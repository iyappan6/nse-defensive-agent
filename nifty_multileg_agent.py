import io
import os
import json
import math
import time
import sqlite3
import argparse
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from scipy.stats import norm
from pathlib import Path
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError, APIError

# ==========================================
# 1. CONFIGURATION & WIN-AND-WIN GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "multileg_trades.db")

STARTING_CAPITAL = 100000.0
LOT_SIZE = 65                   # Nifty 50 lot size (2026 series)
NUM_LOTS = 1
RISK_FREE_RATE = 0.065

DEBIT_TARGET_PCT = 0.28         # +28% target on net debit / strangle
DEBIT_SL_PCT = 0.14             # -14% defined-risk stop-loss (~1:2 reward-to-risk)
TRAIL_TRIGGER_PCT = 0.10        # Start Win-and-Win lock once up +10%
TRAIL_LOCK_RATIO = 0.65         # Lock 65% of peak profit above entry once triggered

CREDIT_TARGET_DECAY_PCT = 0.45  # Capture 45% of credit collected
CREDIT_SL_EXPANSION_PCT = 0.35  # Stop-loss if buyback expands +35% over credit

MAX_TRADES_PER_DAY = 2
POST_SL_COOLDOWN_MINS = 30
MIN_BASE_CONFIDENCE = 64        # Lowered from 72 so valid setups trigger more often

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def get_required_confidence(strategy_name: str, adaptation: dict) -> int:
    min_conf = MIN_BASE_CONFIDENCE + adaptation.get("vix_conf_shift", 0)
    wr = adaptation.get("strat_win_rates", {}).get(strategy_name)
    if wr is not None:
        if wr < 45.0:
            min_conf += 10
        elif wr >= 65.0:
            min_conf -= 4
    return max(60, min(88, int(min_conf)))


def analyze_chart_with_ai(snapshot: dict, chart_png_bytes: bytes, adaptation: dict = None) -> TradeSignal:
    adaptation = adaptation or {}
    win_rate_context = json.dumps(adaptation.get("strat_win_rates", {}))

    prompt = f"""
    You are an active yet disciplined Nifty 50 derivatives strategist.
    Inspect BOTH the attached 4-panel 5-minute chart image AND the live market & volatility metrics below.
    Historical Strategy Win Rates: {win_rate_context}

    Select a DEFINED-RISK strategy whenever a clean regime setup exists (do NOT default to HOLD on minor noise):
    - REGIME A (TRENDING_UP / TRENDING_DOWN, ADX >= 15):
      * BULL_CALL_SPREAD (strike_preference="MULTI_LEG") when 5m spot > EMA_9 >= EMA_21 or 15m trend is BULLISH / turning up with RSI < 74.
      * BEAR_PUT_SPREAD (strike_preference="MULTI_LEG") when 5m spot < EMA_9 <= EMA_21 or 15m trend is BEARISH / turning down with RSI > 26.
      * BUY_CE or BUY_PE (strike_preference="ATM" or "ITM") for sharp breakout/pullback/reversal momentum.
    - REGIME B (RANGING_CHOP, ADX < 24):
      * IRON_CONDOR (strike_preference="MULTI_LEG", setup_trigger="LOW_ADX_RANGE_DECAY") when ADX < 24, VIX >= 10.5, and RSI is roughly between 36 and 64 inside intraday/PDH-PDL bounds.
      * IRON_BUTTERFLY (strike_preference="MULTI_LEG", setup_trigger="LOW_ADX_RANGE_DECAY") when ADX < 20, VIX >= 11.0, and price is pinning near ATM / EMA 21.
    - REGIME C (SQUEEZE_VOLATILE):
      * LONG_STRANGLE (strike_preference="MULTI_LEG", setup_trigger="VOLATILITY_COMPRESSION_STRANGLE") when bollinger_bands.state in ("TIGHT_SQUEEZE", "SQUEEZE_RELEASE_BREAKOUT") and VIX is between 10.0 and 18.0.
    - Emit HOLD (setup_trigger="NONE") ONLY if VIX < 9.5 or past 14:50 IST.

    Live Market, Volatility & Multi-Panel Technical Metrics:
    {json.dumps(snapshot, indent=2)}
    """

    if not client:
        spot = snapshot["spot_price"]
        e9, e21 = snapshot["ema_9_5m"], snapshot["ema_21_5m"]
        adx = snapshot["adx_trend_strength"]["adx_14"]
        if spot > e9 and e9 >= e21 and adx >= 15:
            return TradeSignal(
                action="BULL_CALL_SPREAD",
                setup_trigger="MTF_TREND_PULLBACK",
                strike_preference="MULTI_LEG",
                confidence=70,
                market_regime="TRENDING_UP",
                chart_pattern_read="5m bullish EMA stack with trend strength.",
                reasoning="Bullish EMA alignment supports a defined-risk Bull Call Spread.",
            )
        if spot < e9 and e9 <= e21 and adx >= 15:
            return TradeSignal(
                action="BEAR_PUT_SPREAD",
                setup_trigger="MTF_TREND_PULLBACK",
                strike_preference="MULTI_LEG",
                confidence=70,
                market_regime="TRENDING_DOWN",
                chart_pattern_read="5m bearish EMA stack with trend strength.",
                reasoning="Bearish EMA alignment supports a defined-risk Bear Put Spread.",
            )
        return TradeSignal(
            action="IRON_CONDOR",
            setup_trigger="LOW_ADX_RANGE_DECAY",
            strike_preference="MULTI_LEG",
            confidence=68,
            market_regime="RANGING_CHOP",
            chart_pattern_read="Contained range with moderate ADX.",
            reasoning="Rangebound conditions fit a defined-risk Iron Condor.",
        )

    contents = [
        prompt,
        types.Part.from_bytes(data=chart_png_bytes, mime_type="image/png"),
    ]

    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TradeSignal,
                        temperature=0.15,
                    ),
                )
                return TradeSignal.model_validate_json(response.text)
            except (ServerError, ClientError, APIError) as e:
                last_error = e
                if getattr(e, "code", None) == 404:
                    break
                if getattr(e, "code", None) in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                raise
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)
                continue

    print(f"All Gemini models unavailable after retries ({last_error}). Defaulting to HOLD.", flush=True)
    return TradeSignal(
        action="HOLD",
        setup_trigger="NONE",
        strike_preference="MULTI_LEG",
        confidence=0,
        market_regime="SQUEEZE_VOLATILE",
        chart_pattern_read="Unavailable due to temporary API/network drop.",
        reasoning="Skipped entry due to temporary Gemini API/network drop.",
    )
