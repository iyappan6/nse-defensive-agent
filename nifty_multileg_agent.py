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

# Asymmetric "Win-and-Win" Payoff Guardrails
DEBIT_TARGET_PCT = 0.28         # +28% target on net debit / strangle
DEBIT_SL_PCT = 0.14             # -14% defined-risk stop-loss (~1:2 reward-to-risk)
TRAIL_TRIGGER_PCT = 0.10        # Start Win-and-Win lock once up +10%
TRAIL_LOCK_RATIO = 0.65         # Lock 65% of peak profit above entry once triggered

CREDIT_TARGET_DECAY_PCT = 0.45  # Capture 45% of credit collected on Iron Condor / Butterfly
CREDIT_SL_EXPANSION_PCT = 0.35  # Stop-loss if buyback cost expands +35% over credit

MAX_TRADES_PER_DAY = 2
POST_SL_COOLDOWN_MINS = 30
MIN_BASE_CONFIDENCE = 64

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# ==========================================
# 2. SCHEMA & TELEGRAM NOTIFICATION HELPER
# ==========================================
class TradeSignal(BaseModel):
    action: str = Field(
        description=(
            "BUY_CE, BUY_PE, IRON_CONDOR, IRON_BUTTERFLY, "
            "LONG_STRANGLE, BULL_CALL_SPREAD, BEAR_PUT_SPREAD, or HOLD"
        )
    )
    setup_trigger: str = Field(
        description=(
            "ORB_BREAKOUT, GAP_AND_GO_CONTINUATION, MTF_TREND_PULLBACK, "
            "PDH_PDL_REVERSAL, BB_SQUEEZE_EXPANSION, FIB_GOLDEN_ZONE, "
            "SUPERTREND_MACD_FLIP, LOW_ADX_RANGE_DECAY, "
            "VOLATILITY_COMPRESSION_STRANGLE, or NONE"
        )
    )
    strike_preference: str = Field(description="ATM, ITM, or MULTI_LEG")
    confidence: int = Field(description="Confidence score 0-100")
    market_regime: str = Field(description="TRENDING_UP, TRENDING_DOWN, RANGING_CHOP, or SQUEEZE_VOLATILE")
    chart_pattern_read: str = Field(
        description="Visual reading of candlestick structure, Bollinger Bands, Supertrend, Fibonacci, MACD, and ADX"
    )
    reasoning: str = Field(
        description="Concise institutional justification explaining why this single-leg or multi-leg structure fits the current market regime"
    )


def send_telegram(msg: str, photo_bytes: bytes = None):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg, flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

    if photo_bytes:
        photo_url = f"{base_url}/sendPhoto"
        caption = msg if len(msg) <= 1020 else msg[:1017] + "..."
        files = {"photo": ("nifty_multileg_chart.png", photo_bytes, "image/png")}
        data = {"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"}
        try:
            resp = requests.post(photo_url, data=data, files=files, timeout=15)
            resp.raise_for_status()
            print("Telegram sendPhoto delivered successfully.", flush=True)
            return
        except Exception as e:
            print(f"Telegram sendPhoto failed ({e}); falling back to sendMessage.", flush=True)

    text_url = f"{base_url}/sendMessage"
    try:
        resp = requests.post(
            text_url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg[:4090],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=12,
        )
        resp.raise_for_status()
        print("Telegram sendMessage delivered successfully.", flush=True)
    except Exception as e:
        print(f"Telegram sendMessage failed: {e}", flush=True)


# ==========================================
# 3. SQLITE LEDGER & DYNAMIC ADAPTATION ENGINE
# ==========================================
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                exit_timestamp TEXT,
                symbol TEXT,
                strike REAL,
                opt_type TEXT,
                qty INTEGER,
                entry_price REAL,
                peak_price REAL,
                stop_loss REAL,
                target_price REAL,
                exit_price REAL,
                pnl REAL,
                status TEXT,
                exit_reason TEXT,
                strategy TEXT,
                ai_reasoning TEXT,
                legs_json TEXT,
                is_credit INTEGER DEFAULT 0
            )
        """)


def get_virtual_balance() -> float:
    with sqlite3.connect(DB_PATH) as conn:
        realized_pnl = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'CLOSED'"
        ).fetchone()[0]
    return round(STARTING_CAPITAL + float(realized_pnl or 0.0), 2)


def get_open_trade() -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def compute_dynamic_adaptation(snapshot: dict) -> dict:
    vix = float(snapshot.get("india_vix", 14.0))
    adx = float(snapshot.get("adx_trend_strength", {}).get("adx_14", 20.0))

    vix_conf_shift = 4 if vix >= 19.0 else (-2 if 11.0 <= vix <= 17.5 else 2)
    target_boost = 0.05 if (adx >= 25.0 and vix < 19.0) else 0.0
    sl_tighten = 0.02 if vix >= 19.0 else 0.0

    strat_win_rates = {}
    try:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT strategy, pnl FROM trades WHERE status = 'CLOSED' ORDER BY id DESC LIMIT 40"
            ).fetchall()

        grouped: dict[str, list[float]] = {}
        for strat_tag, pnl in rows:
            base_strat = (strat_tag or "").split(":")[0].strip()
            if base_strat:
                grouped.setdefault(base_strat, []).append(float(pnl or 0.0))

        for s, pnls in grouped.items():
            if len(pnls) >= 3:
                wins = sum(1 for p in pnls if p > 0)
                strat_win_rates[s] = round((wins / len(pnls)) * 100.0, 1)
    except Exception as e:
        print(f"Adaptation DB read fallback: {e}", flush=True)

    return {
        "vix_conf_shift": vix_conf_shift,
        "debit_target_pct": round(DEBIT_TARGET_PCT + target_boost, 3),
        "debit_sl_pct": round(max(0.08, DEBIT_SL_PCT - sl_tighten), 3),
        "credit_target_pct": round(CREDIT_TARGET_DECAY_PCT + (0.05 if vix < 15.0 else 0.0), 3),
        "credit_sl_pct": round(max(0.25, CREDIT_SL_EXPANSION_PCT - (0.05 if vix >= 18.0 else 0.0)), 3),
        "strat_win_rates": strat_win_rates,
    }


def get_required_confidence(strategy_name: str, adaptation: dict) -> int:
    min_conf = MIN_BASE_CONFIDENCE + adaptation.get("vix_conf_shift", 0)
    wr = adaptation.get("strat_win_rates", {}).get(strategy_name)
    if wr is not None:
        if wr < 45.0:
            min_conf += 10
        elif wr >= 65.0:
            min_conf -= 4
    return max(60, min(88, int(min_conf)))


def check_daily_guardrails() -> tuple[bool, str]:
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        trades_today = conn.execute(
            "SELECT COUNT(*) AS cnt FROM trades WHERE timestamp LIKE ?",
            (f"{today_prefix}%",),
        ).fetchone()["cnt"]
        if trades_today >= MAX_TRADES_PER_DAY:
            return False, f"Daily trade limit reached ({trades_today}/{MAX_TRADES_PER_DAY} trades used today)."

        last_closed = conn.execute("""
            SELECT exit_timestamp, exit_reason, pnl
            FROM trades
            WHERE status = 'CLOSED' AND timestamp LIKE ?
            ORDER BY id DESC LIMIT 1
        """, (f"{today_prefix}%",)).fetchone()

    if last_closed and last_closed["exit_timestamp"]:
        is_sl_loss = (last_closed["pnl"] is not None and float(last_closed["pnl"]) < 0) or (
            "STOP LOSS" in (last_closed["exit_reason"] or "")
        )
        if is_sl_loss:
            raw_ts = last_closed["exit_timestamp"].replace(" IST", "")
            last_exit_dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            elapsed_mins = (datetime.now(IST) - last_exit_dt).total_seconds() / 60.0
            if elapsed_mins < POST_SL_COOLDOWN_MINS:
                remaining = int(math.ceil(POST_SL_COOLDOWN_MINS - elapsed_mins))
                return False, f"Post-SL cooldown active ({remaining} min remaining of {POST_SL_COOLDOWN_MINS} min)."

    return True, "OK"


def log_open_trade(
    symbol: str, strike: float, opt_type: str, qty: int,
    entry_price: float, stop_loss: float, target_price: float,
    strategy: str, reasoning: str, legs: list[dict], is_credit: bool = False
) -> int:
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("""
            INSERT INTO trades (
                timestamp, symbol, strike, opt_type, qty, entry_price,
                peak_price, stop_loss, target_price, status, strategy, ai_reasoning,
                legs_json, is_credit
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)
        """, (
            now_ist, symbol, strike, opt_type, qty, entry_price,
            entry_price, stop_loss, target_price, strategy, reasoning,
            json.dumps(legs), 1 if is_credit else 0
        ))
        return cur.lastrowid


def update_trailing_levels(trade_id: int, peak_price: float, stop_loss: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?",
            (peak_price, stop_loss, trade_id),
        )


def log_close_trade(trade_id: int, exit_price: float, pnl: float, reason: str):
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            UPDATE trades
            SET exit_timestamp = ?, exit_price = ?, pnl = ?, status = 'CLOSED', exit_reason = ?
            WHERE id = ?
        """, (now_ist, round(exit_price, 2), round(pnl, 2), reason, trade_id))


# ==========================================
# 4. SYNTHETIC MULTI-LEG OPTION PRICER (BLACK-SCHOLES)
# ==========================================
def get_days_to_weekly_expiry() -> float:
    now = datetime.now(IST)
    days_ahead = (1 - now.weekday()) % 7  # Tuesday = 1
    if days_ahead == 0 and (now.hour > 15 or (now.hour == 15 and now.minute >= 30)):
        days_ahead = 7
    expiry = (now + timedelta(days=days_ahead)).replace(hour=15, minute=30, second=0, microsecond=0)
    seconds_left = max((expiry - now).total_seconds(), 300.0)
    return seconds_left / (365.0 * 24.0 * 3600.0)


def black_scholes_option_price(spot: float, strike: float, vix: float, option_type: str) -> float:
    T = get_days_to_weekly_expiry()
    sigma = max(float(vix) / 100.0, 0.08)
    r = RISK_FREE_RATE
    s_val = max(float(spot), 1.0)
    k_val = max(float(strike), 1.0)

    d1 = (math.log(s_val / k_val) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type.upper() in ("CE", "CALL"):
        price = s_val * norm.cdf(d1) - k_val * math.exp(-r * T) * norm.cdf(d2)
    else:
        price = k_val * math.exp(-r * T) * norm.cdf(-d2) - s_val * norm.cdf(-d1)

    return round(max(float(price), 1.0), 2)


def build_strategy_legs(spot: float, strategy_type: str, strike_preference: str = "ATM") -> tuple[str, list[dict], bool, float]:
    atm = int(round(spot / 50.0) * 50)

    if strategy_type == "BUY_CE":
        strike = atm - 50 if strike_preference == "ITM" else atm
        return f"NIFTY_{strike}_CE", [{"side": "BUY", "strike": float(strike), "opt_type": "CE"}], False, 0.0

    if strategy_type == "BUY_PE":
        strike = atm + 50 if strike_preference == "ITM" else atm
        return f"NIFTY_{strike}_PE", [{"side": "BUY", "strike": float(strike), "opt_type": "PE"}], False, 0.0

    if strategy_type == "BULL_CALL_SPREAD":
        long_ce, short_ce = atm, atm + 200
        return (
            f"BULL_CALL_{long_ce}/{short_ce}_CE",
            [
                {"side": "BUY", "strike": float(long_ce), "opt_type": "CE"},
                {"side": "SELL", "strike": float(short_ce), "opt_type": "CE"},
            ],
            False,
            0.0,
        )

    if strategy_type == "BEAR_PUT_SPREAD":
        long_pe, short_pe = atm, atm - 200
        return (
            f"BEAR_PUT_{long_pe}/{short_pe}_PE",
            [
                {"side": "BUY", "strike": float(long_pe), "opt_type": "PE"},
                {"side": "SELL", "strike": float(short_pe), "opt_type": "PE"},
            ],
            False,
            0.0,
        )

    if strategy_type == "LONG_STRANGLE":
        ce_strike, pe_strike = atm + 100, atm - 100
        return (
            f"STRANGLE_{pe_strike}PE_{ce_strike}CE",
            [
                {"side": "BUY", "strike": float(ce_strike), "opt_type": "CE"},
                {"side": "BUY", "strike": float(pe_strike), "opt_type": "PE"},
            ],
            False,
            0.0,
        )

    if strategy_type == "IRON_CONDOR":
        short_ce, long_ce = atm + 150, atm + 350
        short_pe, long_pe = atm - 150, atm - 350
        return (
            f"IC_{long_pe}/{short_pe}PE_{short_ce}/{long_ce}CE",
            [
                {"side": "SELL", "strike": float(short_ce), "opt_type": "CE"},
                {"side": "BUY", "strike": float(long_ce), "opt_type": "CE"},
                {"side": "SELL", "strike": float(short_pe), "opt_type": "PE"},
                {"side": "BUY", "strike": float(long_pe), "opt_type": "PE"},
            ],
            True,
            200.0 * LOT_SIZE,
        )

    if strategy_type == "IRON_BUTTERFLY":
        short_strike, long_ce, long_pe = atm, atm + 250, atm - 250
        return (
            f"IBF_{long_pe}PE_{short_strike}ATM_{long_ce}CE",
            [
                {"side": "SELL", "strike": float(short_strike), "opt_type": "CE"},
                {"side": "BUY", "strike": float(long_ce), "opt_type": "CE"},
                {"side": "SELL", "strike": float(short_strike), "opt_type": "PE"},
                {"side": "BUY", "strike": float(long_pe), "opt_type": "PE"},
            ],
            True,
            250.0 * LOT_SIZE,
        )

    raise ValueError(f"Unsupported strategy_type: {strategy_type}")


def price_multi_leg_structure(spot: float, vix: float, legs: list[dict], is_credit: bool) -> float:
    net_long_minus_short = 0.0
    for leg in legs:
        prem = black_scholes_option_price(spot, leg["strike"], vix, leg["opt_type"])
        if leg["side"] == "BUY":
            net_long_minus_short += prem
        else:
            net_long_minus_short -= prem

    return round(max(-net_long_minus_short if is_credit else net_long_minus_short, 0.5), 2)


# ==========================================
# 5. MULTI-INDICATOR & PATTERN DETECTION ENGINE
# ==========================================
def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + (multiplier * atr)
    lower_basic = hl2 - (multiplier * atr)

    upper_band = upper_basic.copy()
    lower_band = lower_basic.copy()
    direction = pd.Series(1, index=df.index, dtype=int)
    supertrend = pd.Series(np.nan, index=df.index, dtype=float)

    for i in range(1, len(df)):
        lower_band.iloc[i] = (
            lower_basic.iloc[i]
            if (lower_basic.iloc[i] > lower_band.iloc[i - 1] or close.iloc[i - 1] < lower_band.iloc[i - 1])
            else lower_band.iloc[i - 1]
        )
        upper_band.iloc[i] = (
            upper_basic.iloc[i]
            if (upper_basic.iloc[i] < upper_band.iloc[i - 1] or close.iloc[i - 1] > upper_band.iloc[i - 1])
            else upper_band.iloc[i - 1]
        )
        if direction.iloc[i - 1] == 1:
            direction.iloc[i] = -1 if close.iloc[i] < lower_band.iloc[i] else 1
        else:
            direction.iloc[i] = 1 if close.iloc[i] > upper_band.iloc[i] else -1
        supertrend.iloc[i] = lower_band.iloc[i] if direction.iloc[i] == 1 else upper_band.iloc[i]

    return supertrend, direction


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di


def classify_candle_pattern(row: pd.Series, prev_row: pd.Series) -> dict:
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    po, pc = float(prev_row["Open"]), float(prev_row["Close"])

    total_range = max(h - l, 0.05)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    body_pct = round((body / total_range) * 100, 1)
    upper_wick_pct = round((upper_wick / total_range) * 100, 1)
    lower_wick_pct = round((lower_wick / total_range) * 100, 1)
    is_green = c >= o

    pattern = "STANDARD_CANDLE"
    if body_pct <= 15:
        pattern = "DOJI_INDECISION"
    elif lower_wick_pct >= 55 and body_pct <= 30:
        pattern = "BULLISH_HAMMER_REJECTION"
    elif upper_wick_pct >= 55 and body_pct <= 30:
        pattern = "BEARISH_SHOOTING_STAR_REJECTION"
    elif body_pct >= 75 and is_green:
        pattern = "BULLISH_MARUBOZU_MOMENTUM"
    elif body_pct >= 75 and not is_green:
        pattern = "BEARISH_MARUBOZU_MOMENTUM"
    elif is_green and pc < po and c > po and o <= pc:
        pattern = "BULLISH_ENGULFING"
    elif not is_green and pc > po and c < po and o >= pc:
        pattern = "BEARISH_ENGULFING"

    return {
        "pattern": pattern,
        "direction": "GREEN" if is_green else "RED",
        "body_pct": body_pct,
        "upper_wick_pct": upper_wick_pct,
        "lower_wick_pct": lower_wick_pct,
    }


def detect_rsi_divergence(df: pd.DataFrame, lookback: int = 12) -> str:
    sub = df.tail(lookback)
    if len(sub) < lookback:
        return "NONE"
    half = lookback // 2
    first_half, second_half = sub.iloc[:half], sub.iloc[half:]

    if second_half["Low"].min() < first_half["Low"].min() and second_half["RSI_14"].min() > (first_half["RSI_14"].min() + 2.0):
        return "BULLISH_RSI_DIVERGENCE"
    if second_half["High"].max() > first_half["High"].max() and second_half["RSI_14"].max() < (first_half["RSI_14"].max() - 2.0):
        return "BEARISH_RSI_DIVERGENCE"
    return "NONE"


def fetch_market_data() -> tuple[dict, pd.DataFrame]:
    nifty = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    vix_df = yf.download("^INDIAVIX", period="2d", interval="15m", progress=False)

    if nifty is None or nifty.empty:
        raise ValueError("Unable to fetch Nifty 50 data from Yahoo Finance.")

    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    if vix_df is not None and not vix_df.empty and isinstance(vix_df.columns, pd.MultiIndex):
        vix_df.columns = vix_df.columns.get_level_values(0)

    if nifty.index.tz is None:
        nifty.index = nifty.index.tz_localize("UTC").tz_convert(IST)
    else:
        nifty.index = nifty.index.tz_convert(IST)

    nifty = nifty[~nifty.index.duplicated(keep="last")].sort_index()
    nifty = nifty[["Open", "High", "Low", "Close"]].dropna(subset=["Open", "High", "Low", "Close"])

    nifty["trade_date"] = nifty.index.date
    unique_dates = sorted(nifty["trade_date"].unique())
    latest_date = unique_dates[-1]

    if len(unique_dates) >= 2:
        prev_day_df = nifty[nifty["trade_date"] == unique_dates[-2]]
        pdh = round(float(prev_day_df["High"].max()), 2)
        pdl = round(float(prev_day_df["Low"].min()), 2)
        pdc = round(float(prev_day_df["Close"].iloc[-1]), 2)
    else:
        pdh = round(float(nifty["High"].max()), 2)
        pdl = round(float(nifty["Low"].min()), 2)
        pdc = round(float(nifty["Close"].iloc[0]), 2)

    today_df = nifty[nifty["trade_date"] == latest_date]
    day_high = round(float(today_df["High"].max()), 2) if not today_df.empty else pdh
    day_low = round(float(today_df["Low"].min()), 2) if not today_df.empty else pdl
    today_open = round(float(today_df["Open"].iloc[0]), 2) if not today_df.empty else pdc
    opening_gap_pts = round(today_open - pdc, 2)

    orb_window = today_df[(today_df.index.time >= dt_time(9, 15)) & (today_df.index.time < dt_time(9, 30))]
    orb_ready = len(orb_window) >= 3
    orb_high = round(float(orb_window["High"].max()), 2) if orb_ready else day_high
    orb_low = round(float(orb_window["Low"].min()), 2) if orb_ready else day_low

    nifty["EMA_9"] = nifty["Close"].ewm(span=9, adjust=False).mean()
    nifty["EMA_21"] = nifty["Close"].ewm(span=21, adjust=False).mean()
    nifty["EMA_50"] = nifty["Close"].ewm(span=50, adjust=False).mean()

    nifty["BB_MID"] = nifty["Close"].rolling(window=20).mean()
    bb_std = nifty["Close"].rolling(window=20).std()
    nifty["BB_UPPER"] = nifty["BB_MID"] + (2.0 * bb_std)
    nifty["BB_LOWER"] = nifty["BB_MID"] - (2.0 * bb_std)
    nifty["BB_WIDTH_PCT"] = ((nifty["BB_UPPER"] - nifty["BB_LOWER"]) / nifty["BB_MID"].replace(0, np.nan)) * 100

    nifty["SUPERTREND"], nifty["ST_DIR"] = compute_supertrend(nifty, period=10, multiplier=3.0)

    delta = nifty["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    nifty["RSI_14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    ema_12 = nifty["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = nifty["Close"].ewm(span=26, adjust=False).mean()
    nifty["MACD"] = ema_12 - ema_26
    nifty["MACD_SIGNAL"] = nifty["MACD"].ewm(span=9, adjust=False).mean()
    nifty["MACD_HIST"] = nifty["MACD"] - nifty["MACD_SIGNAL"]

    prev_close = nifty["Close"].shift(1)
    tr = pd.concat([(nifty["High"] - nifty["Low"]), (nifty["High"] - prev_close).abs(), (nifty["Low"] - prev_close).abs()], axis=1).max(axis=1)
    nifty["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    nifty["ATR_SMA_20"] = nifty["ATR_14"].rolling(window=20).mean()
    nifty["ADX_14"], nifty["PLUS_DI"], nifty["MINUS_DI"] = compute_adx(nifty, period=14)

    df_15m = nifty[["Open", "High", "Low", "Close"]].resample("15min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()
    df_15m["EMA_9_15M"] = df_15m["Close"].ewm(span=9, adjust=False).mean()
    df_15m["EMA_21_15M"] = df_15m["Close"].ewm(span=21, adjust=False).mean()

    latest_15m = df_15m.iloc[-1]
    c15 = float(latest_15m["Close"])
    e9_15 = float(latest_15m["EMA_9_15M"])
    e21_15 = float(latest_15m["EMA_21_15M"])
    trend_15m = "BULLISH" if c15 > e9_15 > e21_15 else ("BEARISH" if c15 < e9_15 < e21_15 else "NEUTRAL_OR_CHOPPY")

    nifty = nifty.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "ATR_14", "MACD", "BB_UPPER", "ADX_14"])

    latest, prev = nifty.iloc[-1], nifty.iloc[-2]
    spot = round(float(latest["Close"]), 2)
    atr_val = round(float(latest["ATR_14"]), 2)
    atr_avg = round(float(latest["ATR_SMA_20"]), 2) if pd.notna(latest["ATR_SMA_20"]) else atr_val

    vix_clean = vix_df["Close"].dropna() if (vix_df is not None and not vix_df.empty and "Close" in vix_df) else pd.Series(dtype=float)
    current_vix = float(vix_clean.iloc[-1]) if not vix_clean.empty else 14.0

    swing_range = max(day_high - day_low, 1.0)
    fib_levels = {
        "fib_382": round(day_high - 0.382 * swing_range, 2),
        "fib_500": round(day_high - 0.500 * swing_range, 2),
        "fib_618": round(day_high - 0.618 * swing_range, 2),
    }

    st_now, st_prev = int(latest["ST_DIR"]), int(prev["ST_DIR"])
    st_flip = (
        "FLIPPED_BULLISH_NOW" if (st_now == 1 and st_prev == -1)
        else ("FLIPPED_BEARISH_NOW" if (st_now == -1 and st_prev == 1) else "NO_RECENT_FLIP")
    )

    bb_width_now = round(float(latest["BB_WIDTH_PCT"]), 3)
    bb_width_prev = round(float(prev["BB_WIDTH_PCT"]), 3)
    bb_width_avg = round(float(nifty["BB_WIDTH_PCT"].tail(20).mean()), 3)
    if bb_width_now < (bb_width_avg * 0.80):
        bb_state = "TIGHT_SQUEEZE"
    elif bb_width_now > bb_width_prev and (spot > float(latest["BB_UPPER"]) or spot < float(latest["BB_LOWER"])):
        bb_state = "SQUEEZE_RELEASE_BREAKOUT"
    else:
        bb_state = "NORMAL_EXPANSION"

    macd_hist_now = round(float(latest["MACD_HIST"]), 2)
    macd_hist_prev = round(float(prev["MACD_HIST"]), 2)
    macd_momentum = (
        "BULLISH_EXPANDING" if macd_hist_now > 0 and macd_hist_now > macd_hist_prev
        else "BEARISH_EXPANDING" if macd_hist_now < 0 and macd_hist_now < macd_hist_prev
        else "CONTRACTING_OR_CROSSING"
    )

    candle_info = classify_candle_pattern(latest, prev)
    rsi_div = detect_rsi_divergence(nifty, lookback=12)

    if not orb_ready:
        orb_status = "FORMING_WAIT_UNTIL_0930"
    elif spot > orb_high:
        orb_status = "BULLISH_BREAKOUT_ABOVE_ORB_HIGH"
    elif spot < orb_low:
        orb_status = "BEARISH_BREAKDOWN_BELOW_ORB_LOW"
    else:
        orb_status = "INSIDE_OPENING_RANGE"

    recent = nifty.tail(8)[["Open", "High", "Low", "Close", "EMA_9", "EMA_21", "RSI_14", "MACD_HIST", "ADX_14"]].round(2)

    snapshot = {
        "current_ist_time": datetime.now(IST).strftime("%H:%M IST"),
        "spot_price": spot,
        "today_open": today_open,
        "prev_day_close": pdc,
        "opening_gap_pts": opening_gap_pts,
        "atm_strike": int(round(spot / 50.0) * 50),
        "india_vix": round(current_vix, 2),
        "days_to_weekly_expiry": round(get_days_to_weekly_expiry() * 365.0, 2),
        "latest_candle_structure": candle_info,
        "ema_9_5m": round(float(latest["EMA_9"]), 2),
        "ema_21_5m": round(float(latest["EMA_21"]), 2),
        "ema_50_5m": round(float(latest["EMA_50"]), 2),
        "supertrend_level": round(float(latest["SUPERTREND"]), 2),
        "supertrend_signal": "BULLISH" if st_now == 1 else "BEARISH",
        "supertrend_flip": st_flip,
        "bollinger_bands": {
            "upper": round(float(latest["BB_UPPER"]), 2),
            "middle": round(float(latest["BB_MID"]), 2),
            "lower": round(float(latest["BB_LOWER"]), 2),
            "width_pct": bb_width_now,
            "state": bb_state,
        },
        "rsi_14_5m": round(float(latest["RSI_14"]), 2),
        "rsi_divergence": rsi_div,
        "macd": {
            "macd_line": round(float(latest["MACD"]), 2),
            "signal_line": round(float(latest["MACD_SIGNAL"]), 2),
            "histogram": macd_hist_now,
            "momentum_state": macd_momentum,
        },
        "adx_trend_strength": {
            "adx_14": round(float(latest["ADX_14"]), 2),
            "plus_di": round(float(latest["PLUS_DI"]), 2),
            "minus_di": round(float(latest["MINUS_DI"]), 2),
            "strong_trend": bool(float(latest["ADX_14"]) >= 25.0),
            "choppy_range": bool(float(latest["ADX_14"]) < 20.0),
        },
        "atr_14_5m": atr_val,
        "atr_20_avg": atr_avg,
        "atr_expanding": bool(atr_val >= atr_avg),
        "trend_15m": trend_15m,
        "ema_9_15m": round(e9_15, 2),
        "ema_21_15m": round(e21_15, 2),
        "orb_ready": orb_ready,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_range_pts": round(orb_high - orb_low, 2),
        "orb_status": orb_status,
        "pdh": pdh,
        "pdl": pdl,
        "day_high": day_high,
        "day_low": day_low,
        "intraday_fibonacci": fib_levels,
        "points_to_pdh": round(pdh - spot, 2),
        "points_above_pdl": round(spot - pdl, 2),
        "recent_candles": recent.to_dict(orient="records"),
    }
    return snapshot, nifty


def generate_chart_image(
    df: pd.DataFrame, pdh: float, pdl: float,
    orb_high: float, orb_low: float, orb_ready: bool,
    fib_levels: dict = None, lookback: int = 60
) -> bytes:
    plot_df = df.tail(lookback).copy()
    rsi_70 = pd.Series(
