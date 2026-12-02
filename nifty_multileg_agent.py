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
    rsi_70 = pd.Series(70.0, index=plot_df.index)
    rsi_30 = pd.Series(30.0, index=plot_df.index)
    adx_25 = pd.Series(25.0, index=plot_df.index)

    st_bull = plot_df["SUPERTREND"].where(plot_df["ST_DIR"] == 1, np.nan)
    st_bear = plot_df["SUPERTREND"].where(plot_df["ST_DIR"] == -1, np.nan)
    hist_colors = ["#0f9d58" if val >= 0 else "#db4437" for val in plot_df["MACD_HIST"]]

    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.2),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.2),
        mpf.make_addplot(plot_df["BB_UPPER"], panel=0, color="#78909c", linestyle=":", width=0.9),
        mpf.make_addplot(plot_df["BB_LOWER"], panel=0, color="#78909c", linestyle=":", width=0.9),
        mpf.make_addplot(st_bull, panel=0, color="#00c853", width=1.5),
        mpf.make_addplot(st_bear, panel=0, color="#ff1744", width=1.5),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI (14)", ylim=(10, 90)),
        mpf.make_addplot(rsi_70, panel=1, color="#d93025", linestyle="--", width=0.7),
        mpf.make_addplot(rsi_30, panel=1, color="#1e8e3e", linestyle="--", width=0.7),
        mpf.make_addplot(plot_df["MACD_HIST"], type="bar", panel=2, color=hist_colors, alpha=0.5, ylabel="MACD"),
        mpf.make_addplot(plot_df["MACD"], panel=2, color="#1a73e8", width=1.1),
        mpf.make_addplot(plot_df["MACD_SIGNAL"], panel=2, color="#ff6d00", width=1.1),
        mpf.make_addplot(plot_df["ADX_14"], panel=3, color="#212121", width=1.3, ylabel="ADX (14)"),
        mpf.make_addplot(plot_df["PLUS_DI"], panel=3, color="#0f9d58", width=0.9),
        mpf.make_addplot(plot_df["MINUS_DI"], panel=3, color="#db4437", width=0.9),
        mpf.make_addplot(adx_25, panel=3, color="#616161", linestyle="--", width=0.7),
    ]

    visible_min, visible_max = plot_df["Low"].min(), plot_df["High"].max()
    margin = (visible_max - visible_min) * 0.6

    hlines_levels, hlines_colors, hlines_styles, level_annotations = [], [], [], []

    def try_add_level(price_val: float, color: str, style: str, label_text: str):
        if (visible_min - margin) <= price_val <= (visible_max + margin):
            hlines_levels.append(price_val)
            hlines_colors.append(color)
            hlines_styles.append(style)
            level_annotations.append((price_val, color, label_text))

    try_add_level(pdh, "#0f9d58", "--", f"PDH {pdh}")
    try_add_level(pdl, "#db4437", "--", f"PDL {pdl}")
    if orb_ready:
        try_add_level(orb_high, "#00838f", "-.", f"ORB-H {orb_high}")
        try_add_level(orb_low, "#6a1b9a", "-.", f"ORB-L {orb_low}")
    if fib_levels:
        try_add_level(fib_levels["fib_500"], "#8d6e63", ":", f"Fib 50% {fib_levels['fib_500']}")
        try_add_level(fib_levels["fib_618"], "#5d4037", ":", f"Fib 61.8% {fib_levels['fib_618']}")

    title_orb = f" | ORB: {orb_low}-{orb_high}" if orb_ready else " | ORB: Forming"
    plot_kwargs = dict(
        type="candle",
        style="yahoo",
        title=f"NIFTY 50 (5m Multi-Leg | Lot {LOT_SIZE}) | PDH: {pdh} | PDL: {pdl}{title_orb}",
        ylabel="Spot Price",
        addplot=apds,
        panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(12, 8),
        figscale=1.05,
        datetime_format="%H:%M",
        xrotation=20,
        returnfig=True,
    )
    if hlines_levels:
        plot_kwargs["hlines"] = dict(
            hlines=hlines_levels,
            colors=hlines_colors,
            linestyle=hlines_styles,
            linewidths=1.2,
        )

    fig, axes = mpf.plot(plot_df, **plot_kwargs)
    ax_price = axes[0]
    for price_val, color, label_text in level_annotations:
        ax_price.text(
            0.5,
            price_val,
            f" {label_text} ",
            color="white",
            fontsize=7.5,
            fontweight="bold",
            va="center",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=color, alpha=0.85, edgecolor="none"),
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ==========================================
# 6. ADAPTIVE DIRECTIONAL + MULTI-LEG AI AGENT
# ==========================================
def analyze_chart_with_ai(snapshot: dict, chart_png_bytes: bytes, adaptation: dict = None) -> TradeSignal:
    adaptation = adaptation or {}
    win_rate_context = json.dumps(adaptation.get("strat_win_rates", {}))

    prompt = f"""
    You are an active yet disciplined Nifty 50 derivatives strategist.
    Inspect BOTH the attached 4-panel 5-minute chart image AND the live market & volatility metrics below.
    Historical Strategy Win Rates: {win_rate_context}

    Select a DEFINED-RISK strategy whenever a clean regime setup exists:
    - REGIME A (TRENDING_UP / TRENDING_DOWN, ADX >= 15):
      * BULL_CALL_SPREAD (strike_preference="MULTI_LEG") when 5m spot > EMA_9 >= EMA_21 or 15m trend is BULLISH / turning up with RSI < 74.
      * BEAR_PUT_SPREAD (strike_preference="MULTI_LEG") when 5m spot < EMA_9 <= EMA_21 or 15m trend is BEARISH / turning down with RSI > 26.
      * BUY_CE or BUY_PE (strike_preference="ATM" or "ITM") for sharp breakout/pullback/reversal momentum.
    - REGIME B (RANGING_CHOP, ADX < 24):
      * IRON_CONDOR (strike_preference="MULTI_LEG", setup_trigger="LOW_ADX_RANGE_DECAY") when ADX < 24, VIX >= 10.5, and RSI is roughly between 36 and 64.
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


# ==========================================
# 7. MANAGE EXISTING OPEN POSITION (WIN-AND-WIN TRAILING)
# ==========================================
def evaluate_open_trade(trade: dict, snapshot: dict):
    legs = json.loads(trade["legs_json"]) if trade.get("legs_json") else [
        {"side": "BUY", "strike": trade["strike"], "opt_type": trade["opt_type"]}
    ]
    is_credit = bool(trade.get("is_credit", 0))

    current_val = price_multi_leg_structure(
        spot=snapshot["spot_price"],
        vix=snapshot["india_vix"],
        legs=legs,
        is_credit=is_credit,
    )

    entry_price = float(trade["entry_price"])
    qty = int(trade["qty"] or LOT_SIZE)
    now_ist = datetime.now(IST)
    exit_reason = None

    if is_credit:
        best_low = min(float(trade["peak_price"]), current_val)
        stop_loss = float(trade["stop_loss"])
        target_price = float(trade["target_price"])

        decay_captured_pct = (entry_price - best_low) / max(entry_price, 0.01)
        if decay_captured_pct >= 0.25:
            locked_gain = decay_captured_pct * TRAIL_LOCK_RATIO
            ratcheted_sl = round(entry_price * (1.0 - locked_gain), 2)
            if ratcheted_sl < stop_loss:
                stop_loss = ratcheted_sl
        if best_low != float(trade["peak_price"]) or stop_loss != float(trade["stop_loss"]):
            update_trailing_levels(trade["id"], best_low, stop_loss)

        if current_val <= target_price:
            exit_reason = "CREDIT TARGET DECAY HIT 🎯"
        elif current_val >= stop_loss:
            exit_reason = "WIN-AND-WIN PROFIT LOCK 🔒" if stop_loss < entry_price else "CREDIT STOP LOSS HIT 🛑"
        elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
            exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"

        pnl = (entry_price - current_val) * qty
        pnl_pct = ((entry_price - current_val) / max(entry_price, 0.01)) * 100.0
    else:
        peak_price = max(float(trade["peak_price"]), current_val)
        stop_loss = float(trade["stop_loss"])
        target_price = float(trade["target_price"])

        peak_gain_pct = (peak_price - entry_price) / max(entry_price, 0.01)
        if peak_gain_pct >= TRAIL_TRIGGER_PCT:
            ratcheted_sl = round(entry_price + ((peak_price - entry_price) * TRAIL_LOCK_RATIO), 2)
            if ratcheted_sl > stop_loss:
                stop_loss = ratcheted_sl
        if peak_price != float(trade["peak_price"]) or stop_loss != float(trade["stop_loss"]):
            update_trailing_levels(trade["id"], peak_price, stop_loss)

        if current_val >= target_price:
            exit_reason = "TARGET PROFIT HIT 🎯"
        elif current_val <= stop_loss:
            exit_reason = "WIN-AND-WIN PROFIT LOCK 🔒" if stop_loss > entry_price else "STOP LOSS HIT 🛑"
        elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
            exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"

        pnl = (current_val - entry_price) * qty
        pnl_pct = ((current_val - entry_price) / max(entry_price, 0.01)) * 100.0

    if exit_reason:
        log_close_trade(trade["id"], current_val, pnl, exit_reason)
        new_balance = get_virtual_balance()

        status_icon = "✅" if pnl >= 0 else "❌"
        entry_label = "Credit Received" if is_credit else "Net Debit Paid"
        exit_label = "Buyback Cost" if is_credit else "Exit Value"
        sell_msg = (
            f"{status_icon} <b>[MULTI-LEG ORDER - CLOSED]</b>\n"
            f"<b>Structure:</b> {trade['symbol']} ({trade.get('strategy', 'N/A')})\n"
            f"<b>Reason:</b> {exit_reason}\n"
            f"<b>{entry_label}:</b> ₹{entry_price:.2f} | <b>{exit_label}:</b> ₹{current_val:.2f} ({pnl_pct:+.2f}%)\n"
            f"<b>Qty:</b> {qty} | <b>Realized P&amp;L:</b> ₹{pnl:,.2f}\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']}\n"
            f"<b>Updated Virtual Balance:</b> ₹{new_balance:,.2f}"
        )
        print(sell_msg, flush=True)
        send_telegram(sell_msg)
    else:
        hold_pos_msg = (
            f"📊 Holding {trade['symbol']} [{trade.get('strategy')}] | Entry: ₹{entry_price:.2f} | "
            f"Current: ₹{current_val:.2f} | SL: ₹{stop_loss:.2f} | "
            f"Target: ₹{target_price:.2f} | Unrealized P&amp;L: ₹{pnl:,.2f}"
        )
        print(hold_pos_msg, flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_pos_msg)


# ==========================================
# 8. SINGLE CYCLE & 60s/5m BURST LOOP
# ==========================================
def format_legs_summary(legs: list[dict], spot: float, vix: float) -> str:
    parts = []
    for leg in legs:
        prem = black_scholes_option_price(spot, leg["strike"], vix, leg["opt_type"])
        parts.append(f"{leg['side']} {int(leg['strike'])}{leg['opt_type']} @ ₹{prem:.1f}")
    return " | ".join(parts)


def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    now_ist = datetime.now(IST)
    print(f"\n[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] DB: {DB_PATH} | Lot: {LOT_SIZE}", flush=True)

    snapshot, nifty_df = fetch_market_data()
    open_trade = get_open_trade()

    if open_trade and not test_mode:
        evaluate_open_trade(open_trade, snapshot)
        return True

    if not test_mode:
        if now_ist.weekday() >= 5:
            print("Weekend detected (NSE closed). Exiting burst early.", flush=True)
            return False
        if now_ist.time() < dt_time(9, 15) or now_ist.time() >= dt_time(15, 25):
            print("Outside NSE active trading window (09:15–15:25 IST). Exiting burst early.", flush=True)
            return False
        if now_ist.time() < dt_time(9, 30):
            print("Waiting for 09:30 AM IST opening range completion.", flush=True)
            return True
        if now_ist.time() >= dt_time(15, 5):
            print("Past 03:05 PM IST cutoff (no open position to square off). Exiting burst early.", flush=True)
            return False

        can_trade, guard_msg = check_daily_guardrails()
        if not can_trade:
            print(f"Trade blocked by risk guardrail: {guard_msg}", flush=True)
            return False

    balance = get_virtual_balance()
    adaptation = compute_dynamic_adaptation(snapshot)
    chart_bytes = generate_chart_image(
        nifty_df,
        pdh=snapshot["pdh"],
        pdl=snapshot["pdl"],
        orb_high=snapshot["orb_high"],
        orb_low=snapshot["orb_low"],
        orb_ready=snapshot["orb_ready"],
        fib_levels=snapshot["intraday_fibonacci"],
        lookback=60,
    )
    signal = analyze_chart_with_ai(snapshot, chart_png_bytes=chart_bytes, adaptation=adaptation)
    req_conf = get_required_confidence(signal.action, adaptation)

    print(
        f"Spot: {snapshot['spot_price']} | Regime: {signal.market_regime} | "
        f"ADX: {snapshot['adx_trend_strength']['adx_14']} | BB: {snapshot['bollinger_bands']['state']} | "
        f"Action: {signal.action} [{signal.setup_trigger}] ({signal.confidence}% vs req {req_conf}%)",
        flush=True,
    )

    if test_mode:
        legs_preview = ""
        if signal.action != "HOLD":
            _, legs_list, _, _ = build_strategy_legs(snapshot["spot_price"], signal.action, signal.strike_preference)
            legs_preview = f"\n<b>Proposed Legs:</b> {format_legs_summary(legs_list, snapshot['spot_price'], snapshot['india_vix'])}"

        test_msg = (
            f"🧪 <b>[MULTI-LEG TEST SCAN]</b>\n"
            f"<b>Strategy Pick:</b> {signal.action} ({signal.confidence}% | Req: {req_conf}%)\n"
            f"<b>Regime:</b> {signal.market_regime} | <b>Trigger:</b> {signal.setup_trigger}\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']} | <b>Gap:</b> {snapshot['opening_gap_pts']:+.1f} pts | <b>VIX:</b> {snapshot['india_vix']}\n"
            f"<b>15m Trend:</b> {snapshot['trend_15m']} | <b>ST:</b> {snapshot['supertrend_signal']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}{legs_preview}\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>AI Setup:</b> {signal.reasoning}"
        )
        print(f"Chart Read: {signal.chart_pattern_read}\nReasoning: {signal.reasoning}", flush=True)
        send_telegram(test_msg, photo_bytes=chart_bytes)
        return False

    valid_actions = {
        "BUY_CE", "BUY_PE", "IRON_CONDOR", "IRON_BUTTERFLY",
        "LONG_STRANGLE", "BULL_CALL_SPREAD", "BEAR_PUT_SPREAD"
    }

    if signal.action in valid_actions and signal.confidence >= req_conf:
        symbol, legs, is_credit, margin_per_lot = build_strategy_legs(
            snapshot["spot_price"], signal.action, signal.strike_preference
        )
        qty = LOT_SIZE * NUM_LOTS
        entry_price = price_multi_leg_structure(snapshot["spot_price"], snapshot["india_vix"], legs, is_credit)

        capital_needed = (margin_per_lot * NUM_LOTS) if is_credit else (entry_price * qty)
        if capital_needed > balance:
            print(f"Insufficient virtual balance (₹{balance:,.2f}) for ₹{capital_needed:,.2f} capital/margin.", flush=True)
            return False

        if is_credit:
            t_pct = adaptation["credit_target_pct"]
            sl_pct = adaptation["credit_sl_pct"]
            target_price = round(entry_price * (1.0 - t_pct), 2)
            stop_loss = round(entry_price * (1.0 + sl_pct), 2)
            entry_type_str = f"Net Credit: ₹{entry_price:.2f} | Margin Blocked: ₹{capital_needed:,.2f}"
            targets_str = f"<b>Target Buyback (-{int(t_pct*100)}%):</b> ₹{target_price:.2f} | <b>SL (+{int(sl_pct*100)}%):</b> ₹{stop_loss:.2f}"
        else:
            t_pct = adaptation["debit_target_pct"]
            sl_pct = adaptation["debit_sl_pct"]
            target_price = round(entry_price * (1.0 + t_pct), 2)
            stop_loss = round(entry_price * (1.0 - sl_pct), 2)
            entry_type_str = f"Net Debit: ₹{entry_price:.2f} | Order Value: ₹{capital_needed:,.2f}"
            targets_str = f"<b>Target (+{int(t_pct*100)}%):</b> ₹{target_price:.2f} | <b>SL (-{int(sl_pct*100)}%):</b> ₹{stop_loss:.2f}"

        primary_strike = legs[0]["strike"]
        primary_type = signal.action

        log_open_trade(
            symbol=symbol,
            strike=primary_strike,
            opt_type=primary_type,
            qty=qty,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            strategy=f"{signal.action}:{signal.setup_trigger}",
            reasoning=f"{signal.chart_pattern_read} | {signal.reasoning}",
            legs=legs,
            is_credit=is_credit,
        )

        legs_detail = format_legs_summary(legs, snapshot["spot_price"], snapshot["india_vix"])
        buy_msg = (
            f"🟢 <b>[MULTI-LEG ORDER - {signal.action} PLACED]</b>\n"
            f"<b>Structure:</b> {symbol} | <b>Trigger:</b> {signal.setup_trigger}\n"
            f"<b>Legs:</b> {legs_detail}\n"
            f"<b>{entry_type_str}</b> | <b>Qty:</b> {qty}\n"
            f"{targets_str}\n"
            f"<b>Spot:</b> {snapshot['spot_price']} | <b>VIX:</b> {snapshot['india_vix']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}\n"
            f"<b>Confidence:</b> {signal.confidence}% (Gate: {req_conf}%)\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>AI Setup:</b> {signal.reasoning}"
        )
        print(buy_msg, flush=True)
        send_telegram(buy_msg, photo_bytes=chart_bytes)
        return True
    else:
        hold_msg = (
            f"⏸ <b>[MULTI-LEG HOLD - {signal.market_regime}]</b>\n"
            f"<b>Spot:</b> {snapshot['spot_price']} | <b>ST:</b> {snapshot['supertrend_signal']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>Reason:</b> {signal.reasoning}"
        )
        print(f"HOLD ({signal.market_regime}): {signal.chart_pattern_read} -> {signal.reasoning}", flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_msg)
        return True


def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    print(
        f"Starting {burst_minutes}-minute multi-leg burst loop "
        f"(Open-trade poll: {OPEN_TRADE_POLL_SECS}s | Entry scan: {ENTRY_SCAN_BAR_SECS}s)...",
        flush=True,
    )

    while True:
        check_num += 1
        print(f"=== Burst Check #{check_num} ===", flush=True)
        try:
            keep_going = run_single_cycle(test_mode=False)
        except Exception as e:
            print(f"[ERROR] Check #{check_num} failed ({e}); continuing burst...", flush=True)
            keep_going = True

        if not keep_going:
            break

        has_open_trade = get_open_trade() is not None
        now_ist = datetime.now(IST)

        if has_open_trade:
            sleep_secs = OPEN_TRADE_POLL_SECS
            mode_label = "OPEN MULTI-LEG MONITOR (60s)"
        else:
            elapsed_in_bar = (now_ist.minute % 5) * 60 + now_ist.second
            sleep_secs = max(ENTRY_SCAN_BAR_SECS - elapsed_in_bar + 3, 15)
            mode_label = "NEXT 5M CANDLE"

        if time.monotonic() + sleep_secs > deadline:
            print(f"Approaching {burst_minutes}-minute burst end; exiting loop to commit multileg_trades.db.", flush=True)
            break

        print(f"[{mode_label}] Sleeping {sleep_secs}s...", flush=True)
        time.sleep(sleep_secs)

    print("Burst loop complete. Ready to commit multileg_trades.db.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nifty 50 Multi-Leg & Regime Paper Trading Agent")
    parser.add_argument("--test", action="store_true", help="Force a single test scan and send Telegram chart now")
    parser.add_argument(
        "--burst-minutes",
        type=int,
        default=15,
        help="Duration of internal polling burst in minutes (default: 15, use 5 for single check)",
    )
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
