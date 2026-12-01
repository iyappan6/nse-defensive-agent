import io
import os
import html
import json
import time
import socket
import sqlite3
import argparse
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from scipy.stats import norm
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError, APIError

socket.setdefaulttimeout(15)

# ==========================================
# 1. CONFIGURATION & $5,000 HIGH-WIN-RATE GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

EST = ZoneInfo("America/New_York")
SYMBOL = "SPX"
SPOT_TICKER = "^GSPC"
CHAIN_TICKER = "^SPX"

STARTING_CAPITAL = 5000.0       # $5,000 USD virtual capital
MAX_RISK_PER_TRADE_PCT = 0.30   # Max $1,500 risk (30% of $5,000) per defined-risk spread
CONTRACT_MULTIPLIER = 100       # SPX multiplier ($100 per index point)
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042          # ~4.2% US 10Y Treasury yield proxy
SPX_WING_WIDTH = 10.0           # 10-point defined-risk wings ($1,000 max gross width)

# Asymmetric Debit Spread Exit Rules (Survives 5m noise, lets winners run +45%)
DEBIT_TARGET_PCT = 0.45         # +45% profit target (1.5 : 1 reward-to-risk)
DEBIT_SL_PCT = 0.30             # -30% hard stop-loss (prevents normal 5m spread shakeouts)
BREAKEVEN_LOCK_PCT = 0.15       # Move stop-loss to entry price (0% risk) once up +15%
TRAIL_TRIGGER_PCT = 0.25        # Activate trailing profit lock once up +25%
TRAIL_STEP_PCT = 0.08           # Lock profit 8% below peak value

# High-Probability Credit Spread Exit Rules (~84% OTM Win Rate)
CREDIT_TARGET_DECAY_PCT = 0.50  # Close credit spreads at 50% of max credit captured
CREDIT_SL_MULT = 2.00           # Wider 2.0x stop-loss so intraday IV spikes don't shake out

# Anti-Whipsaw & Confluence Thresholds
MIN_CONFIDENCE_GATE = 74        # Selective 74% quality threshold
MIN_DEBIT_ADX = 23.0            # Minimum ADX(14) required for directional debit spreads
LUNCH_CHOP_MIN_ADX = 26.0       # Stricter ADX required during 11:45-13:30 EST lunch lull
MAX_CALL_RSI = 68.0             # Prevent chasing overbought spikes on Bull Call Spreads
MIN_PUT_RSI = 32.0              # Prevent chasing oversold flushes on Bear Put Spreads

MAX_TRADES_PER_DAY = 2          # Max 2 high-conviction SPX spreads per session
POST_SL_COOLDOWN_MINS = 45      # 45m cooldown after any loss to let regime reset
DB_PATH = "spx_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ==========================================
# 2. TELEGRAM, HTML & YFINANCE HELPERS
# ==========================================
def esc(text) -> str:
    return html.escape(str(text), quote=False) if text is not None else ""

def flatten_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is not None and not df.empty and isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df

def safe_last_float(df: pd.DataFrame, col: str = "Close", default: float = 15.0) -> float:
    if df is None or df.empty:
        return default
    clean_df = flatten_yf_df(df)
    if col not in clean_df.columns:
        return default
    s = clean_df[col].dropna()
    if s.empty:
        return default
    val = s.iloc[-1]
    if isinstance(val, pd.Series):
        val = val.iloc[0]
    return float(val)

def send_telegram(msg: str, photo_bytes: bytes = None):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg, flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

    if photo_bytes:
        photo_url = f"{base_url}/sendPhoto"
        caption = msg if len(msg) <= 1020 else msg[:1017] + "..."
        try:
            resp = requests.post(
                photo_url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                files={"photo": ("spx_5m_chart.png", photo_bytes, "image/png")},
                timeout=15,
            )
            resp.raise_for_status()
            if len(msg) > 1020:
                send_telegram(msg, photo_bytes=None)
            return
        except Exception as e:
            print(f"Telegram sendPhoto failed ({e}); falling back to text.", flush=True)

    text_url = f"{base_url}/sendMessage"
    chunks = [msg[i:i + 3900] for i in range(0, len(msg), 3900)]
    for chunk in chunks:
        try:
            resp = requests.post(
                text_url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=12,
            )
            resp.raise_for_status()
        except Exception as e:
            print(f"Telegram sendMessage failed: {e}", flush=True)

# ==========================================
# 3. SQLITE VIRTUAL LEDGER ($5,000 ACCOUNT)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            exit_timestamp TEXT,
            structure_name TEXT,
            strategy_type TEXT,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            entry_price REAL,
            peak_price REAL,
            stop_loss REAL,
            target_price REAL,
            max_risk_usd REAL,
            max_profit_usd REAL,
            breakeven_desc TEXT,
            iv_pct REAL,
            est_win_prob_pct REAL,
            confidence_pct INTEGER DEFAULT 0,
            net_delta REAL,
            net_gamma REAL,
            net_theta REAL,
            net_vega REAL,
            presell_alerted INTEGER DEFAULT 0,
            exit_price REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            legs_json TEXT,
            is_credit INTEGER DEFAULT 0,
            ai_reasoning TEXT
        )
    """)
    c.execute("PRAGMA table_info(trades)")
    cols = {row[1] for row in c.fetchall()}
    if "confidence_pct" not in cols:
        c.execute("ALTER TABLE trades ADD COLUMN confidence_pct INTEGER DEFAULT 0")
    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'")
    realized = c.fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_open_trade() -> dict | None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None

def check_daily_guardrails() -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",))
    trades_today = c.fetchone()["cnt"]
    if trades_today >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily SPX trade cap reached ({trades_today}/{MAX_TRADES_PER_DAY})."

    c.execute("""
        SELECT exit_timestamp, exit_reason, pnl_usd
        FROM trades
        WHERE status = 'CLOSED' AND timestamp LIKE ?
        ORDER BY id DESC LIMIT 1
    """, (f"{today_prefix}%",))
    last_closed = c.fetchone()
    conn.close()

    if last_closed and last_closed["exit_timestamp"]:
        is_loss = (last_closed["pnl_usd"] is not None and last_closed["pnl_usd"] < 0) or (
            "STOP LOSS" in (last_closed["exit_reason"] or "")
        )
        if is_loss:
            raw_ts = last_closed["exit_timestamp"].replace(" EST", "").replace(" EDT", "")
            last_dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=EST)
            elapsed = (datetime.now(EST) - last_dt).total_seconds() / 60.0
            if elapsed < POST_SL_COOLDOWN_MINS:
                return False, f"Post-SL cooldown ({int(np.ceil(POST_SL_COOLDOWN_MINS - elapsed))}m remaining)."

    return True, "OK"

# ==========================================
# 4. COMPLETE TECHNICAL INDICATORS & PATTERNS
# ==========================================
def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + (multiplier * atr)
    lower_basic = hl2 - (multiplier * atr)

    upper_band, lower_band = upper_basic.copy(), lower_basic.copy()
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
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr

    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di

def detect_chart_patterns(df: pd.DataFrame) -> list[str]:
    patterns = []
    if len(df) < 30:
        return ["INSUFFICIENT_BARS"]

    latest, prev, prev2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    o, h, l, c = float(latest["Open"]), float(latest["High"]), float(latest["Low"]), float(latest["Close"])
    po, pc = float(prev["Open"]), float(prev["Close"])
    p2o, p2c = float(prev2["Open"]), float(prev2["Close"])
    rng = max(h - l, 0.05)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    is_green = c >= o

    if body / rng <= 0.15:
        patterns.append("DOJI_INDECISION")
    elif lower_wick / rng >= 0.55 and body / rng <= 0.30:
        patterns.append("BULLISH_HAMMER")
    elif upper_wick / rng >= 0.55 and body / rng <= 0.30:
        patterns.append("BEARISH_SHOOTING_STAR")
    elif body / rng >= 0.75 and is_green:
        patterns.append("BULLISH_MARUBOZU")
    elif body / rng >= 0.75 and not is_green:
        patterns.append("BEARISH_MARUBOZU")
    elif is_green and pc < po and c > po and o <= pc:
        patterns.append("BULLISH_ENGULFING")
    elif not is_green and pc > po and c < po and o >= pc:
        patterns.append("BEARISH_ENGULFING")
    elif p2c < p2o and abs(pc - po) <= (rng * 0.25) and is_green and c > ((p2o + p2c) / 2):
        patterns.append("MORNING_STAR_REVERSAL")
    elif p2c > p2o and abs(pc - po) <= (rng * 0.25) and not is_green and c < ((p2o + p2c) / 2):
        patterns.append("EVENING_STAR_REVERSAL")

    sub = df.tail(30)
    first_half, second_half = sub.iloc[:15], sub.iloc[15:]
    tol = c * 0.0012

    h1, h2 = first_half["High"].max(), second_half["High"].max()
    l1, l2 = first_half["Low"].min(), second_half["Low"].min()

    if abs(h1 - h2) <= tol and c < sub["Low"].quantile(0.35):
        patterns.append("DOUBLE_TOP_BREAKDOWN")
    if abs(l1 - l2) <= tol and c > sub["High"].quantile(0.65):
        patterns.append("DOUBLE_BOTTOM_BREAKOUT")

    if abs(h1 - h2) <= tol and l2 > (l1 + tol):
        patterns.append("ASCENDING_TRIANGLE")
    elif abs(l1 - l2) <= tol and h2 < (h1 - tol):
        patterns.append("DESCENDING_TRIANGLE")
    elif h2 < (h1 - tol) and l2 > (l1 + tol):
        patterns.append("SYMMETRICAL_TRIANGLE_COIL")
    elif h2 > (h1 + tol) and l2 > (l1 + tol) and (h2 - l2) < (h1 - l1) * 0.85:
        patterns.append("RISING_WEDGE_BEARISH")
    elif h2 < (h1 - tol) and l2 < (l1 - tol) and (h2 - l2) < (h1 - l1) * 0.85:
        patterns.append("FALLING_WEDGE_BULLISH")

    s1, s2, s3 = sub.iloc[:10], sub.iloc[10:20], sub.iloc[20:]
    if s2["High"].max() > s1["High"].max() + tol and s2["High"].max() > s3["High"].max() + tol and abs(s1["High"].max() - s3["High"].max()) <= tol * 1.5:
        patterns.append("HEAD_AND_SHOULDERS_TOP")
    if s2["Low"].min() < s1["Low"].min() - tol and s2["Low"].min() < s3["Low"].min() - tol and abs(s1["Low"].min() - s3["Low"].min()) <= tol * 1.5:
        patterns.append("INVERSE_HEAD_AND_SHOULDERS")

    if second_half["Low"].min() < first_half["Low"].min() and second_half["RSI_14"].min() > (first_half["RSI_14"].min() + 2.5):
        patterns.append("BULLISH_RSI_DIVERGENCE")
    if second_half["High"].max() > first_half["High"].max() and second_half["RSI_14"].max() < (first_half["RSI_14"].max() - 2.5):
        patterns.append("BEARISH_RSI_DIVERGENCE")

    return patterns if patterns else ["TREND_CONTINUATION_BAR"]

def fetch_spx_market_data() -> tuple[dict, pd.DataFrame]:
    df = yf.download(SPOT_TICKER, period="5d", interval="5m", progress=False)
    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)

    if df.empty:
        raise ValueError("Unable to fetch S&P 500 (^GSPC) 5m data.")

    df = flatten_yf_df(df)
    vix_val = safe_last_float(vix_df, col="Close", default=15.0)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(EST)
    else:
        df.index = df.index.tz_convert(EST)

    df["trade_date"] = df.index.date
    unique_dates = sorted(df["trade_date"].unique())
    latest_date = unique_dates[-1]

    if len(unique_dates) >= 2:
        prev_df = df[df["trade_date"] == unique_dates[-2]]
        pdh = round(float(prev_df["High"].max()), 2)
        pdl = round(float(prev_df["Low"].min()), 2)
        pdc = round(float(prev_df["Close"].iloc[-1]), 2)
    else:
        pdh = round(float(df["High"].max()), 2)
        pdl = round(float(df["Low"].min()), 2)
        pdc = round(float(df["Close"].iloc[0]), 2)

    today_df = df[df["trade_date"] == latest_date].copy()
    day_high = round(float(today_df["High"].max()), 2) if not today_df.empty else pdh
    day_low = round(float(today_df["Low"].min()), 2) if not today_df.empty else pdl
    today_open = round(float(today_df["Open"].iloc[0]), 2) if not today_df.empty else pdc

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, 1.0)
    df["TPV"] = typical_price * vol
    df["CUM_TPV"] = df.groupby("trade_date")["TPV"].cumsum()
    df["CUM_VOL"] = df.groupby("trade_date")["Volume"].transform(lambda s: s.replace(0, 1.0).cumsum())
    df["VWAP"] = df["CUM_TPV"] / df["CUM_VOL"]

    orb_window = today_df[(today_df.index.time >= dt_time(9, 30)) & (today_df.index.time < dt_time(9, 45))]
    if len(orb_window) >= 3:
        orb_ready = True
        orb_high = round(float(orb_window["High"].max()), 2)
        orb_low = round(float(orb_window["Low"].min()), 2)
    else:
        orb_ready = False
        orb_high = day_high
        orb_low = day_low

    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    df["BB_MID"] = df["Close"].rolling(window=20).mean()
    bb_std = df["Close"].rolling(window=20).std()
    df["BB_UPPER"] = df["BB_MID"] + (2.0 * bb_std)
    df["BB_LOWER"] = df["BB_MID"] - (2.0 * bb_std)
    df["BB_WIDTH_PCT"] = ((df["BB_UPPER"] - df["BB_LOWER"]) / df["BB_MID"]) * 100

    df["SUPERTREND"], df["ST_DIR"] = compute_supertrend(df, period=10, multiplier=3.0)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss)))

    low_14 = df["Low"].rolling(window=14).min()
    high_14 = df["High"].rolling(window=14).max()
    df["STOCH_K"] = 100 * ((df["Close"] - low_14) / (high_14 - low_14).replace(0, np.nan))
    df["STOCH_D"] = df["STOCH_K"].rolling(window=3).mean()

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ADX_14"], df["PLUS_DI"], df["MINUS_DI"] = compute_adx(df, period=14)

    df_15m = df.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    df_15m["EMA_9"] = df_15m["Close"].ewm(span=9, adjust=False).mean()
    df_15m["EMA_21"] = df_15m["Close"].ewm(span=21, adjust=False).mean()
    l15 = df_15m.iloc[-1]
    trend_15m = (
        "BULLISH" if l15["Close"] > l15["EMA_9"] > l15["EMA_21"]
        else "BEARISH" if l15["Close"] < l15["EMA_9"] < l15["EMA_21"]
        else "NEUTRAL"
    )

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "BB_UPPER", "ADX_14", "ATR_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    vwap_val = round(float(latest["VWAP"]), 2)

    swing = max(day_high - day_low, 0.5)
    fib_levels = {
        "fib_382": round(day_high - 0.382 * swing, 2),
        "fib_500": round(day_high - 0.500 * swing, 2),
        "fib_618": round(day_high - 0.618 * swing, 2),
    }

    bb_width_now = round(float(latest["BB_WIDTH_PCT"]), 3)
    bb_width_avg = round(float(df["BB_WIDTH_PCT"].tail(20).mean()), 3)
    bb_state = (
        "TIGHT_SQUEEZE" if bb_width_now < bb_width_avg * 0.80
        else "BREAKOUT_EXPANSION" if (spot > float(latest["BB_UPPER"]) or spot < float(latest["BB_LOWER"]))
        else "NORMAL"
    )

    now_est = datetime.now(EST)
    snapshot = {
        "ticker": SYMBOL,
        "settlement": "CASH_SETTLED_EUROPEAN (Section 1256)",
        "est_time": now_est.strftime("%Y-%m-%d %H:%M EST"),
        "in_lunch_chop_window": bool(dt_time(11, 45) <= now_est.time() <= dt_time(13, 30)),
        "spot_price": spot,
        "vwap": vwap_val,
        "vwap_bias": "ABOVE_VWAP_BULLISH" if spot >= vwap_val else "BELOW_VWAP_BEARISH",
        "opening_gap_pts": round(today_open - pdc, 2),
        "cboe_vix": round(vix_val, 2),
        "detected_chart_patterns": detect_chart_patterns(df),
        "trend_15m": trend_15m,
        "ema_9_5m": round(float(latest["EMA_9"]), 2),
        "ema_21_5m": round(float(latest["EMA_21"]), 2),
        "ema_50_5m": round(float(latest["EMA_50"]), 2),
        "supertrend_signal": "BULLISH" if int(latest["ST_DIR"]) == 1 else "BEARISH",
        "supertrend_level": round(float(latest["SUPERTREND"]), 2),
        "bollinger_state": bb_state,
        "rsi_14": round(float(latest["RSI_14"]), 2),
        "stoch_k": round(float(latest["STOCH_K"]), 1) if pd.notna(latest["STOCH_K"]) else None,
        "stoch_d": round(float(latest["STOCH_D"]), 1) if pd.notna(latest["STOCH_D"]) else None,
        "macd_hist": round(float(latest["MACD_HIST"]), 3),
        "atr_14": round(float(latest["ATR_14"]), 2),
        "adx_14": round(float(latest["ADX_14"]), 2),
        "plus_di": round(float(latest["PLUS_DI"]), 2),
        "minus_di": round(float(latest["MINUS_DI"]), 2),
        "orb_ready": orb_ready,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "pdh": pdh,
        "pdl": pdl,
        "pdc": pdc,
        "fibonacci": fib_levels,
    }
    return snapshot, df

def generate_chart_image(df: pd.DataFrame, snapshot: dict, lookback: int = 60) -> bytes:
    plot_df = df.tail(lookback).copy()
    st_bull = plot_df["SUPERTREND"].where(plot_df["ST_DIR"] == 1, np.nan)
    st_bear = plot_df["SUPERTREND"].where(plot_df["ST_DIR"] == -1, np.nan)
    hist_colors = ["#0f9d58" if v >= 0 else "#db4437" for v in plot_df["MACD_HIST"]]

    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.2),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.2),
        mpf.make_addplot(plot_df["VWAP"], panel=0, color="#e91e63", linestyle="--", width=1.2),
        mpf.make_addplot(plot_df["BB_UPPER"], panel=0, color="#78909c", linestyle=":", width=0.9),
        mpf.make_addplot(plot_df["BB_LOWER"], panel=0, color="#78909c", linestyle=":", width=0.9),
        mpf.make_addplot(st_bull, panel=0, color="#00c853", width=1.5),
        mpf.make_addplot(st_bear, panel=0, color="#ff1744", width=1.5),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI", ylim=(10, 90)),
        mpf.make_addplot(pd.Series(70.0, index=plot_df.index), panel=1, color="#d93025", linestyle="--", width=0.7),
        mpf.make_addplot(pd.Series(30.0, index=plot_df.index), panel=1, color="#1e8e3e", linestyle="--", width=0.7),
        mpf.make_addplot(plot_df["MACD_HIST"], type="bar", panel=2, color=hist_colors, alpha=0.5, ylabel="MACD"),
        mpf.make_addplot(plot_df["MACD"], panel=2, color="#1a73e8", width=1.1),
        mpf.make_addplot(plot_df["MACD_SIGNAL"], panel=2, color="#ff6d00", width=1.1),
        mpf.make_addplot(plot_df["ADX_14"], panel=3, color="#212121", width=1.3, ylabel="ADX"),
        mpf.make_addplot(plot_df["PLUS_DI"], panel=3, color="#0f9d58", width=0.9),
        mpf.make_addplot(plot_df["MINUS_DI"], panel=3, color="#db4437", width=0.9),
        mpf.make_addplot(pd.Series(25.0, index=plot_df.index), panel=3, color="#616161", linestyle="--", width=0.7),
    ]

    v_min, v_max = plot_df["Low"].min(), plot_df["High"].max()
    margin = (v_max - v_min) * 0.6
    hlines, colors, styles, labels = [], [], [], []

    def add_lvl(val, col, sty, lbl):
        if (v_min - margin) <= val <= (v_max + margin):
            hlines.append(val)
            colors.append(col)
            styles.append(sty)
            labels.append((val, col, lbl))

    add_lvl(snapshot["pdh"], "#0f9d58", "--", f"PDH {snapshot['pdh']}")
    add_lvl(snapshot["pdl"], "#db4437", "--", f"PDL {snapshot['pdl']}")
    if snapshot["orb_ready"]:
        add_lvl(snapshot["orb_high"], "#00838f", "-.", f"ORB-H {snapshot['orb_high']}")
        add_lvl(snapshot["orb_low"], "#6a1b9a", "-.", f"ORB-L {snapshot['orb_low']}")
    add_lvl(snapshot["fibonacci"]["fib_500"], "#8d6e63", ":", f"Fib50% {snapshot['fibonacci']['fib_500']}")

    kwargs = dict(
        type="candle",
        style="yahoo",
        title=f"SPX (5m Anti-Whipsaw Options | $5k Cap) | Spot: {snapshot['spot_price']} | ADX: {snapshot['adx_14']}",
        ylabel="SPX Index",
        addplot=apds,
        panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(12, 8),
        figscale=1.05,
        datetime_format="%H:%M",
        xrotation=20,
        returnfig=True,
    )
    if hlines:
        kwargs["hlines"] = dict(hlines=hlines, colors=colors, linestyle=styles, linewidths=1.2)

    fig, axes = mpf.plot(plot_df, **kwargs)
    for val, col, lbl in labels:
        axes[0].text(
            0.5, val, f" {lbl} ", color="white", fontsize=7.5, fontweight="bold",
            va="center", ha="left", bbox=dict(boxstyle="round,pad=0.18", facecolor=col, alpha=0.85, edgecolor="none"),
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. BLACK-SCHOLES GREEKS & $5K-SIZED SPX SPREAD ENGINE
# ==========================================
def compute_option_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str) -> dict:
    T = max(dte, 0.25) / 365.0
    sigma = max(iv_pct / 100.0, 0.08)
    r = RISK_FREE_RATE

    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))
    vega = (spot * pdf_d1 * np.sqrt(T)) / 100.0

    if opt_type.upper() == "CALL":
        delta = norm.cdf(d1)
        theta_annual = -(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - r * strike * np.exp(-r * T) * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        theta_annual = -(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + r * strike * np.exp(-r * T) * norm.cdf(-d2)

    return {
        "delta": round(float(delta), 3),
        "gamma": round(float(gamma), 4),
        "theta": round(float(theta_annual / 365.0), 3),
        "vega": round(float(vega), 3),
    }

def build_synthetic_spx_chain(spot: float, vix_val: float, dte: int, is_call: bool) -> pd.DataFrame:
    atm = int(round(spot / 5.0) * 5)
    strikes = np.arange(atm - 250, atm + 255, 5.0)
    T = max(dte, 0.5) / 365.0
    sigma = max(vix_val / 100.0, 0.10)
    rows = []
    for k in strikes:
        d1 = (np.log(spot / k) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if is_call:
            mid = max(spot * norm.cdf(d1) - k * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2), 0.10)
            occ_type = "C"
        else:
            mid = max(k * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2) - spot * norm.cdf(-d1), 0.10)
            occ_type = "P"
        mid = round(float(mid), 2)
        spread = round(max(mid * 0.03, 0.10), 2)
        rows.append({
            "contractSymbol": f"SPXW_SYNTH_{int(k)}{occ_type}",
            "strike": float(k),
            "bid": round(max(mid - spread / 2, 0.05), 2),
            "ask": round(mid + spread / 2, 2),
            "lastPrice": mid,
            "impliedVolatility": sigma,
            "openInterest": 5000,
        })
    return pd.DataFrame(rows)

def select_spx_spread_structure(spot: float, strategy_type: str, vix_val: float = 15.0) -> dict:
    tk = yf.Ticker(CHAIN_TICKER)
    expirations = list(tk.options or ())
    today_est = datetime.now(EST).date()
    is_credit = strategy_type in ("BULL_PUT_SPREAD", "BEAR_CALL_SPREAD", "IRON_CONDOR")

    # Use 1-4 DTE so intraday theta burn doesn't crush debit spreads or spike 0DTE gamma
    target_min_dte, target_max_dte = (1, 4)

    if expirations:
        exp_with_dte = []
        for exp_str in expirations:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = (exp_dt - today_est).days
            if dte >= 1:
                exp_with_dte.append((exp_str, dte))

        chosen_exp, chosen_dte = exp_with_dte[0] if exp_with_dte else (expirations[0], 1)
        for exp_str, dte in exp_with_dte:
            if target_min_dte <= dte <= target_max_dte:
                chosen_exp, chosen_dte = exp_str, dte
                break

        chain = tk.option_chain(chosen_exp)
        calls_df = chain.calls.copy()
        puts_df = chain.puts.copy()
    else:
        days_add = 1 if today_est.weekday() < 4 else (7 - today_est.weekday())
        chosen_exp = (today_est + timedelta(days=days_add)).strftime("%Y-%m-%d")
        chosen_dte = days_add
        calls_df = build_synthetic_spx_chain(spot, vix_val, chosen_dte, is_call=True)
        puts_df = build_synthetic_spx_chain(spot, vix_val, chosen_dte, is_call=False)

    def get_contract_row(df: pd.DataFrame, target_strike: float, opt_type: str) -> dict:
        idx = (df["strike"] - target_strike).abs().idxmin()
        row = df.loc[idx]
        bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
        last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 0.0
        mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else round(max(last, 0.10), 2)
        iv = round(float(row["impliedVolatility"]) * 100, 1) if pd.notna(row["impliedVolatility"]) else round(vix_val, 1)
        strike_val = float(row["strike"])
        greeks = compute_option_greeks(spot, strike_val, chosen_dte, iv, opt_type)
        return {
            "contractSymbol": str(row["contractSymbol"]),
            "strike": strike_val,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "mid": mid,
            "iv_pct": iv,
            "greeks": greeks,
        }

    def aggregate_net_greeks(legs: list[dict]) -> dict:
        net = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        for leg in legs:
            sign = 1.0 if leg["side"] == "BUY" else -1.0
            for k in net:
                net[k] += sign * leg["greeks"][k]
        return {k: round(v, 4 if k == "gamma" else 3) for k, v in net.items()}

    T_years = max(chosen_dte, 0.5) / 365.0

    def calc_pop(short_strike: float, iv_pct: float, is_put_below: bool) -> float:
        sigma = max(iv_pct / 100.0, 0.10)
        d2 = (np.log(spot / short_strike) + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T_years) / (sigma * np.sqrt(T_years))
        prob = norm.cdf(d2) if is_put_below else norm.cdf(-d2)
        return round(float(prob) * 100, 1)

    atm = round(spot / 5.0) * 5.0

    if strategy_type == "BULL_CALL_SPREAD":
        long_c = get_contract_row(calls_df, atm, "CALL")
        short_c = get_contract_row(calls_df, long_c["strike"] + SPX_WING_WIDTH, "CALL")
        width = max(short_c["strike"] - long_c["strike"], 5.0)
        net_debit = round(min(max(long_c["mid"] - short_c["mid"], 1.00), width - 1.00), 2)
        breakeven = round(long_c["strike"] + net_debit, 2)
        legs = [
            {"side": "BUY", "opt_type": "CALL", "strike": long_c["strike"], "contractSymbol": long_c["contractSymbol"], "bid": long_c["bid"], "ask": long_c["ask"], "entry_mid": long_c["mid"], "iv_pct": long_c["iv_pct"], "greeks": long_c["greeks"]},
            {"side": "SELL", "opt_type": "CALL", "strike": short_c["strike"], "contractSymbol": short_c["contractSymbol"], "bid": short_c["bid"], "ask": short_c["ask"], "entry_mid": short_c["mid"], "iv_pct": short_c["iv_pct"], "greeks": short_c["greeks"]},
        ]
        return {
            "structure_name": f"SPX {chosen_exp} {long_c['strike']:.0f}/{short_c['strike']:.0f} Bull Call Spread",
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "is_credit": False,
            "entry_price": net_debit,
            "max_risk_usd": round(net_debit * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "max_profit_usd": round((width - net_debit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "breakeven_desc": f"Above {breakeven}",
            "iv_pct": long_c["iv_pct"],
            "est_win_prob_pct": calc_pop(breakeven, long_c["iv_pct"], is_put_below=True),
            "net_greeks": aggregate_net_greeks(legs),
            "legs": legs,
        }

    if strategy_type == "BEAR_PUT_SPREAD":
        long_p = get_contract_row(puts_df, atm, "PUT")
        short_p = get_contract_row(puts_df, long_p["strike"] - SPX_WING_WIDTH, "PUT")
        width = max(long_p["strike"] - short_p["strike"], 5.0)
        net_debit = round(min(max(long_p["mid"] - short_p["mid"], 1.00), width - 1.00), 2)
        breakeven = round(long_p["strike"] - net_debit, 2)
        legs = [
            {"side": "BUY", "opt_type": "PUT", "strike": long_p["strike"], "contractSymbol": long_p["contractSymbol"], "bid": long_p["bid"], "ask": long_p["ask"], "entry_mid": long_p["mid"], "iv_pct": long_p["iv_pct"], "greeks": long_p["greeks"]},
            {"side": "SELL", "opt_type": "PUT", "strike": short_p["strike"], "contractSymbol": short_p["contractSymbol"], "bid": short_p["bid"], "ask": short_p["ask"], "entry_mid": short_p["mid"], "iv_pct": short_p["iv_pct"], "greeks": short_p["greeks"]},
        ]
        return {
            "structure_name": f"SPX {chosen_exp} {long_p['strike']:.0f}/{short_p['strike']:.0f} Bear Put Spread",
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "is_credit": False,
            "entry_price": net_debit,
            "max_risk_usd": round(net_debit * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "max_profit_usd": round((width - net_debit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "breakeven_desc": f"Below {breakeven}",
            "iv_pct": long_p["iv_pct"],
            "est_win_prob_pct": calc_pop(breakeven, long_p["iv_pct"], is_put_below=False),
            "net_greeks": aggregate_net_greeks(legs),
            "legs": legs,
        }

    if strategy_type == "BULL_PUT_SPREAD":
        short_p = get_contract_row(puts_df, spot * 0.990, "PUT")
        long_p = get_contract_row(puts_df, short_p["strike"] - SPX_WING_WIDTH, "PUT")
        width = max(short_p["strike"] - long_p["strike"], 5.0)
        net_credit = round(min(max(short_p["mid"] - long_p["mid"], 0.80), width - 1.00), 2)
        breakeven = round(short_p["strike"] - net_credit, 2)
        legs = [
            {"side": "SELL", "opt_type": "PUT", "strike": short_p["strike"], "contractSymbol": short_p["contractSymbol"], "bid": short_p["bid"], "ask": short_p["ask"], "entry_mid": short_p["mid"], "iv_pct": short_p["iv_pct"], "greeks": short_p["greeks"]},
            {"side": "BUY", "opt_type": "PUT", "strike": long_p["strike"], "contractSymbol": long_p["contractSymbol"], "bid": long_p["bid"], "ask": long_p["ask"], "entry_mid": long_p["mid"], "iv_pct": long_p["iv_pct"], "greeks": long_p["greeks"]},
        ]
        return {
            "structure_name": f"SPX {chosen_exp} {long_p['strike']:.0f}/{short_p['strike']:.0f} Bull Put Spread",
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "is_credit": True,
            "entry_price": net_credit,
            "max_risk_usd": round((width - net_credit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "max_profit_usd": round(net_credit * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "breakeven_desc": f"Above {breakeven}",
            "iv_pct": short_p["iv_pct"],
            "est_win_prob_pct": calc_pop(breakeven, short_p["iv_pct"], is_put_below=True),
            "net_greeks": aggregate_net_greeks(legs),
            "legs": legs,
        }

    if strategy_type == "BEAR_CALL_SPREAD":
        short_c = get_contract_row(calls_df, spot * 1.010, "CALL")
        long_c = get_contract_row(calls_df, short_c["strike"] + SPX_WING_WIDTH, "CALL")
        width = max(long_c["strike"] - short_c["strike"], 5.0)
        net_credit = round(min(max(short_c["mid"] - long_c["mid"], 0.80), width - 1.00), 2)
        breakeven = round(short_c["strike"] + net_credit, 2)
        legs = [
            {"side": "SELL", "opt_type": "CALL", "strike": short_c["strike"], "contractSymbol": short_c["contractSymbol"], "bid": short_c["bid"], "ask": short_c["ask"], "entry_mid": short_c["mid"], "iv_pct": short_c["iv_pct"], "greeks": short_c["greeks"]},
            {"side": "BUY", "opt_type": "CALL", "strike": long_c["strike"], "contractSymbol": long_c["contractSymbol"], "bid": long_c["bid"], "ask": long_c["ask"], "entry_mid": long_c["mid"], "iv_pct": long_c["iv_pct"], "greeks": long_c["greeks"]},
        ]
        return {
            "structure_name": f"SPX {chosen_exp} {short_c['strike']:.0f}/{long_c['strike']:.0f} Bear Call Spread",
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "is_credit": True,
            "entry_price": net_credit,
            "max_risk_usd": round((width - net_credit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "max_profit_usd": round(net_credit * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
            "breakeven_desc": f"Below {breakeven}",
            "iv_pct": short_c["iv_pct"],
            "est_win_prob_pct": calc_pop(breakeven, short_c["iv_pct"], is_put_below=False),
            "net_greeks": aggregate_net_greeks(legs),
            "legs": legs,
        }

    # IRON_CONDOR (10-pt wings on both sides)
    short_p = get_contract_row(puts_df, spot * 0.988, "PUT")
    long_p = get_contract_row(puts_df, short_p["strike"] - SPX_WING_WIDTH, "PUT")
    short_c = get_contract_row(calls_df, spot * 1.012, "CALL")
    long_c = get_contract_row(calls_df, short_c["strike"] + SPX_WING_WIDTH, "CALL")
    wing_width = max(short_p["strike"] - long_p["strike"], long_c["strike"] - short_c["strike"], 5.0)
    net_credit = round(min(max((short_p["mid"] - long_p["mid"]) + (short_c["mid"] - long_c["mid"]), 1.20), wing_width - 1.00), 2)
    be_low = round(short_p["strike"] - net_credit, 2)
    be_high = round(short_c["strike"] + net_credit, 2)
    pop_low = calc_pop(be_low, short_p["iv_pct"], is_put_below=True)
    pop_high = calc_pop(be_high, short_c["iv_pct"], is_put_below=False)
    legs = [
        {"side": "SELL", "opt_type": "PUT", "strike": short_p["strike"], "contractSymbol": short_p["contractSymbol"], "bid": short_p["bid"], "ask": short_p["ask"], "entry_mid": short_p["mid"], "iv_pct": short_p["iv_pct"], "greeks": short_p["greeks"]},
        {"side": "BUY", "opt_type": "PUT", "strike": long_p["strike"], "contractSymbol": long_p["contractSymbol"], "bid": long_p["bid"], "ask": long_p["ask"], "entry_mid": long_p["mid"], "iv_pct": long_p["iv_pct"], "greeks": long_p["greeks"]},
        {"side": "SELL", "opt_type": "CALL", "strike": short_c["strike"], "contractSymbol": short_c["contractSymbol"], "bid": short_c["bid"], "ask": short_c["ask"], "entry_mid": short_c["mid"], "iv_pct": short_c["iv_pct"], "greeks": short_c["greeks"]},
        {"side": "BUY", "opt_type": "CALL", "strike": long_c["strike"], "contractSymbol": long_c["contractSymbol"], "bid": long_c["bid"], "ask": long_c["ask"], "entry_mid": long_c["mid"], "iv_pct": long_c["iv_pct"], "greeks": long_c["greeks"]},
    ]
    return {
        "structure_name": f"SPX {chosen_exp} IC {long_p['strike']:.0f}/{short_p['strike']:.0f}P - {short_c['strike']:.0f}/{long_c['strike']:.0f}C",
        "expiry_date": chosen_exp,
        "dte": chosen_dte,
        "is_credit": True,
        "entry_price": net_credit,
        "max_risk_usd": round((wing_width - net_credit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
        "max_profit_usd": round(net_credit * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2),
        "breakeven_desc": f"{be_low} to {be_high}",
        "iv_pct": round((short_p["iv_pct"] + short_c["iv_pct"]) / 2.0, 1),
        "est_win_prob_pct": round(max(pop_low + pop_high - 100.0, 52.0), 1),
        "net_greeks": aggregate_net_greeks(legs),
        "legs": legs,
    }

# ==========================================
# 6. GEMINI SPX MULTI-PATTERN STRATEGIST
# ==========================================
class SPXSignal(BaseModel):
    action: str = Field(
        description="BULL_CALL_SPREAD, BEAR_PUT_SPREAD, BULL_PUT_SPREAD, BEAR_CALL_SPREAD, IRON_CONDOR, or HOLD"
    )
    pattern_setup: str = Field(
        description=(
            "ORB_BREAKOUT, DOUBLE_BOTTOM_REVERSAL, DOUBLE_TOP_BREAKDOWN, "
            "HEAD_AND_SHOULDERS, TRIANGLE_WEDGE_BREAKOUT, PDH_PDL_SWEEP, "
            "FIB_GOLDEN_BOUNCE, VWAP_SUPERTREND_FLIP, RANGE_THETA_CONDOR, or NONE"
        )
    )
    confidence: int = Field(description="Confidence score 0-100 representing probability and confluence quality of the setup")
    market_regime: str = Field(description="STRONG_UPTREND, STRONG_DOWNTREND, RANGE_CHOP, or SQUEEZE")
    chart_read: str = Field(description="Concise summary of chart pattern, VWAP, Supertrend, RSI, Stochastic, MACD, and ADX")
    reasoning: str = Field(description="Why this defined-risk 10-point SPX spread fits the setup, Greeks, and $5,000 account risk limit")

def analyze_spx_chart_with_ai(snapshot: dict, chart_bytes: bytes) -> SPXSignal:
    if not client:
        return SPXSignal(
            action="HOLD", pattern_setup="NONE", confidence=0,
            market_regime="RANGE_CHOP", chart_read="GEMINI_API_KEY missing.",
            reasoning="Skipped AI analysis because GEMINI_API_KEY is not set."
        )

    prompt = f"""
    You are a disciplined institutional SPX (S&P 500 Index) options strategist managing a $5,000 defined-risk account.
    Inspect BOTH the attached 4-panel 5-minute SPX chart image and the live technical metrics below:
    - Panel 0: Candlesticks, EMA 9/21, pink dashed VWAP, Bollinger Bands 20,2, Supertrend 10,3, PDH, PDL, ORB High/Low, and Fib 50%.
    - Panel 1: RSI (14). Panel 2: MACD (12,26,9). Panel 3: ADX (14) +DI/-DI.

    STRICT ANTI-WHIPSAW RULES (Confidence Gate >= {MIN_CONFIDENCE_GATE}%):
    1. STRONG BULLISH TREND (ADX >= {MIN_DEBIT_ADX}, trend_15m == BULLISH, Spot > VWAP, Supertrend BULLISH, RSI <= {MAX_CALL_RSI}):
       - Emit BULL_CALL_SPREAD (VIX < 18) or BULL_PUT_SPREAD (VIX >= 18).
    2. STRONG BEARISH TREND (ADX >= {MIN_DEBIT_ADX}, trend_15m == BEARISH, Spot < VWAP, Supertrend BEARISH, RSI >= {MIN_PUT_RSI}):
       - Emit BEAR_PUT_SPREAD (VIX < 18) or BEAR_CALL_SPREAD (VIX >= 18).
    3. SUPPORT / RESISTANCE REVERSALS (Hammer, Engulfing, Double Bottom/Top, RSI Divergence at PDH, PDL, ORB, or Fib 50%):
       - Emit BULL_PUT_SPREAD at support or BEAR_CALL_SPREAD at resistance (collect theta instead of chasing).
    4. INTRADAY RANGE CHOP (ADX < 21, price oscillating between ORB High/Low or PDH/PDL):
       - Emit IRON_CONDOR to harvest theta decay.
    5. HOLD:
       - Emit HOLD if ADX < {MIN_DEBIT_ADX} without clear range boundaries, if 5m and 15m trends conflict, or if RSI is overextended (> 68 or < 32).

    Live SPX Technical Snapshot:
    {json.dumps(snapshot, indent=2)}
    """

    contents = [prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")]
    last_error = None

    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SPXSignal,
                        temperature=0.1,
                    ),
                )
                return SPXSignal.model_validate_json(resp.text)
            except (ServerError, ClientError, APIError) as e:
                last_error = e
                code = getattr(e, "code", None)
                if code == 404:
                    break
                if code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                raise
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)
                continue

    print(f"AI analysis fallback exhausted ({last_error}); defaulting to HOLD.", flush=True)
    return SPXSignal(
        action="HOLD", pattern_setup="NONE", confidence=0,
        market_regime="RANGE_CHOP", chart_read="API/network retry exhausted.",
        reasoning="Defaulted to HOLD after transient Gemini network error."
    )

# ==========================================
# 7. 4-STAGE TELEGRAM INTIMATIONS (PRE-BUY, BOUGHT, PRE-SELL, SOLD)
# ==========================================
def format_technical_summary_block(snapshot: dict) -> str:
    patterns_str = ", ".join(snapshot["detected_chart_patterns"])
    stoch_str = f"{snapshot['stoch_k']}/{snapshot['stoch_d']}" if snapshot["stoch_k"] is not None else "N/A"
    return (
        f"📐 <b>SPX Technicals &amp; Patterns:</b>\n"
        f"  • <b>Patterns:</b> {esc(patterns_str)}\n"
        f"  • <b>Trend:</b> 15m {esc(snapshot['trend_15m'])} | ST {esc(snapshot['supertrend_signal'])} ({snapshot['supertrend_level']}) | {esc(snapshot['vwap_bias'])} ({snapshot['vwap']})\n"
        f"  • <b>Oscillators:</b> RSI {snapshot['rsi_14']} | Stoch {stoch_str} | MACD Hist {snapshot['macd_hist']:+.3f}\n"
        f"  • <b>Strength &amp; Vol:</b> ADX {snapshot['adx_14']} (+DI {snapshot['plus_di']} / -DI {snapshot['minus_di']}) | ATR {snapshot['atr_14']} pts | BB {esc(snapshot['bollinger_state'])}\n"
        f"  • <b>Key Levels:</b> ORB {snapshot['orb_low']}-{snapshot['orb_high']} | PDH {snapshot['pdh']} | PDL {snapshot['pdl']} | Fib50% {snapshot['fibonacci']['fib_500']}"
    )

def send_stage1_pre_buy_intimation(
    snapshot: dict, signal: SPXSignal, struct: dict,
    target_price: float, stop_loss: float, chart_bytes: bytes
):
    ng = struct["net_greeks"]
    legs_lines = [
        f"  • <b>{esc(l['side'])} 1x {esc(l['contractSymbol'])}</b> ({l['strike']:.0f} {esc(l['opt_type'])}) | "
        f"Bid/Ask: ${l['bid']:.2f}/${l['ask']:.2f} | Mid: ${l['entry_mid']:.2f} | IV: {l['iv_pct']}% | "
        f"Δ {l['greeks']['delta']:+.2f}, Γ {l['greeks']['gamma']:.4f}"
        for l in struct["legs"]
    ]
    price_label = "Est. Net Credit" if struct["is_credit"] else "Est. Net Debit"

    msg = (
        f"⏳ <b>[STAGE 1: PRE-BUY SPX SETUP ALERT — {esc(signal.action)}]</b>\n"
        f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> (Gate: ≥ {MIN_CONFIDENCE_GATE}%) | <b>Setup:</b> {esc(signal.pattern_setup)}\n"
        f"<b>Structure:</b> {esc(struct['structure_name'])}\n"
        f"<b>Expiration Date:</b> <code>{esc(struct['expiry_date'])}</code> (<b>{struct['dte']} DTE</b>)\n"
        f"<b>Net Position Greeks:</b> Δ <code>{ng['delta']:+.3f}</code> | Γ <code>{ng['gamma']:.4f}</code> | Θ <code>{ng['theta']:+.3f}/d</code> | ν <code>{ng['vega']:+.3f}</code>\n"
        f"<b>IV &amp; Win Prob:</b> IV {struct['iv_pct']}% | Est. POP: <b>{struct['est_win_prob_pct']}%</b>\n"
        f"<b>Proposed Legs:</b>\n" + "\n".join(legs_lines) + "\n"
        f"<b>{price_label}:</b> ${struct['entry_price']:.2f} | <b>Target:</b> ${target_price:.2f} | <b>Stop-Loss:</b> ${stop_loss:.2f}\n"
        f"<b>Max Profit:</b> ${struct['max_profit_usd']:,.2f} | <b>Max Risk:</b> ${struct['max_risk_usd']:,.2f} | <b>Break-Even:</b> {esc(struct['breakeven_desc'])}\n"
        + format_technical_summary_block(snapshot) + "\n"
        f"<b>AI Thesis:</b> {esc(signal.reasoning)}"
    )
    print(msg, flush=True)
    send_telegram(msg, photo_bytes=chart_bytes)

def send_stage2_bought_intimation(
    trade_id: int, signal: SPXSignal, struct: dict,
    target_price: float, stop_loss: float, new_balance: float
):
    ng = struct["net_greeks"]
    action_verb = "Credit Collected" if struct["is_credit"] else "Debit Paid"
    msg = (
        f"🟢 <b>[STAGE 2: SPX TRADE BOUGHT / EXECUTED — ID #{trade_id}]</b>\n"
        f"<b>Structure:</b> {esc(struct['structure_name'])}\n"
        f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> | <b>Strategy:</b> {esc(signal.action)} ({esc(signal.pattern_setup)})\n"
        f"<b>Expiry:</b> <code>{esc(struct['expiry_date'])}</code> ({struct['dte']} DTE) | <b>Contracts:</b> {NUM_CONTRACTS}x100\n"
        f"<b>Fill Price ({action_verb}):</b> <b>${struct['entry_price']:.2f}</b> (${struct['entry_price'] * 100:,.2f} total)\n"
        f"<b>Active Guardrails:</b> Target <b>${target_price:.2f}</b> | Stop-Loss <b>${stop_loss:.2f}</b> (+15% Breakeven Lock)\n"
        f"<b>Position Greeks:</b> Δ {ng['delta']:+.3f} | Γ {ng['gamma']:.4f} | Θ {ng['theta']:+.3f}/day | ν {ng['vega']:+.3f}\n"
        f"<b>Max Risk Committed:</b> ${struct['max_risk_usd']:,.2f} | <b>Remaining $5k Balance:</b> ${new_balance:,.2f}"
    )
    print(msg, flush=True)
    send_telegram(msg)

def send_stage3_pre_sell_intimation(tr: dict, curr_val: float, pnl_usd: float, pnl_pct: float, alert_reason: str):
    msg = (
        f"⚠️ <b>[STAGE 3: PRE-SELL SPX EXIT WARNING — ID #{tr['id']}]</b>\n"
        f"<b>Alert Trigger:</b> {esc(alert_reason)}\n"
        f"<b>Structure:</b> {esc(tr['structure_name'])} (Exp: {esc(tr['expiry_date'])})\n"
        f"<b>Entry Price:</b> ${tr['entry_price']:.2f} | <b>Live Mid Price:</b> <b>${curr_val:.2f}</b>\n"
        f"<b>Target Exit:</b> ${tr['target_price']:.2f} | <b>Active Stop-Loss:</b> ${tr['stop_loss']:.2f}\n"
        f"<b>Unrealized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
        f"<i>Monitoring every 60s for final exit execution...</i>"
    )
    print(msg, flush=True)
    send_telegram(msg)

def send_stage4_sold_intimation(
    tr: dict, exit_val: float, pnl_usd: float, pnl_pct: float, exit_reason: str, new_balance: float
):
    icon = "✅" if pnl_usd >= 0 else "❌"
    msg = (
        f"{icon} <b>[STAGE 4: SPX TRADE SOLD / CLOSED — ID #{tr['id']}]</b>\n"
        f"<b>Structure:</b> {esc(tr['structure_name'])}\n"
        f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
        f"<b>Expiration:</b> {esc(tr['expiry_date'])} | <b>Strategy:</b> {esc(tr['strategy_type'])} (Conf: {tr.get('confidence_pct', 0)}%)\n"
        f"<b>Entry Price:</b> ${tr['entry_price']:.2f} | <b>Exit Fill:</b> <b>${exit_val:.2f}</b>\n"
        f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
        f"<b>Updated Virtual Balance ($5k Start):</b> <b>${new_balance:,.2f}</b>"
    )
    print(msg, flush=True)
    send_telegram(msg)

# ==========================================
# 8. LIVE SPX POSITION MONITOR (BREAKEVEN + TRAILING + PRE-SELL + SOLD)
# ==========================================
def reprice_open_spx_structure(trade: dict) -> float:
    tk = yf.Ticker(CHAIN_TICKER)
    legs = json.loads(trade["legs_json"])
    is_credit = bool(trade["is_credit"])

    if legs[0]["contractSymbol"].startswith("SPXW_SYNTH_"):
        spot_df = yf.download(SPOT_TICKER, period="1d", interval="5m", progress=False)
        vix_df = yf.download("^VIX", period="1d", interval="15m", progress=False)
        spot = safe_last_float(spot_df, col="Close", default=5800.0)
        vix = safe_last_float(vix_df, col="Close", default=15.0)
        exp_dt = datetime.strptime(trade["expiry_date"], "%Y-%m-%d").date()
        dte = max((exp_dt - datetime.now(EST).date()).days, 0)
        calls_df = build_synthetic_spx_chain(spot, vix, dte, is_call=True)
        puts_df = build_synthetic_spx_chain(spot, vix, dte, is_call=False)
    else:
        chain = tk.option_chain(trade["expiry_date"])
        calls_df, puts_df = chain.calls, chain.puts

    net_long_minus_short = 0.0
    for leg in legs:
        df = calls_df if leg["opt_type"] == "CALL" else puts_df
        match = df[df["contractSymbol"] == leg["contractSymbol"]]
        if match.empty:
            idx = (df["strike"] - leg["strike"]).abs().idxmin()
            row = df.loc[idx]
        else:
            row = match.iloc[0]
        bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
        last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else leg["entry_mid"]
        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last
        if leg["side"] == "BUY":
            net_long_minus_short += mid
        else:
            net_long_minus_short -= mid

    val = -net_long_minus_short if is_credit else net_long_minus_short
    return round(max(val, 0.05), 2)

def evaluate_open_spx_trade():
    tr = get_open_trade()
    if not tr:
        return

    now_est = datetime.now(EST)
    try:
        curr_val = reprice_open_spx_structure(tr)
    except Exception as e:
        print(f"Reprice warning for {tr['structure_name']}: {e}", flush=True)
        return

    entry = tr["entry_price"]
    is_credit = bool(tr["is_credit"])
    qty_mult = tr["contracts"] * CONTRACT_MULTIPLIER
    stop_loss = tr["stop_loss"]
    target = tr["target_price"]
    presell_sent = bool(tr.get("presell_alerted", 0))
    exit_reason = None
    presell_reason = None

    if is_credit:
        best_low = min(tr["peak_price"], curr_val)
        if curr_val < tr["peak_price"]:
            decay_ratio = (entry - best_low) / entry
            if decay_ratio >= 0.30:
                new_sl = round(best_low * 1.25, 2)
                if new_sl < stop_loss:
                    stop_loss = new_sl
            elif decay_ratio >= 0.20 and stop_loss > entry:
                stop_loss = entry  # Lock breakeven on credit spread once 20% decayed

            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (best_low, stop_loss, tr["id"]))
            conn.commit()
            conn.close()

        pnl_usd = (entry - curr_val) * qty_mult
        pnl_pct = ((entry - curr_val) / entry) * 100

        if curr_val <= target:
            exit_reason = "50% CREDIT DECAY TARGET HIT 🎯"
        elif curr_val >= stop_loss:
            if stop_loss < entry:
                exit_reason = "CREDIT TRAILING PROFIT LOCK 🔒"
            elif stop_loss == entry:
                exit_reason = "BREAKEVEN RISK-FREE EXIT 🛡️"
            else:
                exit_reason = "CREDIT STOP LOSS HIT 🛑"
        elif not presell_sent:
            target_dist = max(entry - target, 0.01)
            sl_dist = max(stop_loss - entry, 0.01)
            if (entry - curr_val) / target_dist >= 0.80:
                presell_reason = "Approaching 80%+ of Profit Target (Prepare to Take Profit)"
            elif (curr_val - entry) / sl_dist >= 0.80:
                presell_reason = "Approaching 80%+ of Stop-Loss Limit (Risk Warning)"
    else:
        peak = max(tr["peak_price"], curr_val)
        if curr_val > tr["peak_price"]:
            gain_ratio = (peak - entry) / entry
            if gain_ratio >= TRAIL_TRIGGER_PCT:
                new_sl = round(peak * (1 - TRAIL_STEP_PCT), 2)
                if new_sl > stop_loss:
                    stop_loss = new_sl
            elif gain_ratio >= BREAKEVEN_LOCK_PCT and stop_loss < entry:
                stop_loss = entry  # Lock breakeven (+0% loss floor) once up +15%

            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (peak, stop_loss, tr["id"]))
            conn.commit()
            conn.close()

        pnl_usd = (curr_val - entry) * qty_mult
        pnl_pct = ((curr_val - entry) / entry) * 100

        if curr_val >= target:
            exit_reason = "+45% DEBIT PROFIT TARGET HIT 🎯"
        elif curr_val <= stop_loss:
            if stop_loss > entry:
                exit_reason = "TRAILING PROFIT LOCK 🔒"
            elif stop_loss == entry:
                exit_reason = "BREAKEVEN RISK-FREE EXIT 🛡️"
            else:
                exit_reason = "STOP LOSS HIT (-30%) 🛑"
        elif not presell_sent:
            target_dist = max(target - entry, 0.01)
            sl_dist = max(entry - stop_loss, 0.01)
            if (curr_val - entry) / target_dist >= 0.80:
                presell_reason = "Approaching 80%+ of +45% Profit Target"
            elif (entry - curr_val) / sl_dist >= 0.80:
                presell_reason = "Approaching 80%+ of Stop-Loss Limit (Risk Warning)"

    is_expiring_today = tr["expiry_date"] == now_est.strftime("%Y-%m-%d")
    if not exit_reason and is_expiring_today and now_est.time() >= dt_time(15, 45):
        exit_reason = "EXPIRY DAY EOD SQUARE-OFF ⏰"
    elif not exit_reason and not presell_sent and is_expiring_today and now_est.time() >= dt_time(15, 30):
        presell_reason = "15 Minutes Before Expiry EOD Square-Off (15:45 EST)"

    if presell_reason and not exit_reason and not presell_sent:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("UPDATE trades SET presell_alerted = 1 WHERE id = ?", (tr["id"],))
        conn.commit()
        conn.close()
        send_stage3_pre_sell_intimation(tr, curr_val, pnl_usd, pnl_pct, presell_reason)

    if exit_reason:
        now_str = now_est.strftime("%Y-%m-%d %H:%M:%S EST")
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "UPDATE trades SET exit_timestamp = ?, exit_price = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ? WHERE id = ?",
            (now_str, curr_val, round(pnl_usd, 2), exit_reason, tr["id"]),
        )
        conn.commit()
        conn.close()

        bal = get_virtual_balance()
        send_stage4_sold_intimation(tr, curr_val, pnl_usd, pnl_pct, exit_reason, bal)

# ==========================================
# 9. MAIN SCAN CYCLE & 15-MINUTE BURST LOOP
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running SPX Anti-Whipsaw Options Scanner ($5,000 Cap | Gate: >= {MIN_CONFIDENCE_GATE}% | test_mode={test_mode})...", flush=True)

    evaluate_open_spx_trade()

    if not test_mode:
        if now_est.weekday() >= 5:
            print("Weekend detected (US markets closed).", flush=True)
            return False
        if now_est.time() < dt_time(9, 30) or now_est.time() >= dt_time(16, 0):
            print("Outside US regular options hours (09:30–16:00 EST).", flush=True)
            return False
        if now_est.time() < dt_time(9, 45):
            print("Waiting for 09:45 AM EST 15m Opening Range completion.", flush=True)
            return True

        if get_open_trade() is not None:
            return True

        ok, reason = check_daily_guardrails()
        if not ok:
            print(f"[SPX] Trade blocked: {reason}", flush=True)
            return False

    snapshot, df = fetch_spx_market_data()
    chart_bytes = generate_chart_image(df, snapshot, lookback=60)
    signal = analyze_spx_chart_with_ai(snapshot, chart_bytes)

    print(
        f"[SPX] Spot: {snapshot['spot_price']} | VWAP: {snapshot['vwap']} | 15m: {snapshot['trend_15m']} | "
        f"ADX: {snapshot['adx_14']} | RSI: {snapshot['rsi_14']} -> {signal.action} [{signal.pattern_setup}] | "
        f"Confidence: {signal.confidence}% (Gate: >= {MIN_CONFIDENCE_GATE}%)",
        flush=True,
    )

    # Hard Anti-Whipsaw Programmatic Verification
    blocked_reason = None
    if signal.action in ("BULL_CALL_SPREAD", "BEAR_PUT_SPREAD"):
        if snapshot["in_lunch_chop_window"] and snapshot["adx_14"] < LUNCH_CHOP_MIN_ADX:
            blocked_reason = f"Lunch-hour chop filter (ADX {snapshot['adx_14']} < {LUNCH_CHOP_MIN_ADX})"
        elif snapshot["adx_14"] < MIN_DEBIT_ADX:
            blocked_reason = f"Weak trend for debit spread (ADX {snapshot['adx_14']} < {MIN_DEBIT_ADX})"
        elif signal.action == "BULL_CALL_SPREAD" and (snapshot["rsi_14"] > MAX_CALL_RSI or snapshot["trend_15m"] != "BULLISH"):
            blocked_reason = f"Overextended RSI ({snapshot['rsi_14']}) or 15m trend ({snapshot['trend_15m']}) mismatch"
        elif signal.action == "BEAR_PUT_SPREAD" and (snapshot["rsi_14"] < MIN_PUT_RSI or snapshot["trend_15m"] != "BEARISH"):
            blocked_reason = f"Oversold RSI ({snapshot['rsi_14']}) or 15m trend ({snapshot['trend_15m']}) mismatch"

    if blocked_reason:
        print(f"[SPX] Anti-whipsaw filter overrode {signal.action} -> HOLD: {blocked_reason}", flush=True)
        signal.action = "HOLD"
        signal.reasoning = f"{blocked_reason}. {signal.reasoning}"

    if signal.action != "HOLD" and signal.confidence >= MIN_CONFIDENCE_GATE:
        struct = select_spx_spread_structure(snapshot["spot_price"], signal.action, snapshot["cboe_vix"])
        entry = struct["entry_price"]
        if struct["is_credit"]:
            target_price = round(entry * (1 - CREDIT_TARGET_DECAY_PCT), 2)
            stop_loss = round(entry * CREDIT_SL_MULT, 2)
        else:
            target_price = round(entry * (1 + DEBIT_TARGET_PCT), 2)
            stop_loss = round(entry * (1 - DEBIT_SL_PCT), 2)

        # STAGE 1: Pre-Buy Setup Intimation
        send_stage1_pre_buy_intimation(snapshot, signal, struct, target_price, stop_loss, chart_bytes)

        if test_mode:
            return False

        balance = get_virtual_balance()
        max_allowed_risk = round(balance * MAX_RISK_PER_TRADE_PCT, 2)
        if struct["max_risk_usd"] > balance or struct["max_risk_usd"] > max_allowed_risk:
            print(
                f"[SPX] Skipped: Max risk ${struct['max_risk_usd']:,.2f} exceeds 30% cap (${max_allowed_risk:,.2f}) "
                f"or available balance (${balance:,.2f}).",
                flush=True,
            )
            return True

        ng = struct["net_greeks"]
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO trades (
                timestamp, structure_name, strategy_type, expiry_date, dte,
                contracts, entry_price, peak_price, stop_loss, target_price,
                max_risk_usd, max_profit_usd, breakeven_desc, iv_pct, est_win_prob_pct,
                confidence_pct, net_delta, net_gamma, net_theta, net_vega, presell_alerted,
                status, legs_json, is_credit, ai_reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?, ?, ?)
        """, (
            now_est.strftime("%Y-%m-%d %H:%M:%S EST"), struct["structure_name"],
            f"{signal.action}:{signal.pattern_setup}", struct["expiry_date"], struct["dte"],
            NUM_CONTRACTS, entry, entry, stop_loss, target_price,
            struct["max_risk_usd"], struct["max_profit_usd"], struct["breakeven_desc"],
            struct["iv_pct"], struct["est_win_prob_pct"], signal.confidence,
            ng["delta"], ng["gamma"], ng["theta"], ng["vega"],
            json.dumps(struct["legs"]), 1 if struct["is_credit"] else 0,
            f"{signal.chart_read} | {signal.reasoning}"
        ))
        trade_id = cur.lastrowid
        conn.commit()
        conn.close()

        # STAGE 2: Bought Confirmation Intimation
        rem_balance = round(balance - struct["max_risk_usd"], 2)
        send_stage2_bought_intimation(trade_id, signal, struct, target_price, stop_loss, rem_balance)
    else:
        elapsed_sec = round(time.monotonic() - t0, 1)
        if test_mode:
            msg = (
                f"🧪 <b>[SPX TEST SCAN — {esc(signal.action)} | Confidence: {signal.confidence}% (Gate: ≥ {MIN_CONFIDENCE_GATE}%)]</b>\n"
                f"<b>Spot:</b> {snapshot['spot_price']} | <b>VIX:</b> {snapshot['cboe_vix']} | <b>Scan Time:</b> {elapsed_sec}s\n"
                + format_technical_summary_block(snapshot) + "\n"
                f"<b>AI Read:</b> {esc(signal.chart_read)} — {esc(signal.reasoning)}"
            )
            print(msg, flush=True)
            send_telegram(msg, photo_bytes=chart_bytes)
            return False

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== SPX Options Burst Check #{check_num} ===", flush=True)
        try:
            keep_going = run_single_cycle(test_mode=False)
        except Exception as e:
            print(f"[ERROR] Check #{check_num} failed ({e})", flush=True)
            keep_going = True

        if not keep_going:
            break

        has_open = get_open_trade() is not None
        now_est = datetime.now(EST)
        if has_open:
            sleep_secs = OPEN_TRADE_POLL_SECS
        else:
            elapsed = (now_est.minute % 5) * 60 + now_est.second
            sleep_secs = max(ENTRY_SCAN_BAR_SECS - elapsed + 3, 15)

        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPX Anti-Whipsaw Defined-Risk Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single SPX test scan and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst loop duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
