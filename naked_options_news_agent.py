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
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError, APIError

socket.setdefaulttimeout(15)

# ==========================================
# 1. CONFIGURATION & $5,000 STOCKS-ONLY 0DTE GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0         # $5,000 USD virtual capital
MAX_LONG_PREMIUM_USD = 750.0      # Max $750 (15% of $5k) spent on any single-leg long 0DTE Call/Put
MAX_SHORT_COLLATERAL_USD = 4000.0 # Max $4,000 (80% of $5k) locked on single-leg short 0DTE Put/Call (stocks <= $40)
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# Stocks-Only 0DTE Universe (Zero Index/ETF Tickers):
ZERO_DTE_STOCK_UNIVERSE = [
    "NVDA", "TSLA", "AAPL", "AMD", "AMZN", "META", "MSFT", "GOOGL", "AVGO", "MU", "INTC",
    "PLTR", "SOFI", "F", "BAC", "AAL", "NFLX", "COIN", "UBER", "CRM", "JPM", "ORCL",
    "QCOM", "SMCI", "MARA", "HOOD", "RIVN",
]

# 0DTE Intraday Time & Exit Guardrails
ENTRY_START_TIME = dt_time(9, 45)      # Wait for 15m Opening Range (09:30-09:45 EST)
ENTRY_CUTOFF_TIME = dt_time(14, 30)    # Stop opening new 0DTE trades at 14:30 EST
PRESELL_TIME_WARN = dt_time(15, 25)    # Stage 3 warning 15 mins before mandatory close
HARD_SQUARE_OFF_TIME = dt_time(15, 40) # Force exit all 0DTE stock positions before 16:00 EST

# Single-Leg Long Option Exit Rules (BUY_CALL / BUY_PUT)
LONG_TARGET_PCT = 0.35                 # +35% profit target on single-leg 0DTE momentum buys
LONG_SL_PCT = 0.20                     # -20% stop-loss on single-leg 0DTE buys
TRAIL_TRIGGER_PCT = 0.18               # Activate trailing stop at +18% gain
TRAIL_STEP_PCT = 0.07                  # Lock profit 7% below peak

# Single-Leg Short Option Exit Rules (SHORT_PUT / SHORT_CALL on stocks <= $40)
SHORT_TARGET_DECAY_PCT = 0.55          # Buy back to close at 55% premium decay
SHORT_SL_MULT = 1.85                   # Buy back to close if premium rises to 1.85x credit

TARGET_LONG_DELTA = 0.38               # ~0.38 Delta OTM single-leg 0DTE Call/Put
TARGET_SHORT_DELTA = 0.16              # ~0.16 Delta OTM single-leg 0DTE Short Put/Call (~84% OTM win prob)
MIN_OPEN_INTEREST = 200

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 20
MIN_CONFIDENCE_GATE = 78               # Minimum AI confidence (%) required to execute a trade
DB_PATH = "zero_dte_trades.db"

OPEN_TRADE_POLL_SECS = 45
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
                files={"photo": ("0dte_stock_chart.png", photo_bytes, "image/png")},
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
# 3. SQLITE VIRTUAL LEDGER ($5,000 SINGLE-LEG 0DTE)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            exit_timestamp TEXT,
            underlying TEXT,
            contract_symbol TEXT,
            strategy_type TEXT,
            side TEXT,
            opt_type TEXT,
            strike REAL,
            expiry_date TEXT,
            contracts INTEGER,
            entry_price REAL,
            peak_price REAL,
            stop_loss REAL,
            target_price REAL,
            capital_required_usd REAL,
            breakeven_price REAL,
            iv_pct REAL,
            est_win_prob_pct REAL,
            confidence_pct INTEGER DEFAULT 0,
            delta REAL,
            gamma REAL,
            theta_per_hr REAL,
            presell_alerted INTEGER DEFAULT 0,
            exit_price REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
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

def get_locked_capital() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(capital_required_usd), 0) FROM trades WHERE status = 'OPEN'")
    locked = c.fetchone()[0]
    conn.close()
    return round(float(locked), 2)

def get_open_trades() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows

def check_daily_guardrails(underlying: str) -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",))
    if c.fetchone()["cnt"] >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily 0DTE cap reached ({MAX_TRADES_PER_DAY} trades/day)."

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN' AND underlying = ?", (underlying,))
    if c.fetchone()["cnt"] > 0:
        conn.close()
        return False, f"Already holding an open 0DTE contract on {underlying}."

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
                return False, f"Post-SL cooldown ({int(np.ceil(POST_SL_COOLDOWN_MINS - elapsed))}m left)."

    return True, "OK"

# ==========================================
# 4. 5-MINUTE STOCK TECHNICALS & CHART PATTERNS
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
    if len(df) < 25:
        return ["INSUFFICIENT_BARS"]

    latest, prev = df.iloc[-1], df.iloc[-2]
    o, h, l, c = float(latest["Open"]), float(latest["High"]), float(latest["Low"]), float(latest["Close"])
    po, pc = float(prev["Open"]), float(prev["Close"])
    rng = max(h - l, 0.01)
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

    sub = df.tail(24)
    first_half, second_half = sub.iloc[:12], sub.iloc[12:]
    tol = c * 0.0015
    if abs(first_half["High"].max() - second_half["High"].max()) <= tol and c < sub["Low"].quantile(0.35):
        patterns.append("DOUBLE_TOP_BREAKDOWN")
    if abs(first_half["Low"].min() - second_half["Low"].min()) <= tol and c > sub["High"].quantile(0.65):
        patterns.append("DOUBLE_BOTTOM_BREAKOUT")

    if second_half["Low"].min() < first_half["Low"].min() and second_half["RSI_14"].min() > (first_half["RSI_14"].min() + 2.5):
        patterns.append("BULLISH_RSI_DIVERGENCE")
    if second_half["High"].max() > first_half["High"].max() and second_half["RSI_14"].max() < (first_half["RSI_14"].max() - 2.5):
        patterns.append("BEARISH_RSI_DIVERGENCE")

    return patterns if patterns else ["INTRADAY_TREND_BAR"]

def fetch_0dte_stock_data(symbol: str, vix_val: float) -> tuple[dict, pd.DataFrame]:
    df = yf.download(symbol, period="5d", interval="5m", progress=False)
    if df.empty:
        raise ValueError(f"No 5m data for {symbol}")

    df = flatten_yf_df(df)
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
    else:
        pdh = round(float(df["High"].max()), 2)
        pdl = round(float(df["Low"].min()), 2)

    today_df = df[df["trade_date"] == latest_date]
    day_high = round(float(today_df["High"].max()), 2) if not today_df.empty else pdh
    day_low = round(float(today_df["Low"].min()), 2) if not today_df.empty else pdl

    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, 1.0)
    df["VWAP"] = (tp * vol).groupby(df["trade_date"]).cumsum() / vol.groupby(df["trade_date"]).cumsum()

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
    df["BB_MID"] = df["Close"].rolling(window=20).mean()
    bb_std = df["Close"].rolling(window=20).std()
    df["BB_UPPER"] = df["BB_MID"] + (2.0 * bb_std)
    df["BB_LOWER"] = df["BB_MID"] - (2.0 * bb_std)
    df["SUPERTREND"], df["ST_DIR"] = compute_supertrend(df, period=10, multiplier=3.0)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss)))

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    df["ADX_14"], df["PLUS_DI"], df["MINUS_DI"] = compute_adx(df, period=14)

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "BB_UPPER", "ADX_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    vwap_val = round(float(latest["VWAP"]), 2)

    now_est = datetime.now(EST)
    market_close = now_est.replace(hour=16, minute=0, second=0, microsecond=0)
    hours_left = round(max((market_close - now_est).total_seconds() / 3600.0, 0.25), 2)

    snapshot = {
        "ticker": symbol,
        "expiration_type": "0DTE SINGLE-LEG STOCK ONLY",
        "eligible_for_short_naked": bool(spot <= 40.0),
        "hours_until_close": hours_left,
        "est_time": now_est.strftime("%Y-%m-%d %H:%M EST"),
        "spot_price": spot,
        "vwap": vwap_val,
        "vwap_bias": "ABOVE_VWAP_BULLISH" if spot >= vwap_val else "BELOW_VWAP_BEARISH",
        "cboe_vix": round(vix_val, 2),
        "detected_patterns": detect_chart_patterns(df),
        "ema_9": round(float(latest["EMA_9"]), 2),
        "ema_21": round(float(latest["EMA_21"]), 2),
        "supertrend": "BULLISH" if int(latest["ST_DIR"]) == 1 else "BEARISH",
        "rsi_14": round(float(latest["RSI_14"]), 2),
        "macd_hist": round(float(latest["MACD_HIST"]), 3),
        "adx_14": round(float(latest["ADX_14"]), 2),
        "orb_ready": orb_ready,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "pdh": pdh,
        "pdl": pdl,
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
        mpf.make_addplot(st_bull, panel=0, color="#00c853", width=1.5),
        mpf.make_addplot(st_bear, panel=0, color="#ff1744", width=1.5),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI", ylim=(10, 90)),
        mpf.make_addplot(pd.Series(70.0, index=plot_df.index), panel=1, color="#d93025", linestyle="--", width=0.7),
        mpf.make_addplot(pd.Series(30.0, index=plot_df.index), panel=1, color="#1e8e3e", linestyle="--", width=0.7),
        mpf.make_addplot(plot_df["MACD_HIST"], type="bar", panel=2, color=hist_colors, alpha=0.5, ylabel="MACD"),
        mpf.make_addplot(plot_df["MACD"], panel=2, color="#1a73e8", width=1.1),
        mpf.make_addplot(plot_df["MACD_SIGNAL"], panel=2, color="#ff6d00", width=1.1),
        mpf.make_addplot(plot_df["ADX_14"], panel=3, color="#212121", width=1.3, ylabel="ADX"),
        mpf.make_addplot(pd.Series(25.0, index=plot_df.index), panel=3, color="#616161", linestyle="--", width=0.7),
    ]

    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snapshot['ticker']} (Single-Leg 0DTE Stock | {snapshot['hours_until_close']}h Left) | Spot: ${snapshot['spot_price']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(12, 8), figscale=1.05, datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. SINGLE-LEG 0DTE STOCK CONTRACT SELECTOR ($5,000 CAP)
# ==========================================
def compute_0dte_greeks(spot: float, strike: float, hours_left: float, iv_pct: float, opt_type: str, is_short: bool) -> dict:
    T = max(hours_left, 0.15) / (365.0 * 24.0)
    sigma = max(iv_pct / 100.0, 0.12)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))
    if opt_type == "CALL":
        delta = norm.cdf(d1)
        theta_hr = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / (365.0 * 24.0)
        pop = norm.cdf(-d2) * 100.0 if is_short else norm.cdf(d2) * 100.0
    else:
        delta = norm.cdf(d1) - 1.0
        theta_hr = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / (365.0 * 24.0)
        pop = norm.cdf(d2) * 100.0 if is_short else norm.cdf(-d2) * 100.0

    mult = -1.0 if is_short else 1.0
    return {
        "delta": round(float(mult * delta), 3),
        "gamma": round(float(mult * gamma), 4),
        "theta_per_hr": round(float(mult * theta_hr), 3),
        "win_prob_pct": round(float(pop), 1),
    }

def get_todays_0dte_stocks(test_mode: bool = False) -> list[str]:
    today_str = datetime.now(EST).strftime("%Y-%m-%d")
    active = []
    for sym in ZERO_DTE_STOCK_UNIVERSE:
        try:
            exps = list(yf.Ticker(sym).options or ())
            if today_str in exps:
                active.append(sym)
            elif test_mode and sym in ("NVDA", "TSLA", "AAPL", "AMD", "INTC", "PLTR", "SOFI") and exps:
                active.append(sym)
        except Exception:
            continue
    return active

def select_single_leg_0dte_stock_contract(symbol: str, spot: float, action: str, hours_left: float, test_mode: bool = False) -> dict:
    tk = yf.Ticker(symbol)
    exps = list(tk.options or ())
    if not exps:
        raise ValueError(f"No options chain for {symbol}")

    today_str = datetime.now(EST).strftime("%Y-%m-%d")
    chosen_exp = today_str if today_str in exps else (exps[0] if test_mode else None)
    if not chosen_exp:
        raise ValueError(f"{symbol} has no 0DTE expiration today ({today_str}).")

    is_short = action in ("SHORT_PUT", "SHORT_CALL")
    opt_type = "CALL" if action in ("BUY_CALL", "SHORT_CALL") else "PUT"
    side = "SELL" if is_short else "BUY"

    if is_short and spot > 40.0:
        raise ValueError(f"{symbol} (${spot}) exceeds $40 cap for single-leg naked 0DTE selling on a $5,000 account.")

    chain = tk.option_chain(chosen_exp)
    df = chain.calls.copy() if opt_type == "CALL" else chain.puts.copy()

    valid = df[(df["bid"] > 0.05) & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)].copy()
    if valid.empty:
        valid = df[df["bid"] > 0.03].copy()

    if not is_short:
        valid["mid_est"] = (valid["bid"] + valid["ask"]) / 2.0
        valid = valid[valid["mid_est"] * CONTRACT_MULTIPLIER <= MAX_LONG_PREMIUM_USD]

    if valid.empty:
        raise ValueError(f"No affordable single-leg 0DTE {opt_type} contracts under $750 for {symbol}")

    target_delta = TARGET_SHORT_DELTA if is_short else TARGET_LONG_DELTA
    best_row, best_diff = None, 999.0
    for _, r in valid.iterrows():
        iv = float(r["impliedVolatility"]) * 100 if pd.notna(r["impliedVolatility"]) else 35.0
        g = compute_0dte_greeks(spot, float(r["strike"]), hours_left, iv, opt_type, is_short=is_short)
        diff = abs(abs(g["delta"]) - target_delta)
        if diff < best_diff:
            best_diff = diff
            best_row = r

    if best_row is None:
        raise ValueError(f"No matching 0DTE single-leg {opt_type} found for {symbol}")

    strike = float(best_row["strike"])
    bid = round(float(best_row["bid"]), 2)
    ask = round(float(best_row["ask"]), 2)
    mid = round((bid + ask) / 2.0, 2)
    iv = round(float(best_row["impliedVolatility"]) * 100, 1) if pd.notna(best_row["impliedVolatility"]) else 35.0
    g = compute_0dte_greeks(spot, strike, hours_left, iv, opt_type, is_short=is_short)

    if is_short:
        cap_req = round(strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        be = round(strike - mid, 2) if opt_type == "PUT" else round(strike + mid, 2)
    else:
        cap_req = round(mid * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        be = round(strike + mid, 2) if opt_type == "CALL" else round(strike - mid, 2)

    return {
        "contract_symbol": str(best_row["contractSymbol"]),
        "side": side,
        "opt_type": opt_type,
        "strike": strike,
        "expiry_date": chosen_exp,
        "bid": bid,
        "ask": ask,
        "entry_price": mid,
        "iv_pct": iv,
        "capital_required_usd": cap_req,
        "breakeven_price": be,
        "greeks": g,
    }

# ==========================================
# 6. GEMINI SINGLE-LEG 0DTE STOCK STRATEGIST
# ==========================================
class SingleLeg0DTEStockSignal(BaseModel):
    action: str = Field(description="BUY_CALL, BUY_PUT, SHORT_PUT, SHORT_CALL, or HOLD")
    pattern_setup: str = Field(description="ORB_BREAKOUT, VWAP_MOMENTUM, PDH_PDL_REVERSAL, SUPPORT_THETA_DECAY, or NONE")
    confidence: int = Field(description="Confidence score 0-100 representing probability and confluence quality of the setup")
    reasoning: str = Field(description="Concise single-leg 0DTE stock thesis based on chart pattern, VWAP, ORB, ADX, and hours left")

def analyze_single_leg_0dte_with_ai(snapshot: dict, chart_bytes: bytes) -> SingleLeg0DTEStockSignal:
    if not client:
        return SingleLeg0DTEStockSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="GEMINI_API_KEY missing.")

    short_rule = (
        "3. SINGLE-LEG SHORT_PUT / SHORT_CALL (only allowed because eligible_for_short_naked is true, spot <= $40):\n"
        "   - Emit SHORT_PUT at PDL/VWAP support bounce or SHORT_CALL at PDH resistance rejection in low-ADX chop (ADX < 20).\n"
        if snapshot["eligible_for_short_naked"]
        else "3. DO NOT emit SHORT_PUT or SHORT_CALL because spot > $40 exceeds $5k single-leg collateral limit.\n"
    )

    prompt = f"""
    You are a single-leg 0DTE individual stock options trader managing a $5,000 account.
    Inspect BOTH the 4-panel 5m chart image and the live 0DTE stock metrics below, and output an honest confidence percentage (0-100):
    1. SINGLE-LEG BUY_CALL (Bullish Momentum Breakout):
       - Spot > VWAP, Spot > EMA 9 > EMA 21, Supertrend BULLISH, ADX >= 22, and breaking ORB_HIGH or PDH with strong green candle.
    2. SINGLE-LEG BUY_PUT (Bearish Momentum Breakdown):
       - Spot < VWAP, Spot < EMA 9 < EMA 21, Supertrend BEARISH, ADX >= 22, and breaking ORB_LOW or PDL with strong red candle.
    {short_rule}
    4. HOLD: Emit HOLD (with your exact confidence % score) if signals conflict, ADX is weak without clear support/resistance, or confidence < {MIN_CONFIDENCE_GATE}.

    Live Single-Leg 0DTE Stock Snapshot:
    {json.dumps(snapshot, indent=2)}
    """

    contents = [prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")]
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SingleLeg0DTEStockSignal,
                        temperature=0.1,
                    ),
                )
                sig = SingleLeg0DTEStockSignal.model_validate_json(resp.text)
                if sig.action in ("SHORT_PUT", "SHORT_CALL") and not snapshot["eligible_for_short_naked"]:
                    sig.action = "HOLD"
                return sig
            except (ServerError, ClientError, APIError) as e:
                code = getattr(e, "code", None)
                if code == 404:
                    break
                if code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                raise
            except Exception:
                time.sleep(2 ** attempt)
                continue

    return SingleLeg0DTEStockSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="API retry exhausted.")

# ==========================================
# 7. LIVE SINGLE-LEG MONITOR & 4-STAGE TELEGRAM ALERTS
# ==========================================
def reprice_single_leg_0dte(tr: dict) -> float:
    chain = yf.Ticker(tr["underlying"]).option_chain(tr["expiry_date"])
    df = chain.calls if tr["opt_type"] == "CALL" else chain.puts
    match = df[df["contractSymbol"] == tr["contract_symbol"]]
    row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - tr["strike"]).abs().idxmin()]
    bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
    last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else tr["entry_price"]
    mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last
    return round(max(mid, 0.01), 2)

def evaluate_open_0dte_trades():
    open_trades = get_open_trades()
    if not open_trades:
        return

    now_est = datetime.now(EST)
    for tr in open_trades:
        try:
            curr_val = reprice_single_leg_0dte(tr)
        except Exception as e:
            print(f"Reprice warning for {tr['contract_symbol']}: {e}", flush=True)
            continue

        entry = tr["entry_price"]
        is_short = tr["side"] == "SELL"
        qty_mult = tr["contracts"] * CONTRACT_MULTIPLIER
        stop_loss = tr["stop_loss"]
        target = tr["target_price"]
        presell_sent = bool(tr.get("presell_alerted", 0))
        exit_reason, presell_reason = None, None

        if is_short:
            best_low = min(tr["peak_price"], curr_val)
            if curr_val < tr["peak_price"]:
                if (entry - best_low) / entry >= 0.30:
                    new_sl = round(best_low * 1.30, 2)
                    if new_sl < stop_loss:
                        stop_loss = new_sl
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (best_low, stop_loss, tr["id"]))
                conn.commit()
                conn.close()

            pnl_usd = (entry - curr_val) * qty_mult
            pnl_pct = ((entry - curr_val) / entry) * 100
            if curr_val <= target:
                exit_reason = "0DTE 55% DECAY TARGET HIT 🎯"
            elif curr_val >= stop_loss:
                exit_reason = "0DTE PROFIT LOCK 🔒" if stop_loss < entry else "0DTE STOP LOSS HIT 🛑"
            elif not presell_sent:
                if (entry - curr_val) / max(entry - target, 0.01) >= 0.80:
                    presell_reason = "Approaching 80%+ of 0DTE Profit Target"
                elif (curr_val - entry) / max(stop_loss - entry, 0.01) >= 0.80:
                    presell_reason = "Approaching 80%+ of 0DTE Stop-Loss Limit"
        else:
            peak = max(tr["peak_price"], curr_val)
            if curr_val > tr["peak_price"]:
                if (peak - entry) / entry >= TRAIL_TRIGGER_PCT:
                    new_sl = round(peak * (1 - TRAIL_STEP_PCT), 2)
                    if new_sl > stop_loss:
                        stop_loss = new_sl
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (peak, stop_loss, tr["id"]))
                conn.commit()
                conn.close()

            pnl_usd = (curr_val - entry) * qty_mult
            pnl_pct = ((curr_val - entry) / entry) * 100
            if curr_val >= target:
                exit_reason = "0DTE +35% MOMENTUM TARGET HIT 🎯"
            elif curr_val <= stop_loss:
                exit_reason = "0DTE TRAILING PROFIT LOCK 🔒" if stop_loss > entry else "0DTE STOP LOSS HIT 🛑"
            elif not presell_sent:
                if (curr_val - entry) / max(target - entry, 0.01) >= 0.80:
                    presell_reason = "Approaching 80%+ of 0DTE Profit Target"
                elif (entry - curr_val) / max(entry - stop_loss, 0.01) >= 0.80:
                    presell_reason = "Approaching 80%+ of 0DTE Stop-Loss Limit"

        if not exit_reason and now_est.time() >= HARD_SQUARE_OFF_TIME:
            exit_reason = "0DTE EOD MANDATORY SQUARE-OFF (15:40 EST) ⏰"
        elif not exit_reason and not presell_sent and now_est.time() >= PRESELL_TIME_WARN:
            presell_reason = "15 Mins Before Mandatory 0DTE Square-Off (15:40 EST)"

        if presell_reason and not exit_reason and not presell_sent:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET presell_alerted = 1 WHERE id = ?", (tr["id"],))
            conn.commit()
            conn.close()
            send_telegram(
                f"⚠️ <b>[STAGE 3: 0DTE STOCK PRE-EXIT WARNING — ID #{tr['id']}]</b>\n"
                f"<b>Alert:</b> {esc(presell_reason)}\n"
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['side'])} {esc(tr['opt_type'])})\n"
                f"<b>Entry:</b> ${entry:.2f} | <b>Live Mid:</b> <b>${curr_val:.2f}</b>\n"
                f"<b>Unrealized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>"
            )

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
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[STAGE 4: 0DTE STOCK CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['strategy_type'])} | Conf: {tr.get('confidence_pct', 0)}%)\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Entry:</b> ${entry:.2f} | <b>Exit Fill:</b> <b>${curr_val:.2f}</b>\n"
                f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
                f"<b>Updated $5k Balance:</b> <b>${bal:,.2f}</b>"
            )

def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Stocks-Only Single-Leg 0DTE Scanner (test_mode={test_mode})...", flush=True)

    evaluate_open_0dte_trades()

    if not test_mode:
        if now_est.weekday() >= 5:
            return False
        if now_est.time() < dt_time(9, 30) or now_est.time() >= dt_time(16, 0):
            return False
        if now_est.time() < ENTRY_START_TIME:
            print("Waiting for 09:45 AM EST 15m Opening Range completion.", flush=True)
            return True
        if now_est.time() >= ENTRY_CUTOFF_TIME:
            print("Past 14:30 EST 0DTE new-entry cutoff (monitoring open contracts only).", flush=True)
            return True

    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)
    vix_val = safe_last_float(vix_df, col="Close", default=15.0)

    todays_0dte_stocks = get_todays_0dte_stocks(test_mode=test_mode)
    if not todays_0dte_stocks:
        print(f"No individual US stocks expire today ({now_est.strftime('%A')} — stock 0DTEs list Mon/Wed/Fri).", flush=True)
        return False

    print(f"Active 0DTE Stocks Today ({now_est.strftime('%A')}): {todays_0dte_stocks}", flush=True)
    scan_results = []

    for symbol in todays_0dte_stocks:
        if not test_mode:
            ok, reason = check_daily_guardrails(symbol)
            if not ok:
                print(f"[{symbol}] Skipped: {reason}", flush=True)
                continue

        try:
            snapshot, df = fetch_0dte_stock_data(symbol, vix_val)
            chart_bytes = generate_chart_image(df, snapshot, lookback=60)
            signal = analyze_single_leg_0dte_with_ai(snapshot, chart_bytes)

            scan_results.append({
                "symbol": symbol,
                "spot": snapshot["spot_price"],
                "action": signal.action,
                "pattern": signal.pattern_setup,
                "confidence": signal.confidence,
                "reasoning": signal.reasoning,
            })

            print(
                f"[{symbol} 0DTE] Spot: ${snapshot['spot_price']} | VWAP: ${snapshot['vwap']} | "
                f"ADX: {snapshot['adx_14']} -> {signal.action} [{signal.pattern_setup}] | Confidence: {signal.confidence}% (Gate: >= {MIN_CONFIDENCE_GATE}%)",
                flush=True,
            )

            if signal.action != "HOLD" and signal.confidence >= MIN_CONFIDENCE_GATE:
                c_info = select_single_leg_0dte_stock_contract(
                    symbol, snapshot["spot_price"], signal.action, snapshot["hours_until_close"], test_mode=test_mode
                )
                entry = c_info["entry_price"]
                is_short = c_info["side"] == "SELL"
                if is_short:
                    target_price = round(max(entry * (1 - SHORT_TARGET_DECAY_PCT), 0.03), 2)
                    stop_loss = round(entry * SHORT_SL_MULT, 2)
                else:
                    target_price = round(entry * (1 + LONG_TARGET_PCT), 2)
                    stop_loss = round(entry * (1 - LONG_SL_PCT), 2)

                g = c_info["greeks"]
                price_lbl = "Credit Collected" if is_short else "Debit Paid"

                pre_msg = (
                    f"⏳ <b>[STAGE 1: SINGLE-LEG 0DTE STOCK PRE-ENTRY — {esc(symbol)} {esc(signal.action)}]</b>\n"
                    f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> (Gate: ≥ {MIN_CONFIDENCE_GATE}%) | <b>Setup:</b> {esc(signal.pattern_setup)}\n"
                    f"<b>Contract:</b> <code>{esc(c_info['contract_symbol'])}</code> (<b>{esc(c_info['side'])} 1x ${c_info['strike']:.2f} {esc(c_info['opt_type'])}</b>)\n"
                    f"<b>Expiration:</b> <code>{esc(c_info['expiry_date'])}</code> (<b>0DTE — {snapshot['hours_until_close']}h left</b>)\n"
                    f"<b>Bid / Ask / Mid:</b> ${c_info['bid']:.2f} / ${c_info['ask']:.2f} / <b>${entry:.2f}</b> (${entry*100:,.2f})\n"
                    f"<b>Target:</b> ${target_price:.2f} | <b>Stop-Loss:</b> ${stop_loss:.2f} | <b>Break-Even:</b> ${c_info['breakeven_price']:.2f}\n"
                    f"<b>Capital Required:</b> ${c_info['capital_required_usd']:,.2f} | <b>IV:</b> {c_info['iv_pct']}% | <b>POP:</b> <b>{g['win_prob_pct']}%</b>\n"
                    f"<b>0DTE Greeks:</b> Δ {g['delta']:+.3f} | Γ {g['gamma']:.4f} | Θ {g['theta_per_hr']:+.3f}/hr\n"
                    f"<b>Chart Read:</b> {esc(signal.reasoning)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                free_balance = round(get_virtual_balance() - get_locked_capital(), 2)
                if c_info["capital_required_usd"] > free_balance:
                    print(f"[{symbol}] Capital required ${c_info['capital_required_usd']:,.2f} exceeds free $5k balance (${free_balance:,.2f}).", flush=True)
                    continue

                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO trades (
                        timestamp, underlying, contract_symbol, strategy_type, side, opt_type,
                        strike, expiry_date, contracts, entry_price, peak_price, stop_loss,
                        target_price, capital_required_usd, breakeven_price, iv_pct,
                        est_win_prob_pct, confidence_pct, delta, gamma, theta_per_hr, presell_alerted,
                        status, ai_reasoning
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?)
                """, (
                    now_est.strftime("%Y-%m-%d %H:%M:%S EST"), symbol, c_info["contract_symbol"],
                    f"{signal.action}:{signal.pattern_setup}", c_info["side"], c_info["opt_type"],
                    c_info["strike"], c_info["expiry_date"], NUM_CONTRACTS, entry, entry,
                    stop_loss, target_price, c_info["capital_required_usd"], c_info["breakeven_price"],
                    c_info["iv_pct"], g["win_prob_pct"], signal.confidence, g["delta"], g["gamma"], g["theta_per_hr"],
                    signal.reasoning
                ))
                trade_id = cur.lastrowid
                conn.commit()
                conn.close()

                rem_free = round(free_balance - c_info["capital_required_usd"], 2)
                send_telegram(
                    f"🟢 <b>[STAGE 2: SINGLE-LEG 0DTE STOCK OPENED — ID #{trade_id}]</b>\n"
                    f"<b>Contract:</b> <code>{esc(c_info['contract_symbol'])}</code> ({esc(c_info['side'])} {esc(c_info['opt_type'])})\n"
                    f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> | <b>Setup:</b> {esc(signal.pattern_setup)}\n"
                    f"<b>Fill ({price_lbl}):</b> <b>${entry:.2f}</b> | <b>Target:</b> ${target_price:.2f} | <b>Stop-Loss:</b> ${stop_loss:.2f}\n"
                    f"<b>Free $5k Buying Power:</b> ${rem_free:,.2f} | <b>Mandatory Close:</b> 15:40 EST"
                )
                break
        except Exception as e:
            print(f"[{symbol}] 0DTE scan error: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    if test_mode:
        scan_results.sort(key=lambda x: x["confidence"], reverse=True)
        breakdown_lines = [
            f"  • <b>{r['symbol']}</b> (${r['spot']}) — <b>{r['confidence']}%</b> [{esc(r['action'])} | {esc(r['pattern'])}]"
            for r in scan_results
        ]
        send_telegram(
            f"🧪 <b>[STOCKS-ONLY SINGLE-LEG 0DTE TEST COMPLETE ({elapsed}s)]</b>\n"
            f"<b>VIX:</b> {vix_val:.2f} | <b>Entry Confidence Gate:</b> ≥ {MIN_CONFIDENCE_GATE}%\n"
            f"<b>Confidence Scores by Stock:</b>\n" + "\n".join(breakdown_lines) + "\n"
            f"<i>No single-leg 0DTE stock setup cleared the {MIN_CONFIDENCE_GATE}% confidence gate right now.</i>"
        )
        return False

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== Single-Leg 0DTE Stock Burst Check #{check_num} ===", flush=True)
        try:
            keep_going = run_single_cycle(test_mode=False)
        except Exception as e:
            print(f"[ERROR] Check #{check_num} failed ({e})", flush=True)
            keep_going = True

        if not keep_going:
            break

        has_open = len(get_open_trades()) > 0
        now_est = datetime.now(EST)
        sleep_secs = OPEN_TRADE_POLL_SECS if has_open else max(ENTRY_SCAN_BAR_SECS - ((now_est.minute % 5) * 60 + now_est.second) + 3, 15)
        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="US Stocks-Only Single-Leg 0DTE Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single 0DTE stock test scan and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
