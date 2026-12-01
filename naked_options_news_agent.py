import io
import os
import html
import json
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
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError, APIError

# ==========================================
# 1. CONFIGURATION & $5,000 NAKED GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0       # $5,000 USD virtual capital
MAX_COLLATERAL_PCT = 0.80       # Max $4,000 collateral locked per naked contract (stocks <= $40)
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# Liquid US Stocks Under $45 Ideal for Naked Puts & Naked Calls on a $5,000 Account
NAKED_WATCHLIST = ["F", "SOFI", "AAL", "INTC", "PLTR", "T", "VZ", "BAC"]

# Naked Short Option Exit Rules (Profit by buying back cheaper; Loss if option price surges)
TARGET_DECAY_PCT = 0.50         # Buy back to close once 50% of premium collected decays
STOP_LOSS_MULT = 2.00           # Buy back to close if option premium doubles (2.0x credit)
TRAIL_TRIGGER_DECAY = 0.30      # Start locking profit once premium decays 30%
EARNINGS_BLACKOUT_DAYS = 10     # Never hold naked short options across earnings within 10 days

MAX_TRADES_PER_DAY = 2
POST_SL_COOLDOWN_MINS = 30
MIN_CONFIDENCE_PUT = 76
MIN_CONFIDENCE_CALL = 82        # Stricter gate for naked calls due to unlimited upside risk
DB_PATH = "naked_options_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ==========================================
# 2. TELEGRAM & HTML HELPERS
# ==========================================
def esc(text) -> str:
    return html.escape(str(text), quote=False) if text is not None else ""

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
                files={"photo": ("naked_option_chart.png", photo_bytes, "image/png")},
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
# 3. SQLITE VIRTUAL LEDGER & COLLATERAL CHECKS
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            exit_timestamp TEXT,
            ticker TEXT,
            contract_symbol TEXT,
            strategy_type TEXT,
            opt_type TEXT,
            strike REAL,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            credit_received REAL,
            lowest_price REAL,
            stop_loss_price REAL,
            target_buyback REAL,
            collateral_usd REAL,
            breakeven_price REAL,
            iv_pct REAL,
            win_prob_pct REAL,
            net_delta REAL,
            net_gamma REAL,
            net_theta REAL,
            net_vega REAL,
            preclose_alerted INTEGER DEFAULT 0,
            exit_buyback REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            news_headline TEXT,
            ai_reasoning TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'")
    realized = c.fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_locked_collateral() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(collateral_usd), 0) FROM trades WHERE status = 'OPEN'")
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

def check_daily_guardrails(ticker: str) -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",))
    if c.fetchone()["cnt"] >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily cap reached ({MAX_TRADES_PER_DAY} trades/day)."

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN' AND ticker = ?", (ticker,))
    if c.fetchone()["cnt"] > 0:
        conn.close()
        return False, f"Already holding an open naked position on {ticker}."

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
# 4. NEWS CATALYST & EARNINGS BLACKOUT CHECK
# ==========================================
def fetch_stock_news_and_earnings(tk: yf.Ticker) -> tuple[list[str], int | None]:
    headlines = []
    try:
        for item in (tk.news or [])[:5]:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            pub = (content.get("provider") or {}).get("displayName") if isinstance(content.get("provider"), dict) else (content.get("publisher") or "News")
            if title:
                headlines.append(f"[{pub}] {title}")
    except Exception:
        pass

    days_to_earn = None
    try:
        cal = tk.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            ed_list = cal["Earnings Date"]
            if not isinstance(ed_list, list):
                ed_list = [ed_list]
            today_est = datetime.now(EST).date()
            future = [
                (d.date() if isinstance(d, datetime) else pd.to_datetime(d).date())
                for d in ed_list
                if (d.date() if isinstance(d, datetime) else pd.to_datetime(d).date()) >= today_est
            ]
            if future:
                days_to_earn = (min(future) - today_est).days
    except Exception:
        pass

    return headlines, days_to_earn

# ==========================================
# 5. TECHNICAL INDICATORS & PATTERN ENGINE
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
    elif is_green and pc < po and c > po and o <= pc:
        patterns.append("BULLISH_ENGULFING")
    elif not is_green and pc > po and c < po and o >= pc:
        patterns.append("BEARISH_ENGULFING")

    sub = df.tail(24)
    first_half, second_half = sub.iloc[:12], sub.iloc[12:]
    tol = c * 0.002
    if abs(first_half["High"].max() - second_half["High"].max()) <= tol and c < sub["Low"].quantile(0.35):
        patterns.append("DOUBLE_TOP_RESISTANCE")
    if abs(first_half["Low"].min() - second_half["Low"].min()) <= tol and c > sub["High"].quantile(0.65):
        patterns.append("DOUBLE_BOTTOM_SUPPORT")

    if second_half["Low"].min() < first_half["Low"].min() and second_half["RSI_14"].min() > (first_half["RSI_14"].min() + 2.5):
        patterns.append("BULLISH_RSI_DIVERGENCE")
    if second_half["High"].max() > first_half["High"].max() and second_half["RSI_14"].max() < (first_half["RSI_14"].max() - 2.5):
        patterns.append("BEARISH_RSI_DIVERGENCE")

    return patterns if patterns else ["RANGE_OR_TREND_BAR"]

def fetch_stock_snapshot(ticker: str, vix_val: float) -> tuple[dict, pd.DataFrame]:
    tk = yf.Ticker(ticker)
    df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if df.empty:
        raise ValueError(f"No 5m data for {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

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

    # VWAP
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, 1.0)
    df["VWAP"] = (tp * vol).groupby(df["trade_date"]).cumsum() / vol.groupby(df["trade_date"]).cumsum()

    # EMAs, BB, Supertrend, RSI, Stochastic, MACD, ADX, ATR
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    df["BB_MID"] = df["Close"].rolling(window=20).mean()
    bb_std = df["Close"].rolling(window=20).std()
    df["BB_UPPER"] = df["BB_MID"] + (2.0 * bb_std)
    df["BB_LOWER"] = df["BB_MID"] - (2.0 * bb_std)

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

    df["ADX_14"], df["PLUS_DI"], df["MINUS_DI"] = compute_adx(df, period=14)

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "BB_UPPER", "ADX_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    headlines, days_to_earn = fetch_stock_news_and_earnings(tk)

    snapshot = {
        "ticker": ticker,
        "est_time": datetime.now(EST).strftime("%Y-%m-%d %H:%M EST"),
        "spot_price": spot,
        "vwap": round(float(latest["VWAP"]), 2),
        "cboe_vix": round(vix_val, 2),
        "days_to_earnings": days_to_earn,
        "recent_news_headlines": headlines,
        "detected_patterns": detect_chart_patterns(df),
        "ema_9": round(float(latest["EMA_9"]), 2),
        "ema_21": round(float(latest["EMA_21"]), 2),
        "ema_50": round(float(latest["EMA_50"]), 2),
        "supertrend": "BULLISH" if int(latest["ST_DIR"]) == 1 else "BEARISH",
        "bb_upper": round(float(latest["BB_UPPER"]), 2),
        "bb_lower": round(float(latest["BB_LOWER"]), 2),
        "rsi_14": round(float(latest["RSI_14"]), 2),
        "stoch_k": round(float(latest["STOCH_K"]), 1) if pd.notna(latest["STOCH_K"]) else None,
        "macd_hist": round(float(latest["MACD_HIST"]), 3),
        "adx_14": round(float(latest["ADX_14"]), 2),
        "pdh": pdh,
        "pdl": pdl,
        "day_high": day_high,
        "day_low": day_low,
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
        mpf.make_addplot(pd.Series(25.0, index=plot_df.index), panel=3, color="#616161", linestyle="--", width=0.7),
    ]

    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snapshot['ticker']} (5m Naked Put/Call Scanner) | Spot: ${snapshot['spot_price']} | RSI: {snapshot['rsi_14']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(12, 8), figscale=1.05, datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 6. LIVE NAKED PUT / CALL CONTRACT SELECTOR
# ==========================================
def compute_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str) -> dict:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.12)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))
    vega = (spot * pdf_d1 * np.sqrt(T)) / 100.0

    if opt_type == "CALL":
        delta = norm.cdf(d1)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / 365.0
        pop = norm.cdf(-d2) * 100.0  # Probability short call expires OTM
    else:
        delta = norm.cdf(d1) - 1.0
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / 365.0
        pop = norm.cdf(d2) * 100.0   # Probability short put expires OTM

    # Short position Greeks are inverted (-1x)
    return {
        "delta": round(float(-delta), 3),
        "gamma": round(float(-gamma), 4),
        "theta": round(float(-theta), 3),
        "vega": round(float(-vega), 3),
        "win_prob_pct": round(float(pop), 1),
    }

def select_naked_option_contract(ticker: str, spot: float, action: str) -> dict:
    """Selects a 7-16 DTE ~20-25 delta OTM Put (SHORT_PUT) or OTM Call (SHORT_CALL)."""
    tk = yf.Ticker(ticker)
    expirations = list(tk.options or ())
    if not expirations:
        raise ValueError(f"No options chain available for {ticker}")

    today_est = datetime.now(EST).date()
    chosen_exp, chosen_dte = expirations[0], 7
    for exp_str in expirations:
        dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today_est).days
        if 6 <= dte <= 18:
            chosen_exp, chosen_dte = exp_str, dte
            break

    chain = tk.option_chain(chosen_exp)
    if action == "SHORT_PUT":
        df = chain.puts.copy()
        opt_type = "PUT"
        target_strike = spot * 0.93  # ~7% OTM support cushion
    else:
        df = chain.calls.copy()
        opt_type = "CALL"
        target_strike = spot * 1.07  # ~7% OTM resistance cushion

    idx = (df["strike"] - target_strike).abs().idxmin()
    row = df.loc[idx]
    strike = float(row["strike"])
    bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
    last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 0.0
    mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else round(max(last, 0.10), 2)
    iv_pct = round(float(row["impliedVolatility"]) * 100, 1) if pd.notna(row["impliedVolatility"]) else 35.0

    greeks = compute_greeks(spot, strike, chosen_dte, iv_pct, opt_type)
    collateral_usd = round(strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
    breakeven = round(strike - mid, 2) if opt_type == "PUT" else round(strike + mid, 2)

    return {
        "contract_symbol": str(row["contractSymbol"]),
        "opt_type": opt_type,
        "strike": strike,
        "expiry_date": chosen_exp,
        "dte": chosen_dte,
        "bid": round(bid, 2),
        "ask": round(ask, 2),
        "credit_mid": mid,
        "iv_pct": iv_pct,
        "collateral_usd": collateral_usd,
        "breakeven_price": breakeven,
        "greeks": greeks,
    }

# ==========================================
# 7. GEMINI NEWS + TECHNICAL NAKED STRATEGIST
# ==========================================
class NakedOptionSignal(BaseModel):
    action: str = Field(description="SHORT_PUT (sell naked put), SHORT_CALL (sell naked call), or HOLD")
    news_sentiment: str = Field(description="BULLISH_TAILWIND, NEUTRAL_NOISE, or BEARISH_RISK")
    pattern_setup: str = Field(description="SUPPORT_PUT_WRITE, OVERSOLD_RSI_BOUNCE, RESISTANCE_CALL_WRITE, OVERBOUGHT_REJECTION, or NONE")
    confidence: int = Field(description="Confidence score 0-100")
    top_news_takeaway: str = Field(description="1-sentence summary of how today's news affects this stock's safety")
    reasoning: str = Field(description="Technical + news justification for selling this naked put or call")

def analyze_naked_setup_with_ai(snapshot: dict, chart_bytes: bytes) -> NakedOptionSignal:
    if not client:
        return NakedOptionSignal(
            action="HOLD", news_sentiment="NEUTRAL_NOISE", pattern_setup="NONE",
            confidence=0, top_news_takeaway="GEMINI_API_KEY missing.",
            reasoning="Skipped AI scan because GEMINI_API_KEY is not set."
        )

    prompt = f"""
    You are an institutional options seller evaluating whether to sell a NAKED PUT (SHORT_PUT) or NAKED CALL (SHORT_CALL) on {snapshot['ticker']}.
    Inspect BOTH the attached 4-panel 5m chart image and the live news + technical snapshot below.

    STRICT NEWS & TECHNICAL RULES:
    1. EARNINGS SAFETY: If days_to_earnings is not null and <= {EARNINGS_BLACKOUT_DAYS}, you MUST emit HOLD.
    2. SHORT_PUT (Sell OTM Naked Put — Bullish/Neutral Support Play):
       - News check: No bankruptcy, accounting fraud, dividend cut, or SEC investigation headlines. Bullish or neutral sector news is ideal.
       - Technicals: Price pulling back near PDL, Lower Bollinger Band, VWAP, or EMA 50 with bullish reversal signs (Hammer, Bullish Engulfing, Bullish RSI Divergence, or RSI 30–48 stabilizing) and ADX not crashing sharply downward.
    3. SHORT_CALL (Sell OTM Naked Call — Bearish/Overbought Resistance Rejection | High Risk):
       - News check: NO buyout rumors, activist bids, FDA approvals, or major analyst upgrades (naked calls have unlimited upside risk). Bearish/sluggish news is preferred.
       - Technicals: Price stalling at PDH or Upper Bollinger Band with Shooting Star / Bearish Engulfing / Bearish RSI Divergence, RSI >= 65 hooking down, and Spot below or rejecting resistance.
    4. HOLD: Emit HOLD if headlines are binary/unpredictable or technicals are mid-range without clear support/resistance.

    Live News & Technical Snapshot:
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
                        response_schema=NakedOptionSignal,
                        temperature=0.1,
                    ),
                )
                return NakedOptionSignal.model_validate_json(resp.text)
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

    return NakedOptionSignal(
        action="HOLD", news_sentiment="NEUTRAL_NOISE", pattern_setup="NONE",
        confidence=0, top_news_takeaway="API retry exhausted.",
        reasoning="Defaulted to HOLD due to transient API error."
    )

# ==========================================
# 8. 4-STAGE TELEGRAM INTIMATIONS & MONITOR
# ==========================================
def evaluate_open_naked_trades():
    open_trades = get_open_trades()
    if not open_trades:
        return

    now_est = datetime.now(EST)
    for tr in open_trades:
        try:
            tk = yf.Ticker(tr["ticker"])
            chain = tk.option_chain(tr["expiry_date"])
            df = chain.puts if tr["opt_type"] == "PUT" else chain.calls
            match = df[df["contractSymbol"] == tr["contract_symbol"]]
            row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - tr["strike"]).abs().idxmin()]
            bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
            ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
            last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else tr["credit_received"]
            curr_buyback = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > 0) else round(last, 2)
        except Exception as e:
            print(f"Reprice warning for {tr['contract_symbol']}: {e}", flush=True)
            continue

        credit = tr["credit_received"]
        stop_loss = tr["stop_loss_price"]
        target = tr["target_buyback"]
        preclose_sent = bool(tr.get("preclose_alerted", 0))
        pnl_usd = (credit - curr_buyback) * tr["contracts"] * CONTRACT_MULTIPLIER
        pnl_pct = ((credit - curr_buyback) / credit) * 100

        best_low = min(tr["lowest_price"], curr_buyback)
        if curr_buyback < tr["lowest_price"]:
            if (credit - best_low) / credit >= TRAIL_TRIGGER_DECAY:
                new_sl = round(best_low * 1.35, 2)
                if new_sl < stop_loss:
                    stop_loss = new_sl
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET lowest_price = ?, stop_loss_price = ? WHERE id = ?", (best_low, stop_loss, tr["id"]))
            conn.commit()
            conn.close()

        exit_reason = None
        preclose_reason = None

        if curr_buyback <= target:
            exit_reason = "50% PREMIUM DECAY TARGET HIT 🎯"
        elif curr_buyback >= stop_loss:
            exit_reason = "TRAILING PROFIT LOCK 🔒" if stop_loss < credit else "STOP LOSS HIT (BUYBACK) 🛑"
        elif not preclose_sent:
            if (credit - curr_buyback) / max(credit - target, 0.01) >= 0.80:
                preclose_reason = "Approaching 80%+ of 50% Decay Target (Prepare to Buy Back)"
            elif (curr_buyback - credit) / max(stop_loss - credit, 0.01) >= 0.80:
                preclose_reason = "Approaching 80%+ of Stop-Loss Buyback Limit (Risk Warning)"

        # Stage 3: Pre-Buyback / Pre-Close Warning
        if preclose_reason and not exit_reason and not preclose_sent:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET preclose_alerted = 1 WHERE id = ?", (tr["id"],))
            conn.commit()
            conn.close()
            send_telegram(
                f"⚠️ <b>[STAGE 3: PRE-CLOSE BUYBACK WARNING — ID #{tr['id']}]</b>\n"
                f"<b>Alert:</b> {esc(preclose_reason)}\n"
                f"<b>Contract:</b> {esc(tr['contract_symbol'])} ({esc(tr['strategy_type'])})\n"
                f"<b>Credit Sold:</b> ${credit:.2f} | <b>Live Buyback Cost:</b> <b>${curr_buyback:.2f}</b>\n"
                f"<b>Target Buyback:</b> ${target:.2f} | <b>Stop-Loss:</b> ${stop_loss:.2f}\n"
                f"<b>Unrealized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>"
            )

        # Stage 4: Closed / Bought Back Confirmation
        if exit_reason:
            now_str = now_est.strftime("%Y-%m-%d %H:%M:%S EST")
            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                "UPDATE trades SET exit_timestamp = ?, exit_buyback = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ? WHERE id = ?",
                (now_str, curr_buyback, round(pnl_usd, 2), exit_reason, tr["id"]),
            )
            conn.commit()
            conn.close()

            bal = get_virtual_balance()
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[STAGE 4: NAKED OPTION CLOSED / BOUGHT BACK — ID #{tr['id']}]</b>\n"
                f"<b>Contract:</b> {esc(tr['contract_symbol'])} ({esc(tr['strategy_type'])})\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Sold At:</b> ${credit:.2f} | <b>Bought Back At:</b> <b>${curr_buyback:.2f}</b>\n"
                f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
                f"<b>Updated $5k Virtual Balance:</b> <b>${bal:,.2f}</b>"
            )

def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Naked Put/Call News Scanner (test_mode={test_mode})...", flush=True)

    evaluate_open_naked_trades()

    if not test_mode:
        if now_est.weekday() >= 5:
            return False
        if now_est.time() < dt_time(9, 35) or now_est.time() >= dt_time(15, 55):
            return False

    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)
    vix_val = float(vix_df["Close"].dropna().iloc[-1]) if not vix_df.empty else 15.0

    for ticker in NAKED_WATCHLIST:
        if not test_mode:
            ok, reason = check_daily_guardrails(ticker)
            if not ok:
                print(f"[{ticker}] Skipped: {reason}", flush=True)
                continue

        try:
            snapshot, df = fetch_stock_snapshot(ticker, vix_val)
            if snapshot["days_to_earnings"] is not None and snapshot["days_to_earnings"] <= EARNINGS_BLACKOUT_DAYS:
                print(f"[{ticker}] Skipped: Earnings in {snapshot['days_to_earnings']} days.", flush=True)
                continue

            chart_bytes = generate_chart_image(df, snapshot, lookback=60)
            signal = analyze_naked_setup_with_ai(snapshot, chart_bytes)

            print(
                f"[{ticker}] Spot: ${snapshot['spot_price']} | RSI: {snapshot['rsi_14']} | "
                f"News: {signal.news_sentiment} -> {signal.action} ({signal.confidence}%)",
                flush=True,
            )

            min_conf = MIN_CONFIDENCE_CALL if signal.action == "SHORT_CALL" else MIN_CONFIDENCE_PUT
            if signal.action in ("SHORT_PUT", "SHORT_CALL") and signal.confidence >= min_conf:
                contract = select_naked_option_contract(ticker, snapshot["spot_price"], signal.action)
                credit = contract["credit_mid"]
                target_buyback = round(max(credit * (1 - TARGET_DECAY_PCT), 0.05), 2)
                stop_loss_price = round(credit * STOP_LOSS_MULT, 2)
                g = contract["greeks"]

                # Stage 1: Pre-Entry Alert with News, Technicals, Expiry & Greeks
                pre_msg = (
                    f"⏳ <b>[STAGE 1: PRE-SELL NAKED {contract['opt_type']} ALERT — {esc(ticker)}]</b>\n"
                    f"<b>Strategy:</b> {esc(signal.action)} ({esc(signal.pattern_setup)} | {signal.confidence}%)\n"
                    f"<b>Contract:</b> <code>{esc(contract['contract_symbol'])}</code> (${contract['strike']:.2f} {contract['opt_type']})\n"
                    f"<b>Expiration Date:</b> <code>{esc(contract['expiry_date'])}</code> (<b>{contract['dte']} DTE</b>)\n"
                    f"<b>Bid / Ask / Credit:</b> ${contract['bid']:.2f} / ${contract['ask']:.2f} / <b>${credit:.2f}</b> (${credit*100:,.2f})\n"
                    f"<b>IV &amp; Win Prob:</b> IV {contract['iv_pct']}% | Est. OTM Win Prob: <b>{g['win_prob_pct']}%</b>\n"
                    f"<b>Short Greeks:</b> Δ {g['delta']:+.3f} | Γ {g['gamma']:.4f} | Θ {g['theta']:+.3f}/d | ν {g['vega']:+.3f}\n"
                    f"<b>Collateral Required:</b> ${contract['collateral_usd']:,.2f} | <b>Break-Even:</b> ${contract['breakeven_price']:.2f}\n"
                    f"<b>Target Buyback (-50%):</b> ${target_buyback:.2f} | <b>Stop-Loss (2x):</b> ${stop_loss_price:.2f}\n"
                    f"📰 <b>News Catalyst ({esc(signal.news_sentiment)}):</b> {esc(signal.top_news_takeaway)}\n"
                    f"📊 <b>Technicals:</b> Spot ${snapshot['spot_price']} | VWAP ${snapshot['vwap']} | RSI {snapshot['rsi_14']} | ADX {snapshot['adx_14']} | Patterns: {esc(', '.join(snapshot['detected_patterns']))}\n"
                    f"<b>AI Thesis:</b> {esc(signal.reasoning)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                free_capital = round(get_virtual_balance() - get_locked_collateral(), 2)
                max_collat = round(get_virtual_balance() * MAX_COLLATERAL_PCT, 2)
                if contract["collateral_usd"] > free_capital or contract["collateral_usd"] > max_collat:
                    print(f"[{ticker}] Collateral ${contract['collateral_usd']:,.2f} exceeds $5k limit (${max_collat:,.2f}).", flush=True)
                    continue

                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO trades (
                        timestamp, ticker, contract_symbol, strategy_type, opt_type, strike,
                        expiry_date, dte, contracts, credit_received, lowest_price,
                        stop_loss_price, target_buyback, collateral_usd, breakeven_price,
                        iv_pct, win_prob_pct, net_delta, net_gamma, net_theta, net_vega,
                        preclose_alerted, status, news_headline, ai_reasoning
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?, ?)
                """, (
                    now_est.strftime("%Y-%m-%d %H:%M:%S EST"), ticker, contract["contract_symbol"],
                    f"{signal.action}:{signal.pattern_setup}", contract["opt_type"], contract["strike"],
                    contract["expiry_date"], contract["dte"], NUM_CONTRACTS, credit, credit,
                    stop_loss_price, target_buyback, contract["collateral_usd"], contract["breakeven_price"],
                    contract["iv_pct"], g["win_prob_pct"], g["delta"], g["gamma"], g["theta"], g["vega"],
                    signal.top_news_takeaway, signal.reasoning
                ))
                trade_id = cur.lastrowid
                conn.commit()
                conn.close()

                # Stage 2: Executed / Opened Confirmation
                rem_free = round(free_capital - contract["collateral_usd"], 2)
                send_telegram(
                    f"🟢 <b>[STAGE 2: NAKED {contract['opt_type']} SOLD / OPENED — ID #{trade_id}]</b>\n"
                    f"<b>Contract:</b> <code>{esc(contract['contract_symbol'])}</code> (Exp: {esc(contract['expiry_date'])}, {contract['dte']} DTE)\n"
                    f"<b>Credit Collected:</b> <b>${credit:.2f}</b> (${credit*100:,.2f} cash credited)\n"
                    f"<b>Active Guardrails:</b> Target Buyback <b>${target_buyback:.2f}</b> | Stop-Loss <b>${stop_loss_price:.2f}</b>\n"
                    f"<b>Collateral Locked:</b> ${contract['collateral_usd']:,.2f} | <b>Free Buying Power:</b> ${rem_free:,.2f}"
                )
                break
        except Exception as e:
            print(f"[{ticker}] Scan error: {e}", flush=True)

    if test_mode:
        send_telegram(
            f"🧪 <b>[NAKED PUT/CALL TEST SCAN COMPLETE]</b>\n"
            f"Scanned {', '.join(NAKED_WATCHLIST)} (VIX: {vix_val:.2f}) — no setup met the news + technical safety filter right now."
        )
        return False

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== Naked Options Burst Check #{check_num} ===", flush=True)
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
    parser = argparse.ArgumentParser(description="US Naked Put & Call News-Driven Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single test scan and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
