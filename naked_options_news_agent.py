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
# 1. CONFIGURATION & $5,000 GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HEARTBEAT = os.getenv("SEND_HEARTBEAT", "true").lower() == "true"

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0         # $5,000 USD virtual capital
MAX_COLLATERAL_USD = 4000.0       # Max $4,000 (80% of $5k) total collateral per trade
MAX_SPREAD_RISK_USD = 1000.0      # Max $1,000 (20% of $5k) risk per defined-risk credit spread
MAX_CSP_STOCK_PRICE = 40.0        # Stocks <= $40 eligible for Cash-Secured Put (100 shares <= $4,000)
SPREAD_WING_WIDTH = 5.0           # $5-wide defined-risk wings for spreads & all short calls
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# Expanded Major US Stocks Universe (Includes AMD, DELL, NVDA, TSLA, Sub-$40 CSPs, etc.)
STOCK_OPTIONS_UNIVERSE = [
    "AMD", "DELL", "NVDA", "TSLA", "AAPL", "META", "MSFT", "AMZN", "GOOGL", "AVGO", "MU",
    "PLTR", "NFLX", "COIN", "UBER", "CRM", "JPM", "ORCL", "QCOM", "SMCI", "ARM", "TSM",
    "SNOW", "SHOP", "BA", "GE", "LLY",
    "F", "SOFI", "INTC", "BAC", "AAL", "MARA", "RIVN", "SNAP", "PFE", "T", "VZ", "HOOD",
]

TOP_CANDIDATES_PER_CYCLE = 6

# Option Selection & Liquidity Rules
TARGET_SHORT_DELTA = 0.22         # Target ~0.22 Delta OTM short leg (~78-82% expiry POP)
MAX_DELTA_DEVIATION = 0.10        # Accept strikes in [0.12, 0.32] Delta range
MIN_OPEN_INTEREST = 20            # Realistic OI floor across weekly stock chains
MAX_BID_ASK_SPREAD_PCT = 0.40     # Allow realistic $0.10-$0.30 bid-ask spreads on OTM equity options
MIN_DTE = 3
MAX_DTE = 21

# Exit & Risk Guardrails
SHORT_TARGET_DECAY_PCT = 0.50     # Buy back once 50% of credit collected decays
SHORT_SL_MULT = 2.00              # Buy back if buyback price doubles (2.0x credit)
BREAKEVEN_DECAY_PCT = 0.25        # Lock breakeven stop once 25% of credit has decayed
TRAIL_TRIGGER_DECAY = 0.35        # Lock profit once 35% of credit has decayed

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 20
MIN_CONFIDENCE_GATE = 68          # Minimum technical setup quality score (0-100)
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
                files={"photo": ("options_setup_chart.png", photo_bytes, "image/png")},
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
# 3. SQLITE VIRTUAL LEDGER & REALIZED WIN RATE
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
            structure_name TEXT,
            strategy_type TEXT,
            opt_type TEXT,
            strike REAL,
            wing_strike REAL,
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
            confidence_pct INTEGER DEFAULT 0,
            net_delta REAL,
            net_gamma REAL,
            net_theta REAL,
            preclose_alerted INTEGER DEFAULT 0,
            exit_buyback REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            legs_json TEXT,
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

def get_locked_collateral() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(collateral_usd), 0) FROM trades WHERE status = 'OPEN'")
    locked = c.fetchone()[0]
    conn.close()
    return round(float(locked), 2)

def get_empirical_win_stats() -> tuple[int, int, float]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0) FROM trades WHERE status = 'CLOSED'")
    total_closed, wins = c.fetchone()
    conn.close()
    win_rate = round((wins / total_closed) * 100.0, 1) if total_closed > 0 else 0.0
    return int(wins), int(total_closed), win_rate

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
        return False, f"Already holding an open position on {ticker}."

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
# 4. MULTI-INDICATOR + BIG-MOVER RANKER
# ==========================================
def pre_rank_stocks(tickers: list[str], test_mode: bool = False) -> list[tuple[str, float, str]]:
    """
    Ranks stocks by BOTH big intraday percentage surges/drops (like AMD/DELL +6% to +8%)
    AND mean-reversion setups (RSI + Bollinger Bands + EMA 9/21 trend).
    """
    unique_tickers = list(dict.fromkeys(tickers))
    bulk = yf.download(unique_tickers, period="5d", interval="5m", group_by="ticker", threads=True, progress=False)
    if bulk.empty:
        return [(t, 0.0, "NEUTRAL") for t in unique_tickers[:TOP_CANDIDATES_PER_CYCLE]]

    scored = []
    for sym in unique_tickers:
        if not test_mode:
            ok, _ = check_daily_guardrails(sym)
            if not ok:
                continue
        try:
            sub = bulk if len(unique_tickers) == 1 else (bulk[sym] if sym in bulk else pd.DataFrame())
            if sub.empty or "Close" not in sub.columns:
                continue
            close = sub["Close"].dropna()
            if len(close) < 30:
                continue

            spot = float(close.iloc[-1])

            # Calculate % change vs prior session close (catches +6% to +8% movers like AMD/DELL)
            idx_est = close.index.tz_localize("UTC").tz_convert(EST) if close.index.tz is None else close.index.tz_convert(EST)
            dates = sorted(set(idx_est.date))
            if len(dates) >= 2:
                prev_close = float(close[idx_est.date == dates[-2]].iloc[-1])
                day_chg_pct = ((spot - prev_close) / prev_close) * 100.0
            else:
                day_chg_pct = ((spot - float(close.iloc[0])) / float(close.iloc[0])) * 100.0

            ema9 = close.ewm(span=9, adjust=False).mean()
            ema21 = close.ewm(span=21, adjust=False).mean()

            delta = close.diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            avg_gain = float(gain.iloc[-1])
            avg_loss = float(loss.iloc[-1])
            rsi = 100.0 if avg_loss == 0 and avg_gain > 0 else (50.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss))))

            bb_mid = close.rolling(20).mean().iloc[-1]
            bb_std = close.rolling(20).std().iloc[-1]
            if pd.isna(bb_mid) or pd.isna(bb_std) or bb_std <= 0:
                continue

            bb_position = (spot - bb_mid) / (2.0 * bb_std)

            # 1. Strong Breakout Surge (+3.5% or more) -> Sell OTM Put below new support (ride momentum with high IV)
            surge_put_score = (day_chg_pct * 5.0) if (day_chg_pct >= 3.0 and ema9.iloc[-1] > ema21.iloc[-1]) else 0.0
            # 2. Sharp Flush (-3.5% or more) -> Sell OTM Call above breakdown resistance
            flush_call_score = (abs(day_chg_pct) * 5.0) if (day_chg_pct <= -3.0 and ema9.iloc[-1] < ema21.iloc[-1]) else 0.0

            # 3. Standard Pullback / Resistance Mean-Reversion Scores
            put_rev_score = max(0.0, 48.0 - rsi) + max(0.0, -bb_position) * 15.0 + (8.0 if ema9.iloc[-1] > ema21.iloc[-1] else 0.0)
            call_rev_score = max(0.0, rsi - 52.0) + max(0.0, bb_position) * 15.0 + (8.0 if ema9.iloc[-1] < ema21.iloc[-1] else 0.0)

            put_total = max(surge_put_score, put_rev_score)
            call_total = max(flush_call_score, call_rev_score)

            best_score = max(put_total, call_total)
            if surge_put_score > put_rev_score and surge_put_score >= call_total:
                bias_hint = f"SURGE_PUT (+{day_chg_pct:.1f}%)"
            elif flush_call_score > call_rev_score and flush_call_score >= put_total:
                bias_hint = f"FLUSH_CALL ({day_chg_pct:.1f}%)"
            else:
                bias_hint = "PUT_SETUP" if put_total >= call_total else "CALL_SETUP"

            if best_score >= 8.0:
                scored.append((best_score, sym, bias_hint))
        except Exception:
            continue

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(sym, round(score, 1), hint) for score, sym, hint in scored[:TOP_CANDIDATES_PER_CYCLE]]

# ==========================================
# 5. TECHNICALS, CHART & BREAKEVEN POP ENGINE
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

def fetch_stock_snapshot(ticker: str, vix_val: float) -> tuple[dict, pd.DataFrame]:
    tk = yf.Ticker(ticker)
    df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if df.empty:
        raise ValueError(f"No 5m data for {ticker}")

    df = flatten_yf_df(df)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(EST)
    else:
        df.index = df.index.tz_convert(EST)

    df["trade_date"] = df.index.date
    unique_dates = sorted(df["trade_date"].unique())
    if len(unique_dates) >= 2:
        prev_df = df[df["trade_date"] == unique_dates[-2]]
        pdh = round(float(prev_df["High"].max()), 2)
        pdl = round(float(prev_df["Low"].min()), 2)
        pdc = float(prev_df["Close"].iloc[-1])
    else:
        pdh = round(float(df["High"].max()), 2)
        pdl = round(float(df["Low"].min()), 2)
        pdc = float(df["Close"].iloc[0])

    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, 1.0)
    df["VWAP"] = (tp * vol).groupby(df["trade_date"]).cumsum() / vol.groupby(df["trade_date"]).cumsum()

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

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "BB_UPPER"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    day_chg_pct = round(((spot - pdc) / pdc) * 100.0, 2)

    headlines = []
    try:
        for item in (tk.news or [])[:3]:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            if title:
                headlines.append(title)
    except Exception:
        pass

    put_mode = "CASH_SECURED_PUT" if spot <= MAX_CSP_STOCK_PRICE else "BULL_PUT_SPREAD ($5w)"
    snapshot = {
        "ticker": ticker,
        "day_change_pct": day_chg_pct,
        "put_structure_mode": put_mode,
        "call_structure_mode": "BEAR_CALL_SPREAD ($5w Defined-Risk)",
        "est_time": datetime.now(EST).strftime("%Y-%m-%d %H:%M EST"),
        "spot_price": spot,
        "vwap": round(float(latest["VWAP"]), 2),
        "cboe_vix": round(vix_val, 2),
        "recent_news": headlines,
        "ema_9": round(float(latest["EMA_9"]), 2),
        "ema_21": round(float(latest["EMA_21"]), 2),
        "supertrend": "BULLISH" if int(latest["ST_DIR"]) == 1 else "BEARISH",
        "bb_upper": round(float(latest["BB_UPPER"]), 2),
        "bb_lower": round(float(latest["BB_LOWER"]), 2),
        "rsi_14": round(float(latest["RSI_14"]), 2),
        "macd_hist": round(float(latest["MACD_HIST"]), 3),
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
    ]

    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snapshot['ticker']} ({snapshot['day_change_pct']:+.1f}%) | Spot: ${snapshot['spot_price']} | RSI: {snapshot['rsi_14']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2),
        figratio=(12, 7.5), figscale=1.05, datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def compute_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str, is_short: bool = True) -> dict:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.15)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))

    if opt_type == "CALL":
        delta = norm.cdf(d1)
        d2 = d1 - sigma * np.sqrt(T)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / 365.0
    else:
        delta = norm.cdf(d1) - 1.0
        d2 = d1 - sigma * np.sqrt(T)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / 365.0

    mult = -1.0 if is_short else 1.0
    return {
        "delta": round(float(mult * delta), 3),
        "gamma": round(float(mult * gamma), 4),
        "theta": round(float(mult * theta), 3),
        "win_prob_pct": 0.0,
    }

def calculate_expiry_pop(
    spot: float,
    breakeven: float,
    dte: int,
    iv_pct: float,
    opt_type: str,
) -> float:
    """Calculates Black-Scholes risk-neutral probability of expiring beyond the trade's breakeven."""
    if spot <= 0 or breakeven <= 0 or dte <= 0:
        return 0.0

    T = dte / 365.0
    sigma = iv_pct / 100.0
    if not np.isfinite(sigma) or sigma <= 0:
        return 0.0

    d2 = (
        np.log(spot / breakeven)
        + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T
    ) / (sigma * np.sqrt(T))

    if opt_type == "PUT":
        probability = norm.cdf(d2)
    else:
        probability = norm.cdf(-d2)

    return round(float(probability * 100.0), 1)

def safe_iv_pct(iv_raw, fallback_iv: float) -> float:
    """Handles Yahoo Finance's 0.00001 IV bug on OTM strikes by falling back to VIX-scaled IV."""
    if pd.notna(iv_raw) and float(iv_raw) > 0.05:
        return round(float(iv_raw) * 100.0, 1)
    return round(fallback_iv, 1)

def validate_option_quote(row: pd.Series, label: str, fallback_iv: float) -> tuple[float, float, float, float]:
    bid = float(row["bid"]) if pd.notna(row.get("bid")) else 0.0
    ask = float(row["ask"]) if pd.notna(row.get("ask")) else 0.0
    if bid <= 0.03 or ask <= bid:
        raise ValueError(f"Invalid or crossed bid/ask quote on {label} (${bid}/${ask})")

    mid = round((bid + ask) / 2.0, 2)
    if (ask - bid) / mid > MAX_BID_ASK_SPREAD_PCT:
        raise ValueError(f"Wide bid-ask spread on {label} (${bid:.2f}/${ask:.2f})")

    iv_pct = safe_iv_pct(row.get("impliedVolatility"), fallback_iv)
    return round(bid, 2), round(ask, 2), mid, iv_pct

def select_short_option_structure(ticker: str, spot: float, action: str, vix_val: float = 15.0) -> dict:
    tk = yf.Ticker(ticker)
    expirations = list(tk.options or ())
    if not expirations:
        raise ValueError(f"No options chain available for {ticker}")

    today_est = datetime.now(EST).date()
    valid_expirations = []
    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        dte = (exp_date - today_est).days
        if MIN_DTE <= dte <= MAX_DTE:
            valid_expirations.append((exp_str, dte))

    if not valid_expirations:
        raise ValueError(f"No expiration between {MIN_DTE} and {MAX_DTE} DTE for {ticker}")

    chosen_exp, chosen_dte = min(valid_expirations, key=lambda item: abs(item[1] - 7))
    fallback_iv = max(vix_val * 1.8, 35.0)

    chain = tk.option_chain(chosen_exp)
    is_put = action == "SHORT_PUT"
    df = chain.puts.copy() if is_put else chain.calls.copy()
    opt_type = "PUT" if is_put else "CALL"

    if is_put:
        otm_df = df[
            (df["strike"] < spot * 0.99)
            & (df["bid"].fillna(0) > 0.03)
            & (df["ask"].fillna(0) > df["bid"].fillna(0))
            & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)
        ].copy()
    else:
        otm_df = df[
            (df["strike"] > spot * 1.01)
            & (df["bid"].fillna(0) > 0.03)
            & (df["ask"].fillna(0) > df["bid"].fillna(0))
            & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)
        ].copy()

    if otm_df.empty:
        raise ValueError(f"No liquid OTM {opt_type} strikes (OI >= {MIN_OPEN_INTEREST}) for {ticker} ({chosen_exp})")

    best_row = None
    best_diff = 999.0
    for _, r in otm_df.iterrows():
        iv = safe_iv_pct(r.get("impliedVolatility"), fallback_iv)
        g = compute_greeks(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=True)
        diff = abs(abs(g["delta"]) - TARGET_SHORT_DELTA)
        if diff <= MAX_DELTA_DEVIATION and diff < best_diff:
            best_diff = diff
            best_row = r

    if best_row is None:
        raise ValueError(f"No {opt_type} strike within {TARGET_SHORT_DELTA:.2f} ± {MAX_DELTA_DEVIATION:.2f} Delta for {ticker}")

    bid, ask, mid, iv = validate_option_quote(best_row, str(best_row["contractSymbol"]), fallback_iv)
    short_strike = float(best_row["strike"])
    short_g = compute_greeks(spot, short_strike, chosen_dte, iv, opt_type, is_short=True)

    # Case 1: Cash-Secured Put ONLY (is_put and spot <= $40)
    if is_put and spot <= MAX_CSP_STOCK_PRICE:
        collat = round(short_strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if collat > MAX_COLLATERAL_USD:
            raise ValueError(f"CSP collateral ${collat:,.2f} exceeds ${MAX_COLLATERAL_USD:,.2f} cap")

        breakeven = round(short_strike - mid, 2)
        short_g["win_prob_pct"] = calculate_expiry_pop(spot, breakeven, chosen_dte, iv, "PUT")
        return {
            "structure_name": f"{ticker} {chosen_exp} ${short_strike:.2f} Cash-Secured Put (Δ{short_g['delta']:+.2f})",
            "opt_type": "PUT",
            "strike": short_strike,
            "wing_strike": None,
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "bid": bid,
            "ask": ask,
            "credit_mid": mid,
            "iv_pct": iv,
            "collateral_usd": collat,
            "breakeven_price": breakeven,
            "greeks": short_g,
            "legs": [{
                "side": "SELL", "opt_type": "PUT", "strike": short_strike,
                "contractSymbol": str(best_row["contractSymbol"]), "entry_mid": mid,
            }],
        }

    # Case 2: Defined-Risk $5-Wide Credit Spread (All SHORT_CALLs + SHORT_PUTs on stocks > $40)
    wing_target = short_strike - SPREAD_WING_WIDTH if is_put else short_strike + SPREAD_WING_WIDTH
    wing_candidates = df[
        ((df["strike"] < short_strike) if is_put else (df["strike"] > short_strike))
        & (df["bid"].fillna(0) > 0.01)
        & (df["ask"].fillna(0) > df["bid"].fillna(0))
    ].copy()
    if wing_candidates.empty:
        raise ValueError(f"No valid protective wing quotes for {ticker} ({chosen_exp})")

    wing_idx = (wing_candidates["strike"] - wing_target).abs().idxmin()
    wing_row = wing_candidates.loc[wing_idx]
    w_bid, w_ask, wing_mid, wing_iv = validate_option_quote(wing_row, str(wing_row["contractSymbol"]), fallback_iv)
    wing_strike = float(wing_row["strike"])

    width = abs(short_strike - wing_strike)
    net_credit = round(mid - wing_mid, 2)
    if net_credit <= 0.05:
        raise ValueError(f"Spread has no positive executable credit (${net_credit:.2f}) for {ticker}")
    if width <= net_credit:
        raise ValueError(f"Invalid spread width (${width:.2f}) vs credit (${net_credit:.2f}) for {ticker}")

    max_loss = round((width - net_credit) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
    if max_loss > MAX_SPREAD_RISK_USD or max_loss > MAX_COLLATERAL_USD:
        raise ValueError(f"Spread max loss ${max_loss:,.2f} exceeds ${MAX_SPREAD_RISK_USD:,.2f} risk budget")

    breakeven = round(short_strike - net_credit, 2) if is_put else round(short_strike + net_credit, 2)
    long_g = compute_greeks(spot, wing_strike, chosen_dte, wing_iv, opt_type, is_short=False)
    net_g = {
        "delta": round(short_g["delta"] + long_g["delta"], 3),
        "gamma": round(short_g["gamma"] + long_g["gamma"], 4),
        "theta": round(short_g["theta"] + long_g["theta"], 3),
        "win_prob_pct": calculate_expiry_pop(spot, breakeven, chosen_dte, iv, opt_type),
    }
    label = "Bull Put Spread" if is_put else "Bear Call Spread"
    return {
        "structure_name": f"{ticker} {chosen_exp} ${short_strike:.0f}/${wing_strike:.0f} {label}",
        "opt_type": opt_type,
        "strike": short_strike,
        "wing_strike": wing_strike,
        "expiry_date": chosen_exp,
        "dte": chosen_dte,
        "bid": bid,
        "ask": ask,
        "credit_mid": net_credit,
        "iv_pct": iv,
        "collateral_usd": max_loss,
        "breakeven_price": breakeven,
        "greeks": net_g,
        "legs": [
            {"side": "SELL", "opt_type": opt_type, "strike": short_strike, "contractSymbol": str(best_row["contractSymbol"]), "entry_mid": mid},
            {"side": "BUY", "opt_type": opt_type, "strike": wing_strike, "contractSymbol": str(wing_row["contractSymbol"]), "entry_mid": wing_mid},
        ],
    }

# ==========================================
# 6. GEMINI SETUP QUALITY EVALUATOR
# ==========================================
class ShortOptionSetupSignal(BaseModel):
    action: str = Field(description="SHORT_PUT, SHORT_CALL, or HOLD")
    pattern_setup: str = Field(description="MOMENTUM_BREAKOUT_PUT, SUPPORT_HOLD_PUT, RESISTANCE_REJECTION_CALL, OVERBOUGHT_FADE_CALL, or NONE")
    confidence: int = Field(description="Technical setup quality score 0-100 (NOT probability of profit)")
    reasoning: str = Field(description="Objective technical and news evaluation")

def analyze_with_ai(snapshot: dict, chart_bytes: bytes) -> ShortOptionSetupSignal:
    if not client:
        return ShortOptionSetupSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="GEMINI_API_KEY missing.")

    prompt = f"""
    You are an options setup evaluation assistant managing a $5,000 defined-risk account.
    Evaluate the chart and live snapshot below to identify high-quality SHORT_PUT or SHORT_CALL setups:

1. SHORT_PUT (Sell OTM Put / Bull Put Spread below support):
  - Trigger on strong bullish breakouts (day_change_pct >= +3.0% with Spot > VWAP and EMA 9 > EMA 21 — ride the breakout by selling OTM puts underneath new support) OR pullbacks holding above PDL / Lower BB / VWAP.
2. SHORT_CALL (Sell OTM Bear Call Spread above resistance):
  - Trigger on sharp bearish breakdowns (day_change_pct <= -3.0% below VWAP and EMA 9 < EMA 21) OR rallies rejecting PDH / Upper BB with fading MACD/RSI. Do NOT sell calls against a +5% bullish breakout!
3. HOLD:
  - Select HOLD if indicators conflict, price is flat mid-range, or recent_news shows binary event risk (buyout, SEC probe, dividend cut).

    Never invent probability estimates.
    Confidence (0-100) represents technical setup quality ONLY — it is NOT the probability of profit.

    Live Snapshot:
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
                        response_schema=ShortOptionSetupSignal,
                        temperature=0.1,
                    ),
                )
                return ShortOptionSetupSignal.model_validate_json(resp.text)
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

    return ShortOptionSetupSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="API retry exhausted.")

# ==========================================
# 7. LIVE POSITION MONITOR & 4-STAGE ALERTS
# ==========================================
def reprice_short_structure(tr: dict) -> float:
    chain = yf.Ticker(tr["ticker"]).option_chain(tr["expiry_date"])
    df = chain.puts if tr["opt_type"] == "PUT" else chain.calls
    legs = json.loads(tr["legs_json"])

    net_short_minus_long = 0.0
    for leg in legs:
        match = df[df["contractSymbol"] == leg["contractSymbol"]]
        row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - leg["strike"]).abs().idxmin()]
        bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
        if bid <= 0 or ask <= bid:
            raise ValueError(f"Unexecutable live quote on {leg['contractSymbol']} (${bid}/${ask})")
        mid = (bid + ask) / 2.0
        if leg["side"] == "SELL":
            net_short_minus_long += mid
        else:
            net_short_minus_long -= mid
    return round(max(net_short_minus_long, 0.02), 2)

def evaluate_open_trades():
    open_trades = get_open_trades()
    if not open_trades:
        return

    now_est = datetime.now(EST)
    for tr in open_trades:
        try:
            curr_buyback = reprice_short_structure(tr)
        except Exception as e:
            print(f"Reprice warning for {tr['structure_name']}: {e}", flush=True)
            continue

        credit = tr["credit_received"]
        stop_loss = tr["stop_loss_price"]
        target = tr["target_buyback"]
        preclose_sent = bool(tr.get("preclose_alerted", 0))
        pnl_usd = (credit - curr_buyback) * tr["contracts"] * CONTRACT_MULTIPLIER
        pnl_pct = ((credit - curr_buyback) / credit) * 100.0

        best_low = min(tr["lowest_price"], curr_buyback)
        if curr_buyback < tr["lowest_price"]:
            decay_ratio = (credit - best_low) / credit
            if decay_ratio >= TRAIL_TRIGGER_DECAY:
                new_sl = round(best_low * 1.25, 2)
                if new_sl < stop_loss:
                    stop_loss = new_sl
            elif decay_ratio >= BREAKEVEN_DECAY_PCT and stop_loss > credit:
                stop_loss = credit

            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET lowest_price = ?, stop_loss_price = ? WHERE id = ?", (best_low, stop_loss, tr["id"]))
            conn.commit()
            conn.close()

        exit_reason, preclose_reason = None, None
        if curr_buyback <= target:
            exit_reason = "50% PREMIUM DECAY TARGET HIT 🎯"
        elif curr_buyback >= stop_loss:
            if stop_loss < credit:
                exit_reason = "TRAILING PROFIT LOCK 🔒"
            elif stop_loss == credit:
                exit_reason = "BREAKEVEN RISK-FREE EXIT 🛡️"
            else:
                exit_reason = "STOP LOSS HIT (BUYBACK) 🛑"
        elif not preclose_sent:
            if (credit - curr_buyback) / max(credit - target, 0.01) >= 0.80:
                preclose_reason = "Approaching 80%+ of 50% Decay Target"
            elif (curr_buyback - credit) / max(stop_loss - credit, 0.01) >= 0.80:
                preclose_reason = "Approaching 80%+ of Stop-Loss Limit"

        if preclose_reason and not exit_reason and not preclose_sent:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET preclose_alerted = 1 WHERE id = ?", (tr["id"],))
            conn.commit()
            conn.close()
            send_telegram(
                f"⚠️ <b>[STAGE 3: PRE-CLOSE BUYBACK WARNING — ID #{tr['id']}]</b>\n"
                f"<b>Alert:</b> {esc(preclose_reason)}\n"
                f"<b>Structure:</b> {esc(tr['structure_name'])}\n"
                f"<b>Sold At:</b> ${credit:.2f} | <b>Live Buyback:</b> <b>${curr_buyback:.2f}</b>\n"
                f"<b>Unrealized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>"
            )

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
            wins, total_closed, emp_win_rate = get_empirical_win_stats()
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[STAGE 4: SHORT OPTION CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Structure:</b> {esc(tr['structure_name'])} (Setup Quality: {tr.get('confidence_pct', 0)}%)\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Sold At:</b> ${credit:.2f} | <b>Bought Back At:</b> <b>${curr_buyback:.2f}</b>\n"
                f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
                f"<b>Empirical Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed} trades) | <b>Balance:</b> <b>${bal:,.2f}</b>"
            )

# ==========================================
# 8. MAIN SCAN CYCLE & 15-MINUTE BURST LOOP
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Validated Short Options Scanner (Gate: >= {MIN_CONFIDENCE_GATE}% | test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5:
            return False
        if now_est.time() < dt_time(9, 35) or now_est.time() >= dt_time(15, 55):
            return False

    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)
    vix_val = safe_last_float(vix_df, col="Close", default=15.0)

    ranked_candidates = pre_rank_stocks(STOCK_OPTIONS_UNIVERSE, test_mode=test_mode)
    print(f"Top {len(ranked_candidates)} multi-indicator setups: {ranked_candidates}", flush=True)

    scan_summary = []
    for ticker, rank_score, bias_hint in ranked_candidates:
        try:
            snapshot, df = fetch_stock_snapshot(ticker, vix_val)
            chart_bytes = generate_chart_image(df, snapshot, lookback=60)
            signal = analyze_with_ai(snapshot, chart_bytes)

            status_note = f"{signal.action}"
            print(
                f"[{ticker}] Spot: ${snapshot['spot_price']} ({snapshot['day_change_pct']:+.1f}%) | RSI: {snapshot['rsi_14']} | "
                f"Rank: {rank_score} ({bias_hint}) -> {signal.action} [{signal.pattern_setup}] | Quality: {signal.confidence}%",
                flush=True,
            )

            if signal.action in ("SHORT_PUT", "SHORT_CALL") and signal.confidence >= MIN_CONFIDENCE_GATE:
                try:
                    struct = select_short_option_structure(ticker, snapshot["spot_price"], signal.action, vix_val=vix_val)
                except Exception as chain_err:
                    status_note = f"{signal.action} (Chain skipped: {chain_err})"
                    print(f"[{ticker}] {status_note}", flush=True)
                    scan_summary.append({
                        "ticker": ticker,
                        "spot": snapshot["spot_price"],
                        "chg": snapshot["day_change_pct"],
                        "status": status_note,
                        "confidence": signal.confidence,
                    })
                    continue

                credit = struct["credit_mid"]
                target_buyback = round(max(credit * (1 - SHORT_TARGET_DECAY_PCT), 0.04), 2)
                stop_loss_price = round(credit * SHORT_SL_MULT, 2)
                g = struct["greeks"]

                legs_txt = "\n".join(
                    f"  • <b>{esc(l['side'])} 1x {esc(l['contractSymbol'])}</b> (${l['strike']:.2f} {esc(l['opt_type'])}) @ ${l['entry_mid']:.2f}"
                    for l in struct["legs"]
                )

                pre_msg = (
                    f"⏳ <b>[STAGE 1: PRE-SELL {struct['opt_type']} SETUP — {esc(ticker)} ({snapshot['day_change_pct']:+.1f}%)]</b>\n"
                    f"<b>Setup Quality Score:</b> <b>{signal.confidence}%</b> (Gate: ≥ {MIN_CONFIDENCE_GATE}%)\n"
                    f"<b>Model Expiry POP (vs Breakeven):</b> <b>{g['win_prob_pct']}%</b> (BS risk-neutral est.)\n"
                    f"<b>Structure:</b> {esc(struct['structure_name'])} ({struct['dte']} DTE)\n"
                    f"<b>Legs:</b>\n{legs_txt}\n"
                    f"<b>Net Credit:</b> <b>${credit:.2f}</b> (${credit*100:,.2f}) | <b>Target (-50%):</b> ${target_buyback:.2f} | <b>Stop-Loss (2x):</b> ${stop_loss_price:.2f}\n"
                    f"<b>Max Risk / Collateral:</b> ${struct['collateral_usd']:,.2f} | <b>Breakeven:</b> ${struct['breakeven_price']:.2f}\n"
                    f"<b>Greeks:</b> Δ {g['delta']:+.3f} | Γ {g['gamma']:.4f} | Θ {g['theta']:+.3f}/day\n"
                    f"<b>Evaluation:</b> {esc(signal.reasoning)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                free_capital = round(get_virtual_balance() - get_locked_collateral(), 2)
                if struct["collateral_usd"] > free_capital or struct["collateral_usd"] > MAX_COLLATERAL_USD:
                    print(f"[{ticker}] Risk/Collateral ${struct['collateral_usd']:,.2f} exceeds free $5k balance (${free_capital:,.2f}).", flush=True)
                    continue

                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO trades (
                        timestamp, ticker, structure_name, strategy_type, opt_type, strike, wing_strike,
                        expiry_date, dte, contracts, credit_received, lowest_price,
                        stop_loss_price, target_buyback, collateral_usd, breakeven_price,
                        iv_pct, win_prob_pct, confidence_pct, net_delta, net_gamma, net_theta,
                        preclose_alerted, status, legs_json, ai_reasoning
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?, ?)
                """, (
                    now_est.strftime("%Y-%m-%d %H:%M:%S EST"), ticker, struct["structure_name"],
                    f"{signal.action}:{signal.pattern_setup}", struct["opt_type"], struct["strike"], struct["wing_strike"],
                    struct["expiry_date"], struct["dte"], NUM_CONTRACTS, credit, credit,
                    stop_loss_price, target_buyback, struct["collateral_usd"], struct["breakeven_price"],
                    struct["iv_pct"], g["win_prob_pct"], signal.confidence, g["delta"], g["gamma"], g["theta"],
                    json.dumps(struct["legs"]), signal.reasoning
                ))
                trade_id = cur.lastrowid
                conn.commit()
                conn.close()

                rem_free = round(free_capital - struct["collateral_usd"], 2)
                send_telegram(
                    f"🟢 <b>[STAGE 2: SHORT {struct['opt_type']} OPENED — ID #{trade_id}]</b>\n"
                    f"<b>Structure:</b> {esc(struct['structure_name'])}\n"
                    f"<b>Setup Quality:</b> <b>{signal.confidence}%</b> | <b>Model Expiry POP:</b> <b>{g['win_prob_pct']}%</b>\n"
                    f"<b>Credit Collected:</b> <b>${credit:.2f}</b> | <b>Target:</b> ${target_buyback:.2f} | <b>Stop-Loss:</b> ${stop_loss_price:.2f} (+25% BE Lock)\n"
                    f"<b>Free $5k Buying Power:</b> ${rem_free:,.2f}"
                )
                break

            scan_summary.append({
                "ticker": ticker,
                "spot": snapshot["spot_price"],
                "chg": snapshot["day_change_pct"],
                "status": status_note,
                "confidence": signal.confidence,
            })
        except Exception as e:
            print(f"[{ticker}] Scan error: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    is_half_hour = (now_est.minute % 30) < 5
    if test_mode or (SEND_HEARTBEAT and is_half_hour):
        wins, total_closed, emp_win_rate = get_empirical_win_stats()
        scan_summary.sort(key=lambda x: x["confidence"], reverse=True)
        lines = (
            [
                f"  • <b>{r['ticker']}</b> (${r['spot']}, {r['chg']:+.1f}%) — Quality <b>{r['confidence']}%</b> [{esc(r['status'])}]"
                for r in scan_summary
            ]
            if scan_summary
            else ["  • No stocks cleared the multi-indicator rank threshold right now."]
        )
        send_telegram(
            f"📡 <b>[OPTIONS SCANNER HEARTBEAT ({elapsed}s)]</b>\n"
            f"<b>VIX:</b> {vix_val:.2f} | <b>Quality Gate:</b> ≥ {MIN_CONFIDENCE_GATE}% | <b>Open Trades:</b> {len(get_open_trades())}\n"
            f"<b>Historical Realized Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed} completed trades)\n"
            f"<b>Top Candidate Setups:</b>\n" + "\n".join(lines)
        )

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== Short Options Burst Check #{check_num} ===", flush=True)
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
    parser = argparse.ArgumentParser(description="Validated Short Put & Credit Spread Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single test scan and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
