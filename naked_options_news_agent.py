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
# 1. CONFIGURATION & $5,000 ACTIVE GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HEARTBEAT = os.getenv("SEND_HEARTBEAT", "true").lower() == "true"

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0         # $5,000 USD virtual capital
MAX_COLLATERAL_USD = 4000.0       # Max $4,000 (80% of $5k) collateral per trade
MAX_DIRECT_NAKED_PRICE = 42.0     # Stocks <= $42 trade direct Naked Put / Naked Call (100 shares <= $4,200)
SPREAD_WING_WIDTH = 5.0           # Mega-caps > $42 auto-cap risk via $5-wide credit spreads (<= $500 risk)
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# Sub-$42 Direct Naked Candidates + Mega-Cap Leaders ($5-wide Credit Spreads)
STOCK_OPTIONS_UNIVERSE = [
    "F", "SOFI", "INTC", "BAC", "AAL", "MARA", "RIVN", "SNAP", "PFE", "T", "VZ", "HOOD",
    "NVDA", "TSLA", "AAPL", "AMD", "PLTR", "META", "MSFT", "AMZN", "GOOGL", "AVGO", "MU",
    "NFLX", "COIN", "UBER", "CRM", "JPM", "ORCL", "QCOM", "SMCI",
]

TOP_CANDIDATES_PER_CYCLE = 6      # Deep-scan top 6 extreme RSI/BB setups per 5m bar (~20s runtime)

# High-Win-Rate Short Option Rules (~80% OTM Probability + 50% Early Profit Take)
TARGET_SHORT_DELTA = 0.20         # ~0.20 Delta OTM (~80% statistical probability of expiring OTM)
MIN_OPEN_INTEREST = 25            # Realistic OI floor so valid OTM strikes aren't silently dropped
MIN_DTE = 4                       # 4-18 DTE sweet spot for steady theta decay without 0DTE gamma spikes
MAX_DTE = 18

SHORT_TARGET_DECAY_PCT = 0.50     # Buy back to close once 50% of credit collected decays
SHORT_SL_MULT = 2.00              # Buy back to close if option/spread price doubles (2.0x credit)
BREAKEVEN_DECAY_PCT = 0.25        # Lock breakeven buyback once 25% of credit has decayed
TRAIL_TRIGGER_DECAY = 0.35        # Lock profit once 35% of credit has decayed

MAX_TRADES_PER_DAY = 3            # Allow up to 3 short-premium trades per session
POST_SL_COOLDOWN_MINS = 20
MIN_CONFIDENCE_GATE = 65          # Active 65% threshold so valid setups execute reliably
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
# 4. FAST BATCH PRE-FILTER (TOP 6 MOVERS)
# ==========================================
def pre_rank_stocks(tickers: list[str], test_mode: bool = False) -> list[str]:
    unique_tickers = list(dict.fromkeys(tickers))
    bulk = yf.download(unique_tickers, period="5d", interval="5m", group_by="ticker", threads=True, progress=False)
    if bulk.empty:
        return unique_tickers[:TOP_CANDIDATES_PER_CYCLE]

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
            if len(close) < 20:
                continue
            spot = float(close.iloc[-1])
            delta = close.diff()
            gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            rsi = float((100 - (100 / (1 + (gain / loss)))).iloc[-1])

            rsi_edge = abs(rsi - 50.0)
            direct_bonus = 6.0 if spot <= MAX_DIRECT_NAKED_PRICE else 0.0
            scored.append((rsi_edge + direct_bonus, sym))
        except Exception:
            continue

    scored.sort(reverse=True)
    return [sym for _, sym in scored[:TOP_CANDIDATES_PER_CYCLE]]

# ==========================================
# 5. TECHNICALS, CHART & GREEKS ENGINE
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
    else:
        pdh = round(float(df["High"].max()), 2)
        pdl = round(float(df["Low"].min()), 2)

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

    headlines = []
    try:
        for item in (tk.news or [])[:3]:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            if title:
                headlines.append(title)
    except Exception:
        pass

    snapshot = {
        "ticker": ticker,
        "execution_mode": "DIRECT_NAKED" if spot <= MAX_DIRECT_NAKED_PRICE else "SPREAD_CAPPED ($5w)",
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
        title=f"{snapshot['ticker']} (5m Active Naked Put/Call | ~80% POP) | Spot: ${snapshot['spot_price']} | RSI: {snapshot['rsi_14']}",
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
    sigma = max(iv_pct / 100.0, 0.12)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))

    if opt_type == "CALL":
        delta = norm.cdf(d1)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / 365.0
        pop = norm.cdf(-d2) * 100.0
    else:
        delta = norm.cdf(d1) - 1.0
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / 365.0
        pop = norm.cdf(d2) * 100.0

    mult = -1.0 if is_short else 1.0
    return {
        "delta": round(float(mult * delta), 3),
        "gamma": round(float(mult * gamma), 4),
        "theta": round(float(mult * theta), 3),
        "win_prob_pct": round(float(pop), 1),
    }

def select_short_option_structure(ticker: str, spot: float, action: str) -> dict:
    tk = yf.Ticker(ticker)
    expirations = list(tk.options or ())
    if not expirations:
        raise ValueError(f"No options chain available for {ticker}")

    today_est = datetime.now(EST).date()
    chosen_exp, chosen_dte = expirations[0], 7
    for exp_str in expirations:
        dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today_est).days
        if MIN_DTE <= dte <= MAX_DTE:
            chosen_exp, chosen_dte = exp_str, dte
            break

    chain = tk.option_chain(chosen_exp)
    is_put = action == "SHORT_PUT"
    df = chain.puts.copy() if is_put else chain.calls.copy()
    opt_type = "PUT" if is_put else "CALL"

    if is_put:
        otm_df = df[(df["strike"] < spot * 0.99) & (df["bid"] > 0.04) & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)].copy()
        if otm_df.empty:
            otm_df = df[(df["strike"] < spot * 0.99) & (df["bid"] > 0.03)].copy()
    else:
        otm_df = df[(df["strike"] > spot * 1.01) & (df["bid"] > 0.04) & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)].copy()
        if otm_df.empty:
            otm_df = df[(df["strike"] > spot * 1.01) & (df["bid"] > 0.03)].copy()

    if otm_df.empty:
        raise ValueError(f"No liquid OTM {opt_type} strikes available for {ticker} ({chosen_exp})")

    best_row, best_diff = None, 999.0
    for _, r in otm_df.iterrows():
        iv = float(r["impliedVolatility"]) * 100 if pd.notna(r["impliedVolatility"]) else 35.0
        g = compute_greeks(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=True)
        diff = abs(abs(g["delta"]) - TARGET_SHORT_DELTA)
        if diff < best_diff:
            best_diff = diff
            best_row = r

    if best_row is None:
        raise ValueError(f"No ~0.20 Delta {opt_type} found for {ticker}")

    short_strike = float(best_row["strike"])
    bid = round(float(best_row["bid"]), 2)
    ask = round(float(best_row["ask"]), 2)
    mid = round((bid + ask) / 2.0, 2)
    iv = round(float(best_row["impliedVolatility"]) * 100, 1) if pd.notna(best_row["impliedVolatility"]) else 35.0
    short_g = compute_greeks(spot, short_strike, chosen_dte, iv, opt_type, is_short=True)

    # Sub-$42 stocks -> Direct Naked Put / Naked Call
    if spot <= MAX_DIRECT_NAKED_PRICE:
        collat = round(short_strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        be = round(short_strike - mid, 2) if is_put else round(short_strike + mid, 2)
        return {
            "structure_name": f"{ticker} {chosen_exp} ${short_strike:.2f} Naked {opt_type} (Δ{short_g['delta']:+.2f})",
            "opt_type": opt_type,
            "strike": short_strike,
            "wing_strike": None,
            "expiry_date": chosen_exp,
            "dte": chosen_dte,
            "bid": bid,
            "ask": ask,
            "credit_mid": mid,
            "iv_pct": iv,
            "collateral_usd": collat,
            "breakeven_price": be,
            "greeks": short_g,
            "legs": [{
                "side": "SELL", "opt_type": opt_type, "strike": short_strike,
                "contractSymbol": str(best_row["contractSymbol"]), "entry_mid": mid,
            }],
        }

    # Mega-caps > $42 -> $5-wide OTM Credit Spread ($500 max collateral cap)
    wing_target = short_strike - SPREAD_WING_WIDTH if is_put else short_strike + SPREAD_WING_WIDTH
    wing_idx = (df["strike"] - wing_target).abs().idxmin()
    wing_row = df.loc[wing_idx]
    wing_strike = float(wing_row["strike"])
    w_bid = float(wing_row["bid"]) if pd.notna(wing_row["bid"]) else 0.0
    w_ask = float(wing_row["ask"]) if pd.notna(wing_row["ask"]) else 0.0
    wing_mid = round((w_bid + w_ask) / 2.0, 2) if (w_bid > 0 and w_ask > 0) else round(float(wing_row["lastPrice"]), 2)
    wing_iv = round(float(wing_row["impliedVolatility"]) * 100, 1) if pd.notna(wing_row["impliedVolatility"]) else iv

    width = max(abs(short_strike - wing_strike), 1.0)
    net_credit = round(max(mid - wing_mid, 0.25), 2)
    collat = round(max(width - net_credit, 0.50) * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
    be = round(short_strike - net_credit, 2) if is_put else round(short_strike + net_credit, 2)
    long_g = compute_greeks(spot, wing_strike, chosen_dte, wing_iv, opt_type, is_short=False)
    net_g = {
        "delta": round(short_g["delta"] + long_g["delta"], 3),
        "gamma": round(short_g["gamma"] + long_g["gamma"], 4),
        "theta": round(short_g["theta"] + long_g["theta"], 3),
        "win_prob_pct": short_g["win_prob_pct"],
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
        "collateral_usd": collat,
        "breakeven_price": be,
        "greeks": net_g,
        "legs": [
            {"side": "SELL", "opt_type": opt_type, "strike": short_strike, "contractSymbol": str(best_row["contractSymbol"]), "entry_mid": mid},
            {"side": "BUY", "opt_type": opt_type, "strike": wing_strike, "contractSymbol": str(wing_row["contractSymbol"]), "entry_mid": wing_mid},
        ],
    }

# ==========================================
# 6. GEMINI ACTIVE SHORT PUT / CALL STRATEGIST
# ==========================================
class NakedOptionSignal(BaseModel):
    action: str = Field(description="SHORT_PUT, SHORT_CALL, or HOLD")
    pattern_setup: str = Field(description="SUPPORT_PUT_WRITE, OVERSOLD_BOUNCE, RESISTANCE_CALL_WRITE, OVERBOUGHT_FADE, or NONE")
    confidence: int = Field(description="Confidence score 0-100 representing probability that the ~0.20 Delta strike expires OTM")
    reasoning: str = Field(description="Concise technical + news justification")

def analyze_with_ai(snapshot: dict, chart_bytes: bytes) -> NakedOptionSignal:
    if not client:
        return NakedOptionSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="GEMINI_API_KEY missing.")

    prompt = f"""
    You are an active options income strategist selling ~0.20 Delta (~80% OTM win probability) puts and calls on a $5,000 account.
    Do NOT sit idle in HOLD unless news has an imminent binary catalyst (buyout, FDA ruling, fraud). Always select the higher-probability side (SHORT_PUT or SHORT_CALL) with an honest confidence percentage (65-95):

    1. SHORT_PUT (Sell OTM Put below support):
       - Price pulling back near PDL, Lower BB, VWAP, or EMA 21, OR RSI <= 49, OR Supertrend BULLISH.
    2. SHORT_CALL (Sell OTM Call above resistance):
       - Price extended near PDH or Upper BB, OR RSI >= 51 stalling/hooking down, OR Supertrend BEARISH.
    3. HOLD: Emit HOLD ONLY if recent_news mentions an imminent buyout, SEC probe, or dividend cut.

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
                        response_schema=NakedOptionSignal,
                        temperature=0.15,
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

    return NakedOptionSignal(action="HOLD", pattern_setup="NONE", confidence=0, reasoning="API retry exhausted.")

# ==========================================
# 7. LIVE POSITION MONITOR & 4-STAGE TELEGRAM ALERTS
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
        last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else leg["entry_mid"]
        mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else last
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
        pnl_pct = ((credit - curr_buyback) / credit) * 100

        best_low = min(tr["lowest_price"], curr_buyback)
        if curr_buyback < tr["lowest_price"]:
            decay_ratio = (credit - best_low) / credit
            if decay_ratio >= TRAIL_TRIGGER_DECAY:
                new_sl = round(best_low * 1.25, 2)
                if new_sl < stop_loss:
                    stop_loss = new_sl
            elif decay_ratio >= BREAKEVEN_DECAY_PCT and stop_loss > credit:
                stop_loss = credit  # Lock breakeven once 25% of credit has decayed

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
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[STAGE 4: SHORT OPTION CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Structure:</b> {esc(tr['structure_name'])} (Conf: {tr.get('confidence_pct', 0)}%)\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Sold At:</b> ${credit:.2f} | <b>Bought Back At:</b> <b>${curr_buyback:.2f}</b>\n"
                f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
                f"<b>Updated $5k Balance:</b> <b>${bal:,.2f}</b>"
            )

def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Active Naked Put/Call Scanner (~80% POP | Gate: >= {MIN_CONFIDENCE_GATE}% | test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5:
            return False
        if now_est.time() < dt_time(9, 35) or now_est.time() >= dt_time(15, 55):
            return False

    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)
    vix_val = safe_last_float(vix_df, col="Close", default=15.0)

    top_tickers = pre_rank_stocks(STOCK_OPTIONS_UNIVERSE, test_mode=test_mode)
    print(f"Top {len(top_tickers)} ranked stocks for AI scan: {top_tickers}", flush=True)

    scan_summary = []
    for ticker in top_tickers:
        try:
            snapshot, df = fetch_stock_snapshot(ticker, vix_val)
            chart_bytes = generate_chart_image(df, snapshot, lookback=60)
            signal = analyze_with_ai(snapshot, chart_bytes)

            scan_summary.append({
                "ticker": ticker,
                "spot": snapshot["spot_price"],
                "rsi": snapshot["rsi_14"],
                "action": signal.action,
                "confidence": signal.confidence,
            })

            print(
                f"[{ticker}] Spot: ${snapshot['spot_price']} | RSI: {snapshot['rsi_14']} -> "
                f"{signal.action} [{signal.pattern_setup}] | Confidence: {signal.confidence}% (Gate: >= {MIN_CONFIDENCE_GATE}%)",
                flush=True,
            )

            if signal.action in ("SHORT_PUT", "SHORT_CALL") and signal.confidence >= MIN_CONFIDENCE_GATE:
                struct = select_short_option_structure(ticker, snapshot["spot_price"], signal.action)
                credit = struct["credit_mid"]
                target_buyback = round(max(credit * (1 - SHORT_TARGET_DECAY_PCT), 0.04), 2)
                stop_loss_price = round(credit * SHORT_SL_MULT, 2)
                g = struct["greeks"]

                legs_txt = "\n".join(
                    f"  • <b>{esc(l['side'])} 1x {esc(l['contractSymbol'])}</b> (${l['strike']:.2f} {esc(l['opt_type'])}) @ ${l['entry_mid']:.2f}"
                    for l in struct["legs"]
                )

                pre_msg = (
                    f"⏳ <b>[STAGE 1: PRE-SELL {struct['opt_type']} ALERT — {esc(ticker)}]</b>\n"
                    f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> (Gate: ≥ {MIN_CONFIDENCE_GATE}%) | <b>Est. Win Prob (POP):</b> <b>{g['win_prob_pct']}%</b>\n"
                    f"<b>Structure:</b> {esc(struct['structure_name'])} ({struct['dte']} DTE)\n"
                    f"<b>Legs:</b>\n{legs_txt}\n"
                    f"<b>Net Credit:</b> <b>${credit:.2f}</b> (${credit*100:,.2f}) | <b>Target Buyback (-50%):</b> ${target_buyback:.2f} | <b>Stop-Loss (2x):</b> ${stop_loss_price:.2f}\n"
                    f"<b>Collateral Required:</b> ${struct['collateral_usd']:,.2f} | <b>Break-Even:</b> ${struct['breakeven_price']:.2f}\n"
                    f"<b>Greeks:</b> Δ {g['delta']:+.3f} | Γ {g['gamma']:.4f} | Θ {g['theta']:+.3f}/day\n"
                    f"<b>AI Thesis:</b> {esc(signal.reasoning)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                free_capital = round(get_virtual_balance() - get_locked_collateral(), 2)
                if struct["collateral_usd"] > free_capital or struct["collateral_usd"] > MAX_COLLATERAL_USD:
                    print(f"[{ticker}] Collateral ${struct['collateral_usd']:,.2f} exceeds free $5k buying power (${free_capital:,.2f}).", flush=True)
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
                    f"<b>AI Confidence:</b> <b>{signal.confidence}%</b> | <b>Est. Win Prob:</b> <b>{g['win_prob_pct']}%</b>\n"
                    f"<b>Credit Collected:</b> <b>${credit:.2f}</b> | <b>Target Buyback:</b> ${target_buyback:.2f} | <b>Stop-Loss:</b> ${stop_loss_price:.2f} (+25% Breakeven Lock)\n"
                    f"<b>Free $5k Buying Power:</b> ${rem_free:,.2f}"
                )
                break
        except Exception as e:
            print(f"[{ticker}] Scan error: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    is_half_hour = (now_est.minute % 30) < 5
    if test_mode or (SEND_HEARTBEAT and is_half_hour):
        scan_summary.sort(key=lambda x: x["confidence"], reverse=True)
        lines = [
            f"  • <b>{r['ticker']}</b> (${r['spot']}, RSI {r['rsi']}) — <b>{r['confidence']}%</b> [{esc(r['action'])}]"
            for r in scan_summary
        ]
        send_telegram(
            f"📡 <b>[NAKED PUT/CALL HEARTBEAT ({elapsed}s)]</b>\n"
            f"<b>VIX:</b> {vix_val:.2f} | <b>Gate:</b> ≥ {MIN_CONFIDENCE_GATE}% | <b>Open Trades:</b> {len(get_open_trades())}\n"
            f"<b>Top Ranked Setups:</b>\n" + "\n".join(lines)
        )

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== Naked Put/Call Burst Check #{check_num} ===", flush=True)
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
    parser = argparse.ArgumentParser(description="Active High-Win-Rate Naked Put & Call Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single test scan and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
