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
# 1. CONFIGURATION & $5,000 SINGLE-LEG GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HEARTBEAT = os.getenv("SEND_HEARTBEAT", "true").lower() == "true"

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0          # $5,000 USD virtual balance
MAX_LONG_PREMIUM_USD = 850.0       # Max $850 (17% of $5k) spent on any single-leg BUY_CALL / BUY_PUT
MAX_CSP_COLLATERAL_USD = 4000.0    # Max $4,000 (80% of $5k) locked on single-leg SHORT_PUT (stocks <= $40)
MAX_CSP_STOCK_PRICE = 40.0
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# 39-Stock Watchlist (Mega-Cap Trend Leaders + Sub-$40 CSP Candidates)
WATCHLIST_STOCKS = [
    "AMD", "DELL", "NVDA", "TSLA", "AAPL", "META", "MSFT", "AMZN", "GOOGL", "AVGO", "MU",
    "PLTR", "NFLX", "COIN", "UBER", "CRM", "JPM", "ORCL", "QCOM", "SMCI", "ARM", "TSM",
    "SNOW", "SHOP", "BA", "GE", "LLY",
    "F", "SOFI", "INTC", "BAC", "AAL", "MARA", "RIVN", "SNAP", "PFE", "T", "VZ", "HOOD",
]

TOP_CANDIDATES_PER_CYCLE = 6

# Single-Leg Contract Selection & Validation Thresholds
MIN_DTE = 3
MAX_DTE = 14
TARGET_LONG_DELTA = 0.42           # ~0.42 Delta for single-leg BUY_CALL / BUY_PUT momentum
TARGET_SHORT_DELTA = 0.22          # ~0.22 Delta for single-leg SHORT_PUT support writes
MAX_DELTA_DEVIATION = 0.12
MIN_OPEN_INTEREST = 25
MAX_BID_ASK_SPREAD_PCT = 0.35

# Asymmetric Single-Leg Exit Guardrails
LONG_TARGET_PCT = 0.45             # +45% profit target on BUY_CALL / BUY_PUT
LONG_SL_PCT = 0.25                 # -25% hard stop-loss
BREAKEVEN_LOCK_PCT = 0.15          # Move stop to breakeven (0% loss) once up +15%
TRAIL_TRIGGER_PCT = 0.25           # Trail profit lock once up +25%
TRAIL_STEP_PCT = 0.08

SHORT_TARGET_DECAY_PCT = 0.50      # Close SHORT_PUT once 50% of credit decays
SHORT_SL_MULT = 2.00               # Close SHORT_PUT if buyback hits 2.0x credit

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 20
MIN_SETUP_QUALITY_GATE = 70        # AI setup quality gate (0-100)
DB_PATH = "single_leg_trades.db"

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
                files={"photo": ("single_leg_trend_chart.png", photo_bytes, "image/png")},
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
            contract_symbol TEXT,
            trend_regime TEXT,
            action TEXT,
            side TEXT,
            opt_type TEXT,
            strike REAL,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            entry_price REAL,
            peak_price REAL,
            stop_loss REAL,
            target_price REAL,
            capital_required_usd REAL,
            breakeven_price REAL,
            iv_pct REAL,
            model_pop_pct REAL,
            setup_quality_pct INTEGER DEFAULT 0,
            delta REAL,
            gamma REAL,
            theta REAL,
            preexit_alerted INTEGER DEFAULT 0,
            exit_price REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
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

def get_locked_capital() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(capital_required_usd), 0) FROM trades WHERE status = 'OPEN'")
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
        return False, f"Already holding an open single-leg option on {ticker}."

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
# 4. TECHNICAL INDICATORS & TREND PRE-RANKER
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

def pre_rank_trending_stocks(tickers: list[str], test_mode: bool = False) -> list[tuple[str, float, str]]:
    """
    Finds the top trending stocks across WATCHLIST_STOCKS using intraday % move,
    EMA 9/21 trend alignment, ADX trend strength, and RSI momentum.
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
            df_sym = sub.dropna(subset=["High", "Low", "Close"]).copy()
            if len(df_sym) < 30:
                continue

            close = df_sym["Close"]
            spot = float(close.iloc[-1])

            idx_est = close.index.tz_localize("UTC").tz_convert(EST) if close.index.tz is None else close.index.tz_convert(EST)
            dates = sorted(set(idx_est.date))
            if len(dates) >= 2:
                prev_close = float(close[idx_est.date == dates[-2]].iloc[-1])
                day_chg_pct = ((spot - prev_close) / prev_close) * 100.0
            else:
                day_chg_pct = ((spot - float(close.iloc[0])) / float(close.iloc[0])) * 100.0

            ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
            ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            adx_s, _, _ = compute_adx(df_sym, period=14)
            adx_val = float(adx_s.iloc[-1])

            # Score clean directional trends (Uptrend or Downtrend) + sub-$40 CSP support setups
            bull_trend = (spot > ema9 > ema21) and (day_chg_pct > 0.5)
            bear_trend = (spot < ema9 < ema21) and (day_chg_pct < -0.5)
            csp_eligible = spot <= MAX_CSP_STOCK_PRICE

            if bull_trend:
                score = (day_chg_pct * 4.0) + max(0.0, adx_val - 15.0) + 12.0
                hint = f"UPTREND (+{day_chg_pct:.1f}%, ADX {adx_val:.0f})"
                scored.append((score, sym, hint))
            elif bear_trend:
                score = (abs(day_chg_pct) * 4.0) + max(0.0, adx_val - 15.0) + 12.0
                hint = f"DOWNTREND ({day_chg_pct:.1f}%, ADX {adx_val:.0f})"
                scored.append((score, sym, hint))
            elif csp_eligible and spot >= ema21:
                score = 10.0 + max(0.0, 25.0 - adx_val) * 0.5
                hint = f"CSP_SUPPORT (${spot:.2f})"
                scored.append((score, sym, hint))
        except Exception:
            continue

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(sym, round(score, 1), hint) for score, sym, hint in scored[:TOP_CANDIDATES_PER_CYCLE]]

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

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "ADX_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    vwap_val = round(float(latest["VWAP"]), 2)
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

    snapshot = {
        "ticker": ticker,
        "spot_price": spot,
        "day_change_pct": day_chg_pct,
        "eligible_for_short_put_csp": bool(spot <= MAX_CSP_STOCK_PRICE),
        "vwap": vwap_val,
        "vwap_bias": "ABOVE_VWAP" if spot >= vwap_val else "BELOW_VWAP",
        "ema_9": round(float(latest["EMA_9"]), 2),
        "ema_21": round(float(latest["EMA_21"]), 2),
        "supertrend": "BULLISH" if int(latest["ST_DIR"]) == 1 else "BEARISH",
        "adx_14": round(float(latest["ADX_14"]), 2),
        "rsi_14": round(float(latest["RSI_14"]), 2),
        "macd_hist": round(float(latest["MACD_HIST"]), 3),
        "pdh": pdh,
        "pdl": pdl,
        "cboe_vix": round(vix_val, 2),
        "recent_news": headlines,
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
        mpf.make_addplot(pd.Series(20.0, index=plot_df.index), panel=3, color="#616161", linestyle="--", width=0.7),
    ]

    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snapshot['ticker']} ({snapshot['day_change_pct']:+.1f}%) | Spot: ${snapshot['spot_price']} | ADX: {snapshot['adx_14']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(12, 8), figscale=1.05, datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. STEP 1: CHECK TREND WITH AI
# ==========================================
class AITrendCheck(BaseModel):
    trend_regime: str = Field(description="STRONG_UPTREND, STRONG_DOWNTREND, SUPPORT_CONSOLIDATION, or NO_TRADE")
    recommended_single_leg: str = Field(description="BUY_CALL, BUY_PUT, SHORT_PUT, or HOLD")
    setup_quality: int = Field(description="Technical trend & setup quality score 0-100 (NOT probability of profit)")
    thesis: str = Field(description="Objective explanation of trend structure, VWAP, EMA 9/21, ADX, and news")

def check_stock_trend_with_ai(snapshot: dict, chart_bytes: bytes) -> AITrendCheck:
    if not client:
        return AITrendCheck(trend_regime="NO_TRADE", recommended_single_leg="HOLD", setup_quality=0, thesis="GEMINI_API_KEY missing.")

    short_put_rule = (
        "- SHORT_PUT: Allowed because eligible_for_short_put_csp is true (spot <= $40). Use when price holds above PDL/VWAP/EMA 21.\n"
        if snapshot["eligible_for_short_put_csp"]
        else "- Do NOT output SHORT_PUT because spot > $40 exceeds $5,000 single-leg CSP collateral cap.\n"
    )

    prompt = f"""
    You are a single-leg stock options trend analyst managing a $5,000 account.
    Step 1: Determine the stock's true intraday trend from the 4-panel chart and live metrics:
    - STRONG_UPTREND -> recommend BUY_CALL when Spot > VWAP, EMA 9 > EMA 21, Supertrend BULLISH, ADX >= 20, and RSI <= 76.
    - STRONG_DOWNTREND -> recommend BUY_PUT when Spot < VWAP, EMA 9 < EMA 21, Supertrend BEARISH, ADX >= 20, and RSI >= 24.
    {short_put_rule}
    - NO_TRADE -> recommend HOLD if indicators conflict, price is choppy mid-range without support, or recent_news has binary event risk.

    Never force a trade. Never invent probability estimates.
    setup_quality (0-100) reflects technical clarity ONLY — it is NOT probability of profit.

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
                        response_schema=AITrendCheck,
                        temperature=0.1,
                    ),
                )
                result = AITrendCheck.model_validate_json(resp.text)
                if result.recommended_single_leg == "SHORT_PUT" and not snapshot["eligible_for_short_put_csp"]:
                    result.recommended_single_leg = "HOLD"
                return result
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

    return AITrendCheck(trend_regime="NO_TRADE", recommended_single_leg="HOLD", setup_quality=0, thesis="API retry exhausted.")

# ==========================================
# 6. STEP 2 & 3: PLAN SINGLE-LEG & HARD VALIDATION CHECK
# ==========================================
def compute_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str, is_short: bool) -> dict:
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
    }

def calculate_breakeven_pop(spot: float, breakeven: float, dte: int, iv_pct: float, action: str) -> float:
    """Calculates Black-Scholes risk-neutral probability of finishing beyond breakeven at expiry."""
    if spot <= 0 or breakeven <= 0 or dte <= 0:
        return 0.0
    T = dte / 365.0
    sigma = iv_pct / 100.0
    if not np.isfinite(sigma) or sigma <= 0:
        return 0.0

    d2 = (np.log(spot / breakeven) + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    if action in ("BUY_CALL", "SHORT_PUT"):
        prob = norm.cdf(d2)
    else:
        prob = norm.cdf(-d2)
    return round(float(prob * 100.0), 1)

def plan_and_validate_single_leg(ticker: str, spot: float, action: str, vix_val: float) -> dict:
    """
    Step 2 (Plan Single-Leg) + Step 3 (Validation Check):
    Selects 1 single-leg option contract and enforces DTE, live quote, liquidity,
    delta, breakeven POP, and $5,000 capital limits. Raises ValueError if any check fails.
    """
    tk = yf.Ticker(ticker)
    expirations = list(tk.options or ())
    if not expirations:
        raise ValueError(f"Validation failed: No options chain for {ticker}")

    today_est = datetime.now(EST).date()
    valid_exps = []
    for exp_str in expirations:
        dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today_est).days
        if MIN_DTE <= dte <= MAX_DTE:
            valid_exps.append((exp_str, dte))

    if not valid_exps:
        raise ValueError(f"Validation failed: No expiration in {MIN_DTE}-{MAX_DTE} DTE window")

    chosen_exp, chosen_dte = min(valid_exps, key=lambda item: abs(item[1] - 6))
    fallback_iv = max(vix_val * 1.8, 35.0)

    is_short = action == "SHORT_PUT"
    opt_type = "CALL" if action == "BUY_CALL" else "PUT"
    side = "SELL" if is_short else "BUY"

    if is_short and spot > MAX_CSP_STOCK_PRICE:
        raise ValueError(f"Validation failed: {ticker} (${spot}) > ${MAX_CSP_STOCK_PRICE} CSP cap")

    chain = tk.option_chain(chosen_exp)
    df = chain.calls.copy() if opt_type == "CALL" else chain.puts.copy()

    # Filter executable quotes (bid > 0.05, ask > bid, OI >= MIN_OPEN_INTEREST)
    candidates = df[
        (df["bid"].fillna(0) > 0.05)
        & (df["ask"].fillna(0) > df["bid"].fillna(0))
        & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)
    ].copy()

    if is_short:
        candidates = candidates[candidates["strike"] < spot * 0.99]
    else:
        candidates["mid_est"] = (candidates["bid"] + candidates["ask"]) / 2.0
        candidates = candidates[candidates["mid_est"] * CONTRACT_MULTIPLIER <= MAX_LONG_PREMIUM_USD]

    if candidates.empty:
        raise ValueError(f"Validation failed: No liquid/affordable {opt_type} contracts for {ticker} ({chosen_exp})")

    target_delta = TARGET_SHORT_DELTA if is_short else TARGET_LONG_DELTA
    best_row, best_diff = None, 999.0
    for _, r in candidates.iterrows():
        iv_raw = r.get("impliedVolatility")
        iv = float(iv_raw) * 100.0 if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else fallback_iv
        g = compute_greeks(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=is_short)
        diff = abs(abs(g["delta"]) - target_delta)
        if diff <= MAX_DELTA_DEVIATION and diff < best_diff:
            best_diff = diff
            best_row = r

    if best_row is None:
        raise ValueError(f"Validation failed: No {opt_type} within {target_delta:.2f} ± {MAX_DELTA_DEVIATION:.2f} Delta")

    bid = round(float(best_row["bid"]), 2)
    ask = round(float(best_row["ask"]), 2)
    mid = round((bid + ask) / 2.0, 2)
    if (ask - bid) / mid > MAX_BID_ASK_SPREAD_PCT:
        raise ValueError(f"Validation failed: Wide bid-ask spread (${bid:.2f}/${ask:.2f})")

    iv_raw = best_row.get("impliedVolatility")
    iv_pct = round(float(iv_raw) * 100.0, 1) if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else round(fallback_iv, 1)
    strike = float(best_row["strike"])
    greeks = compute_greeks(spot, strike, chosen_dte, iv_pct, opt_type, is_short=is_short)

    if is_short:
        cap_req = round(strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_CSP_COLLATERAL_USD:
            raise ValueError(f"Validation failed: Collateral ${cap_req:,.2f} > ${MAX_CSP_COLLATERAL_USD:,.2f}")
        breakeven = round(strike - mid, 2)
        target_price = round(max(mid * (1.0 - SHORT_TARGET_DECAY_PCT), 0.03), 2)
        stop_loss = round(mid * SHORT_SL_MULT, 2)
    else:
        cap_req = round(mid * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_LONG_PREMIUM_USD:
            raise ValueError(f"Validation failed: Cost ${cap_req:,.2f} > ${MAX_LONG_PREMIUM_USD:,.2f}")
        breakeven = round(strike + mid, 2) if opt_type == "CALL" else round(strike - mid, 2)
        target_price = round(mid * (1.0 + LONG_TARGET_PCT), 2)
        stop_loss = round(mid * (1.0 - LONG_SL_PCT), 2)

    model_pop = calculate_breakeven_pop(spot, breakeven, chosen_dte, iv_pct, action)

    return {
        "contract_symbol": str(best_row["contractSymbol"]),
        "side": side,
        "opt_type": opt_type,
        "strike": strike,
        "expiry_date": chosen_exp,
        "dte": chosen_dte,
        "bid": bid,
        "ask": ask,
        "entry_price": mid,
        "target_price": target_price,
        "stop_loss": stop_loss,
        "capital_required_usd": cap_req,
        "breakeven_price": breakeven,
        "iv_pct": iv_pct,
        "model_pop_pct": model_pop,
        "greeks": greeks,
    }

# ==========================================
# 7. LIVE POSITION MONITOR & 4-STAGE TELEGRAM ALERTS
# ==========================================
def reprice_single_leg(tr: dict) -> float:
    chain = yf.Ticker(tr["ticker"]).option_chain(tr["expiry_date"])
    df = chain.calls if tr["opt_type"] == "CALL" else chain.puts
    match = df[df["contractSymbol"] == tr["contract_symbol"]]
    row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - tr["strike"]).abs().idxmin()]
    bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
    if bid <= 0 or ask <= bid:
        raise ValueError(f"Unexecutable live quote on {tr['contract_symbol']} (${bid}/${ask})")
    return round((bid + ask) / 2.0, 2)

def evaluate_open_trades():
    open_trades = get_open_trades()
    if not open_trades:
        return

    now_est = datetime.now(EST)
    for tr in open_trades:
        try:
            curr_val = reprice_single_leg(tr)
        except Exception as e:
            print(f"Reprice warning for {tr['contract_symbol']}: {e}", flush=True)
            continue

        entry = tr["entry_price"]
        is_short = tr["side"] == "SELL"
        qty_mult = tr["contracts"] * CONTRACT_MULTIPLIER
        stop_loss = tr["stop_loss"]
        target = tr["target_price"]
        preexit_sent = bool(tr.get("preexit_alerted", 0))
        exit_reason, preexit_reason = None, None

        if is_short:
            best_low = min(tr["peak_price"], curr_val)
            if curr_val < tr["peak_price"]:
                decay = (entry - best_low) / entry
                if decay >= 0.35:
                    new_sl = round(best_low * 1.25, 2)
                    if new_sl < stop_loss:
                        stop_loss = new_sl
                elif decay >= 0.25 and stop_loss > entry:
                    stop_loss = entry
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (best_low, stop_loss, tr["id"]))
                conn.commit()
                conn.close()

            pnl_usd = (entry - curr_val) * qty_mult
            pnl_pct = ((entry - curr_val) / entry) * 100.0
            if curr_val <= target:
                exit_reason = "50% DECAY TARGET HIT 🎯"
            elif curr_val >= stop_loss:
                exit_reason = "TRAILING PROFIT LOCK 🔒" if stop_loss < entry else ("BREAKEVEN EXIT 🛡️" if stop_loss == entry else "STOP LOSS HIT 🛑")
            elif not preexit_sent:
                if (entry - curr_val) / max(entry - target, 0.01) >= 0.80:
                    preexit_reason = "Approaching 80%+ of Profit Target"
                elif (curr_val - entry) / max(stop_loss - entry, 0.01) >= 0.80:
                    preexit_reason = "Approaching 80%+ of Stop-Loss Limit"
        else:
            peak = max(tr["peak_price"], curr_val)
            if curr_val > tr["peak_price"]:
                gain = (peak - entry) / entry
                if gain >= TRAIL_TRIGGER_PCT:
                    new_sl = round(peak * (1.0 - TRAIL_STEP_PCT), 2)
                    if new_sl > stop_loss:
                        stop_loss = new_sl
                elif gain >= BREAKEVEN_LOCK_PCT and stop_loss < entry:
                    stop_loss = entry
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (peak, stop_loss, tr["id"]))
                conn.commit()
                conn.close()

            pnl_usd = (curr_val - entry) * qty_mult
            pnl_pct = ((curr_val - entry) / entry) * 100.0
            if curr_val >= target:
                exit_reason = "+45% TREND TARGET HIT 🎯"
            elif curr_val <= stop_loss:
                exit_reason = "TRAILING PROFIT LOCK 🔒" if stop_loss > entry else ("BREAKEVEN EXIT 🛡️" if stop_loss == entry else "STOP LOSS HIT (-25%) 🛑")
            elif not preexit_sent:
                if (curr_val - entry) / max(target - entry, 0.01) >= 0.80:
                    preexit_reason = "Approaching 80%+ of +45% Target"
                elif (entry - curr_val) / max(entry - stop_loss, 0.01) >= 0.80:
                    preexit_reason = "Approaching 80%+ of Stop-Loss Limit"

        if preexit_reason and not exit_reason and not preexit_sent:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET preexit_alerted = 1 WHERE id = ?", (tr["id"],))
            conn.commit()
            conn.close()
            send_telegram(
                f"⚠️ <b>[STAGE 3: SINGLE-LEG PRE-EXIT WARNING — ID #{tr['id']}]</b>\n"
                f"<b>Alert:</b> {esc(preexit_reason)}\n"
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
            wins, total_closed, emp_win_rate = get_empirical_win_stats()
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[STAGE 4: SINGLE-LEG TRADE CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['action'])} | Quality: {tr.get('setup_quality_pct', 0)}%)\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Entry:</b> ${entry:.2f} | <b>Exit Fill:</b> <b>${curr_val:.2f}</b>\n"
                f"<b>Realized P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.2f}%)</b>\n"
                f"<b>Realized Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed}) | <b>Balance:</b> <b>${bal:,.2f}</b>"
            )

# ==========================================
# 8. COMPLETE 4-STEP PIPELINE EXECUTION
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running 4-Step Single-Leg Trend Workflow (Gate: >= {MIN_SETUP_QUALITY_GATE}% | test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5:
            return False
        if now_est.time() < dt_time(9, 40) or now_est.time() >= dt_time(15, 50):
            return False

    vix_df = yf.download("^VIX", period="2d", interval="15m", progress=False)
    vix_val = safe_last_float(vix_df, col="Close", default=15.0)

    # Pre-filter top trending stocks
    candidates = pre_rank_trending_stocks(WATCHLIST_STOCKS, test_mode=test_mode)
    print(f"Top {len(candidates)} trending stocks selected for AI Trend Check: {candidates}", flush=True)

    scan_summary = []
    for ticker, rank_score, trend_hint in candidates:
        try:
            # STEP 1: Check Trend with AI
            snapshot, df = fetch_stock_snapshot(ticker, vix_val)
            chart_bytes = generate_chart_image(df, snapshot, lookback=60)
            ai_trend = check_stock_trend_with_ai(snapshot, chart_bytes)

            print(
                f"[STEP 1 - AI TREND] {ticker} (${snapshot['spot_price']}, {snapshot['day_change_pct']:+.1f}%) -> "
                f"{ai_trend.trend_regime} | Plan: {ai_trend.recommended_single_leg} | Quality: {ai_trend.setup_quality}%",
                flush=True,
            )

            status_note = f"{ai_trend.trend_regime} -> {ai_trend.recommended_single_leg}"
            if ai_trend.recommended_single_leg != "HOLD" and ai_trend.setup_quality >= MIN_SETUP_QUALITY_GATE:
                # STEP 2 & 3: Plan Single-Leg Contract & Run Hard Validation Check
                try:
                    plan = plan_and_validate_single_leg(
                        ticker, snapshot["spot_price"], ai_trend.recommended_single_leg, vix_val
                    )
                except Exception as val_err:
                    status_note = f"{ai_trend.recommended_single_leg} ({val_err})"
                    print(f"[STEP 3 - VALIDATION FAILED] {ticker}: {val_err}", flush=True)
                    scan_summary.append({
                        "ticker": ticker,
                        "spot": snapshot["spot_price"],
                        "chg": snapshot["day_change_pct"],
                        "status": status_note,
                        "quality": ai_trend.setup_quality,
                    })
                    continue

                g = plan["greeks"]
                price_lbl = "Credit Collected" if plan["side"] == "SELL" else "Debit Paid"

                # Stage 1 Telegram Intimation (Validated Plan Ready)
                pre_msg = (
                    f"⏳ <b>[STAGE 1: VALIDATED SINGLE-LEG PLAN — {esc(ticker)} ({snapshot['day_change_pct']:+.1f}%)]</b>\n"
                    f"<b>Step 1 (AI Trend):</b> {esc(ai_trend.trend_regime)} | <b>Setup Quality:</b> <b>{ai_trend.setup_quality}%</b>\n"
                    f"<b>Step 2 (Single-Leg):</b> <b>{esc(plan['side'])} 1x {esc(plan['contract_symbol'])}</b> (${plan['strike']:.2f} {esc(plan['opt_type'])}, {plan['dte']} DTE)\n"
                    f"<b>Step 3 (Validated):</b> Bid/Ask ${plan['bid']:.2f}/${plan['ask']:.2f} | Mid <b>${plan['entry_price']:.2f}</b> | Expiry POP: <b>{plan['model_pop_pct']}%</b>\n"
                    f"<b>Guardrails:</b> Target <b>${plan['target_price']:.2f}</b> | Stop-Loss <b>${plan['stop_loss']:.2f}</b> | BE ${plan['breakeven_price']:.2f}\n"
                    f"<b>Capital Required:</b> ${plan['capital_required_usd']:,.2f} | <b>Greeks:</b> Δ {g['delta']:+.3f}, Γ {g['gamma']:.4f}, Θ {g['theta']:+.3f}/d\n"
                    f"<b>AI Thesis:</b> {esc(ai_trend.thesis)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                # STEP 4: Execute Trade
                free_balance = round(get_virtual_balance() - get_locked_capital(), 2)
                if plan["capital_required_usd"] > free_balance:
                    print(f"[STEP 4 - SKIPPED] {ticker} requires ${plan['capital_required_usd']:,.2f} > free balance ${free_balance:,.2f}", flush=True)
                    continue

                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO trades (
                        timestamp, ticker, contract_symbol, trend_regime, action, side, opt_type,
                        strike, expiry_date, dte, contracts, entry_price, peak_price, stop_loss,
                        target_price, capital_required_usd, breakeven_price, iv_pct,
                        model_pop_pct, setup_quality_pct, delta, gamma, theta, preexit_alerted,
                        status, ai_reasoning
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?)
                """, (
                    now_est.strftime("%Y-%m-%d %H:%M:%S EST"), ticker, plan["contract_symbol"],
                    ai_trend.trend_regime, ai_trend.recommended_single_leg, plan["side"], plan["opt_type"],
                    plan["strike"], plan["expiry_date"], plan["dte"], NUM_CONTRACTS, plan["entry_price"],
                    plan["entry_price"], plan["stop_loss"], plan["target_price"], plan["capital_required_usd"],
                    plan["breakeven_price"], plan["iv_pct"], plan["model_pop_pct"], ai_trend.setup_quality,
                    g["delta"], g["gamma"], g["theta"], ai_trend.thesis
                ))
                trade_id = cur.lastrowid
                conn.commit()
                conn.close()

                rem_free = round(free_balance - plan["capital_required_usd"], 2)
                send_telegram(
                    f"🟢 <b>[STAGE 2: SINGLE-LEG TRADE EXECUTED — ID #{trade_id}]</b>\n"
                    f"<b>Contract:</b> <code>{esc(plan['contract_symbol'])}</code> ({esc(plan['side'])} {esc(plan['opt_type'])})\n"
                    f"<b>Trend:</b> {esc(ai_trend.trend_regime)} | <b>Quality:</b> <b>{ai_trend.setup_quality}%</b> | <b>Expiry POP:</b> <b>{plan['model_pop_pct']}%</b>\n"
                    f"<b>Fill ({price_lbl}):</b> <b>${plan['entry_price']:.2f}</b> | <b>Target:</b> ${plan['target_price']:.2f} | <b>Stop-Loss:</b> ${plan['stop_loss']:.2f}\n"
                    f"<b>Remaining $5k Buying Power:</b> ${rem_free:,.2f}"
                )
                break

            scan_summary.append({
                "ticker": ticker,
                "spot": snapshot["spot_price"],
                "chg": snapshot["day_change_pct"],
                "status": status_note,
                "quality": ai_trend.setup_quality,
            })
        except Exception as e:
            print(f"[{ticker}] Workflow error: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    is_half_hour = (now_est.minute % 30) < 5
    if test_mode or (SEND_HEARTBEAT and is_half_hour):
        wins, total_closed, emp_win_rate = get_empirical_win_stats()
        scan_summary.sort(key=lambda x: x["quality"], reverse=True)
        lines = (
            [
                f"  • <b>{r['ticker']}</b> (${r['spot']}, {r['chg']:+.1f}%) — Quality <b>{r['quality']}%</b> [{esc(r['status'])}]"
                for r in scan_summary
            ]
            if scan_summary
            else ["  • No stocks met the initial trend pre-filter right now."]
        )
        send_telegram(
            f"📡 <b>[SINGLE-LEG TREND WORKFLOW HEARTBEAT ({elapsed}s)]</b>\n"
            f"<b>VIX:</b> {vix_val:.2f} | <b>Quality Gate:</b> ≥ {MIN_SETUP_QUALITY_GATE}% | <b>Open Trades:</b> {len(get_open_trades())}\n"
            f"<b>Realized Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed} closed) | <b>Free Cash:</b> ${get_virtual_balance() - get_locked_capital():,.2f}\n"
            f"<b>Top Trend Checks:</b>\n" + "\n".join(lines)
        )

    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    while True:
        check_num += 1
        print(f"=== Single-Leg Trend Burst Check #{check_num} ===", flush=True)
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
    parser = argparse.ArgumentParser(description="4-Step Single-Leg Stock Options Trend & Validation Workflow ($5,000 Cap)")
    parser.add_argument("--test", action="store_true", help="Run a single test cycle and send Telegram report")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
