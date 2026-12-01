import io
import os
import json
import time
import sqlite3
import argparse
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
from scipy.stats import norm
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError, APIError

# ==========================================
# 1. CONFIGURATION & RISK GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

IST = ZoneInfo("Asia/Kolkata")
STARTING_CAPITAL = 100000.0     # ₹1,00,000 virtual capital
LOT_SIZE = 75                   # Nifty lot size
NUM_LOTS = 1
RISK_FREE_RATE = 0.065          # 6.5% RBI repo rate proxy

# Profit Lock, Daily Cap & Cooldown Rules
TARGET_PROFIT_PCT = 0.20        # +20% target on option premium
INITIAL_SL_PCT = 0.12           # -12% initial hard stop-loss
TRAIL_TRIGGER_PCT = 0.10        # Start trailing once up +10%
TRAIL_STEP_PCT = 0.05           # Lock profit 5% below peak premium
MAX_TRADES_PER_DAY = 2          # Hard daily trade cap
POST_SL_COOLDOWN_MINS = 30      # Cooldown after any losing stop-loss exit
DB_PATH = "paper_trades.db"

# Continuous Loop Intervals
ENTRY_SCAN_INTERVAL_SECS = 300  # Check new setups every 5 minutes (300s)
OPEN_TRADE_CHECK_SECS = 60      # Monitor open trade SL/Target every 60 seconds
OFF_HOURS_SLEEP_SECS = 300      # Sleep 5 minutes when market is closed

# Models tried in order when experiencing 503/429 spikes or 404 unavailability
FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY)

# ==========================================
# 2. TELEGRAM NOTIFICATION HELPER (TEXT + PHOTO)
# ==========================================
def send_telegram(msg: str, photo_bytes: bytes = None):
    """Sends HTML-formatted notifications to Telegram, attaching a PNG chart via sendPhoto when provided."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing; skipping notification.", flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

    # Use sendPhoto when chart PNG bytes are provided
    if photo_bytes:
        photo_url = f"{base_url}/sendPhoto"
        # Telegram photo captions are capped at 1024 characters
        caption = msg if len(msg) <= 1020 else msg[:1017] + "..."
        files = {
            "photo": ("nifty_5m_chart.png", photo_bytes, "image/png"),
        }
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "caption": caption,
            "parse_mode": "HTML",
        }
        try:
            resp = requests.post(photo_url, data=data, files=files, timeout=15)
            resp.raise_for_status()
            return
        except Exception as e:
            print(f"Telegram sendPhoto failed ({e}); falling back to text message.", flush=True)

    # Default text-only sendMessage (used for SELL alerts or fallback)
    text_url = f"{base_url}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(text_url, json=payload, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"Telegram sendMessage failed: {e}", flush=True)

# ==========================================
# 3. VIRTUAL LEDGER & DAILY GUARDRAIL QUERIES
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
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
            ai_reasoning TEXT
        )
    """)
    c.execute("PRAGMA table_info(trades)")
    cols = [row[1] for row in c.fetchall()]
    if "strategy" not in cols:
        c.execute("ALTER TABLE trades ADD COLUMN strategy TEXT DEFAULT 'LEGACY'")

    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'CLOSED'")
    realized_pnl = c.fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized_pnl, 2)

def get_open_trade() -> dict | None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None

def check_daily_guardrails() -> tuple[bool, str]:
    """Enforces max 2 trades/day and 30-minute cooldown after a stop-loss exit."""
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    c.execute("SELECT COUNT(*) AS cnt FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",))
    trades_today = c.fetchone()["cnt"]
    if trades_today >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily trade limit reached ({trades_today}/{MAX_TRADES_PER_DAY} trades used today)."

    c.execute("""
        SELECT exit_timestamp, exit_reason, pnl
        FROM trades
        WHERE status = 'CLOSED' AND timestamp LIKE ?
        ORDER BY id DESC LIMIT 1
    """, (f"{today_prefix}%",))
    last_closed = c.fetchone()
    conn.close()

    if last_closed and last_closed["exit_timestamp"]:
        is_sl_loss = (last_closed["pnl"] is not None and last_closed["pnl"] < 0) or (
            "STOP LOSS" in (last_closed["exit_reason"] or "")
        )
        if is_sl_loss:
            raw_ts = last_closed["exit_timestamp"].replace(" IST", "")
            last_exit_dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            elapsed_mins = (datetime.now(IST) - last_exit_dt).total_seconds() / 60.0
            if elapsed_mins < POST_SL_COOLDOWN_MINS:
                remaining = int(np.ceil(POST_SL_COOLDOWN_MINS - elapsed_mins))
                return False, f"Post-SL cooldown active ({remaining} min remaining of {POST_SL_COOLDOWN_MINS} min)."

    return True, "OK"

def log_open_trade(
    symbol: str, strike: float, opt_type: str, qty: int,
    entry_price: float, stop_loss: float, target_price: float,
    strategy: str, reasoning: str
) -> int:
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO trades (
            timestamp, symbol, strike, opt_type, qty, entry_price,
            peak_price, stop_loss, target_price, status, strategy, ai_reasoning
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
    """, (
        now_ist, symbol, strike, opt_type, qty, entry_price,
        entry_price, stop_loss, target_price, strategy, reasoning
    ))
    trade_id = c.lastrowid
    conn.commit()
    conn.close()
    return trade_id

def update_trailing_levels(trade_id: int, peak_price: float, stop_loss: float):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?
    """, (peak_price, stop_loss, trade_id))
    conn.commit()
    conn.close()

def log_close_trade(trade_id: int, exit_price: float, pnl: float, reason: str):
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        UPDATE trades
        SET exit_timestamp = ?, exit_price = ?, pnl = ?, status = 'CLOSED', exit_reason = ?
        WHERE id = ?
    """, (now_ist, exit_price, round(pnl, 2), reason, trade_id))
    conn.commit()
    conn.close()

# ==========================================
# 4. SYNTHETIC OPTION PRICER (BLACK-SCHOLES)
# ==========================================
def get_days_to_weekly_expiry() -> float:
    """Calculates fractional days until next Thursday 15:30 IST."""
    now = datetime.now(IST)
    days_ahead = (3 - now.weekday()) % 7  # Thursday = 3
    if days_ahead == 0 and (now.hour > 15 or (now.hour == 15 and now.minute >= 30)):
        days_ahead = 7
    expiry = (now + timedelta(days=days_ahead)).replace(hour=15, minute=30, second=0, microsecond=0)
    seconds_left = max((expiry - now).total_seconds(), 300)
    return seconds_left / (365.0 * 24 * 3600)

def black_scholes_option_price(spot: float, strike: float, vix: float, option_type: str) -> float:
    """Computes realistic option premium from Nifty Spot and India VIX."""
    T = get_days_to_weekly_expiry()
    sigma = max(vix / 100.0, 0.08)
    r = RISK_FREE_RATE

    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "CE":
        price = spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)

    return round(max(float(price), 1.0), 2)

# ==========================================
# 5. MARKET DATA, ORB, MTF & CHART RENDERER
# ==========================================
def fetch_market_data() -> tuple[dict, pd.DataFrame]:
    """Fetches Nifty 50 5m candles, computes ORB (9:15-9:30), 5m/15m EMAs, RSI, ATR, and PDH/PDL."""
    nifty = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    vix_df = yf.download("^INDIAVIX", period="2d", interval="15m", progress=False)

    if nifty.empty:
        raise ValueError("Unable to fetch Nifty 50 data from Yahoo Finance.")

    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    if isinstance(vix_df.columns, pd.MultiIndex):
        vix_df.columns = vix_df.columns.get_level_values(0)

    if nifty.index.tz is None:
        nifty.index = nifty.index.tz_localize("UTC").tz_convert(IST)
    else:
        nifty.index = nifty.index.tz_convert(IST)

    # Previous Day High (PDH) & Previous Day Low (PDL)
    nifty["trade_date"] = nifty.index.date
    unique_dates = sorted(nifty["trade_date"].unique())
    latest_date = unique_dates[-1]

    if len(unique_dates) >= 2:
        prev_date = unique_dates[-2]
        prev_day_df = nifty[nifty["trade_date"] == prev_date]
        pdh = round(float(prev_day_df["High"].max()), 2)
        pdl = round(float(prev_day_df["Low"].min()), 2)
    else:
        pdh = round(float(nifty["High"].max()), 2)
        pdl = round(float(nifty["Low"].min()), 2)

    # 15-Minute Opening Range Breakout (09:15 - 09:30 IST)
    today_df = nifty[nifty["trade_date"] == latest_date]
    orb_window = today_df[
        (today_df.index.time >= dt_time(9, 15)) & (today_df.index.time < dt_time(9, 30))
    ]
    if len(orb_window) >= 3:
        orb_ready = True
        orb_high = round(float(orb_window["High"].max()), 2)
        orb_low = round(float(orb_window["Low"].min()), 2)
    else:
        orb_ready = False
        orb_high = round(float(today_df["High"].max()), 2) if not today_df.empty else pdh
        orb_low = round(float(today_df["Low"].min()), 2) if not today_df.empty else pdl

    # 5-Minute Indicators
    nifty["EMA_9"] = nifty["Close"].ewm(span=9, adjust=False).mean()
    nifty["EMA_21"] = nifty["Close"].ewm(span=21, adjust=False).mean()

    delta = nifty["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss
    nifty["RSI_14"] = 100 - (100 / (1 + rs))

    prev_close = nifty["Close"].shift(1)
    tr = pd.concat([
        nifty["High"] - nifty["Low"],
        (nifty["High"] - prev_close).abs(),
        (nifty["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    nifty["ATR_14"] = tr.ewm(alpha=1/14, adjust=False).mean()
    nifty["ATR_SMA_20"] = nifty["ATR_14"].rolling(window=20).mean()

    # 15-Minute Higher-Timeframe Trend Alignment
    df_15m = nifty.resample("15min").agg({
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

    if c15 > e9_15 > e21_15:
        trend_15m = "BULLISH"
    elif c15 < e9_15 < e21_15:
        trend_15m = "BEARISH"
    else:
        trend_15m = "NEUTRAL_OR_CHOPPY"

    nifty = nifty.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "ATR_14"])

    latest = nifty.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    atr_val = round(float(latest["ATR_14"]), 2)
    atr_avg = round(float(latest["ATR_SMA_20"]), 2) if pd.notna(latest["ATR_SMA_20"]) else atr_val
    current_vix = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else 13.5

    if not orb_ready:
        orb_status = "FORMING_WAIT_UNTIL_0930"
    elif spot > orb_high:
        orb_status = "BULLISH_BREAKOUT_ABOVE_ORB_HIGH"
    elif spot < orb_low:
        orb_status = "BEARISH_BREAKDOWN_BELOW_ORB_LOW"
    else:
        orb_status = "INSIDE_OPENING_RANGE"

    recent = nifty.tail(10)[["Open", "High", "Low", "Close", "EMA_9", "EMA_21", "RSI_14", "ATR_14"]].round(2)

    snapshot = {
        "current_ist_time": datetime.now(IST).strftime("%H:%M IST"),
        "spot_price": spot,
        "india_vix": round(current_vix, 2),
        "ema_9_5m": round(float(latest["EMA_9"]), 2),
        "ema_21_5m": round(float(latest["EMA_21"]), 2),
        "rsi_14_5m": round(float(latest["RSI_14"]), 2),
        "atr_14_5m": atr_val,
        "atr_20_avg": atr_avg,
        "atr_expanding": bool(atr_val >= atr_avg),
        "trend_15m": trend_15m,
        "ema_9_15m": round(e9_15, 2),
        "ema_21_15m": round(e21_15, 2),
        "orb_ready": orb_ready,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_status": orb_status,
        "pdh": pdh,
        "pdl": pdl,
        "points_to_pdh": round(pdh - spot, 2),
        "points_above_pdl": round(spot - pdl, 2),
        "recent_candles": recent.to_dict(orient="records"),
    }
    return snapshot, nifty

def generate_chart_image(
    df: pd.DataFrame, pdh: float, pdl: float,
    orb_high: float, orb_low: float, orb_ready: bool, lookback: int = 60
) -> bytes:
    """Renders a 5m candlestick chart with EMA 9/21, PDH/PDL, ORB High/Low, and RSI 14."""
    plot_df = df.tail(lookback).copy()

    rsi_70 = pd.Series(70.0, index=plot_df.index)
    rsi_30 = pd.Series(30.0, index=plot_df.index)

    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.3),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.3),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.3, ylabel="RSI (14)", ylim=(10, 90)),
        mpf.make_addplot(rsi_70, panel=1, color="#d93025", linestyle="--", width=0.8),
        mpf.make_addplot(rsi_30, panel=1, color="#1e8e3e", linestyle="--", width=0.8),
    ]

    visible_min = plot_df["Low"].min()
    visible_max = plot_df["High"].max()
    margin = (visible_max - visible_min) * 0.6

    hlines_levels = []
    hlines_colors = []
    hlines_styles = []

    if (visible_min - margin) <= pdh <= (visible_max + margin):
        hlines_levels.append(pdh)
        hlines_colors.append("#0f9d58")
        hlines_styles.append("--")
    if (visible_min - margin) <= pdl <= (visible_max + margin):
        hlines_levels.append(pdl)
        hlines_colors.append("#db4437")
        hlines_styles.append("--")

    if orb_ready:
        if (visible_min - margin) <= orb_high <= (visible_max + margin):
            hlines_levels.append(orb_high)
            hlines_colors.append("#00838f")
            hlines_styles.append(":")
        if (visible_min - margin) <= orb_low <= (visible_max + margin):
            hlines_levels.append(orb_low)
            hlines_colors.append("#6a1b9a")
            hlines_styles.append(":")

    title_orb = f" | ORB: {orb_low}-{orb_high}" if orb_ready else " | ORB: Forming"
    plot_kwargs = dict(
        type="candle",
        style="yahoo",
        title=f"NIFTY 50 (5m) | PDH: {pdh} | PDL: {pdl}{title_orb}",
        ylabel="Spot Price",
        addplot=apds,
        panel_ratios=(3, 1),
        figratio=(12, 7),
        figscale=1.1,
        datetime_format="%H:%M",
        xrotation=20,
    )

    if hlines_levels:
        plot_kwargs["hlines"] = dict(
            hlines=hlines_levels,
            colors=hlines_colors,
            linestyle=hlines_styles,
            linewidths=1.2,
        )

    buf = io.BytesIO()
    plot_kwargs["savefig"] = dict(fname=buf, format="png", dpi=150, bbox_inches="tight")
    mpf.plot(plot_df, **plot_kwargs)
    buf.seek(0)
    return buf.read()

# ==========================================
# 6. ADAPTIVE 3-STRATEGY AI AGENT (GEMINI VISION)
# ==========================================
class TradeSignal(BaseModel):
    action: str = Field(description="BUY_CE, BUY_PE, or HOLD")
    strategy: str = Field(
        description="ORB_BREAKOUT, MTF_TREND_PULLBACK, PDH_PDL_REVERSAL, or NONE"
    )
    confidence: int = Field(description="Confidence score 0-100")
    market_regime: str = Field(description="TRENDING_UP, TRENDING_DOWN, RANGING, or VOLATILE")
    reasoning: str = Field(description="Concise technical justification citing the chosen strategy and chart structure")

def analyze_chart_with_ai(snapshot: dict, chart_png_bytes: bytes) -> TradeSignal:
    prompt = f"""
    You are an institutional intraday Nifty 50 options trader.
    Inspect BOTH the attached 5-minute candlestick chart image:
- Blue line = 5m EMA 9 | Orange line = 5m EMA 21
- Green dashed = PDH | Red dashed = PDL
- Teal dotted = 15m ORB High | Purple dotted = 15m ORB Low
- Lower panel = RSI 14
    AND the live numerical metrics below. Evaluate the market against THREE specific strategies
    and emit BUY_CE, BUY_PE, or HOLD (with strategy="NONE" if holding):

    STRATEGY 1: ORB_BREAKOUT (15-Min Opening Range Breakout, valid 09:30 AM - 11:30 AM IST)
- Requires orb_ready == true.
- BUY_CE: Strong bullish 5m candle closes cleanly above orb_high, Spot > ema_9_5m > ema_21_5m, RSI 14 between 55 and 72, atr_expanding == true, and NOT blocked immediately beneath PDH (points_to_pdh > 20 or already above PDH).
- BUY_PE: Strong bearish 5m candle closes cleanly below orb_low, Spot < ema_9_5m < ema_21_5m, RSI 14 between 28 and 45, atr_expanding == true, and NOT blocked immediately above PDL (points_above_pdl > 20 or already below PDL).

    STRATEGY 2: MTF_TREND_PULLBACK (Multi-Timeframe Trend Continuation, valid 10:00 AM - 02:45 PM IST)
- BUY_CE: trend_15m == "BULLISH" AND 5m ema_9_5m > ema_21_5m. Price pulls back near 5m EMA 9 or EMA 21 and prints a bullish continuation close with RSI 14 between 55 and 70 and atr_expanding == true.
- BUY_PE: trend_15m == "BEARISH" AND 5m ema_9_5m < ema_21_5m. Price rallies into 5m EMA 9 or EMA 21 and prints a bearish rejection/continuation close with RSI 14 between 30 and 45 and atr_expanding == true.

    STRATEGY 3: PDH_PDL_REVERSAL (Liquidity Sweep & Rejection Reversal at Key Levels)
- BUY_PE: Price spikes/wicks above PDH (creating a liquidity sweep) but rejects sharply with a long upper wick and closes back BELOW PDH, while RSI 14 > 65 hooks downward.
- BUY_CE: Price dips/wicks below PDL (liquidity sweep) but rejects sharply with a long lower wick and closes back ABOVE PDL, while RSI 14 < 35 hooks upward.

    GLOBAL HOLD RULES (Strict):
- Emit HOLD (strategy="NONE") if India VIX < 10.5, if price is trapped in narrow sideways chop inside the ORB with contracting ATR, or if none of the 3 strategies has a clean high-probability trigger.

    Live Market & Strategy Metrics:
    {json.dumps(snapshot, indent=2)}
    """

    contents = [
        prompt,
        types.Part.from_bytes(data=chart_png_bytes, mime_type="image/png"),
    ]

    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 4):  # Up to 3 attempts per model
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TradeSignal,
                        temperature=0.1,
                    ),
                )
                return TradeSignal.model_validate_json(response.text)
            except (ServerError, ClientError, APIError) as e:
                last_error = e
                status_code = getattr(e, "code", None)
                if status_code == 404:
                    print(f"[{model_name}] Model not available (404). Switching to next fallback model...", flush=True)
                    break
                if status_code in (429, 500, 502, 503, 504):
                    wait_secs = 2 ** attempt  # 2s, 4s, 8s
                    print(f"[{model_name}] Transient API {status_code} on attempt {attempt}/3. Retrying in {wait_secs}s...", flush=True)
                    time.sleep(wait_secs)
                    continue
                raise

    print(f"All Gemini models unavailable after retries ({last_error}). Defaulting to HOLD for this cycle.", flush=True)
    return TradeSignal(
        action="HOLD",
        strategy="NONE",
        confidence=0,
        market_regime="VOLATILE",
        reasoning="Skipped entry due to temporary Gemini API overload.",
    )

# ==========================================
# 7. MANAGE EXISTING OPEN POSITION (SELL CHECK)
# ==========================================
def evaluate_open_trade(trade: dict, snapshot: dict):
    """Evaluates an open paper trade and triggers SELL + Telegram alert on target, SL, or EOD exit."""
    current_premium = black_scholes_option_price(
        spot=snapshot["spot_price"],
        strike=trade["strike"],
        vix=snapshot["india_vix"],
        option_type=trade["opt_type"],
    )

    entry_price = trade["entry_price"]
    peak_price = max(trade["peak_price"], current_premium)
    stop_loss = trade["stop_loss"]
    target_price = trade["target_price"]
    qty = trade["qty"]

    if current_premium > trade["peak_price"]:
        if (peak_price - entry_price) / entry_price >= TRAIL_TRIGGER_PCT:
            new_sl = round(peak_price * (1 - TRAIL_STEP_PCT), 2)
            if new_sl > stop_loss:
                stop_loss = new_sl
        update_trailing_levels(trade["id"], peak_price, stop_loss)

    now_ist = datetime.now(IST)
    exit_reason = None

    if current_premium >= target_price:
        exit_reason = "TARGET PROFIT HIT 🎯"
    elif current_premium <= stop_loss:
        exit_reason = "TRAILING PROFIT LOCK 🔒" if stop_loss > entry_price else "STOP LOSS HIT 🛑"
    elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
        exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"

    if exit_reason:
        pnl = (current_premium - entry_price) * qty
        pnl_pct = ((current_premium - entry_price) / entry_price) * 100
        log_close_trade(trade["id"], current_premium, pnl, exit_reason)
        new_balance = get_virtual_balance()

        status_icon = "✅" if pnl >= 0 else "❌"
        sell_msg = (
            f"{status_icon} <b>[PAPER ORDER - SELL]</b>\n"
            f"<b>Contract:</b> {trade['symbol']} ({trade.get('strategy', 'N/A')})\n"
            f"<b>Reason:</b> {exit_reason}\n"
            f"<b>Buy Price:</b> ₹{entry_price:.2f}\n"
            f"<b>Sell Price:</b> ₹{current_premium:.2f} ({pnl_pct:+.2f}%)\n"
            f"<b>Qty:</b> {qty} | <b>Realized P&L:</b> ₹{pnl:,.2f}\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']}\n"
            f"<b>Updated Virtual Balance:</b> ₹{new_balance:,.2f}"
        )
        print(sell_msg, flush=True)
        send_telegram(sell_msg)
    else:
        unrealized_pnl = (current_premium - entry_price) * qty
        print(
            f"[{now_ist.strftime('%H:%M:%S IST')}] Holding {trade['symbol']} [{trade.get('strategy')}] | "
            f"Buy: ₹{entry_price:.2f} | LTP: ₹{current_premium:.2f} | SL: ₹{stop_loss:.2f} | "
            f"Target: ₹{target_price:.2f} | Unrealized P&L: ₹{unrealized_pnl:,.2f}",
            flush=True,
        )

# ==========================================
# 8. SINGLE CYCLE & CONTINUOUS RUNNER
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    """
    Executes one check cycle.
    Returns True if an OPEN position exists after this cycle (so the loop can poll faster).
    """
    init_db()
    now_ist = datetime.now(IST)
    print(f"\n[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Checking Nifty Paper Agent...", flush=True)

    snapshot, nifty_df = fetch_market_data()
    open_trade = get_open_trade()

    # Step 1: If a trade is already open, monitor & check SELL conditions
    if open_trade and not test_mode:
        evaluate_open_trade(open_trade, snapshot)
        return get_open_trade() is not None

    # Step 2: Check market time window (09:30 AM - 03:05 PM IST) unless --test
    if not test_mode:
        if now_ist.weekday() >= 5:
            print("Weekend detected (NSE closed).", flush=True)
            return False
        if now_ist.time() < dt_time(9, 30):
            print("Waiting for 09:30 AM IST opening range completion.", flush=True)
            return False
        if now_ist.time() >= dt_time(15, 5):
            print("Past 03:05 PM IST cutoff. No new intraday entries.", flush=True)
            return False

        # Step 3: Enforce Max 2 Trades/Day & 30-Min Post-SL Cooldown
        can_trade, guard_msg = check_daily_guardrails()
        if not can_trade:
            print(f"Trade blocked by risk guardrail: {guard_msg}", flush=True)
            return False

    # Step 4: Render 5m Chart (EMAs + PDH/PDL + ORB + RSI) & analyze 3 strategies with Gemini Vision
    balance = get_virtual_balance()
    chart_bytes = generate_chart_image(
        nifty_df,
        pdh=snapshot["pdh"],
        pdl=snapshot["pdl"],
        orb_high=snapshot["orb_high"],
        orb_low=snapshot["orb_low"],
        orb_ready=snapshot["orb_ready"],
        lookback=60,
    )
    signal = analyze_chart_with_ai(snapshot, chart_png_bytes=chart_bytes)

    print(
        f"Spot: {snapshot['spot_price']} | VIX: {snapshot['india_vix']} | "
        f"15m Trend: {snapshot['trend_15m']} | Strategy: {signal.strategy} | "
        f"Signal: {signal.action} ({signal.confidence}%)",
        flush=True,
    )

    if test_mode:
        test_msg = (
            f"🧪 <b>[TEST SCAN - NO ORDER PLACED]</b>\n"
            f"<b>Signal:</b> {signal.action} ({signal.confidence}%)\n"
            f"<b>Strategy:</b> {signal.strategy} | <b>Regime:</b> {signal.market_regime}\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']} | <b>VIX:</b> {snapshot['india_vix']}\n"
            f"<b>15m Trend:</b> {snapshot['trend_15m']} | <b>ORB:</b> {snapshot['orb_low']}–{snapshot['orb_high']}\n"
            f"<b>AI Setup:</b> {signal.reasoning}"
        )
        print(f"Test Reasoning: {signal.reasoning}", flush=True)
        send_telegram(test_msg, photo_bytes=chart_bytes)
        return get_open_trade() is not None

    if signal.action in ("BUY_CE", "BUY_PE") and signal.strategy != "NONE" and signal.confidence >= 75:
        opt_type = "CE" if signal.action == "BUY_CE" else "PE"
        atm_strike = round(snapshot["spot_price"] / 50) * 50
        symbol = f"NIFTY_{atm_strike}_{opt_type}"
        qty = LOT_SIZE * NUM_LOTS

        entry_price = black_scholes_option_price(
            spot=snapshot["spot_price"],
            strike=atm_strike,
            vix=snapshot["india_vix"],
            option_type=opt_type,
        )
        total_cost = entry_price * qty

        if total_cost > balance:
            print(f"Insufficient virtual balance (₹{balance:,.2f}) for ₹{total_cost:,.2f} order.", flush=True)
            return False

        stop_loss = round(entry_price * (1 - INITIAL_SL_PCT), 2)
        target_price = round(entry_price * (1 + TARGET_PROFIT_PCT), 2)

        log_open_trade(
            symbol=symbol,
            strike=atm_strike,
            opt_type=opt_type,
            qty=qty,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            strategy=signal.strategy,
            reasoning=signal.reasoning,
        )

        buy_msg = (
            f"🟢 <b>[PAPER ORDER - BUY PLACED]</b>\n"
            f"<b>Strategy:</b> {signal.strategy}\n"
            f"<b>Contract:</b> {symbol}\n"
            f"<b>Buy Price:</b> ₹{entry_price:.2f} | <b>Qty:</b> {qty}\n"
            f"<b>Order Value:</b> ₹{total_cost:,.2f}\n"
            f"<b>Target (+{int(TARGET_PROFIT_PCT*100)}%):</b> ₹{target_price:.2f}\n"
            f"<b>Initial SL (-{int(INITIAL_SL_PCT*100)}%):</b> ₹{stop_loss:.2f}\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']} | <b>15m Trend:</b> {snapshot['trend_15m']}\n"
            f"<b>ORB:</b> {snapshot['orb_low']}–{snapshot['orb_high']} | <b>PDH/PDL:</b> {snapshot['pdh']}/{snapshot['pdl']}\n"
            f"<b>Confidence:</b> {signal.confidence}%\n"
            f"<b>AI Setup:</b> {signal.reasoning}"
        )
        print(buy_msg, flush=True)
        send_telegram(buy_msg, photo_bytes=chart_bytes)
        return True
    else:
        print(f"HOLD ({signal.market_regime}): {signal.reasoning}", flush=True)
        return False

def run_continuous_loop():
    """Runs continuously: polls every 60s when a trade is open, every 5m on candle close when flat."""
    print(
        f"Starting Nifty Paper Trading Agent (Continuous Mode) | "
        f"Entry Scan: {ENTRY_SCAN_INTERVAL_SECS}s | Open Trade Check: {OPEN_TRADE_CHECK_SECS}s",
        flush=True,
    )
    while True:
        try:
            has_open_trade = run_single_cycle(test_mode=False)
        except KeyboardInterrupt:
            print("\nStopped by user.", flush=True)
            break
        except Exception as e:
            print(f"[ERROR] Cycle failed ({e}); will retry next interval.", flush=True)
            has_open_trade = get_open_trade() is not None

        now_ist = datetime.now(IST)
        market_open = (
            now_ist.weekday() < 5
            and dt_time(9, 15) <= now_ist.time() <= dt_time(15, 35)
        )

        if has_open_trade:
            sleep_secs = OPEN_TRADE_CHECK_SECS
        elif market_open:
            # Align sleep to the next 5-minute candle boundary (+3s buffer for Yahoo Finance bar close)
            elapsed_in_bar = (now_ist.minute % 5) * 60 + now_ist.second
            sleep_secs = max(ENTRY_SCAN_INTERVAL_SECS - elapsed_in_bar + 3, 10)
        else:
            sleep_secs = OFF_HOURS_SLEEP_SECS

        print(f"Sleeping {sleep_secs}s until next check...", flush=True)
        try:
            time.sleep(sleep_secs)
        except KeyboardInterrupt:
            print("\nStopped by user.", flush=True)
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nifty 50 Intraday Options Paper Trading Agent")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit (for cron/GitHub Actions)")
    parser.add_argument("--test", action="store_true", help="Run a diagnostic scan and send chart to Telegram")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    elif args.once:
        run_single_cycle(test_mode=False)
    else:
        run_continuous_loop()
