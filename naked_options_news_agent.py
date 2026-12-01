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

socket.setdefaulttimeout(15)

# ==========================================
# 1. CONFIGURATION & $5,000 SINGLE-LEG GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0          # $5,000 USD virtual balance
MAX_LONG_PREMIUM_USD = 1200.0      # Max $1,200 (24% of $5k) per single-leg BUY_CALL / BUY_PUT
MAX_CSP_COLLATERAL_USD = 4000.0    # Max $4,000 (80% of $5k) per single-leg SHORT_PUT (stocks <= $40)
MAX_CSP_STOCK_PRICE = 40.0
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# High-Liquidity Single-Leg Watchlist
WATCHLIST_STOCKS = [
    "AMD", "DELL", "NVDA", "TSLA", "PLTR", "AAPL", "META", "AMZN", "MSFT", "COIN",
    "INTC", "SOFI", "F", "BAC", "MARA", "RIVN", "HOOD", "SNAP", "AAL", "PFE",
]

# Single-Leg Contract Selection & Validation
MIN_DTE = 2
MAX_DTE = 16
TARGET_LONG_DELTA = 0.30           # ~0.30 Delta keeps AMD/DELL/NVDA/TSLA single-leg contracts affordable ($250-$1,100)
TARGET_SHORT_DELTA = 0.22          # ~0.22 Delta for sub-$40 Cash-Secured Puts
MAX_DELTA_DEVIATION = 0.16
MIN_OPEN_INTEREST = 5

# Profit-Locking Single-Leg Exit Guardrails
LONG_TARGET_PCT = 0.28             # +28% profit target (captures intraday single-leg swings reliably)
LONG_SL_PCT = 0.22                 # -22% hard stop-loss
BREAKEVEN_LOCK_PCT = 0.12          # Lock breakeven (0% loss) once up +12%
TRAIL_TRIGGER_PCT = 0.18           # Activate trailing profit lock once up +18%
TRAIL_STEP_PCT = 0.06              # Lock profit 6% below peak

SHORT_TARGET_DECAY_PCT = 0.50      # Close SHORT_PUT once 50% of credit decays
SHORT_SL_MULT = 2.00

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 15
MIN_SETUP_QUALITY_GATE = 65
DB_PATH = "single_leg_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ==========================================
# 2. TELEGRAM & YFINANCE HELPERS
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
    return float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)

def send_telegram(msg: str, photo_bytes: bytes = None):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg, flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
    if photo_bytes:
        try:
            resp = requests.post(
                f"{base_url}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": msg[:1020], "parse_mode": "HTML"},
                files={"photo": ("single_leg_chart.png", photo_bytes, "image/png")},
                timeout=15,
            )
            resp.raise_for_status()
            if len(msg) > 1020:
                send_telegram(msg, photo_bytes=None)
            return
        except Exception as e:
            print(f"sendPhoto fallback ({e})", flush=True)

    for chunk in [msg[i:i + 3900] for i in range(0, len(msg), 3900)]:
        try:
            requests.post(
                f"{base_url}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=12,
            ).raise_for_status()
        except Exception as e:
            print(f"sendMessage failed: {e}", flush=True)

# ==========================================
# 3. SQLITE VIRTUAL LEDGER ($5,000 ACCOUNT)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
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
    realized = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'").fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_locked_capital() -> float:
    conn = sqlite3.connect(DB_PATH)
    locked = conn.execute("SELECT COALESCE(SUM(capital_required_usd), 0) FROM trades WHERE status = 'OPEN'").fetchone()[0]
    conn.close()
    return round(float(locked), 2)

def get_empirical_win_stats() -> tuple[int, int, float]:
    conn = sqlite3.connect(DB_PATH)
    total, wins = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0) FROM trades WHERE status = 'CLOSED'"
    ).fetchone()
    conn.close()
    win_rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    return int(wins), int(total), win_rate

def get_open_trades() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC").fetchall()]
    conn.close()
    return rows

def check_daily_guardrails(ticker: str) -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    if c.execute("SELECT COUNT(*) FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",)).fetchone()[0] >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily cap ({MAX_TRADES_PER_DAY}) reached"

    if c.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN' AND ticker = ?", (ticker,)).fetchone()[0] > 0:
        conn.close()
        return False, f"Already open on {ticker}"

    last = c.execute(
        "SELECT exit_timestamp, pnl_usd FROM trades WHERE status = 'CLOSED' AND timestamp LIKE ? ORDER BY id DESC LIMIT 1",
        (f"{today_prefix}%",),
    ).fetchone()
    conn.close()

    if last and last["exit_timestamp"] and (last["pnl_usd"] or 0) < 0:
        last_dt = datetime.strptime(last["exit_timestamp"].replace(" EST", "").replace(" EDT", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=EST)
        elapsed = (datetime.now(EST) - last_dt).total_seconds() / 60.0
        if elapsed < POST_SL_COOLDOWN_MINS:
            return False, f"Cooldown ({int(POST_SL_COOLDOWN_MINS - elapsed)}m left)"

    return True, "OK"

# ==========================================
# 4. TECHNICAL INDICATORS & TREND SCANNER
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

def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    return dx.ewm(alpha=1 / period, adjust=False).mean()

def fetch_stock_snapshot(ticker: str, vix_val: float) -> tuple[dict, pd.DataFrame]:
    tk = yf.Ticker(ticker)
    df = tk.history(period="5d", interval="5m")
    if df is None or df.empty:
        df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if df is None or df.empty:
        raise ValueError(f"No 5m data for {ticker}")

    df = flatten_yf_df(df)
    df.index = df.index.tz_localize("UTC").tz_convert(EST) if df.index.tz is None else df.index.tz_convert(EST)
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
    df["ADX_14"] = compute_adx(df, period=14)

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "MACD", "ADX_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    vwap_val = round(float(latest["VWAP"]), 2)
    day_chg_pct = round(((spot - pdc) / pdc) * 100.0, 2)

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
    }
    return snapshot, df

def pre_rank_trending_stocks(tickers: list[str], vix_val: float, test_mode: bool = False) -> list[tuple[dict, pd.DataFrame, float]]:
    ranked = []
    for sym in dict.fromkeys(tickers):
        if not test_mode:
            ok, _ = check_daily_guardrails(sym)
            if not ok:
                continue
        try:
            snap, df = fetch_stock_snapshot(sym, vix_val)
            spot = snap["spot_price"]
            chg = snap["day_change_pct"]
            adx = snap["adx_14"]
            bull_2of3 = sum([spot > snap["vwap"], snap["ema_9"] > snap["ema_21"], snap["supertrend"] == "BULLISH"]) >= 2
            bear_2of3 = sum([spot < snap["vwap"], snap["ema_9"] < snap["ema_21"], snap["supertrend"] == "BEARISH"]) >= 2

            score = abs(chg) * 4.5 + max(0.0, adx - 12.0)
            if bull_2of3 or bear_2of3:
                score += 18.0
            if spot <= MAX_CSP_STOCK_PRICE:
                score += 6.0

            ranked.append((score, snap, df))
        except Exception as e:
            print(f"[PRE-SCAN SKIP] {sym}: {e}", flush=True)
            continue

    ranked.sort(key=lambda x: x[0], reverse=True)
    return [(snap, df, round(score, 1)) for score, snap, df in ranked[:6]]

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
        mpf.make_addplot(plot_df["MACD_HIST"], type="bar", panel=2, color=hist_colors, alpha=0.5, ylabel="MACD"),
        mpf.make_addplot(plot_df["ADX_14"], panel=3, color="#212121", width=1.3, ylabel="ADX"),
    ]
    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snapshot['ticker']} ({snapshot['day_change_pct']:+.1f}%) | Spot: ${snapshot['spot_price']} | ADX: {snapshot['adx_14']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(11, 7.5), datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. STEP 1: CHECK TREND WITH AI (2-OF-3 CONFIRMATION)
# ==========================================
class AITrendCheck(BaseModel):
    trend_regime: str = Field(description="UPTREND, DOWNTREND, CSP_SUPPORT, or NO_TRADE")
    recommended_single_leg: str = Field(description="BUY_CALL, BUY_PUT, SHORT_PUT, or HOLD")
    setup_quality: int = Field(description="Technical trend quality score 0-100")
    thesis: str = Field(description="Concise rationale")

def rule_based_trend_signal(snapshot: dict, note: str = "") -> AITrendCheck:
    spot, vwap = snapshot["spot_price"], snapshot["vwap"]
    e9, e21 = snapshot["ema_9"], snapshot["ema_21"]
    st = snapshot["supertrend"]
    adx, rsi = snapshot["adx_14"], snapshot["rsi_14"]
    chg = snapshot["day_change_pct"]

    bull_votes = sum([spot > vwap, e9 > e21, st == "BULLISH"])
    bear_votes = sum([spot < vwap, e9 < e21, st == "BEARISH"])

    if bull_votes >= 2 and rsi <= 78 and (adx >= 16 or chg >= 1.2):
        qual = min(int(68 + bull_votes * 4 + abs(chg) * 2), 92)
        return AITrendCheck(
            trend_regime="UPTREND",
            recommended_single_leg="BUY_CALL",
            setup_quality=qual,
            thesis=f"Bullish 2-of-3 trend ({bull_votes}/3: Spot vs VWAP, EMA9>21, ST {st}, {chg:+.1f}%). {note}".strip(),
        )
    if bear_votes >= 2 and rsi >= 22 and (adx >= 16 or chg <= -1.2):
        qual = min(int(68 + bear_votes * 4 + abs(chg) * 2), 92)
        return AITrendCheck(
            trend_regime="DOWNTREND",
            recommended_single_leg="BUY_PUT",
            setup_quality=qual,
            thesis=f"Bearish 2-of-3 trend ({bear_votes}/3: Spot vs VWAP, EMA9<21, ST {st}, {chg:+.1f}%). {note}".strip(),
        )
    if snapshot["eligible_for_short_put_csp"] and spot >= snapshot["pdl"]:
        return AITrendCheck(
            trend_regime="CSP_SUPPORT",
            recommended_single_leg="SHORT_PUT",
            setup_quality=70,
            thesis=f"Sub-$40 Cash-Secured Put support above PDL (${snapshot['pdl']}). {note}".strip(),
        )
    return AITrendCheck(
        trend_regime="NO_TRADE",
        recommended_single_leg="HOLD",
        setup_quality=50,
        thesis=f"Choppy range (ADX {adx}, RSI {rsi}). {note}".strip(),
    )

def check_stock_trend_with_ai(snapshot: dict, chart_bytes: bytes) -> AITrendCheck:
    quant_signal = rule_based_trend_signal(snapshot)
    if not client:
        return quant_signal

    short_put_rule = (
        "- SHORT_PUT: Allowed because spot <= $40 (Cash-Secured Put <= $4,000).\n"
        if snapshot["eligible_for_short_put_csp"]
        else "- Do NOT output SHORT_PUT because spot > $40.\n"
    )

    prompt = f"""
    You are a single-leg stock options trend trader managing a $5,000 account.
    Evaluate the 4-panel chart and metrics. Require 2-of-3 alignment (Spot vs VWAP, EMA 9 vs 21, Supertrend) — do NOT require perfection:
    - BUY_CALL: Bullish trend or VWAP reclaim (Spot > VWAP and EMA 9 > EMA 21 or Supertrend BULLISH, RSI <= 78).
    - BUY_PUT: Bearish trend or VWAP breakdown (Spot < VWAP and EMA 9 < EMA 21 or Supertrend BEARISH, RSI >= 22).
    {short_put_rule}
    - HOLD: Only if indicators are completely flat/conflicting.

    Live Snapshot:
    {json.dumps(snapshot, indent=2)}
    """

    for model_name in FALLBACK_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")],
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=AITrendCheck, temperature=0.1),
            )
            res = AITrendCheck.model_validate_json(resp.text)
            if res.recommended_single_leg == "SHORT_PUT" and not snapshot["eligible_for_short_put_csp"]:
                res.recommended_single_leg = "HOLD"
            # If AI says HOLD despite a strong >= 2.5% intraday trend move, honor the quantitative trend signal
            if res.recommended_single_leg == "HOLD" and quant_signal.recommended_single_leg != "HOLD" and abs(snapshot["day_change_pct"]) >= 2.5:
                return quant_signal
            return res
        except Exception as e:
            print(f"[AI fallback {model_name}]: {e}", flush=True)
            continue

    return rule_based_trend_signal(snapshot, "(Quant fallback)")

# ==========================================
# 6. STEP 2 & 3: SINGLE-LEG PLAN & SMART QUOTE VALIDATION
# ==========================================
def compute_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str, is_short: bool) -> dict:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.18)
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
    return {"delta": round(float(mult * delta), 3), "gamma": round(float(mult * gamma), 4), "theta": round(float(mult * theta), 3)}

def calculate_breakeven_pop(spot: float, breakeven: float, dte: int, iv_pct: float, action: str) -> float:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.18)
    d2 = (np.log(spot / breakeven) + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    prob = norm.cdf(d2) if action in ("BUY_CALL", "SHORT_PUT") else norm.cdf(-d2)
    return round(float(prob * 100.0), 1)

def resolve_option_price(row: pd.Series) -> tuple[float, float, float]:
    """Resolves executable option price even when Yahoo Finance returns 0.00 bid/ask."""
    bid = float(row["bid"]) if pd.notna(row.get("bid")) and float(row["bid"]) > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row.get("ask")) and float(row["ask"]) > 0 else 0.0
    last = float(row["lastPrice"]) if pd.notna(row.get("lastPrice")) and float(row["lastPrice"]) > 0 else 0.0

    if bid > 0.03 and ask > bid:
        return round(bid, 2), round(ask, 2), round((bid + ask) / 2.0, 2)
    if last > 0.05:
        return round(last * 0.96, 2), round(last * 1.04, 2), round(last, 2)
    raise ValueError("No valid bid/ask or lastPrice quote")

def plan_and_validate_single_leg(ticker: str, spot: float, action: str, vix_val: float) -> dict:
    tk = yf.Ticker(ticker)
    expirations = list(tk.options or ())
    if not expirations:
        raise ValueError(f"No options chain for {ticker}")

    today_est = datetime.now(EST).date()
    valid_exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today_est).days) for e in expirations]
    valid_exps = [(e, d) for e, d in valid_exps if MIN_DTE <= d <= MAX_DTE]
    if not valid_exps:
        raise ValueError(f"No expiry in {MIN_DTE}-{MAX_DTE} DTE")

    chosen_exp, chosen_dte = min(valid_exps, key=lambda x: abs(x[1] - 5))
    fallback_iv = max(vix_val * 1.8, 35.0)

    is_short = action == "SHORT_PUT"
    opt_type = "CALL" if action == "BUY_CALL" else "PUT"
    side = "SELL" if is_short else "BUY"

    if is_short and spot > MAX_CSP_STOCK_PRICE:
        raise ValueError(f"{ticker} (${spot}) > ${MAX_CSP_STOCK_PRICE} CSP cap")

    chain = tk.option_chain(chosen_exp)
    df = chain.calls.copy() if opt_type == "CALL" else chain.puts.copy()

    # Keep rows that have EITHER valid bid/ask OR valid lastPrice (handles Yahoo 0-bid bug)
    df["est_price"] = np.where(
        (df["bid"].fillna(0) > 0.03) & (df["ask"].fillna(0) > df["bid"].fillna(0)),
        (df["bid"] + df["ask"]) / 2.0,
        df["lastPrice"].fillna(0),
    )
    candidates = df[(df["est_price"] > 0.10) & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)].copy()
    if candidates.empty:
        candidates = df[df["est_price"] > 0.10].copy()

    if is_short:
        candidates = candidates[candidates["strike"] < spot * 0.99]
    else:
        candidates = candidates[candidates["est_price"] * CONTRACT_MULTIPLIER <= MAX_LONG_PREMIUM_USD]

    if candidates.empty:
        raise ValueError(f"No single-leg {opt_type} under ${MAX_LONG_PREMIUM_USD:.0f} for {ticker} ({chosen_exp})")

    target_delta = TARGET_SHORT_DELTA if is_short else TARGET_LONG_DELTA
    best_row, best_diff = None, 999.0
    for _, r in candidates.iterrows():
        iv_raw = r.get("impliedVolatility")
        iv = float(iv_raw) * 100.0 if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else fallback_iv
        g = compute_greeks(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=is_short)
        diff = abs(abs(g["delta"]) - target_delta)
        if diff <= MAX_DELTA_DEVIATION and diff < best_diff:
            best_diff, best_row = diff, r

    if best_row is None:
        raise ValueError(f"No {opt_type} within {target_delta:.2f} ± {MAX_DELTA_DEVIATION:.2f} Delta")

    bid, ask, mid = resolve_option_price(best_row)
    iv_raw = best_row.get("impliedVolatility")
    iv_pct = round(float(iv_raw) * 100.0, 1) if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else round(fallback_iv, 1)
    strike = float(best_row["strike"])
    greeks = compute_greeks(spot, strike, chosen_dte, iv_pct, opt_type, is_short=is_short)

    if is_short:
        cap_req = round(strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_CSP_COLLATERAL_USD:
            raise ValueError(f"Collateral ${cap_req:,.2f} > ${MAX_CSP_COLLATERAL_USD:,.2f}")
        breakeven = round(strike - mid, 2)
        target_price = round(max(mid * (1.0 - SHORT_TARGET_DECAY_PCT), 0.03), 2)
        stop_loss = round(mid * SHORT_SL_MULT, 2)
    else:
        cap_req = round(mid * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_LONG_PREMIUM_USD:
            raise ValueError(f"Cost ${cap_req:,.2f} > ${MAX_LONG_PREMIUM_USD:,.2f}")
        breakeven = round(strike + mid, 2) if opt_type == "CALL" else round(strike - mid, 2)
        target_price = round(mid * (1.0 + LONG_TARGET_PCT), 2)
        stop_loss = round(mid * (1.0 - LONG_SL_PCT), 2)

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
        "model_pop_pct": calculate_breakeven_pop(spot, breakeven, chosen_dte, iv_pct, action),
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
    _, _, mid = resolve_option_price(row)
    return mid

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
            elif not preexit_sent and (entry - curr_val) / max(entry - target, 0.01) >= 0.80:
                preexit_reason = "Approaching 80%+ of Profit Target"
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
                exit_reason = "+28% TREND TARGET HIT 🎯"
            elif curr_val <= stop_loss:
                exit_reason = "TRAILING PROFIT LOCK 🔒" if stop_loss > entry else ("BREAKEVEN EXIT 🛡️" if stop_loss == entry else "STOP LOSS HIT (-22%) 🛑")
            elif not preexit_sent and (curr_val - entry) / max(target - entry, 0.01) >= 0.80:
                preexit_reason = "Approaching 80%+ of +28% Target"

        if preexit_reason and not exit_reason and not preexit_sent:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET preexit_alerted = 1 WHERE id = ?", (tr["id"],))
            conn.commit()
            conn.close()
            send_telegram(
                f"⚠️ <b>[STAGE 3: SINGLE-LEG PRE-EXIT WARNING — ID #{tr['id']}]</b>\n"
                f"<b>Alert:</b> {esc(preexit_reason)}\n"
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['side'])} {esc(tr['opt_type'])})\n"
                f"<b>Entry:</b> ${entry:.2f} | <b>Live Mid:</b> <b>${curr_val:.2f}</b> | <b>P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.1f}%)</b>"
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
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['action'])})\n"
                f"<b>Exit Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Entry:</b> ${entry:.2f} | <b>Exit:</b> <b>${curr_val:.2f}</b> | <b>P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.1f}%)</b>\n"
                f"<b>Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed}) | <b>Balance:</b> <b>${bal:,.2f}</b>"
            )

# ==========================================
# 8. COMPLETE 4-STEP PIPELINE EXECUTION
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Single-Leg Trend Workflow (test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5 or now_est.time() < dt_time(9, 40) or now_est.time() >= dt_time(15, 50):
            return False

    vix_val = safe_last_float(yf.download("^VIX", period="2d", interval="15m", progress=False), default=15.0)
    candidates = pre_rank_trending_stocks(WATCHLIST_STOCKS, vix_val, test_mode=test_mode)

    scan_summary = []
    for snapshot, df, _ in candidates:
        ticker = snapshot["ticker"]
        try:
            chart_bytes = render_chart(df, snapshot)
            ai_trend = check_stock_trend_with_ai(snapshot, chart_bytes)
            print(f"[STEP 1] {ticker} (${snapshot['spot_price']}, {snapshot['day_change_pct']:+.1f}%) -> {ai_trend.recommended_single_leg} ({ai_trend.setup_quality}%)", flush=True)

            status_note = f"{ai_trend.trend_regime} -> {ai_trend.recommended_single_leg}"
            if ai_trend.recommended_single_leg != "HOLD" and ai_trend.setup_quality >= MIN_SETUP_QUALITY_GATE:
                try:
                    plan = plan_and_validate_single_leg(ticker, snapshot["spot_price"], ai_trend.recommended_single_leg, vix_val)
                except Exception as val_err:
                    status_note = f"{ai_trend.recommended_single_leg} ({val_err})"
                    scan_summary.append({"ticker": ticker, "spot": snapshot["spot_price"], "chg": snapshot["day_change_pct"], "status": status_note, "quality": ai_trend.setup_quality})
                    continue

                g = plan["greeks"]
                price_lbl = "Credit Collected" if plan["side"] == "SELL" else "Debit Paid"
                pre_msg = (
                    f"⏳ <b>[STAGE 1: SINGLE-LEG PLAN — {esc(ticker)} ({snapshot['day_change_pct']:+.1f}%)]</b>\n"
                    f"<b>Trend:</b> {esc(ai_trend.trend_regime)} | <b>Quality:</b> <b>{ai_trend.setup_quality}%</b>\n"
                    f"<b>Contract:</b> <b>{esc(plan['side'])} 1x {esc(plan['contract_symbol'])}</b> (${plan['strike']:.2f} {esc(plan['opt_type'])}, {plan['dte']} DTE)\n"
                    f"<b>Entry Mid:</b> <b>${plan['entry_price']:.2f}</b> | <b>Target (+28%):</b> ${plan['target_price']:.2f} | <b>Stop (-22%):</b> ${plan['stop_loss']:.2f}\n"
                    f"<b>Capital:</b> ${plan['capital_required_usd']:,.2f} | <b>Greeks:</b> Δ {g['delta']:+.3f}, Θ {g['theta']:+.3f}/d\n"
                    f"<b>Thesis:</b> {esc(ai_trend.thesis)}"
                )
                print(pre_msg, flush=True)
                send_telegram(pre_msg, photo_bytes=chart_bytes)

                if test_mode:
                    return False

                free_balance = round(get_virtual_balance() - get_locked_capital(), 2)
                if plan["capital_required_usd"] > free_balance:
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

                send_telegram(
                    f"🟢 <b>[STAGE 2: SINGLE-LEG OPENED — ID #{trade_id}]</b>\n"
                    f"<b>Contract:</b> <code>{esc(plan['contract_symbol'])}</code> ({esc(plan['side'])} {esc(plan['opt_type'])})\n"
                    f"<b>Fill ({price_lbl}):</b> <b>${plan['entry_price']:.2f}</b> | <b>Target:</b> ${plan['target_price']:.2f} | <b>Stop:</b> ${plan['stop_loss']:.2f} (+12% BE Lock)"
                )
                break

            scan_summary.append({"ticker": ticker, "spot": snapshot["spot_price"], "chg": snapshot["day_change_pct"], "status": status_note, "quality": ai_trend.setup_quality})
        except Exception as e:
            print(f"[{ticker}] Error: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    if test_mode or (now_est.minute % 30) < 5:
        wins, total_closed, emp_win_rate = get_empirical_win_stats()
        lines = [f"  • <b>{r['ticker']}</b> (${r['spot']}, {r['chg']:+.1f}%) — <b>{r['quality']}%</b> [{esc(r['status'])}]" for r in scan_summary]
        send_telegram(
            f"📡 <b>[SINGLE-LEG SCANNER REPORT ({elapsed}s)]</b>\n"
            f"<b>Win Rate:</b> <b>{emp_win_rate}%</b> ({wins}/{total_closed}) | <b>Free Cash:</b> ${get_virtual_balance() - get_locked_capital():,.2f}\n"
            + ("\n".join(lines) if lines else "• No tickers returned data.")
        )
    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    while True:
        try:
            if not run_single_cycle(test_mode=False):
                break
        except Exception as e:
            print(f"[ERROR] {e}", flush=True)
        has_open = len(get_open_trades()) > 0
        now_est = datetime.now(EST)
        sleep_secs = OPEN_TRADE_POLL_SECS if has_open else max(ENTRY_SCAN_BAR_SECS - ((now_est.minute % 5) * 60 + now_est.second) + 3, 15)
        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-Leg Stock Options Trend Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--burst-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
