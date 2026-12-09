import io
import os
import json
import math
import time
import sqlite3
import argparse
from pathlib import Path
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from scipy.stats import norm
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
LOT_SIZE = 65
NUM_LOTS = 1
RISK_FREE_RATE = 0.065

# Debit risk/reward parameters
DEBIT_TARGET_PCT = 0.30
DEBIT_SL_PCT = 0.14
TRAIL_TRIGGER_PCT = 0.12
TRAIL_LOCK_RATIO = 0.65

# Credit risk/reward parameters (risk-anchored)
CREDIT_TARGET_DECAY_PCT = 0.45
CREDIT_MAX_LOSS_PCT_OF_RISK = 0.25  # Stop out if unrealized loss hits 25% of max spread risk
CREDIT_TRAIL_TRIGGER_PCT = 0.35     # Lock profit only after 35% premium decay

# Regime & Extension Guardrails
MIN_DIRECTIONAL_ADX = 20.0
MAX_RANGE_ADX = 24.5
MAX_VWAP_ATR_STRETCH = 1.50
MAX_EMA21_ATR_STRETCH = 1.65

POST_SL_COOLDOWN_MINS = 30
MIN_BASE_CONFIDENCE = 66

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# ==========================================
# 2. SCHEMA & TELEGRAM HELPER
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
    chart_pattern_read: str = Field(description="Concise technical and visual chart summary")
    reasoning: str = Field(description="Concise rationale for selected structure")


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
                files={"photo": ("nifty_multileg_chart.png", photo_bytes, "image/png")},
                timeout=15,
            )
            resp.raise_for_status()
            return
        except Exception as e:
            print(f"sendPhoto fallback ({e}); sending text.", flush=True)

    try:
        resp = requests.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg[:4090],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=12,
        )
        resp.raise_for_status()
    except Exception as e:
        print(f"sendMessage failed: {e}", flush=True)


# ==========================================
# 3. SQLITE LEDGER & ADAPTATION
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
        realized = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'CLOSED'"
        ).fetchone()[0]
    return round(STARTING_CAPITAL + float(realized or 0.0), 2)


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
        "credit_risk_sl_pct": round(max(0.18, CREDIT_MAX_LOSS_PCT_OF_RISK - (0.04 if vix >= 18.0 else 0.0)), 3),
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
    return max(62, min(88, int(min_conf)))


def check_daily_guardrails() -> tuple[bool, str]:
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        # Filter by exit_timestamp so any stop-loss closed today triggers cooldown
        last_closed = conn.execute("""
            SELECT exit_timestamp, exit_reason, pnl
            FROM trades
            WHERE status = 'CLOSED' AND exit_timestamp LIKE ?
            ORDER BY exit_timestamp DESC, id DESC LIMIT 1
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
                rem = int(math.ceil(POST_SL_COOLDOWN_MINS - elapsed_mins))
                return False, f"Post-SL cooldown active ({rem}m left)."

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
# 4. BLACK-SCHOLES & MULTI-LEG PRICER
# ==========================================
def get_days_to_weekly_expiry() -> float:
    now = datetime.now(IST)
    # Nifty 50 weekly options expire every Tuesday
    days_ahead = (1 - now.weekday()) % 7
    if days_ahead == 0 and (now.hour > 15 or (now.hour == 15 and now.minute >= 30)):
        days_ahead = 7
    expiry = (now + timedelta(days=days_ahead)).replace(hour=15, minute=30, second=0, microsecond=0)
    secs_left = max((expiry - now).total_seconds(), 300.0)
    return secs_left / (365.0 * 24.0 * 3600.0)


def get_live_nifty_spot(fallback_price: float) -> float:
    """Fetch latest live/intraday spot price from yfinance fast_info, falling back cleanly."""
    try:
        ticker = yf.Ticker("^NSEI")
        fi = getattr(ticker, "fast_info", None)
        for attr in ("last_price", "regularMarketPrice", "previous_close"):
            val = getattr(fi, attr, None) if fi is not None else None
            if val is not None and not pd.isna(val) and float(val) > 1000.0:
                return round(float(val), 2)
    except Exception:
        pass
    return round(float(fallback_price), 2)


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


def compute_spread_width_pts(legs: list[dict]) -> float:
    ce_strikes = [l["strike"] for l in legs if l["opt_type"] == "CE"]
    pe_strikes = [l["strike"] for l in legs if l["opt_type"] == "PE"]
    ce_width = (max(ce_strikes) - min(ce_strikes)) if len(ce_strikes) >= 2 else 0.0
    pe_width = (max(pe_strikes) - min(pe_strikes)) if len(pe_strikes) >= 2 else 0.0
    widths = [w for w in (ce_width, pe_width) if w > 0]
    return max(widths) if widths else 200.0


def price_multi_leg_structure(spot: float, vix: float, legs: list[dict], is_credit: bool) -> float:
    net_long_minus_short = 0.0
    for leg in legs:
        prem = black_scholes_option_price(spot, leg["strike"], vix, leg["opt_type"])
        if leg["side"] == "BUY":
            net_long_minus_short += prem
        else:
            net_long_minus_short -= prem

    if is_credit:
        # Net credit received when entering (positive), or cost-to-close if adverse
        return round(max(-net_long_minus_short, 0.5), 2)
    return round(max(net_long_minus_short, 0.5), 2)


# ==========================================
# 5. INDICATORS, VWAP & CHART GENERATOR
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


def compute_session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    eff_vol = np.where(vol > 0, vol, (df["High"] - df["Low"]).clip(lower=1.0))
    eff_vol_series = pd.Series(eff_vol, index=df.index)
    pv = tp * eff_vol_series
    cum_pv = pv.groupby(df["trade_date"]).cumsum()
    cum_vol = eff_vol_series.groupby(df["trade_date"]).cumsum()
    return cum_pv / cum_vol.replace(0, np.nan)


def classify_candle_pattern(row: pd.Series, prev_row: pd.Series) -> dict:
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    po, pc = float(prev_row["Open"]), float(prev_row["Close"])

    total_range = max(h - l, 0.05)
    body = abs(c - o)
    body_pct = round((body / total_range) * 100, 1)
    is_green = c >= o

    pattern = "STANDARD_CANDLE"
    if body_pct <= 15:
        pattern = "DOJI_INDECISION"
    elif ((min(o, c) - l) / total_range) >= 0.55 and body_pct <= 30:
        pattern = "BULLISH_HAMMER_REJECTION"
    elif ((h - max(o, c)) / total_range) >= 0.55 and body_pct <= 30:
        pattern = "BEARISH_SHOOTING_STAR_REJECTION"
    elif is_green and pc < po and c > po and o <= pc:
        pattern = "BULLISH_ENGULFING"
    elif not is_green and pc > po and c < po and o >= pc:
        pattern = "BEARISH_ENGULFING"

    return {"pattern": pattern, "direction": "GREEN" if is_green else "RED", "body_pct": body_pct}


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
    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in nifty.columns]
    nifty = nifty[keep_cols].dropna(subset=["Open", "High", "Low", "Close"])

    bar_close_spot = round(float(nifty["Close"].iloc[-1]), 2)
    live_spot = get_live_nifty_spot(bar_close_spot)

    now_ist = datetime.now(IST)
    last_bar_start = nifty.index[-1]
    if last_bar_start <= now_ist < (last_bar_start + timedelta(minutes=5)) and len(nifty) > 60:
        confirmed_nifty = nifty.iloc[:-1].copy()
    else:
        confirmed_nifty = nifty.copy()

    confirmed_nifty["trade_date"] = confirmed_nifty.index.date
    unique_dates = sorted(confirmed_nifty["trade_date"].unique())
    latest_date = unique_dates[-1]

    if len(unique_dates) >= 2:
        prev_day_df = confirmed_nifty[confirmed_nifty["trade_date"] == unique_dates[-2]]
        pdh = round(float(prev_day_df["High"].max()), 2)
        pdl = round(float(prev_day_df["Low"].min()), 2)
        pdc = round(float(prev_day_df["Close"].iloc[-1]), 2)
    else:
        pdh = round(float(confirmed_nifty["High"].max()), 2)
        pdl = round(float(confirmed_nifty["Low"].min()), 2)
        pdc = round(float(confirmed_nifty["Close"].iloc[0]), 2)

    today_df = confirmed_nifty[confirmed_nifty["trade_date"] == latest_date]
    day_high = round(float(today_df["High"].max()), 2) if not today_df.empty else pdh
    day_low = round(float(today_df["Low"].min()), 2) if not today_df.empty else pdl
    today_open = round(float(today_df["Open"].iloc[0]), 2) if not today_df.empty else pdc
    opening_gap_pts = round(today_open - pdc, 2)

    orb_window = today_df[(today_df.index.time >= dt_time(9, 15)) & (today_df.index.time < dt_time(9, 30))]
    orb_ready = len(orb_window) >= 3
    orb_high = round(float(orb_window["High"].max()), 2) if orb_ready else day_high
    orb_low = round(float(orb_window["Low"].min()), 2) if orb_ready else day_low

    confirmed_nifty["VWAP"] = compute_session_vwap(confirmed_nifty)
    confirmed_nifty["EMA_9"] = confirmed_nifty["Close"].ewm(span=9, adjust=False).mean()
    confirmed_nifty["EMA_21"] = confirmed_nifty["Close"].ewm(span=21, adjust=False).mean()
    confirmed_nifty["EMA_50"] = confirmed_nifty["Close"].ewm(span=50, adjust=False).mean()

    confirmed_nifty["BB_MID"] = confirmed_nifty["Close"].rolling(window=20).mean()
    bb_std = confirmed_nifty["Close"].rolling(window=20).std()
    confirmed_nifty["BB_UPPER"] = confirmed_nifty["BB_MID"] + (2.0 * bb_std)
    confirmed_nifty["BB_LOWER"] = confirmed_nifty["BB_MID"] - (2.0 * bb_std)
    confirmed_nifty["BB_WIDTH_PCT"] = ((confirmed_nifty["BB_UPPER"] - confirmed_nifty["BB_LOWER"]) / confirmed_nifty["BB_MID"].replace(0, np.nan)) * 100

    confirmed_nifty["SUPERTREND"], confirmed_nifty["ST_DIR"] = compute_supertrend(confirmed_nifty, period=10, multiplier=3.0)

    delta = confirmed_nifty["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    confirmed_nifty["RSI_14"] = (100 - (100 / (1 + (gain / loss.replace(0, np.nan))))).fillna(50.0)

    ema_12 = confirmed_nifty["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = confirmed_nifty["Close"].ewm(span=26, adjust=False).mean()
    confirmed_nifty["MACD"] = ema_12 - ema_26
    confirmed_nifty["MACD_SIGNAL"] = confirmed_nifty["MACD"].ewm(span=9, adjust=False).mean()
    confirmed_nifty["MACD_HIST"] = confirmed_nifty["MACD"] - confirmed_nifty["MACD_SIGNAL"]

    prev_close = confirmed_nifty["Close"].shift(1)
    tr = pd.concat([
        (confirmed_nifty["High"] - confirmed_nifty["Low"]),
        (confirmed_nifty["High"] - prev_close).abs(),
        (confirmed_nifty["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    confirmed_nifty["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    confirmed_nifty["ATR_SMA_20"] = confirmed_nifty["ATR_14"].rolling(window=20).mean()
    confirmed_nifty["ADX_14"], confirmed_nifty["PLUS_DI"], confirmed_nifty["MINUS_DI"] = compute_adx(confirmed_nifty, period=14)

    df_15m = confirmed_nifty[["Open", "High", "Low", "Close"]].resample("15min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()
    last_15m_start = df_15m.index[-1]
    if last_15m_start <= now_ist < (last_15m_start + timedelta(minutes=15)) and len(df_15m) > 1:
        df_15m = df_15m.iloc[:-1]

    df_15m["EMA_9_15M"] = df_15m["Close"].ewm(span=9, adjust=False).mean()
    df_15m["EMA_21_15M"] = df_15m["Close"].ewm(span=21, adjust=False).mean()

    latest_15m = df_15m.iloc[-1]
    c15 = float(latest_15m["Close"])
    e9_15 = float(latest_15m["EMA_9_15M"])
    e21_15 = float(latest_15m["EMA_21_15M"])
    trend_15m = "BULLISH" if c15 > e9_15 > e21_15 else ("BEARISH" if c15 < e9_15 < e21_15 else "NEUTRAL_OR_CHOPPY")

    confirmed_nifty = confirmed_nifty.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "ATR_14", "MACD", "BB_UPPER", "ADX_14", "VWAP"])
    latest, prev = confirmed_nifty.iloc[-1], confirmed_nifty.iloc[-2]
    confirmed_close = round(float(latest["Close"]), 2)
    atr_val = round(float(latest["ATR_14"]), 2)
    atr_avg = round(float(latest["ATR_SMA_20"]), 2) if pd.notna(latest["ATR_SMA_20"]) else atr_val

    vwap_val = round(float(latest["VWAP"]), 2)
    ema21_val = round(float(latest["EMA_21"]), 2)
    vwap_dist_pts = round(live_spot - vwap_val, 2)
    vwap_atr_stretch = round(abs(vwap_dist_pts) / max(atr_val, 1.0), 2)
    ema21_atr_stretch = round(abs(live_spot - ema21_val) / max(atr_val, 1.0), 2)
    is_overextended = bool(
        vwap_atr_stretch > MAX_VWAP_ATR_STRETCH or ema21_atr_stretch > MAX_EMA21_ATR_STRETCH
    )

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
    bb_width_avg = round(float(confirmed_nifty["BB_WIDTH_PCT"].tail(20).mean()), 3)
    if bb_width_now < (bb_width_avg * 0.80):
        bb_state = "TIGHT_SQUEEZE"
    elif bb_width_now > bb_width_prev and (confirmed_close > float(latest["BB_UPPER"]) or confirmed_close < float(latest["BB_LOWER"])):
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
    rsi_div = detect_rsi_divergence(confirmed_nifty, lookback=12)

    if not orb_ready:
        orb_status = "FORMING_WAIT_UNTIL_0930"
    elif live_spot > orb_high:
        orb_status = "BULLISH_BREAKOUT_ABOVE_ORB_HIGH"
    elif live_spot < orb_low:
        orb_status = "BEARISH_BREAKDOWN_BELOW_ORB_LOW"
    else:
        orb_status = "INSIDE_OPENING_RANGE"

    recent = confirmed_nifty.tail(8)[["Open", "High", "Low", "Close", "VWAP", "EMA_9", "EMA_21", "RSI_14", "MACD_HIST", "ADX_14"]].round(2)

    snapshot = {
        "current_ist_time": now_ist.strftime("%H:%M IST"),
        "confirmed_bar_time": latest.name.strftime("%H:%M IST"),
        "live_spot_price": live_spot,
        "confirmed_close_price": confirmed_close,
        "spot_price": live_spot,
        "today_open": today_open,
        "prev_day_close": pdc,
        "opening_gap_pts": opening_gap_pts,
        "atm_strike": int(round(live_spot / 50.0) * 50),
        "india_vix": round(current_vix, 2),
        "days_to_weekly_expiry": round(get_days_to_weekly_expiry() * 365.0, 2),
        "latest_candle_structure": candle_info,
        "vwap": vwap_val,
        "vwap_position": "ABOVE_VWAP" if live_spot > vwap_val else "BELOW_VWAP",
        "vwap_dist_pts": vwap_dist_pts,
        "vwap_atr_stretch": vwap_atr_stretch,
        "ema21_atr_stretch": ema21_atr_stretch,
        "is_overextended": is_overextended,
        "ema_9_5m": round(float(latest["EMA_9"]), 2),
        "ema_21_5m": ema21_val,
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
            "choppy_range": bool(float(latest["ADX_14"]) < MIN_DIRECTIONAL_ADX),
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
        "points_to_pdh": round(pdh - live_spot, 2),
        "points_above_pdl": round(live_spot - pdl, 2),
        "recent_candles": recent.to_dict(orient="records"),
    }
    return snapshot, confirmed_nifty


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
        mpf.make_addplot(plot_df["VWAP"], panel=0, color="#6a1b9a", linestyle="-.", width=1.4),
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

    visible_min, visible_max = float(plot_df["Low"].min()), float(plot_df["High"].max())
    margin = max((visible_max - visible_min) * 0.6, 20.0)
    hlines_levels, hlines_colors, hlines_styles = [], [], []

    for price_val, color, style in [
        (pdh, "#0f9d58", "--"),
        (pdl, "#db4437", "--"),
        (orb_high if orb_ready else None, "#00838f", "-."),
        (orb_low if orb_ready else None, "#6a1b9a", "-."),
        (fib_levels["fib_500"] if fib_levels else None, "#8d6e63", ":"),
    ]:
        if price_val is not None and (visible_min - margin) <= price_val <= (visible_max + margin):
            hlines_levels.append(price_val)
            hlines_colors.append(color)
            hlines_styles.append(style)

    plot_kwargs = dict(
        type="candle",
        style="yahoo",
        title=f"NIFTY 50 (5m Confirmed | Lot {LOT_SIZE}) | PDH: {pdh} | PDL: {pdl}",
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
        plot_kwargs["hlines"] = dict(hlines=hlines_levels, colors=hlines_colors, linestyle=hlines_styles, linewidths=1.2)

    fig, _ = mpf.plot(plot_df, **plot_kwargs)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ==========================================
# 6. HARD REGIME / VWAP / ATR VALIDATOR & AI SELECTOR
# ==========================================
def validate_regime_alignment(action: str, snapshot: dict) -> tuple[bool, str]:
    if action == "HOLD":
        return True, "HOLD"

    spot = float(snapshot["spot_price"])
    vwap = float(snapshot["vwap"])
    e9 = float(snapshot["ema_9_5m"])
    e21 = float(snapshot["ema_21_5m"])
    adx = float(snapshot["adx_trend_strength"]["adx_14"])
    plus_di = float(snapshot["adx_trend_strength"]["plus_di"])
    minus_di = float(snapshot["adx_trend_strength"]["minus_di"])
    trend_15m = snapshot["trend_15m"]
    bb_state = snapshot["bollinger_bands"]["state"]
    candle_pat = snapshot["latest_candle_structure"]["pattern"]
    is_overextended = bool(snapshot["is_overextended"])

    bullish_actions = {"BUY_CE", "BULL_CALL_SPREAD"}
    bearish_actions = {"BUY_PE", "BEAR_PUT_SPREAD"}
    range_credit_actions = {"IRON_CONDOR", "IRON_BUTTERFLY"}

    if action in bullish_actions:
        if adx < MIN_DIRECTIONAL_ADX or plus_di <= minus_di:
            return False, f"Blocked {action}: weak/bearish ADX ({adx:.1f}, +DI {plus_di:.1f} vs -DI {minus_di:.1f})."
        if trend_15m != "BULLISH":
            return False, f"Blocked {action}: 15m trend is {trend_15m} (requires BULLISH)."
        if not (spot > vwap and spot > e9 > e21):
            return False, f"Blocked {action}: spot {spot} not above VWAP {vwap} & EMA9/21."
        if is_overextended:
            return False, f"Blocked {action}: overextended ({snapshot['vwap_atr_stretch']}x ATR from VWAP)."
        if candle_pat in ("BEARISH_SHOOTING_STAR_REJECTION", "BEARISH_ENGULFING"):
            return False, f"Blocked {action}: bearish rejection candle ({candle_pat})."

    elif action in bearish_actions:
        if adx < MIN_DIRECTIONAL_ADX or minus_di <= plus_di:
            return False, f"Blocked {action}: weak/bullish ADX ({adx:.1f}, -DI {minus_di:.1f} vs +DI {plus_di:.1f})."
        if trend_15m != "BEARISH":
            return False, f"Blocked {action}: 15m trend is {trend_15m} (requires BEARISH)."
        if not (spot < vwap and spot < e9 < e21):
            return False, f"Blocked {action}: spot {spot} not below VWAP {vwap} & EMA9/21."
        if is_overextended:
            return False, f"Blocked {action}: overextended ({snapshot['vwap_atr_stretch']}x ATR from VWAP)."
        if candle_pat in ("BULLISH_HAMMER_REJECTION", "BULLISH_ENGULFING"):
            return False, f"Blocked {action}: bullish rejection candle ({candle_pat})."

    elif action in range_credit_actions:
        if adx > MAX_RANGE_ADX:
            return False, f"Blocked {action}: ADX {adx:.1f} > {MAX_RANGE_ADX} (strong directional trend)."
        if bb_state == "SQUEEZE_RELEASE_BREAKOUT":
            return False, f"Blocked {action}: active Bollinger breakout expansion."
        if trend_15m != "NEUTRAL_OR_CHOPPY" and adx >= 21.0:
            return False, f"Blocked {action}: 15m trend is {trend_15m} with rising ADX {adx:.1f}."

    elif action == "LONG_STRANGLE":
        if bb_state not in ("TIGHT_SQUEEZE", "SQUEEZE_RELEASE_BREAKOUT"):
            return False, f"Blocked LONG_STRANGLE: BB state is {bb_state} (no compression/breakout)."

    return True, "OK"


def analyze_chart_with_ai(snapshot: dict, chart_png_bytes: bytes, adaptation: dict = None) -> TradeSignal:
    adaptation = adaptation or {}
    spot = snapshot["spot_price"]
    vwap = snapshot["vwap"]
    e9, e21 = snapshot["ema_9_5m"], snapshot["ema_21_5m"]
    adx = snapshot["adx_trend_strength"]["adx_14"]
    trend_15m = snapshot["trend_15m"]
    is_overextended = snapshot["is_overextended"]
    bb_state = snapshot["bollinger_bands"]["state"]

    if (
        not is_overextended
        and trend_15m == "BULLISH"
        and spot > vwap
        and spot > e9 > e21
        and adx >= MIN_DIRECTIONAL_ADX
    ):
        fallback = TradeSignal(
            action="BULL_CALL_SPREAD",
            setup_trigger="MTF_TREND_PULLBACK",
            strike_preference="MULTI_LEG",
            confidence=70,
            market_regime="TRENDING_UP",
            chart_pattern_read="Confirmed 5m & 15m bullish EMA stack above VWAP.",
            reasoning="Aligned 15m/5m bullish trend above VWAP with healthy ADX and no ATR overextension.",
        )
    elif (
        not is_overextended
        and trend_15m == "BEARISH"
        and spot < vwap
        and spot < e9 < e21
        and adx >= MIN_DIRECTIONAL_ADX
    ):
        fallback = TradeSignal(
            action="BEAR_PUT_SPREAD",
            setup_trigger="MTF_TREND_PULLBACK",
            strike_preference="MULTI_LEG",
            confidence=70,
            market_regime="TRENDING_DOWN",
            chart_pattern_read="Confirmed 5m & 15m bearish EMA stack below VWAP.",
            reasoning="Aligned 15m/5m bearish trend below VWAP with healthy ADX and no ATR overextension.",
        )
    elif bb_state in ("TIGHT_SQUEEZE", "SQUEEZE_RELEASE_BREAKOUT") and not is_overextended:
        fallback = TradeSignal(
            action="LONG_STRANGLE",
            setup_trigger="BB_SQUEEZE_EXPANSION",
            strike_preference="MULTI_LEG",
            confidence=69,
            market_regime="SQUEEZE_VOLATILE",
            chart_pattern_read=f"Bollinger state is {bb_state}, signaling volatility expansion.",
            reasoning="Volatility compression/release supports defined-debit strangle.",
        )
    elif adx < 18.0 and trend_15m == "NEUTRAL_OR_CHOPPY" and bb_state != "SQUEEZE_RELEASE_BREAKOUT":
        fallback = TradeSignal(
            action="IRON_CONDOR",
            setup_trigger="LOW_ADX_RANGE_DECAY",
            strike_preference="MULTI_LEG",
            confidence=68,
            market_regime="RANGING_CHOP",
            chart_pattern_read="Low ADX (<18) and neutral 15m trend indicate rangebound price action.",
            reasoning="Contained intraday range with low ADX supports defined-risk Iron Condor decay.",
        )
    else:
        fallback = TradeSignal(
            action="HOLD",
            setup_trigger="NONE",
            strike_preference="MULTI_LEG",
            confidence=50,
            market_regime="RANGING_CHOP",
            chart_pattern_read="Mixed MTF trend, ADX, or VWAP/ATR extension.",
            reasoning="Regime filters do not align cleanly; waiting for confirmed setup.",
        )

    if not client:
        return fallback

    prompt = (
        "You are a disciplined Nifty 50 options strategist. Analyze confirmed 5m/15m candles and live spot.\n"
        "Strict Rules:\n"
        "1. Directional trades (BULL_CALL_SPREAD, BEAR_PUT_SPREAD, BUY_CE, BUY_PE) require ADX >= 20, "
        "15m trend alignment, live spot on the right side of VWAP, and is_overextended == false.\n"
        "2. Range credit trades (IRON_CONDOR, IRON_BUTTERFLY) require ADX <= 24.5 and no BB squeeze breakout.\n"
        "3. LONG_STRANGLE requires bollinger_bands.state in TIGHT_SQUEEZE or SQUEEZE_RELEASE_BREAKOUT.\n"
        "4. If filters conflict or price is overextended from VWAP/EMA21, return HOLD.\n"
        f"Historical Strategy Win Rates: {json.dumps(adaptation.get('strat_win_rates', {}))}\n"
        f"Metrics:\n{json.dumps(snapshot, indent=2)}"
    )

    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, types.Part.from_bytes(data=chart_png_bytes, mime_type="image/png")],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=TradeSignal,
                        temperature=0.1,
                    ),
                )
                return TradeSignal.model_validate_json(response.text)
            except (ServerError, ClientError, APIError) as e:
                if getattr(e, "code", None) == 404:
                    break
                time.sleep(1.5 * attempt)
            except Exception:
                time.sleep(1.5 * attempt)

    return fallback


# ==========================================
# 7. MANAGE OPEN POSITION & RUN LOOP
# ==========================================
def format_legs_summary(legs: list[dict], spot: float, vix: float) -> str:
    return " | ".join(
        f"{l['side']} {int(l['strike'])}{l['opt_type']} @ ₹{black_scholes_option_price(spot, l['strike'], vix, l['opt_type']):.1f}"
        for l in legs
    )


def evaluate_open_trade(trade: dict, snapshot: dict):
    legs = json.loads(trade["legs_json"]) if trade.get("legs_json") else [
        {"side": "BUY", "strike": trade["strike"], "opt_type": trade["opt_type"]}
    ]
    is_credit = bool(trade.get("is_credit", 0))
    mark_spot = float(snapshot.get("live_spot_price", snapshot["spot_price"]))
    current_val = price_multi_leg_structure(mark_spot, snapshot["india_vix"], legs, is_credit)

    entry_price = float(trade["entry_price"])
    qty = int(trade["qty"] or LOT_SIZE)
    now_ist = datetime.now(IST)
    exit_reason = None

    if is_credit:
        # For credit trades, lower current_val means favorable decay (profit).
        best_low = min(float(trade["peak_price"]), current_val)
        stop_loss = float(trade["stop_loss"])
        target_price = float(trade["target_price"])
        decay_pct = (entry_price - best_low) / max(entry_price, 0.01)

        if decay_pct >= CREDIT_TRAIL_TRIGGER_PCT:
            actual_gain_pts = max(0.0, entry_price - best_low)
            locked_debit_cap = round(entry_price - (actual_gain_pts * TRAIL_LOCK_RATIO), 2)
            # Only tighten stop_loss downward (toward target_price)
            stop_loss = min(stop_loss, max(target_price, locked_debit_cap))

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
            locked_sl = round(entry_price + ((peak_price - entry_price) * TRAIL_LOCK_RATIO), 2)
            stop_loss = max(stop_loss, min(target_price, locked_sl))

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
        new_bal = get_virtual_balance()
        icon = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{icon} <b>[MULTI-LEG ORDER - CLOSED]</b>\n"
            f"<b>Structure:</b> {trade['symbol']} | <b>Reason:</b> {exit_reason}\n"
            f"<b>Entry:</b> ₹{entry_price:.2f} | <b>Exit:</b> ₹{current_val:.2f} ({pnl_pct:+.2f}%)\n"
            f"<b>Qty:</b> {qty} | <b>Realized P&amp;L:</b> ₹{pnl:+,.2f}\n"
            f"<b>Updated Virtual Balance:</b> ₹{new_bal:,.2f}"
        )
        print(msg, flush=True)
        send_telegram(msg)
    else:
        hold_msg = (
            f"📊 Holding {trade['symbol']} | Live Spot: {mark_spot:.2f} | Entry: ₹{entry_price:.2f} "
            f"| Current: ₹{current_val:.2f} | Target: ₹{target_price:.2f} | SL: ₹{stop_loss:.2f}"
        )
        print(hold_msg, flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_msg)


def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    now_ist = datetime.now(IST)
    snapshot, nifty_df = fetch_market_data()
    open_trade = get_open_trade()

    if open_trade and not test_mode:
        evaluate_open_trade(open_trade, snapshot)
        return True

    if not test_mode:
        if now_ist.weekday() >= 5:
            return False
        if now_ist.time() < dt_time(9, 15) or now_ist.time() >= dt_time(15, 25):
            return False
        if now_ist.time() < dt_time(9, 30):
            return True
        if now_ist.time() >= dt_time(15, 5):
            return False
        can_trade, guard_msg = check_daily_guardrails()
        if not can_trade:
            print(f"Blocked: {guard_msg}", flush=True)
            return False

    balance = get_virtual_balance()
    adaptation = compute_dynamic_adaptation(snapshot)
    chart_bytes = generate_chart_image(
        nifty_df, snapshot["pdh"], snapshot["pdl"],
        snapshot["orb_high"], snapshot["orb_low"], snapshot["orb_ready"],
        snapshot["intraday_fibonacci"], lookback=60,
    )
    signal = analyze_chart_with_ai(snapshot, chart_bytes, adaptation)
    req_conf = get_required_confidence(signal.action, adaptation)

    regime_ok, regime_reason = validate_regime_alignment(signal.action, snapshot)
    if not regime_ok:
        print(f"Regime Gate: {regime_reason}", flush=True)
        signal.action = "HOLD"
        signal.reasoning = f"{regime_reason} | AI note: {signal.reasoning}"

    if test_mode:
        msg = (
            f"🧪 <b>[MULTI-LEG TEST SCAN]</b>\n"
            f"<b>Action:</b> {signal.action} ({signal.confidence}% vs {req_conf}%) | <b>Lot:</b> {LOT_SIZE}\n"
            f"<b>Live Spot:</b> {snapshot['live_spot_price']} (5m Close: {snapshot['confirmed_close_price']}) | <b>VWAP:</b> {snapshot['vwap']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}\n"
            f"<b>15m Trend:</b> {snapshot['trend_15m']} | <b>Overextended:</b> {snapshot['is_overextended']}\n"
            f"<b>Reason:</b> {signal.reasoning}"
        )
        send_telegram(msg, photo_bytes=chart_bytes)
        return False

    valid_actions = {
        "BUY_CE", "BUY_PE", "IRON_CONDOR", "IRON_BUTTERFLY",
        "LONG_STRANGLE", "BULL_CALL_SPREAD", "BEAR_PUT_SPREAD"
    }
    if signal.action in valid_actions and signal.confidence >= req_conf:
        live_spot = float(snapshot["live_spot_price"])
        symbol, legs, is_credit, _ = build_strategy_legs(
            live_spot, signal.action, signal.strike_preference
        )
        qty = LOT_SIZE * NUM_LOTS
        entry_price = price_multi_leg_structure(live_spot, snapshot["india_vix"], legs, is_credit)
        spread_width_pts = compute_spread_width_pts(legs)

        if is_credit:
            margin_per_lot = spread_width_pts * LOT_SIZE
            capital_needed = margin_per_lot * NUM_LOTS
        else:
            capital_needed = entry_price * qty

        if capital_needed > balance:
            print(f"Insufficient balance ₹{balance:,.2f} for ₹{capital_needed:,.2f}.", flush=True)
            return False

        if is_credit:
            t_pct = adaptation["credit_target_pct"]
            risk_sl_pct = adaptation["credit_risk_sl_pct"]
            max_risk_per_share = max(spread_width_pts - entry_price, entry_price * 0.5)
            max_loss_per_share = round(max_risk_per_share * risk_sl_pct, 2)
            target_price = round(max(entry_price * (1.0 - t_pct), 0.5), 2)
            stop_loss = round(entry_price + max_loss_per_share, 2)
        else:
            t_pct, sl_pct = adaptation["debit_target_pct"], adaptation["debit_sl_pct"]
            target_price = round(entry_price * (1.0 + t_pct), 2)
            stop_loss = round(max(entry_price * (1.0 - sl_pct), 0.5), 2)

        log_open_trade(
            symbol=symbol,
            strike=legs[0]["strike"],
            opt_type=signal.action,
            qty=qty,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            strategy=f"{signal.action}:{signal.setup_trigger}",
            reasoning=signal.reasoning,
            legs=legs,
            is_credit=is_credit,
        )

        msg = (
            f"🟢 <b>[MULTI-LEG ORDER - {signal.action} PLACED]</b>\n"
            f"<b>Structure:</b> {symbol} | <b>Qty:</b> {qty}\n"
            f"<b>Legs:</b> {format_legs_summary(legs, live_spot, snapshot['india_vix'])}\n"
            f"<b>Live Spot:</b> {live_spot:.2f} | <b>Entry:</b> ₹{entry_price:.2f} | <b>Target:</b> ₹{target_price:.2f} | <b>SL:</b> ₹{stop_loss:.2f}\n"
            f"<b>VWAP:</b> {snapshot['vwap']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']} | <b>15m:</b> {snapshot['trend_15m']}\n"
            f"<b>Confidence:</b> {signal.confidence}% | <b>Reason:</b> {signal.reasoning}"
        )
        print(msg, flush=True)
        send_telegram(msg, photo_bytes=chart_bytes)
    else:
        print(f"HOLD ({signal.confidence}% vs {req_conf}%): {signal.reasoning}", flush=True)
    return True


def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    while True:
        try:
            keep_going = run_single_cycle(test_mode=False)
        except Exception as e:
            print(f"[ERROR] Cycle failed: {e}", flush=True)
            keep_going = True
        if not keep_going:
            break
        has_open = get_open_trade() is not None
        now_ist = datetime.now(IST)
        if has_open:
            sleep_secs = OPEN_TRADE_POLL_SECS
        else:
            elapsed_in_bar = (now_ist.minute % 5) * 60 + now_ist.second
            sleep_secs = max(ENTRY_SCAN_BAR_SECS - elapsed_in_bar + 3, 15)
        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nifty 50 Multi-Leg Paper Trading Agent")
    parser.add_argument("--test", action="store_true", help="Run a single test scan")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()
    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
