import argparse
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta
import io
import os
from pathlib import Path
import sqlite3
import time
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
import yfinance as yf

# ==========================================
# 1. CONFIGURATION & RISK GUARDRAILS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "paper_trades.db"

TELEGRAM_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

IST = ZoneInfo("Asia/Kolkata")
STARTING_CAPITAL = 100000.0      # ₹1,00,000 virtual capital
LOT_SIZE = 65                    # Nifty 50 F&O lot size
NUM_LOTS = 1
RISK_FREE_RATE = 0.065           # 6.5% interest rate proxy

# Risk-Reward, Profit Lock, Daily Win-Lock & RCA Cooldown Rules
TARGET_PROFIT_PCT = 0.20         # +20% target on option premium
INITIAL_SL_PCT = 0.09            # -9% initial hard stop-loss
MIN_ENTRY_CONFIDENCE = 76        # Higher deterministic technical score cutoff (0-100)
MIN_ENTRY_ADX = 22.0             # Minimum ADX(14) required for directional entries

WIN_LOCK_BE_TRIGGER_PCT = 0.08   # +8% peak -> lock +3.0% floor
WIN_LOCK_BE_FLOOR_PCT = 0.03
WIN_LOCK_MID_TRIGGER_PCT = 0.13  # +13% peak -> lock +8.0% floor
WIN_LOCK_MID_FLOOR_PCT = 0.08
WIN_LOCK_HIGH_TRIGGER_PCT = 0.17 # +17% peak -> lock +13.0% floor
WIN_LOCK_HIGH_FLOOR_PCT = 0.13

GIVEBACK_MIN_PEAK_PCT = 0.13     # Activate giveback guard once peak >= +13%
GIVEBACK_RETAIN_RATIO = 0.65     # Exit if gain drops below 65% of peak gain

DAILY_WIN_LOCK_INR = 3000.0      # Lock session win & pause new entries once realized PnL >= ₹3,000
POST_SL_COOLDOWN_MINS = 30       # Global cooldown after any losing stop-loss exit
RCA_COOLDOWN_MINS = 45           # Per-strategy/direction RCA cooldown after a loss

# Burst Loop Intervals
OPEN_TRADE_POLL_SECS = 60        # Check open position SL/Target every 60 seconds
ENTRY_SCAN_BAR_SECS = 300        # Scan for new entries on 5-minute candle boundaries


@dataclass
class TradeSignal:
    action: str               # "BUY_CE", "BUY_PE", or "HOLD"
    strategy: str             # Strategy name or "NONE"
    strike_preference: str    # "ATM" or "ITM"
    confidence: int           # 0-100 technical score
    market_regime: str        # "TRENDING_UP", "TRENDING_DOWN", "RANGING", or "VOLATILE"
    chart_pattern_read: str
    reasoning: str


@dataclass
class DynamicTradePlan:
    allowed: bool
    required_confidence: int
    strike_preference: str
    plan_notes: str


# ==========================================
# 2. TELEGRAM NOTIFICATION HELPER (TEXT + PHOTO)
# ==========================================
def send_telegram(msg: str, photo_bytes: bytes | None = None):
    """Sends HTML-formatted notifications to Telegram, attaching a PNG chart via sendPhoto when provided."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("ERROR: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID secret is missing!", flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

    if photo_bytes:
        photo_url = f"{base_url}/sendPhoto"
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
            print("Telegram sendPhoto delivered successfully.", flush=True)
            return
        except Exception as e:
            print(f"Telegram sendPhoto failed ({e}); falling back to text message.", flush=True)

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
        print("Telegram sendMessage delivered successfully.", flush=True)
    except Exception as e:
        print(f"Telegram sendMessage failed: {e}", flush=True)


# ==========================================
# 3. VIRTUAL LEDGER, RCA LESSONS & GUARDRAILS
# ==========================================
def init_rca_table(db_path: Path = DB_PATH):
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS rca_lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_date TEXT NOT NULL,
            opt_type TEXT NOT NULL,
            strategy TEXT NOT NULL,
            market_regime TEXT NOT NULL,
            rca_code TEXT NOT NULL,
            rca_summary TEXT NOT NULL,
            avoid_until TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def init_db():
    conn = sqlite3.connect(str(DB_PATH))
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
            entry_delta REAL,
            entry_theta REAL,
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
        c.execute("ALTER TABLE trades ADD COLUMN strategy TEXT DEFAULT 'DETERMINISTIC'")
    if "entry_delta" not in cols:
        c.execute("ALTER TABLE trades ADD COLUMN entry_delta REAL")
    if "entry_theta" not in cols:
        c.execute("ALTER TABLE trades ADD COLUMN entry_theta REAL")

    conn.commit()
    conn.close()
    init_rca_table(DB_PATH)


def get_virtual_balance() -> float:
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'CLOSED'")
    realized_pnl = c.fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + float(realized_pnl or 0.0), 2)


def get_today_realized_pnl() -> float:
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute(
        "SELECT COALESCE(SUM(pnl), 0) FROM trades WHERE status = 'CLOSED' AND exit_timestamp LIKE ?",
        (f"{today_prefix}%",),
    )
    val = float(c.fetchone()[0] or 0.0)
    conn.close()
    return round(val, 2)


def get_open_trade() -> dict | None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None


def check_daily_guardrails() -> tuple[bool, str]:
    """Enforces daily profit lock and 30-minute cooldown after a stop-loss exit (no daily trade count cap)."""
    today_realized = get_today_realized_pnl()
    if today_realized >= DAILY_WIN_LOCK_INR:
        return False, f"Daily win lock active (realized PnL ₹{today_realized:+,.2f} >= ₹{DAILY_WIN_LOCK_INR:,.2f})."

    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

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


def record_rca_mistake(trade: dict, snapshot: dict, exit_reason: str, pnl: float) -> tuple[str, str] | None:
    """Logs root cause of a losing trade so the agent avoids repeating the same mistake."""
    if pnl >= 0:
        return None
    init_rca_table(DB_PATH)
    now_ist = datetime.now(IST)
    opt_type = trade.get("opt_type") or "CE"
    strategy = trade.get("strategy") or "UNKNOWN"
    adx = float(snapshot.get("adx_trend_strength", {}).get("adx_14", 20.0))
    trend_15m = snapshot.get("trend_15m", "NEUTRAL_OR_CHOPPY")
    st_sig = snapshot.get("supertrend_signal", "BULLISH")

    if (opt_type == "CE" and trend_15m != "BULLISH") or (opt_type == "PE" and trend_15m != "BEARISH"):
        rca_code = "WEAK_OR_COUNTER_15M_TREND"
        summary = f"{trade.get('symbol')} {opt_type} ({strategy}) lacked aligned 15m trend ({trend_15m}) and lost ₹{abs(pnl):.2f}."
        cooldown = 60
    elif adx < MIN_ENTRY_ADX or trend_15m == "NEUTRAL_OR_CHOPPY":
        rca_code = "CHOP_LOW_ADX"
        summary = f"{trade.get('symbol')} {opt_type} ({strategy}) lost in chop/low ADX ({adx:.1f}, {exit_reason})."
        cooldown = RCA_COOLDOWN_MINS
    else:
        rca_code = "REGIME_REVERSAL"
        summary = f"{trade.get('symbol')} {opt_type} ({strategy}) reversed ({exit_reason}, ST={st_sig}, PnL ₹{pnl:.2f})."
        cooldown = RCA_COOLDOWN_MINS

    avoid_until = (now_ist + timedelta(minutes=cooldown)).isoformat()
    regime = "TRENDING_UP" if st_sig == "BULLISH" else "TRENDING_DOWN"

    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("""
        INSERT INTO rca_lessons (
            session_date, opt_type, strategy, market_regime,
            rca_code, rca_summary, avoid_until, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        now_ist.strftime("%Y-%m-%d"),
        opt_type,
        strategy,
        regime,
        rca_code,
        summary,
        avoid_until,
        now_ist.isoformat(),
    ))
    conn.commit()
    conn.close()
    print(f"[RCA RECORDED] {rca_code}: {summary} (avoid until {avoid_until})", flush=True)
    return rca_code, summary


def get_today_rca_lessons() -> list[dict]:
    """Reads today's RCA lessons from SQLite with cooldown status."""
    init_rca_table(DB_PATH)
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("""
        SELECT id, opt_type, strategy, market_regime, rca_code, rca_summary, avoid_until, created_at
        FROM rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
    """, (today_str,))
    rows = c.fetchall()
    conn.close()

    lessons = []
    for row in rows:
        avoid_dt = datetime.fromisoformat(row["avoid_until"])
        if avoid_dt.tzinfo is None:
            avoid_dt = avoid_dt.replace(tzinfo=IST)
        secs_left = (avoid_dt - now_ist).total_seconds()
        lessons.append({
            "id": row["id"],
            "opt_type": row["opt_type"],
            "strategy": row["strategy"],
            "market_regime": row["market_regime"],
            "rca_code": row["rca_code"],
            "rca_summary": row["rca_summary"],
            "cooldown_active": secs_left > 0,
            "mins_left": max(1, int(np.ceil(secs_left / 60.0))) if secs_left > 0 else 0,
        })
    return lessons


def plan_trade_with_rca(
    opt_type: str,
    strategy: str,
    market_regime: str,
    strike_preference: str,
    snapshot: dict,
) -> DynamicTradePlan:
    """
    Reads today's RCA lessons and dynamically plans entry gating, required score,
    and strike preference before placing a trade.
    """
    lessons = get_today_rca_lessons()
    if not lessons:
        return DynamicTradePlan(
            allowed=True,
            required_confidence=MIN_ENTRY_CONFIDENCE,
            strike_preference=strike_preference,
            plan_notes="No prior RCA losses today; baseline plan active.",
        )

    required_conf = MIN_ENTRY_CONFIDENCE
    chosen_strike_pref = strike_preference
    notes = []
    adx = float(snapshot.get("adx_trend_strength", {}).get("adx_14", 0.0))

    for lesson in lessons:
        same_side = lesson["opt_type"] == opt_type
        same_strat = lesson["strategy"] == strategy
        same_regime = lesson["market_regime"] == market_regime
        code = lesson["rca_code"]

        if lesson["cooldown_active"]:
            if code in ("COUNTER_15M_TREND", "WEAK_OR_COUNTER_15M_TREND") and same_side and same_regime:
                return DynamicTradePlan(
                    allowed=False,
                    required_confidence=required_conf,
                    strike_preference=chosen_strike_pref,
                    plan_notes=f"Blocked by active [{code}] ({lesson['mins_left']}m left): {lesson['rca_summary']}",
                )
            if code == "CHOP_LOW_ADX" and adx < 25.0:
                return DynamicTradePlan(
                    allowed=False,
                    required_confidence=required_conf,
                    strike_preference=chosen_strike_pref,
                    plan_notes=f"Blocked by active [{code}] ({lesson['mins_left']}m left) while ADX={adx:.1f} < 25: {lesson['rca_summary']}",
                )
            if same_side and same_strat:
                return DynamicTradePlan(
                    allowed=False,
                    required_confidence=required_conf,
                    strike_preference=chosen_strike_pref,
                    plan_notes=f"Blocked by active [{code}] on {opt_type}/{strategy} ({lesson['mins_left']}m left): {lesson['rca_summary']}",
                )

        if same_side and same_strat:
            required_conf = max(required_conf, MIN_ENTRY_CONFIDENCE + 6)
            chosen_strike_pref = "ITM"
            notes.append(f"Prior {opt_type}/{strategy} loss [{code}] -> require score>={required_conf}, prefer ITM.")
        elif same_side and same_regime:
            required_conf = max(required_conf, MIN_ENTRY_CONFIDENCE + 4)
            chosen_strike_pref = "ITM"
            notes.append(f"Prior {opt_type} loss in {market_regime} [{code}] -> require score>={required_conf}, prefer ITM.")
        elif code == "CHOP_LOW_ADX":
            required_conf = max(required_conf, MIN_ENTRY_CONFIDENCE + 4)
            notes.append(f"Prior chop loss today -> require score>={required_conf}.")

    if not notes:
        notes.append(f"Reviewed {len(lessons)} RCA lesson(s); no conflict with {opt_type}/{strategy}.")

    return DynamicTradePlan(
        allowed=True,
        required_confidence=min(required_conf, 95),
        strike_preference=chosen_strike_pref,
        plan_notes=" | ".join(notes),
    )


def log_open_trade(
    symbol: str, strike: float, opt_type: str, qty: int,
    entry_price: float, entry_delta: float, entry_theta: float,
    stop_loss: float, target_price: float,
    strategy: str, reasoning: str
) -> int:
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("""
        INSERT INTO trades (
            timestamp, symbol, strike, opt_type, qty, entry_price,
            entry_delta, entry_theta, peak_price, stop_loss, target_price,
            status, strategy, ai_reasoning
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
    """, (
        now_ist, symbol, strike, opt_type, qty, entry_price,
        entry_delta, entry_theta, entry_price, stop_loss, target_price,
        strategy, reasoning
    ))
    trade_id = c.lastrowid
    conn.commit()
    conn.close()
    return trade_id


def update_trailing_levels(trade_id: int, peak_price: float, stop_loss: float):
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("""
        UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?
    """, (peak_price, stop_loss, trade_id))
    conn.commit()
    conn.close()


def log_close_trade(trade_id: int, exit_price: float, pnl: float, reason: str):
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("""
        UPDATE trades
        SET exit_timestamp = ?, exit_price = ?, pnl = ?, status = 'CLOSED', exit_reason = ?
        WHERE id = ?
    """, (now_ist, exit_price, round(pnl, 2), reason, trade_id))
    conn.commit()
    conn.close()


# ==========================================
# 4. SYNTHETIC OPTION PRICER & GREEKS (BLACK-SCHOLES)
# ==========================================
def get_days_to_weekly_expiry() -> float:
    """Calculates fractional years until next Tuesday 15:30 IST (Nifty weekly expiry day)."""
    now = datetime.now(IST)
    days_ahead = (1 - now.weekday()) % 7  # Tuesday = 1
    if days_ahead == 0 and (now.hour > 15 or (now.hour == 15 and now.minute >= 30)):
        days_ahead = 7
    expiry = (now + timedelta(days=days_ahead)).replace(hour=15, minute=30, second=0, microsecond=0)
    seconds_left = max((expiry - now).total_seconds(), 300)
    return seconds_left / (365.0 * 24 * 3600)


def black_scholes_option_metrics(spot: float, strike: float, vix: float, option_type: str) -> dict:
    """Computes CE/PE option premium, Delta, and daily Theta (per calendar day) from Spot and India VIX."""
    T = get_days_to_weekly_expiry()
    sigma = max(vix / 100.0, 0.08)
    r = RISK_FREE_RATE
    sqrt_T = np.sqrt(T)

    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    pdf_d1 = norm.pdf(d1)

    if option_type == "CE":
        price = spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)
        delta = float(norm.cdf(d1))
        annual_theta = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * strike * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
        delta = float(norm.cdf(d1) - 1.0)
        annual_theta = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * strike * np.exp(-r * T) * norm.cdf(-d2)

    daily_theta = float(annual_theta / 365.0)
    return {
        "price": round(max(float(price), 1.0), 2),
        "delta": round(delta, 3),
        "theta": round(daily_theta, 2),  # Expected daily decay in ₹ per option unit
    }


def black_scholes_option_price(spot: float, strike: float, vix: float, option_type: str) -> float:
    """Backward-compatible helper returning only the Black-Scholes option price."""
    return black_scholes_option_metrics(spot, strike, vix, option_type)["price"]


# ==========================================
# 5. MULTI-INDICATOR & PATTERN DETECTION ENGINE
# ==========================================
def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + (multiplier * atr)
    lower_basic = hl2 - (multiplier * atr)

    upper_band = upper_basic.copy()
    lower_band = lower_basic.copy()
    direction = pd.Series(1, index=df.index, dtype=int)
    supertrend = pd.Series(np.nan, index=df.index, dtype=float)

    for i in range(1, len(df)):
        if lower_basic.iloc[i] > lower_band.iloc[i - 1] or close.iloc[i - 1] < lower_band.iloc[i - 1]:
            lower_band.iloc[i] = lower_basic.iloc[i]
        else:
            lower_band.iloc[i] = lower_band.iloc[i - 1]

        if upper_basic.iloc[i] < upper_band.iloc[i - 1] or close.iloc[i - 1] > upper_band.iloc[i - 1]:
            upper_band.iloc[i] = upper_basic.iloc[i]
        else:
            upper_band.iloc[i] = upper_band.iloc[i - 1]

        if direction.iloc[i - 1] == 1:
            direction.iloc[i] = -1 if close.iloc[i] < lower_band.iloc[i] else 1
        else:
            direction.iloc[i] = 1 if close.iloc[i] > upper_band.iloc[i] else -1

        supertrend.iloc[i] = lower_band.iloc[i] if direction.iloc[i] == 1 else upper_band.iloc[i]

    return supertrend, direction


def compute_adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan).fillna(0.5)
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
    first_half = sub.iloc[:half]
    second_half = sub.iloc[half:]

    if second_half["Low"].min() < first_half["Low"].min() and second_half["RSI_14"].min() > (first_half["RSI_14"].min() + 2.0):
        return "BULLISH_RSI_DIVERGENCE"
    if second_half["High"].max() > first_half["High"].max() and second_half["RSI_14"].max() < (first_half["RSI_14"].max() - 2.0):
        return "BEARISH_RSI_DIVERGENCE"
    return "NONE"


def fetch_market_data() -> tuple[dict, pd.DataFrame]:
    """Fetches Nifty 50 5m candles and computes multi-timeframe indicators, Fibonacci levels, and chart patterns."""
    nifty = yf.download("^NSEI", period="5d", interval="5m", progress=False)
    vix_df = yf.download("^INDIAVIX", period="2d", interval="15m", progress=False)

    if nifty is None or nifty.empty:
        raise ValueError("Unable to fetch Nifty 50 data from Yahoo Finance.")

    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    if vix_df is not None and isinstance(vix_df.columns, pd.MultiIndex):
        vix_df.columns = vix_df.columns.get_level_values(0)

    if nifty.index.tz is None:
        nifty.index = nifty.index.tz_localize("UTC").tz_convert(IST)
    else:
        nifty.index = nifty.index.tz_convert(IST)

    nifty["trade_date"] = nifty.index.date
    unique_dates = sorted(nifty["trade_date"].unique())
    latest_date = unique_dates[-1]

    if len(unique_dates) >= 2:
        prev_date = unique_dates[-2]
        prev_day_df = nifty[nifty["trade_date"] == prev_date]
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

    orb_window = today_df[
        (today_df.index.time >= dt_time(9, 15)) & (today_df.index.time < dt_time(9, 30))
    ]
    if len(orb_window) >= 3:
        orb_ready = True
        orb_high = round(float(orb_window["High"].max()), 2)
        orb_low = round(float(orb_window["Low"].min()), 2)
    else:
        orb_ready = False
        orb_high = day_high
        orb_low = day_low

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
    tr = pd.concat([
        nifty["High"] - nifty["Low"],
        (nifty["High"] - prev_close).abs(),
        (nifty["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    nifty["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    nifty["ATR_SMA_20"] = nifty["ATR_14"].rolling(window=20).mean()
    nifty["ADX_14"], nifty["PLUS_DI"], nifty["MINUS_DI"] = compute_adx(nifty, period=14)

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

    nifty = nifty.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "ATR_14", "MACD", "BB_UPPER", "ADX_14"])

    latest = nifty.iloc[-1]
    prev = nifty.iloc[-2]
    spot = round(float(latest["Close"]), 2)
    atr_val = round(float(latest["ATR_14"]), 2)
    atr_avg = round(float(latest["ATR_SMA_20"]), 2) if pd.notna(latest["ATR_SMA_20"]) else atr_val

    vix_raw = (
        float(vix_df["Close"].dropna().iloc[-1])
        if (vix_df is not None and not vix_df.empty and not vix_df["Close"].dropna().empty)
        else 13.5
    )
    current_vix = vix_raw if np.isfinite(vix_raw) and vix_raw > 0 else 13.5

    swing_range = max(day_high - day_low, 1.0)
    fib_382 = round(day_high - 0.382 * swing_range, 2)
    fib_500 = round(day_high - 0.500 * swing_range, 2)
    fib_618 = round(day_high - 0.618 * swing_range, 2)

    st_now = int(latest["ST_DIR"])
    st_prev = int(prev["ST_DIR"])
    if st_now == 1 and st_prev == -1:
        st_flip = "FLIPPED_BULLISH_NOW"
    elif st_now == -1 and st_prev == 1:
        st_flip = "FLIPPED_BEARISH_NOW"
    else:
        st_flip = "NO_RECENT_FLIP"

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

    recent = nifty.tail(8)[
        ["Open", "High", "Low", "Close", "EMA_9", "EMA_21", "RSI_14", "MACD_HIST", "ADX_14"]
    ].round(2)

    snapshot = {
        "current_ist_time": datetime.now(IST).strftime("%H:%M IST"),
        "spot_price": spot,
        "today_open": today_open,
        "prev_day_close": pdc,
        "opening_gap_pts": opening_gap_pts,
        "india_vix": round(current_vix, 2),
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
        "orb_status": orb_status,
        "pdh": pdh,
        "pdl": pdl,
        "day_high": day_high,
        "day_low": day_low,
        "intraday_fibonacci": {"fib_382": fib_382, "fib_500": fib_500, "fib_618": fib_618},
        "points_to_pdh": round(pdh - spot, 2),
        "points_above_pdl": round(spot - pdl, 2),
        "recent_candles": recent.to_dict(orient="records"),
    }
    return snapshot, nifty


def generate_chart_image(
    df: pd.DataFrame, pdh: float, pdl: float,
    orb_high: float, orb_low: float, orb_ready: bool,
    fib_levels: dict | None = None, lookback: int = 60
) -> bytes:
    """Renders a 4-panel 5m chart with visual level annotations."""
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

    visible_min = plot_df["Low"].min()
    visible_max = plot_df["High"].max()
    margin = (visible_max - visible_min) * 0.6

    hlines_levels = []
    hlines_colors = []
    hlines_styles = []
    level_annotations = []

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
        title=f"NIFTY 50 (5m CE/PE Scalp) | PDH: {pdh} | PDL: {pdl}{title_orb}",
        ylabel="Spot Price",
        addplot=apds,
        panel_ratios=(4, 1.2, 1.2, 1.2),
        figratio=(13, 9),
        figscale=1.15,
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
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ==========================================
# 6. TECHNICAL SCORE & DETERMINISTIC SIGNAL
# ==========================================
def compute_technical_score(snapshot: dict) -> tuple[int, str, str, str]:
    """
    Computes a deterministic 0-100 technical score for Nifty 5m/15m CE/PE setups
    with strict 15m trend alignment, ADX strength >= MIN_ENTRY_ADX, and threshold MIN_ENTRY_CONFIDENCE.
    Returns (score_0_to_100, action, strategy, strike_preference).
    """
    spot = float(snapshot["spot_price"])
    vix = float(snapshot["india_vix"])
    ema9 = float(snapshot["ema_9_5m"])
    ema21 = float(snapshot["ema_21_5m"])
    st_sig = snapshot["supertrend_signal"]
    st_flip = snapshot["supertrend_flip"]
    trend_15m = snapshot["trend_15m"]
    rsi = float(snapshot["rsi_14_5m"])
    adx = float(snapshot["adx_trend_strength"]["adx_14"])
    plus_di = float(snapshot["adx_trend_strength"]["plus_di"])
    minus_di = float(snapshot["adx_trend_strength"]["minus_di"])
    macd_hist = float(snapshot["macd"]["histogram"])
    orb_ready = bool(snapshot["orb_ready"])
    orb_high = float(snapshot["orb_high"])
    orb_low = float(snapshot["orb_low"])
    pdl = float(snapshot["pdl"])
    fib = snapshot.get("intraday_fibonacci") or {}
    fib_500 = float(fib.get("fib_500", spot))
    fib_618 = float(fib.get("fib_618", spot))
    candle = snapshot.get("latest_candle_structure") or {}
    c_dir = candle.get("direction", "GREEN")

    if vix < 10.0 or adx < MIN_ENTRY_ADX:
        return 35, "HOLD", "NONE", "ATM"

    if (
        st_sig == "BULLISH"
        and trend_15m == "BULLISH"
        and plus_di > minus_di
        and spot > ema9 > ema21
    ):
        score = 54
        strategy = "MTF_TREND_PULLBACK"
        strike_pref = "ITM"

        if orb_ready and spot > orb_high and 52 <= rsi <= 75:
            score += 22
            strategy = "ORB_BREAKOUT"
            strike_pref = "ATM"
        elif st_flip == "FLIPPED_BULLISH_NOW" and macd_hist > 0:
            score += 20
            strategy = "SUPERTREND_MACD_FLIP"
            strike_pref = "ATM"
        elif min(fib_500, fib_618) <= spot <= max(fib_500, fib_618) and rsi >= 48:
            score += 18
            strategy = "FIB_GOLDEN_ZONE_BOUNCE"
            strike_pref = "ITM"

        if macd_hist > 0:
            score += 6
        if adx >= 25.0:
            score += 6
        if c_dir == "GREEN":
            score += 5

        final_score = min(int(score), 95)
        action = "BUY_CE" if final_score >= MIN_ENTRY_CONFIDENCE else "HOLD"
        return final_score, action, strategy, strike_pref

    if (
        st_sig == "BEARISH"
        and trend_15m == "BEARISH"
        and minus_di > plus_di
        and spot < ema9 < ema21
    ):
        score = 54
        strategy = "MTF_TREND_PULLBACK"
        strike_pref = "ITM"

        if orb_ready and spot < orb_low and 25 <= rsi <= 48:
            score += 22
            strategy = "ORB_BREAKOUT"
            strike_pref = "ATM"
        elif st_flip == "FLIPPED_BEARISH_NOW" and macd_hist < 0:
            score += 20
            strategy = "SUPERTREND_MACD_FLIP"
            strike_pref = "ATM"
        elif pdl > 0 and abs(spot - pdl) <= (spot * 0.0025) and c_dir == "RED":
            score += 18
            strategy = "PDH_PDL_REVERSAL"
            strike_pref = "ITM"

        if macd_hist < 0:
            score += 6
        if adx >= 25.0:
            score += 6
        if c_dir == "RED":
            score += 5

        final_score = min(int(score), 95)
        action = "BUY_PE" if final_score >= MIN_ENTRY_CONFIDENCE else "HOLD"
        return final_score, action, strategy, strike_pref

    return 48, "HOLD", "NONE", "ATM"


def evaluate_deterministic_signal(snapshot: dict) -> TradeSignal:
    """Wraps compute_technical_score with regime labeling and human-readable setup notes."""
    spot = float(snapshot["spot_price"])
    vix = float(snapshot["india_vix"])
    ema9 = float(snapshot["ema_9_5m"])
    ema21 = float(snapshot["ema_21_5m"])
    st_sig = snapshot["supertrend_signal"]
    trend_15m = snapshot["trend_15m"]
    rsi = float(snapshot["rsi_14_5m"])
    adx = float(snapshot["adx_trend_strength"]["adx_14"])
    plus_di = float(snapshot["adx_trend_strength"]["plus_di"])
    minus_di = float(snapshot["adx_trend_strength"]["minus_di"])
    macd_hist = float(snapshot["macd"]["histogram"])
    candle = snapshot.get("latest_candle_structure") or {}
    c_pat = candle.get("pattern", "STANDARD_CANDLE")
    c_dir = candle.get("direction", "GREEN")

    if spot > ema9 > ema21 and st_sig == "BULLISH" and trend_15m == "BULLISH" and adx >= MIN_ENTRY_ADX:
        regime = "TRENDING_UP"
    elif spot < ema9 < ema21 and st_sig == "BEARISH" and trend_15m == "BEARISH" and adx >= MIN_ENTRY_ADX:
        regime = "TRENDING_DOWN"
    elif vix >= 18.0:
        regime = "VOLATILE"
    else:
        regime = "RANGING"

    tech_score, action, strategy, strike_pref = compute_technical_score(snapshot)
    chart_read = f"{c_pat} ({c_dir}), ST={st_sig}, 15m={trend_15m}, ADX={adx:.1f}"

    if action == "BUY_CE":
        reasoning = (
            f"TechScore={tech_score}/100: Bullish 15m & 5m alignment above EMA9/EMA21 and ST "
            f"with RSI={rsi:.1f}, ADX={adx:.1f} (+DI={plus_di:.1f}), MACD_HIST={macd_hist:+.2f}."
        )
    elif action == "BUY_PE":
        reasoning = (
            f"TechScore={tech_score}/100: Bearish 15m & 5m alignment below EMA9/EMA21 and ST "
            f"with RSI={rsi:.1f}, ADX={adx:.1f} (-DI={minus_di:.1f}), MACD_HIST={macd_hist:+.2f}."
        )
    else:
        reasoning = (
            f"TechScore={tech_score}/100 (< {MIN_ENTRY_CONFIDENCE}) or 15m/ADX<{MIN_ENTRY_ADX:.0f} filter not met; holding flat."
        )

    return TradeSignal(
        action=action,
        strategy=strategy,
        strike_preference=strike_pref,
        confidence=tech_score,
        market_regime=regime,
        chart_pattern_read=chart_read,
        reasoning=reasoning,
    )


# ==========================================
# 7. TIERED WIN-LOCK & OPEN POSITION MANAGER
# ==========================================
def compute_tiered_win_lock_stop(
    entry_price: float,
    peak_price: float,
    current_stop: float,
) -> tuple[float, str]:
    """Ratchets stop-loss upward across tiered profit floors as peak premium rises."""
    stop = float(current_stop)
    stage = "INITIAL_SL"
    peak_pct = (peak_price - entry_price) / max(entry_price, 1e-6)

    if peak_pct >= WIN_LOCK_BE_TRIGGER_PCT:
        floor_be = round(entry_price * (1.0 + WIN_LOCK_BE_FLOOR_PCT), 2)
        if floor_be > stop:
            stop = floor_be
            stage = "WIN_LOCK_BE_PLUS_3PCT"

    if peak_pct >= WIN_LOCK_MID_TRIGGER_PCT:
        floor_mid = round(entry_price * (1.0 + WIN_LOCK_MID_FLOOR_PCT), 2)
        if floor_mid > stop:
            stop = floor_mid
            stage = "WIN_LOCK_MID_PLUS_8PCT"

    if peak_pct >= WIN_LOCK_HIGH_TRIGGER_PCT:
        floor_high = round(entry_price * (1.0 + WIN_LOCK_HIGH_FLOOR_PCT), 2)
        if floor_high > stop:
            stop = floor_high
            stage = "WIN_LOCK_HIGH_PLUS_13PCT"

    return round(stop, 2), stage


def evaluate_open_trade(trade: dict, snapshot: dict):
    """Evaluates an open CE or PE paper trade with tiered win-lock, giveback guard, live Greeks, and RCA capture."""
    metrics = black_scholes_option_metrics(
        spot=snapshot["spot_price"],
        strike=trade["strike"],
        vix=snapshot["india_vix"],
        option_type=trade["opt_type"],
    )
    current_premium = metrics["price"]
    cur_delta = metrics["delta"]
    cur_theta = metrics["theta"]

    entry_price = float(trade["entry_price"])
    entry_delta = trade.get("entry_delta")
    entry_theta = trade.get("entry_theta")
    peak_price = max(float(trade["peak_price"]), current_premium)
    stop_loss, lock_stage = compute_tiered_win_lock_stop(
        entry_price=entry_price,
        peak_price=peak_price,
        current_stop=float(trade["stop_loss"]),
    )
    target_price = float(trade["target_price"])
    qty = int(trade["qty"])

    if peak_price > float(trade["peak_price"]) or stop_loss > float(trade["stop_loss"]):
        update_trailing_levels(trade["id"], peak_price, stop_loss)

    peak_gain = max(peak_price - entry_price, 0.0)
    cur_gain = current_premium - entry_price
    peak_pct = peak_gain / max(entry_price, 1e-6)
    giveback_triggered = (
        peak_pct >= GIVEBACK_MIN_PEAK_PCT
        and cur_gain < (peak_gain * GIVEBACK_RETAIN_RATIO)
    )

    now_ist = datetime.now(IST)
    exit_reason = None

    if current_premium >= target_price:
        exit_reason = f"TARGET PROFIT HIT (+{int(TARGET_PROFIT_PCT*100)}%) 🎯"
    elif giveback_triggered:
        exit_reason = f"PEAK GIVEBACK WIN-LOCK ({lock_stage}) 🔒"
    elif current_premium <= stop_loss:
        exit_reason = f"TIERED WIN-LOCK ({lock_stage}) 🔒" if stop_loss > entry_price else "STOP LOSS HIT 🛑"
    elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
        exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"

    if exit_reason:
        pnl = (current_premium - entry_price) * qty
        pnl_pct = ((current_premium - entry_price) / entry_price) * 100
        log_close_trade(trade["id"], current_premium, pnl, exit_reason)

        rca_info = record_rca_mistake(trade, snapshot, exit_reason, pnl) if pnl < 0 else None
        new_balance = get_virtual_balance()
        today_realized = get_today_realized_pnl()

        status_icon = "✅" if pnl >= 0 else "❌"
        rca_line = f"\n<b>RCA Lesson:</b> [{rca_info[0]}] {rca_info[1]}" if rca_info else ""
        if entry_delta is not None and entry_theta is not None:
            greeks_line = (
                f"\n<b>Greeks (Entry → Exit):</b> Δ {float(entry_delta):+.2f} → {cur_delta:+.2f} | "
                f"Θ ₹{float(entry_theta):+.2f} → ₹{cur_theta:+.2f}/day"
            )
        else:
            greeks_line = f"\n<b>Exit Greeks:</b> Δ {cur_delta:+.2f} | Θ ₹{cur_theta:+.2f}/day"

        sell_msg = (
            f"{status_icon} <b>[PAPER ORDER - SELL]</b>\n"
            f"<b>Contract:</b> {trade['symbol']} ({trade.get('strategy', 'N/A')})\n"
            f"<b>Reason:</b> {exit_reason}\n"
            f"<b>Buy Price:</b> ₹{entry_price:.2f} | <b>Peak:</b> ₹{peak_price:.2f}\n"
            f"<b>Sell Price:</b> ₹{current_premium:.2f} ({pnl_pct:+.2f}%)"
            f"{greeks_line}\n"
            f"<b>Qty:</b> {qty} | <b>Realized P&L:</b> ₹{pnl:,.2f}\n"
            f"<b>Today Realized P&L:</b> ₹{today_realized:+,.2f} (Win Lock: ₹{DAILY_WIN_LOCK_INR:,.0f})\n"
            f"<b>Updated Virtual Balance:</b> ₹{new_balance:,.2f}{rca_line}"
        )
        print(sell_msg, flush=True)
        send_telegram(sell_msg)
    else:
        unrealized_pnl = (current_premium - entry_price) * qty
        hold_pos_msg = (
            f"📊 Holding {trade['symbol']} [{trade.get('strategy')}] | Buy: ₹{entry_price:.2f} | "
            f"Peak: ₹{peak_price:.2f} | LTP: ₹{current_premium:.2f} | SL: ₹{stop_loss:.2f} ({lock_stage}) | "
            f"Target: ₹{target_price:.2f} | Δ {cur_delta:+.2f}, Θ ₹{cur_theta:+.2f}/d | "
            f"Unrealized P&L: ₹{unrealized_pnl:,.2f}"
        )
        print(hold_pos_msg, flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_pos_msg)


# ==========================================
# 8. SINGLE CYCLE & 60s/5m BURST LOOP
# ==========================================
def select_option_strike(spot: float, opt_type: str, strike_preference: str) -> float:
    """Selects ATM or 1-strike ITM Nifty strike (50-point intervals)."""
    atm = round(spot / 50) * 50
    if strike_preference == "ITM":
        return float(atm - 50 if opt_type == "CE" else atm + 50)
    return float(atm)


def run_single_cycle(test_mode: bool = False) -> bool:
    """Runs one deterministic CE/PE check cycle with dynamic RCA planning before entry."""
    init_db()
    now_ist = datetime.now(IST)
    print(f"\n[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running Nifty CE/PE Check (test_mode={test_mode})...", flush=True)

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
    signal = evaluate_deterministic_signal(snapshot)

    print(
        f"Spot: {snapshot['spot_price']} | Gap: {snapshot['opening_gap_pts']} | ST: {snapshot['supertrend_signal']} | "
        f"15m: {snapshot['trend_15m']} | ADX: {snapshot['adx_trend_strength']['adx_14']} | "
        f"Strategy: {signal.strategy} -> {signal.action} (TechScore={signal.confidence}/100)",
        flush=True,
    )

    if test_mode:
        atm_strike = select_option_strike(snapshot["spot_price"], "CE", "ATM")
        ce_preview = black_scholes_option_metrics(snapshot["spot_price"], atm_strike, snapshot["india_vix"], "CE")
        pe_preview = black_scholes_option_metrics(snapshot["spot_price"], atm_strike, snapshot["india_vix"], "PE")
        test_msg = (
            f"🧪 <b>[GITHUB TEST SCAN - DETERMINISTIC CE/PE]</b>\n"
            f"<b>Signal:</b> {signal.action} (TechScore: {signal.confidence}/100) | <b>Strategy:</b> {signal.strategy} ({signal.strike_preference})\n"
            f"<b>Nifty Spot:</b> {snapshot['spot_price']} | <b>Gap:</b> {snapshot['opening_gap_pts']:+.1f} pts | <b>VIX:</b> {snapshot['india_vix']}\n"
            f"<b>ATM {int(atm_strike)} Greeks:</b> CE ₹{ce_preview['price']:.2f} (Δ {ce_preview['delta']:+.2f}, Θ ₹{ce_preview['theta']:+.2f}/d) | "
            f"PE ₹{pe_preview['price']:.2f} (Δ {pe_preview['delta']:+.2f}, Θ ₹{pe_preview['theta']:+.2f}/d)\n"
            f"<b>15m Trend:</b> {snapshot['trend_15m']} | <b>Supertrend:</b> {snapshot['supertrend_signal']} ({snapshot['supertrend_level']})\n"
            f"<b>RSI:</b> {snapshot['rsi_14_5m']} ({snapshot['rsi_divergence']}) | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>Setup:</b> {signal.reasoning}"
        )
        print(f"Chart Read: {signal.chart_pattern_read}\nReasoning: {signal.reasoning}", flush=True)
        send_telegram(test_msg, photo_bytes=chart_bytes)
        return False

    if signal.action in ("BUY_CE", "BUY_PE") and signal.strategy != "NONE":
        opt_type = "CE" if signal.action == "BUY_CE" else "PE"

        plan = plan_trade_with_rca(
            opt_type=opt_type,
            strategy=signal.strategy,
            market_regime=signal.market_regime,
            strike_preference=signal.strike_preference,
            snapshot=snapshot,
        )
        print(f"[RCA PLAN] {plan.plan_notes}", flush=True)

        if not plan.allowed:
            print(f"Entry blocked by RCA plan: {plan.plan_notes}", flush=True)
            return True

        if signal.confidence < plan.required_confidence:
            print(
                f"Entry skipped: TechScore {signal.confidence}/100 < RCA-adjusted required score {plan.required_confidence}/100.",
                flush=True,
            )
            return True

        selected_strike = select_option_strike(snapshot["spot_price"], opt_type, plan.strike_preference)
        symbol = f"NIFTY_{int(selected_strike)}_{opt_type}"
        qty = LOT_SIZE * NUM_LOTS

        opt_metrics = black_scholes_option_metrics(
            spot=snapshot["spot_price"],
            strike=selected_strike,
            vix=snapshot["india_vix"],
            option_type=opt_type,
        )
        entry_price = opt_metrics["price"]
        entry_delta = opt_metrics["delta"]
        entry_theta = opt_metrics["theta"]
        lot_daily_theta = round(entry_theta * qty, 2)
        total_cost = entry_price * qty

        if total_cost > balance:
            print(f"Insufficient virtual balance (₹{balance:,.2f}) for ₹{total_cost:,.2f} order.", flush=True)
            return False

        stop_loss = round(entry_price * (1 - INITIAL_SL_PCT), 2)
        target_price = round(entry_price * (1 + TARGET_PROFIT_PCT), 2)

        log_open_trade(
            symbol=symbol,
            strike=selected_strike,
            opt_type=opt_type,
            qty=qty,
            entry_price=entry_price,
            entry_delta=entry_delta,
            entry_theta=entry_theta,
            stop_loss=stop_loss,
            target_price=target_price,
            strategy=signal.strategy,
            reasoning=f"{signal.chart_pattern_read} | {signal.reasoning} | RCA Plan: {plan.plan_notes}",
        )

        buy_msg = (
            f"🟢 <b>[PAPER ORDER - {signal.action} PLACED]</b>\n"
            f"<b>Strategy:</b> {signal.strategy} ({plan.strike_preference})\n"
            f"<b>Contract:</b> {symbol}\n"
            f"<b>Buy Price:</b> ₹{entry_price:.2f} | <b>Qty:</b> {qty}\n"
            f"<b>Order Value:</b> ₹{total_cost:,.2f}\n"
            f"<b>Entry Greeks:</b> Δ {entry_delta:+.2f} | Θ ₹{entry_theta:+.2f}/day (₹{lot_daily_theta:+,.2f}/lot)\n"
            f"<b>Target (+{int(TARGET_PROFIT_PCT*100)}%):</b> ₹{target_price:.2f}\n"
            f"<b>Initial SL (-{int(INITIAL_SL_PCT*100)}%):</b> ₹{stop_loss:.2f}\n"
            f"<b>Win-Lock Tiers:</b> +8%→+3% | +13%→+8% | +17%→+13%\n"
            f"<b>Spot:</b> {snapshot['spot_price']} | <b>15m:</b> {snapshot['trend_15m']} | <b>ST:</b> {snapshot['supertrend_signal']}\n"
            f"<b>RSI:</b> {snapshot['rsi_14_5m']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']} | <b>TechScore:</b> {signal.confidence}/{plan.required_confidence}\n"
            f"<b>RCA Plan:</b> {plan.plan_notes}\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>Setup:</b> {signal.reasoning}"
        )
        print(buy_msg, flush=True)
        send_telegram(buy_msg, photo_bytes=chart_bytes)
        return True
    else:
        hold_msg = (
            f"⏸ <b>[HOLD - {signal.market_regime}]</b>\n"
            f"<b>Spot:</b> {snapshot['spot_price']} | <b>ST:</b> {snapshot['supertrend_signal']} | <b>ADX:</b> {snapshot['adx_trend_strength']['adx_14']}\n"
            f"<b>Chart Read:</b> {signal.chart_pattern_read}\n"
            f"<b>Reason:</b> {signal.reasoning}"
        )
        print(f"HOLD ({signal.market_regime}): {signal.chart_pattern_read} -> {signal.reasoning}", flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_msg)
        return True


def run_burst_loop(burst_minutes: int = 15):
    """
    Runs inside a `burst_minutes` window before exiting to commit paper_trades.db:
    - When an OPEN trade exists: polls every 60 seconds so win-lock & target exits trigger fast.
    - When flat (no open trade): sleeps until the next 5-minute candle boundary (+3s buffer).
    """
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    check_num = 0
    print(
        f"Starting {burst_minutes}-minute deterministic CE/PE burst loop "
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
            mode_label = "OPEN TRADE MONITOR (60s)"
        else:
            elapsed_in_bar = (now_ist.minute % 5) * 60 + now_ist.second
            sleep_secs = max(ENTRY_SCAN_BAR_SECS - elapsed_in_bar + 3, 15)
            mode_label = "NEXT 5M CANDLE"

        if time.monotonic() + sleep_secs > deadline:
            print(f"Approaching {burst_minutes}-minute burst end; exiting loop to commit paper_trades.db.", flush=True)
            break

        print(f"[{mode_label}] Sleeping {sleep_secs}s...", flush=True)
        time.sleep(sleep_secs)

    print("Burst loop complete. Ready to commit paper_trades.db.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nifty 50 Deterministic CE/PE Paper Trading Agent")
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
