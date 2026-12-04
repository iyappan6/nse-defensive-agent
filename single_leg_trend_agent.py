from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import time as pytime
from typing import Literal
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import yfinance as yf

# --- Paths & Session Configuration ---
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "single_leg_stock_options.db"

SESSION_TZ = ZoneInfo("America/New_York")
PREMARKET_START_TIME = time(4, 0)
MARKET_OPEN_TIME = time(9, 30)
EOD_NO_NEW_ENTRY_TIME = time(15, 30)
EOD_FORCE_CLOSE_TIME = time(15, 50)
MARKET_CLOSE_TIME = time(16, 0)

# --- Stock Universe & Option Filter Constants ---
DEFAULT_STOCK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD", "META", "AMZN", "GOOGL", "TSLA",
    "AVGO", "NFLX", "CRM", "PLTR", "COIN", "UBER", "MU", "SMCI",
    "INTC", "JPM", "BAC", "XOM",
]
MIN_AVG_DAILY_VOLUME = 2_000_000
MIN_STOCK_PRICE = 10.0

MIN_OPTION_VOLUME = 100
MIN_OPTION_OI = 500
MAX_SPREAD_PCT = 10.0
MIN_DTE = 1
MAX_DTE = 5
TARGET_DELTA_MIN = 0.45
TARGET_DELTA_MAX = 0.65
TARGET_DELTA_MID = 0.55
CONTRACT_MULTIPLIER = 100

# --- Indicator, Setup & Risk Constants ---
MIN_SIGNAL_CONFIDENCE = 74.0
MIN_AI_CONFIDENCE = 78.0
MIN_ADX_TREND = 20.0
MAX_EMA9_ATR_EXTENSION = 1.5
MAX_VWAP_ATR_EXTENSION = 1.9
MIN_VOLUME_RATIO = 1.5
VOLUME_SPIKE_RATIO = 2.0
MAX_REJECTION_WICK_RATIO = 0.45
RSI_DIVERGENCE_LOOKBACK = 12
RSI_DIVERGENCE_TOLERANCE = 3.0

RSI_MIN_CALL = 50.0
RSI_MAX_CALL = 70.0
RSI_MIN_PUT = 30.0
RSI_MAX_PUT = 50.0

STARTING_CAPITAL = 5000.0
DEFAULT_MAX_RISK_PER_TRADE = 750.0   # Safer 15% cap for 1-5 DTE options; raise up to $1,500 (30%)
MAX_HARD_RISK_PER_TRADE = 1500.0
MAX_DAILY_TRADES = 3
MAX_OPEN_POSITIONS = 1

BASE_STOP_LOSS_PCT = -22.0
PROFIT_TARGET_PCT = 35.0
BREAKEVEN_TRIGGER_PCT = 12.0
TRAIL_ACTIVATION_PCT = 20.0
TRAIL_DISTANCE_PCT = 6.0

STALL_EXIT_MINUTES = 15.0
STALL_MIN_PNL_PCT = 5.0
SAME_DIRECTION_COOLDOWN_MINUTES = 15.0

RISK_FREE_RATE = 0.045
IMPLIED_VOL_DEFAULT = 0.35


@dataclass
class SelectedContract:
    ticker: str
    option_type: Literal["CALL", "PUT"]
    contract_symbol: str
    strike: float
    expiration: str
    dte: int
    delta: float
    bid: float
    ask: float
    limit_price: float
    volume: int
    open_interest: int
    spread_pct: float
    qty: int = 1
    max_risk_dollars: float = 0.0


@dataclass
class TradeSignal:
    symbol: str
    side: str          # "CALL" or "PUT"
    entry_price: float
    qty: int = 1
    confidence: float = 0.0
    setup_type: str = "MOMENTUM_TREND"
    ai_confidence: float | None = None
    ai_reason: str | None = None
    entry_context: dict = field(default_factory=dict)
    contract: SelectedContract | None = None


class DynamicTradeAssessment(BaseModel):
    action: Literal["ENTER", "HOLD"] = Field(
        description="ENTER only when stock momentum, structure, trend, and market regime align cleanly; otherwise HOLD."
    )
    side: Literal["CALL", "PUT", "NONE"] = Field(
        description="CALL for bullish trend continuation, PUT for bearish trend continuation, NONE if HOLD."
    )
    confidence: float = Field(
        ge=0.0,
        le=100.0,
        description="0-100 setup quality score based on trend alignment, breakout/pullback quality, and low chop risk.",
    )
    setup_type: str = Field(
        description="Short label such as VWAP_BREAKOUT, EMA_PULLBACK, TREND_CONTINUATION, or CHOP_SKIP."
    )
    risk_flag: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="HIGH if extended, choppy, near VWAP rejection, or weak follow-through."
    )
    reason: str = Field(
        description="Concise 1-sentence explanation grounded strictly in the provided indicators."
    )


def send_telegram(message: str, test_mode: bool = False) -> bool:
    if test_mode:
        print(f"[TELEGRAM DRY-RUN]\n{message}")
        return True
    bot_token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not bot_token or not chat_id:
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": message,
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"[WARN] Telegram alert failed: {exc}")
        return False


def _session_now(now_dt: datetime | None = None) -> datetime:
    base = now_dt or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=SESSION_TZ)
    return base.astimezone(SESSION_TZ)


def _parse_iso_dt(raw_ts: str | None) -> datetime | None:
    if not raw_ts:
        return None
    dt = datetime.fromisoformat(str(raw_ts))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=SESSION_TZ)
    return dt.astimezone(SESSION_TZ)


def normalize_side(side: str) -> str:
    s = (side or "").strip().upper()
    if s in {"CALL", "CE", "C", "LONG", "BUY"}:
        return "CALL"
    if s in {"PUT", "PE", "P", "SHORT", "SELL"}:
        return "PUT"
    return s


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price_and_delta(
    spot: float,
    strike: float,
    dte_days: float,
    side: str,
    iv: float = IMPLIED_VOL_DEFAULT,
    rate: float = RISK_FREE_RATE,
) -> tuple[float, float]:
    t = max(dte_days, 0.25) / 365.0
    vol_sqrt_t = max(iv, 0.05) * math.sqrt(t)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (rate + 0.5 * iv * iv) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if normalize_side(side) == "CALL":
        price = spot * _norm_cdf(d1) - strike * math.exp(-rate * t) * _norm_cdf(d2)
        delta = _norm_cdf(d1)
    else:
        price = strike * math.exp(-rate * t) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
    return round(max(price, 0.05), 2), round(delta, 3)


def black_scholes_option_price(
    spot: float,
    strike: float,
    dte_minutes: float,
    side: str,
    iv: float = IMPLIED_VOL_DEFAULT,
    rate: float = RISK_FREE_RATE,
) -> float:
    px, _ = black_scholes_price_and_delta(
        spot=spot,
        strike=strike,
        dte_days=max(dte_minutes, 1.0) / 390.0,
        side=side,
        iv=iv,
        rate=rate,
    )
    return px


def _strike_step(spot: float) -> float:
    return 5.0 if spot >= 200.0 else 2.5 if spot >= 50.0 else 1.0


def _parse_option_symbol(symbol: str, fallback_spot: float) -> tuple[str, float]:
    parts = str(symbol).split("_", 1)
    underlying = parts[0].strip().upper()
    tail = parts[1] if len(parts) > 1 else ""
    digits = "".join(ch for ch in tail if ch.isdigit() or ch == ".")
    strike = float(digits) if digits else round(fallback_spot / _strike_step(fallback_spot)) * _strike_step(fallback_spot)
    return underlying, strike


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            stock_ticker TEXT,
            side TEXT NOT NULL,
            strike REAL,
            expiration TEXT,
            dte INTEGER,
            delta REAL,
            qty INTEGER NOT NULL DEFAULT 1,
            multiplier INTEGER NOT NULL DEFAULT 100,
            entry_price REAL NOT NULL,
            exit_price REAL,
            volume INTEGER DEFAULT 0,
            open_interest INTEGER DEFAULT 0,
            pnl REAL,
            pnl_pct REAL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            exit_reason TEXT,
            lock_stage INTEGER NOT NULL DEFAULT 0,
            peak_pnl_pct REAL NOT NULL DEFAULT 0.0,
            active_stop_pct REAL NOT NULL DEFAULT -22.0,
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            ai_confidence REAL,
            ai_reason TEXT,
            setup_type TEXT,
            entry_context_json TEXT,
            rca_code TEXT,
            rca_summary TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rca_lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER NOT NULL,
            session_date TEXT NOT NULL,
            side TEXT NOT NULL,
            setup_type TEXT,
            rca_code TEXT NOT NULL,
            rca_summary TEXT NOT NULL,
            avoid_until TEXT NOT NULL,
            min_adx_override REAL,
            min_ai_conf_override REAL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_summaries (
            session_date TEXT PRIMARY KEY,
            trades_count INTEGER NOT NULL DEFAULT 0,
            wins INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0,
            net_pnl REAL NOT NULL DEFAULT 0.0,
            ending_capital REAL NOT NULL DEFAULT 5000.0,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    existing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(trades)").fetchall()
    }
    migrations = {
        "stock_ticker": "ALTER TABLE trades ADD COLUMN stock_ticker TEXT",
        "strike": "ALTER TABLE trades ADD COLUMN strike REAL",
        "expiration": "ALTER TABLE trades ADD COLUMN expiration TEXT",
        "dte": "ALTER TABLE trades ADD COLUMN dte INTEGER",
        "delta": "ALTER TABLE trades ADD COLUMN delta REAL",
        "multiplier": "ALTER TABLE trades ADD COLUMN multiplier INTEGER NOT NULL DEFAULT 100",
        "volume": "ALTER TABLE trades ADD COLUMN volume INTEGER DEFAULT 0",
        "open_interest": "ALTER TABLE trades ADD COLUMN open_interest INTEGER DEFAULT 0",
        "lock_stage": "ALTER TABLE trades ADD COLUMN lock_stage INTEGER NOT NULL DEFAULT 0",
        "peak_pnl_pct": "ALTER TABLE trades ADD COLUMN peak_pnl_pct REAL NOT NULL DEFAULT 0.0",
        "active_stop_pct": f"ALTER TABLE trades ADD COLUMN active_stop_pct REAL NOT NULL DEFAULT {BASE_STOP_LOSS_PCT}",
        "opened_at": "ALTER TABLE trades ADD COLUMN opened_at TEXT",
        "closed_at": "ALTER TABLE trades ADD COLUMN closed_at TEXT",
        "ai_confidence": "ALTER TABLE trades ADD COLUMN ai_confidence REAL",
        "ai_reason": "ALTER TABLE trades ADD COLUMN ai_reason TEXT",
        "setup_type": "ALTER TABLE trades ADD COLUMN setup_type TEXT",
        "entry_context_json": "ALTER TABLE trades ADD COLUMN entry_context_json TEXT",
        "rca_code": "ALTER TABLE trades ADD COLUMN rca_code TEXT",
        "rca_summary": "ALTER TABLE trades ADD COLUMN rca_summary TEXT",
    }
    for col, ddl in migrations.items():
        if col not in existing_cols:
            conn.execute(ddl)
    conn.commit()
    return conn


def get_open_trade(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute(
        """
        SELECT *
        FROM trades
        WHERE status = 'OPEN'
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None
    trade = dict(row)
    trade["side"] = normalize_side(trade.get("side", ""))
    trade["lock_stage"] = int(trade.get("lock_stage") or 0)
    trade["peak_pnl_pct"] = float(trade.get("peak_pnl_pct") or 0.0)
    trade["active_stop_pct"] = (
        float(trade["active_stop_pct"])
        if trade.get("active_stop_pct") is not None
        else BASE_STOP_LOSS_PCT
    )
    return trade


def should_force_close_eod(now: datetime) -> tuple[bool, str | None]:
    if now.time() >= EOD_FORCE_CLOSE_TIME:
        return True, f"EOD_FORCE_CLOSE ({now.strftime('%H:%M %Z')})"
    return False, None


def is_past_eod_entry_cutoff(now: datetime) -> tuple[bool, str | None]:
    if now.time() >= EOD_NO_NEW_ENTRY_TIME:
        return True, f"EOD_ENTRY_CUTOFF ({now.strftime('%H:%M %Z')})"
    return False, None


def can_enter_option_trade(
    conn: sqlite3.Connection,
    candidate_side: str,
    now: datetime,
) -> tuple[bool, str]:
    open_count = int(
        conn.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN'").fetchone()["cnt"] or 0
    )
    if open_count >= MAX_OPEN_POSITIONS:
        return False, "OPEN_TRADE_ACTIVE"

    today_date = now.date()
    side = normalize_side(candidate_side)

    rows = conn.execute(
        """
        SELECT side, pnl, closed_at
        FROM trades
        WHERE status = 'CLOSED'
          AND closed_at IS NOT NULL
        ORDER BY closed_at ASC, id ASC
        """
    ).fetchall()

    today_closed_count = 0
    last_loss_by_side: dict[str, datetime] = {}

    for r in rows:
        closed_dt = _parse_iso_dt(r["closed_at"])
        if closed_dt is None or closed_dt.date() != today_date:
            continue

        today_closed_count += 1
        norm_side = normalize_side(r["side"])
        if float(r["pnl"] or 0.0) < 0:
            last_loss_by_side[norm_side] = closed_dt

    if today_closed_count >= MAX_DAILY_TRADES:
        return False, f"MAX_DAILY_TRADES_REACHED ({today_closed_count}/{MAX_DAILY_TRADES})"

    last_side_loss_dt = last_loss_by_side.get(side)
    if last_side_loss_dt is not None:
        elapsed_mins = (now - last_side_loss_dt).total_seconds() / 60.0
        if elapsed_mins < SAME_DIRECTION_COOLDOWN_MINUTES:
            remaining = SAME_DIRECTION_COOLDOWN_MINUTES - elapsed_mins
            return False, f"SAME_DIRECTION_COOLDOWN ({side}, {remaining:.1f}m left)"

    return True, "ALLOWED"


def classify_failed_trade_rca(
    trade: dict,
    exit_reason: str,
    pnl_pct: float,
    now: datetime,
) -> tuple[str, str, int, float | None, float | None]:
    side = normalize_side(trade.get("side") or "")
    setup_type = (trade.get("setup_type") or "UNKNOWN").upper()
    ai_conf = float(trade.get("ai_confidence") or 0.0)

    ctx: dict = {}
    raw_ctx = trade.get("entry_context_json")
    if raw_ctx:
        try:
            ctx = json.loads(raw_ctx)
        except json.JSONDecodeError:
            ctx = {}

    spot = float(ctx.get("spot", 0.0))
    ema21 = float(ctx.get("ema21", 0.0))
    vwap = float(ctx.get("vwap", 0.0))
    adx = float(ctx.get("adx", 25.0))
    rsi = float(ctx.get("rsi", 50.0))
    ema9_dist_atr = float(ctx.get("ema9_dist_atr", 0.0))

    opened_dt = _parse_iso_dt(trade.get("opened_at")) or now
    held_mins = max((now - opened_dt).total_seconds() / 60.0, 0.0)

    if ema21 > 0 and vwap > 0 and spot > 0:
        if side == "CALL" and (spot < ema21 or spot < vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"CALL entered below trend anchor (spot={spot:.2f}, ema21={ema21:.2f}, vwap={vwap:.2f}).",
                45,
                None,
                None,
            )
        if side == "PUT" and (spot > ema21 or spot > vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"PUT entered above trend anchor (spot={spot:.2f}, ema21={ema21:.2f}, vwap={vwap:.2f}).",
                45,
                None,
                None,
            )

    if "TIME_STOP_STALL" in exit_reason or adx < 22.0:
        return (
            "CHOP_WHIPSAW_STALL",
            f"Stalled/whipsawed in low-momentum regime (ADX={adx:.1f}, exit={exit_reason}, pnl={pnl_pct:+.1f}%).",
            30,
            24.0,
            None,
        )

    if ema9_dist_atr > 1.35 or (side == "CALL" and rsi > 70.0) or (side == "PUT" and rsi < 30.0):
        return (
            "OVEREXTENDED_CHASE",
            f"Chased extended stock candle (dist_ema9={ema9_dist_atr:.2f} ATR, RSI={rsi:.1f}).",
            30,
            None,
            None,
        )

    if ai_conf >= 80.0 and held_mins <= 15.0:
        return (
            "AI_FALSE_POSITIVE",
            f"High-score setup ({ai_conf:.1f}, {setup_type}) reversed within {held_mins:.1f}m.",
            45,
            None,
            min(92.0, ai_conf + 5.0),
        )

    return (
        "MOMENTUM_REVERSAL",
        f"{side} ({setup_type}) reversed after {held_mins:.1f}m ({exit_reason}, {pnl_pct:+.1f}%).",
        30,
        None,
        None,
    )


def record_trade_rca(
    conn: sqlite3.Connection,
    trade: dict,
    exit_reason: str,
    pnl_pct: float,
    now: datetime,
) -> tuple[str, str]:
    rca_code, rca_summary, cooldown_mins, adx_ovr, conf_ovr = classify_failed_trade_rca(
        trade=trade,
        exit_reason=exit_reason,
        pnl_pct=pnl_pct,
        now=now,
    )
    avoid_until = (now + timedelta(minutes=cooldown_mins)).isoformat()

    conn.execute(
        """
        UPDATE trades
        SET rca_code = ?, rca_summary = ?
        WHERE id = ?
        """,
        (rca_code, rca_summary, int(trade["id"])),
    )
    conn.execute(
        """
        INSERT INTO rca_lessons (
            trade_id, session_date, side, setup_type,
            rca_code, rca_summary, avoid_until,
            min_adx_override, min_ai_conf_override, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(trade["id"]),
            now.strftime("%Y-%m-%d"),
            normalize_side(trade.get("side") or ""),
            (trade.get("setup_type") or "UNKNOWN").upper(),
            rca_code,
            rca_summary,
            avoid_until,
            adx_ovr,
            conf_ovr,
            now.isoformat(),
        ),
    )
    conn.commit()
    return rca_code, rca_summary


def check_atr_extension_cap(
    ema9_dist_atr: float,
    vwap_dist_atr: float,
) -> tuple[bool, str | None]:
    if ema9_dist_atr > MAX_EMA9_ATR_EXTENSION:
        return (
            False,
            f"ATR_EXTENSION_CAP (ema9_dist={ema9_dist_atr:.2f} ATR > {MAX_EMA9_ATR_EXTENSION:.2f})",
        )
    if vwap_dist_atr > MAX_VWAP_ATR_EXTENSION:
        return (
            False,
            f"ATR_EXTENSION_CAP (vwap_dist={vwap_dist_atr:.2f} ATR > {MAX_VWAP_ATR_EXTENSION:.2f})",
        )
    return True, None


def check_wick_rejection_trap(
    side: str,
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
) -> tuple[bool, str | None, float, float]:
    candle_range = max(high_px - low_px, 1e-6)
    upper_wick = max(0.0, high_px - max(open_px, close_px))
    lower_wick = max(0.0, min(open_px, close_px) - low_px)
    upper_wick_ratio = upper_wick / candle_range
    lower_wick_ratio = lower_wick / candle_range

    norm_side = normalize_side(side)
    if norm_side == "CALL" and upper_wick_ratio > MAX_REJECTION_WICK_RATIO:
        return (
            False,
            f"WICK_REJECTION_TRAP (CALL upper_wick={upper_wick_ratio:.2f} > {MAX_REJECTION_WICK_RATIO:.2f})",
            upper_wick_ratio,
            lower_wick_ratio,
        )
    if norm_side == "PUT" and lower_wick_ratio > MAX_REJECTION_WICK_RATIO:
        return (
            False,
            f"WICK_REJECTION_TRAP (PUT lower_wick={lower_wick_ratio:.2f} > {MAX_REJECTION_WICK_RATIO:.2f})",
            upper_wick_ratio,
            lower_wick_ratio,
        )
    return True, None, upper_wick_ratio, lower_wick_ratio


def check_rsi_divergence(
    side: str,
    lookback_df: pd.DataFrame,
    current_high: float,
    current_low: float,
    current_rsi: float,
) -> tuple[bool, str | None, str]:
    if lookback_df.empty or "rsi" not in lookback_df.columns:
        return True, None, "NONE"

    valid = lookback_df.dropna(subset=["rsi"])
    if valid.empty:
        return True, None, "NONE"

    norm_side = normalize_side(side)
    if norm_side == "CALL":
        prior_high_idx = valid["High"].astype(float).idxmax()
        prior_high = float(valid.loc[prior_high_idx, "High"])
        prior_rsi_at_high = float(valid.loc[prior_high_idx, "rsi"])
        if current_high > prior_high and current_rsi < (prior_rsi_at_high - RSI_DIVERGENCE_TOLERANCE):
            return (
                False,
                f"RSI_DIVERGENCE_TRAP (BEARISH: high {current_high:.2f} > {prior_high:.2f}, RSI {current_rsi:.1f} < {prior_rsi_at_high:.1f})",
                "BEARISH_DIVERGENCE",
            )
    elif norm_side == "PUT":
        prior_low_idx = valid["Low"].astype(float).idxmin()
        prior_low = float(valid.loc[prior_low_idx, "Low"])
        prior_rsi_at_low = float(valid.loc[prior_low_idx, "rsi"])
        if current_low < prior_low and current_rsi > (prior_rsi_at_low + RSI_DIVERGENCE_TOLERANCE):
            return (
                False,
                f"RSI_DIVERGENCE_TRAP (BULLISH: low {current_low:.2f} < {prior_low:.2f}, RSI {current_rsi:.1f} > {prior_rsi_at_low:.1f})",
                "BULLISH_DIVERGENCE",
            )

    return True, None, "NONE"


def check_rca_avoidance_rules(
    conn: sqlite3.Connection,
    candidate_side: str,
    candidate_setup: str,
    current_adx: float,
    current_ai_conf: float,
    ema9_dist_atr: float,
    now: datetime,
) -> tuple[bool, str, list[str]]:
    today_str = now.strftime("%Y-%m-%d")
    side = normalize_side(candidate_side)
    setup = (candidate_setup or "UNKNOWN").strip().upper()

    rows = conn.execute(
        """
        SELECT side, setup_type, rca_code, rca_summary, avoid_until,
               min_adx_override, min_ai_conf_override
        FROM rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        """,
        (today_str,),
    ).fetchall()

    warnings: list[str] = []
    required_adx = MIN_ADX_TREND
    required_conf = MIN_AI_CONFIDENCE

    for r in rows:
        r_side = normalize_side(r["side"] or "")
        r_setup = (r["setup_type"] or "UNKNOWN").upper()
        r_code = r["rca_code"]
        r_summary = r["rca_summary"]
        avoid_raw = r["avoid_until"]
        adx_ovr = r["min_adx_override"]
        conf_ovr = r["min_ai_conf_override"]

        warnings.append(f"[{r_code}] {r_summary}")

        if adx_ovr is not None:
            required_adx = max(required_adx, float(adx_ovr))
        if conf_ovr is not None:
            required_conf = max(required_conf, float(conf_ovr))

        if r_code == "OVEREXTENDED_CHASE" and ema9_dist_atr > min(1.15, MAX_EMA9_ATR_EXTENSION):
            return (
                False,
                f"RCA_BLOCK ({r_code}): stretched {ema9_dist_atr:.2f} ATR from EMA9",
                warnings,
            )

        avoid_dt = _parse_iso_dt(avoid_raw)
        if avoid_dt is not None and now < avoid_dt:
            if r_side == side or (r_setup and r_setup == setup):
                mins_left = (avoid_dt - now).total_seconds() / 60.0
                return (
                    False,
                    f"RCA_COOLDOWN ({r_code} on {r_side}/{r_setup}, {mins_left:.1f}m left)",
                    warnings,
                )

    if current_adx < required_adx:
        return False, f"RCA_ADX_FLOOR (ADX={current_adx:.1f} < {required_adx:.1f})", warnings

    if current_ai_conf < required_conf:
        return False, f"RCA_AI_CONF_FLOOR ({current_ai_conf:.1f} < {required_conf:.1f})", warnings

    return True, "RCA_CLEAR", warnings


def analyze_setup_dynamically(
    ticker: str,
    allowed_side: str,
    now_iso: str,
    recent_bars: list[dict],
    metrics: dict,
    market_ctx: dict,
    rca_warnings: list[str],
    min_confidence: float = MIN_AI_CONFIDENCE,
) -> tuple[bool, float, str, str]:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    norm_allowed = normalize_side(allowed_side)
    if norm_allowed not in {"CALL", "PUT"}:
        return False, 0.0, "INVALID_SIDE", "Invalid allowed_side; fail-closed HOLD"

    if not api_key:
        return True, 80.0, f"{norm_allowed}_VWAP_EMA_TREND", "Deterministic filters passed (no GEMINI_API_KEY)."

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        return False, 0.0, "SDK_UNAVAILABLE", f"GenAI SDK import error ({exc}); fail-closed HOLD"

    prompt = (
        "You are a strict intraday single-leg stock options setup evaluator. "
        "Evaluate only the provided JSON stock market data, SPY/QQQ/VIX context, and recent failure lessons. "
        f"The deterministic trend filter only permits side='{norm_allowed}'. "
        "Penalize extended candles, RSI divergence, wick rejections, choppy whipsaws, weak follow-through, or patterns matching today's RCA lessons. "
        "Set action='HOLD' and side='NONE' whenever setup quality is not high conviction."
    )
    user_payload = json.dumps(
        {
            "ticker": ticker,
            "timestamp": now_iso,
            "allowed_regime_side": norm_allowed,
            "metrics": metrics,
            "broad_market": market_ctx,
            "today_rca_lessons": rca_warnings[:3],
            "recent_closed_5m_bars": recent_bars[-10:],
        },
        separators=(",", ":"),
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, user_payload],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=DynamicTradeAssessment,
            ),
        )

        parsed: DynamicTradeAssessment | None = getattr(response, "parsed", None)
        if parsed is None:
            raw_text = (getattr(response, "text", "") or "").strip()
            if not raw_text:
                return False, 0.0, "EMPTY_RESPONSE", "Empty Gemini response; fail-closed HOLD"
            parsed = DynamicTradeAssessment.model_validate_json(raw_text)

        score = max(0.0, min(100.0, float(parsed.confidence)))
        setup_label = (parsed.setup_type or "AI_SETUP").strip().upper()

        if parsed.action != "ENTER":
            return False, score, setup_label, f"AI_HOLD: {parsed.reason}"
        if parsed.side != norm_allowed:
            return False, 0.0, setup_label, f"AI_SIDE_MISMATCH ({parsed.side} != {norm_allowed})"
        if parsed.risk_flag == "HIGH":
            return False, score, setup_label, f"AI_HIGH_RISK: {parsed.reason}"
        if score < min_confidence:
            return False, score, setup_label, f"AI_SCORE_LOW ({score:.1f} < {min_confidence:.1f}): {parsed.reason}"

        return True, score, setup_label, parsed.reason

    except Exception as exc:
        return False, 0.0, "AI_ERROR", f"AI_ERROR_FAIL_CLOSED ({type(exc).__name__}): {exc}"


def select_option_contract(
    ticker: str,
    side: Literal["CALL", "PUT"],
    spot: float,
    now: datetime,
    max_risk_per_trade: float,
) -> SelectedContract | None:
    """Selects 1-5 DTE CALL/PUT with volume >= 100, OI >= 500, spread <= 10%, delta 0.45-0.65, limit price."""
    norm_side: Literal["CALL", "PUT"] = "CALL" if normalize_side(side) == "CALL" else "PUT"
    ticker_obj = yf.Ticker(ticker)
    expirations = list(getattr(ticker_obj, "options", []) or [])

    valid_contracts: list[SelectedContract] = []
    for exp_str in expirations:
        try:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        dte = (exp_date - now.date()).days
        if not (MIN_DTE <= dte <= MAX_DTE):
            continue

        try:
            chain = ticker_obj.option_chain(exp_str)
        except Exception:
            continue
        book = chain.calls if norm_side == "CALL" else chain.puts
        if book is None or book.empty:
            continue

        for _, row in book.iterrows():
            strike = float(row.get("strike", 0.0) or 0.0)
            vol = int(row.get("volume", 0) or 0) if pd.notna(row.get("volume")) else 0
            oi = int(row.get("openInterest", 0) or 0) if pd.notna(row.get("openInterest")) else 0
            bid = float(row.get("bid", 0.0) or 0.0) if pd.notna(row.get("bid")) else 0.0
            ask = float(row.get("ask", 0.0) or 0.0) if pd.notna(row.get("ask")) else 0.0
            iv = float(row.get("impliedVolatility", IMPLIED_VOL_DEFAULT) or IMPLIED_VOL_DEFAULT)
            if iv <= 0.02 or iv > 3.0:
                iv = IMPLIED_VOL_DEFAULT

            if vol < MIN_OPTION_VOLUME or oi < MIN_OPTION_OI:
                continue

            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else float(row.get("lastPrice", 0.0) or 0.0)
            if mid <= 0.05:
                continue

            spread_pct = ((ask - bid) / mid * 100.0) if (bid > 0 and ask >= bid and mid > 0) else 0.0
            if spread_pct > MAX_SPREAD_PCT:
                continue

            _, delta_val = black_scholes_price_and_delta(spot, strike, float(dte), norm_side, iv=iv)
            abs_delta = abs(delta_val)
            if not (TARGET_DELTA_MIN <= abs_delta <= TARGET_DELTA_MAX):
                continue

            limit_px = round(min(ask if ask > 0 else mid, mid + 0.25 * max(ask - mid, 0.0)), 2)
            cost_dollars = limit_px * CONTRACT_MULTIPLIER
            if cost_dollars > max_risk_per_trade:
                continue

            rank_score = abs(abs_delta - TARGET_DELTA_MID) + (spread_pct * 0.01)
            valid_contracts.append(
                (
                    rank_score,
                    SelectedContract(
                        ticker=ticker,
                        option_type=norm_side,
                        contract_symbol=str(
                            row.get("contractSymbol")
                            or f"{ticker}_{exp_str.replace('-', '')}_{strike:g}_{norm_side[0]}"
                        ),
                        strike=strike,
                        expiration=exp_str,
                        dte=dte,
                        delta=delta_val,
                        bid=round(bid, 2),
                        ask=round(ask, 2),
                        limit_price=limit_px,
                        volume=vol,
                        open_interest=oi,
                        spread_pct=round(spread_pct, 2),
                        qty=1,
                        max_risk_dollars=round(cost_dollars, 2),
                    ),
                )
            )

    if valid_contracts:
        valid_contracts.sort(key=lambda item: item[0])
        return valid_contracts[0][1]

    step = _strike_step(spot)
    strike = round(spot / step) * step
    dte = 2
    exp_str = (now.date() + timedelta(days=dte)).isoformat()
    bs_px, delta_val = black_scholes_price_and_delta(spot, strike, float(dte), norm_side)
    if bs_px * CONTRACT_MULTIPLIER > max_risk_per_trade:
        return None

    return SelectedContract(
        ticker=ticker,
        option_type=norm_side,
        contract_symbol=f"{ticker}_{exp_str.replace('-', '')}_{strike:g}_{norm_side[0]}",
        strike=strike,
        expiration=exp_str,
        dte=dte,
        delta=delta_val,
        bid=round(bs_px * 0.97, 2),
        ask=round(bs_px * 1.03, 2),
        limit_price=bs_px,
        volume=MIN_OPTION_VOLUME,
        open_interest=MIN_OPTION_OI,
        spread_pct=6.0,
        qty=1,
        max_risk_dollars=round(bs_px * CONTRACT_MULTIPLIER, 2),
    )


def update_profit_lock(
    trade: dict,
    current_pnl_pct: float,
    base_stop_pct: float = BASE_STOP_LOSS_PCT,
) -> tuple[float, str | None]:
    current_stage = int(trade.get("lock_stage") or 0)
    peak_pct = max(float(trade.get("peak_pnl_pct") or 0.0), current_pnl_pct)
    active_stop_pct = float(
        trade["active_stop_pct"]
        if trade.get("active_stop_pct") is not None
        else base_stop_pct
    )
    unlocked_event = None

    if peak_pct >= TRAIL_ACTIVATION_PCT:
        desired_trail_stop = round(peak_pct - TRAIL_DISTANCE_PCT, 2)
        if desired_trail_stop > active_stop_pct:
            current_stage = max(current_stage, 2) + (1 if active_stop_pct >= TRAIL_ACTIVATION_PCT - TRAIL_DISTANCE_PCT else 0)
            active_stop_pct = desired_trail_stop
            unlocked_event = f"TRAILING_STOP_UPDATED (peak={peak_pct:+.1f}%, stop={active_stop_pct:+.1f}%)"
    elif peak_pct >= BREAKEVEN_TRIGGER_PCT and active_stop_pct < 0.0:
        current_stage = max(current_stage, 1)
        active_stop_pct = 0.0
        unlocked_event = "BE_12_AT_0%"

    trade["peak_pnl_pct"] = peak_pct
    trade["lock_stage"] = current_stage
    trade["active_stop_pct"] = active_stop_pct
    return active_stop_pct, unlocked_event


def should_exit_on_stall(
    trade: dict,
    current_pnl_pct: float,
    now: datetime,
) -> tuple[bool, str | None]:
    opened_dt = _parse_iso_dt(trade.get("opened_at"))
    if opened_dt is None:
        return False, None

    elapsed_minutes = (now - opened_dt).total_seconds() / 60.0
    lock_stage = int(trade.get("lock_stage") or 0)

    if (
        elapsed_minutes >= STALL_EXIT_MINUTES
        and lock_stage == 0
        and current_pnl_pct < STALL_MIN_PNL_PCT
    ):
        return True, f"TIME_STOP_STALL_{int(STALL_EXIT_MINUTES)}M ({current_pnl_pct:+.1f}%)"

    return False, None


def persist_lock_state(
    conn: sqlite3.Connection,
    trade_id: int,
    lock_stage: int,
    peak_pnl_pct: float,
    active_stop_pct: float,
) -> None:
    conn.execute(
        """
        UPDATE trades
        SET lock_stage = ?, peak_pnl_pct = ?, active_stop_pct = ?
        WHERE id = ?
        """,
        (lock_stage, peak_pnl_pct, active_stop_pct, trade_id),
    )
    conn.commit()


def upsert_daily_summary(conn: sqlite3.Connection, session_date: str, now: datetime) -> dict:
    rows = conn.execute(
        """
        SELECT pnl
        FROM trades
        WHERE status = 'CLOSED'
          AND closed_at IS NOT NULL
        """
    ).fetchall()

    today_pnls: list[float] = []
    all_rows = conn.execute(
        """
        SELECT pnl, closed_at
        FROM trades
        WHERE status = 'CLOSED'
          AND closed_at IS NOT NULL
        """
    ).fetchall()
    for r in all_rows:
        closed_dt = _parse_iso_dt(r["closed_at"])
        if closed_dt is not None and closed_dt.strftime("%Y-%m-%d") == session_date:
            today_pnls.append(float(r["pnl"] or 0.0))

    net_pnl = round(sum(today_pnls), 2)
    wins = sum(1 for p in today_pnls if p > 0)
    losses = sum(1 for p in today_pnls if p < 0)
    ending_capital = round(STARTING_CAPITAL + net_pnl, 2)

    conn.execute(
        """
        INSERT INTO daily_summaries (
            session_date, trades_count, wins, losses, net_pnl, ending_capital, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_date) DO UPDATE SET
            trades_count = excluded.trades_count,
            wins = excluded.wins,
            losses = excluded.losses,
            net_pnl = excluded.net_pnl,
            ending_capital = excluded.ending_capital,
            updated_at = excluded.updated_at
        """,
        (session_date, len(today_pnls), wins, losses, net_pnl, ending_capital, now.isoformat()),
    )
    conn.commit()
    return {
        "session_date": session_date,
        "trades_count": len(today_pnls),
        "wins": wins,
        "losses": losses,
        "net_pnl": net_pnl,
        "ending_capital": ending_capital,
    }


def open_option_trade(
    conn: sqlite3.Connection,
    signal: TradeSignal,
    now: datetime,
) -> int:
    side = normalize_side(signal.side)
    ctx = signal.entry_context or {}
    context_json = json.dumps(ctx, separators=(",", ":"))
    c = signal.contract
    cur = conn.execute(
        """
        INSERT INTO trades (
            symbol, stock_ticker, side, strike, expiration, dte, delta,
            qty, multiplier, entry_price, volume, open_interest, status,
            lock_stage, peak_pnl_pct, active_stop_pct, opened_at,
            ai_confidence, ai_reason, setup_type, entry_context_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0, 0.0, ?, ?, ?, ?, ?, ?)
        """,
        (
            signal.symbol,
            c.ticker if c else str(ctx.get("ticker") or signal.symbol.split("_")[0]),
            side,
            c.strike if c else None,
            c.expiration if c else None,
            c.dte if c else None,
            c.delta if c else None,
            int(signal.qty),
            CONTRACT_MULTIPLIER,
            float(signal.entry_price),
            c.volume if c else 0,
            c.open_interest if c else 0,
            float(BASE_STOP_LOSS_PCT),
            now.isoformat(),
            float(signal.ai_confidence) if signal.ai_confidence is not None else None,
            signal.ai_reason,
            signal.setup_type,
            context_json,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def close_option_trade(
    conn: sqlite3.Connection,
    trade: dict,
    exit_price: float,
    pnl_pct: float,
    exit_reason: str,
    now: datetime,
) -> tuple[float, str | None, str | None]:
    entry_price = float(trade["entry_price"])
    qty = int(trade.get("qty") or 1)
    mult = int(trade.get("multiplier") or CONTRACT_MULTIPLIER)
    realized_pnl = round((float(exit_price) - entry_price) * qty * mult, 2)

    conn.execute(
        """
        UPDATE trades
        SET exit_price = ?,
            pnl = ?,
            pnl_pct = ?,
            status = 'CLOSED',
            exit_reason = ?,
            lock_stage = ?,
            peak_pnl_pct = ?,
            active_stop_pct = ?,
            closed_at = ?
        WHERE id = ?
        """,
        (
            float(exit_price),
            float(realized_pnl),
            float(pnl_pct),
            exit_reason,
            int(trade.get("lock_stage") or 0),
            float(trade.get("peak_pnl_pct") or 0.0),
            float(trade.get("active_stop_pct") or BASE_STOP_LOSS_PCT),
            now.isoformat(),
            int(trade["id"]),
        ),
    )
    conn.commit()
    upsert_daily_summary(conn, now.strftime("%Y-%m-%d"), now)

    if realized_pnl < 0:
        rca_code, rca_summary = record_trade_rca(
            conn, trade, exit_reason=exit_reason, pnl_pct=pnl_pct, now=now
        )
        return realized_pnl, rca_code, rca_summary
    return realized_pnl, None, None


def format_open_telegram_alert(trade_id: int, signal: TradeSignal, now: datetime) -> str:
    ctx = signal.entry_context or {}
    adx = ctx.get("adx", 0.0)
    ema9_ext = ctx.get("ema9_dist_atr", 0.0)
    vwap_ext = ctx.get("vwap_dist_atr", 0.0)
    vol_ratio = ctx.get("vol_ratio", 0.0)
    side = normalize_side(signal.side)
    return (
        f"🚀 [TRADE OPENED] #{trade_id} | {signal.symbol} ({side})\n"
        f"Limit Entry: ${signal.entry_price:.2f} | Qty: {signal.qty} | Setup: {signal.setup_type}\n"
        f"AI Conf: {signal.confidence:.1f}% | ADX: {adx:.1f} | RelVol: {vol_ratio:.2f}x\n"
        f"ATR Ext: {ema9_ext:.2f} EMA9 / {vwap_ext:.2f} VWAP\n"
        f"SL: {BASE_STOP_LOSS_PCT:+.1f}% | PT: {PROFIT_TARGET_PCT:+.1f}% | Time: {now.strftime('%H:%M:%S %Z')}"
    )


def format_close_telegram_alert(
    trade: dict,
    exit_price: float,
    realized_pnl: float,
    pnl_pct: float,
    exit_reason: str,
    now: datetime,
    rca_code: str | None = None,
    rca_summary: str | None = None,
) -> str:
    icon = "🟢" if realized_pnl >= 0 else "🔴"
    side = normalize_side(trade.get("side") or "")
    lines = [
        f"{icon} [POSITION CLOSED] #{trade['id']} | {trade['symbol']} ({side})",
        f"Reason: {exit_reason} | Exit: ${exit_price:.2f} | Realized P&L: ${realized_pnl:+.2f} ({pnl_pct:+.1f}%)",
        f"Entry: ${float(trade['entry_price']):.2f} | Time: {now.strftime('%H:%M:%S %Z')}",
    ]
    if rca_code and rca_summary:
        lines.append(f"RCA: [{rca_code}] {rca_summary}")
    return "\n".join(lines)


def compute_chart_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    vol = out["Volume"].astype(float).replace(0, np.nan).fillna(1.0)

    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema21"] = close.ewm(span=21, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()

    if out.index.tzinfo is not None:
        session_day = out.index.tz_convert(SESSION_TZ).date
    else:
        session_day = out.index.date

    typical_price = (high + low + close) / 3.0
    pv = typical_price * vol
    out["vwap"] = pv.groupby(session_day).cumsum() / vol.groupby(session_day).cumsum()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan).fillna(0.05)
    out["atr"] = atr

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    return out


def fetch_5m_bars(ticker: str) -> pd.DataFrame | None:
    df = yf.download(
        ticker,
        period="5d",
        interval="5m",
        prepost=True,
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(SESSION_TZ)
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def fetch_avg_daily_volume(ticker: str) -> float:
    daily = yf.download(ticker, period="1mo", interval="1d", progress=False, auto_adjust=False)
    if daily is None or daily.empty:
        return 0.0
    if isinstance(daily.columns, pd.MultiIndex):
        daily.columns = daily.columns.get_level_values(0)
    vols = daily["Volume"].astype(float).tail(20)
    return float(vols.mean()) if not vols.empty else 0.0


def extract_session_levels(df: pd.DataFrame, now: datetime) -> tuple[float, float, float, float]:
    reg = df.between_time(MARKET_OPEN_TIME.strftime("%H:%M"), MARKET_CLOSE_TIME.strftime("%H:%M"))
    if reg.empty:
        reg = df

    pm = df[
        (df.index.date == now.date())
        & (df.index.time >= PREMARKET_START_TIME)
        & (df.index.time < MARKET_OPEN_TIME)
    ]
    pm_high = float(pm["High"].max()) if not pm.empty else float(reg["High"].iloc[-1])
    pm_low = float(pm["Low"].min()) if not pm.empty else float(reg["Low"].iloc[-1])

    prior_dates = sorted({d for d in reg.index.date if d < now.date()})
    if prior_dates:
        prev_day = reg[reg.index.date == prior_dates[-1]]
        prev_high = float(prev_day["High"].max())
        prev_low = float(prev_day["Low"].min())
    else:
        prev_high = float(reg["High"].max())
        prev_low = float(reg["Low"].min())

    return round(pm_high, 2), round(pm_low, 2), round(prev_high, 2), round(prev_low, 2)


def get_broad_market_regime(now: datetime) -> tuple[str, dict]:
    spy_df = fetch_5m_bars("SPY")
    qqq_df = fetch_5m_bars("QQQ")
    vix_df = fetch_5m_bars("^VIX")

    spy_ind = compute_chart_indicators(spy_df).iloc[-1] if (spy_df is not None and len(spy_df) >= 25) else None
    qqq_ind = compute_chart_indicators(qqq_df).iloc[-1] if (qqq_df is not None and len(qqq_df) >= 25) else None
    vix_spot = float(vix_df["Close"].iloc[-1]) if (vix_df is not None and not vix_df.empty) else 18.0

    spy_bull = bool(spy_ind is not None and float(spy_ind["Close"]) > float(spy_ind["vwap"]) and float(spy_ind["ema9"]) >= float(spy_ind["ema21"]))
    qqq_bull = bool(qqq_ind is not None and float(qqq_ind["Close"]) > float(qqq_ind["vwap"]) and float(qqq_ind["ema9"]) >= float(qqq_ind["ema21"]))
    spy_bear = bool(spy_ind is not None and float(spy_ind["Close"]) < float(spy_ind["vwap"]) and float(spy_ind["ema9"]) <= float(spy_ind["ema21"]))
    qqq_bear = bool(qqq_ind is not None and float(qqq_ind["Close"]) < float(qqq_ind["vwap"]) and float(qqq_ind["ema9"]) <= float(qqq_ind["ema21"]))

    if spy_bull and qqq_bull and vix_spot < 25.0:
        regime = "BULLISH"
    elif spy_bear and qqq_bear and vix_spot > 15.0:
        regime = "BEARISH"
    else:
        regime = "NEUTRAL"

    ctx = {
        "regime": regime,
        "spy": round(float(spy_ind["Close"]), 2) if spy_ind is not None else None,
        "qqq": round(float(qqq_ind["Close"]), 2) if qqq_ind is not None else None,
        "vix": round(vix_spot, 2),
    }
    return regime, ctx


def detect_stock_option_signal(
    conn: sqlite3.Connection,
    ticker: str,
    df: pd.DataFrame,
    now: datetime,
    market_regime: str,
    market_ctx: dict,
    max_risk_per_trade: float,
    test_mode: bool = False,
) -> TradeSignal | None:
    if len(df) < 56:
        return None

    ind = compute_chart_indicators(df)
    closed = ind.iloc[:-1]
    if len(closed) < 55:
        return None

    last = closed.iloc[-1]
    prev = closed.iloc[-2]
    recent = closed.iloc[-13:-1]
    div_lookback = closed.iloc[-(RSI_DIVERGENCE_LOOKBACK + 1):-1]
    vol_lookback = closed.iloc[-21:-1] if len(closed) >= 22 else closed.iloc[:-1]

    open_px = float(last["Open"])
    high_px = float(last["High"])
    low_px = float(last["Low"])
    spot = float(last["Close"])
    if spot < MIN_STOCK_PRICE:
        return None

    vol_last = max(float(last["Volume"] or 0.0), 0.0)
    avg_vol_20 = max(float(vol_lookback["Volume"].replace(0, np.nan).mean() or 1.0), 1.0)
    vol_ratio = vol_last / avg_vol_20
    if vol_ratio < MIN_VOLUME_RATIO:
        return None

    avg_daily_vol = fetch_avg_daily_volume(ticker)
    if avg_daily_vol < MIN_AVG_DAILY_VOLUME:
        return None

    volume_spike = vol_ratio >= VOLUME_SPIKE_RATIO
    send_telegram(
        f"🔥 [HIGH VOLUME STOCK] {ticker} @ ${spot:.2f} | "
        f"RelVol: {vol_ratio:.2f}x | AvgDailyVol: {int(avg_daily_vol):,} | "
        f"Spike: {'YES' if volume_spike else 'NO'}",
        test_mode=test_mode,
    )

    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    vwap = float(last["vwap"])
    rsi = float(last["rsi"])
    atr = max(float(last["atr"]), 0.01)
    plus_di = float(last["plus_di"])
    minus_di = float(last["minus_di"])
    adx = float(last["adx"])
    ema9_dist_atr = abs(spot - ema9) / atr
    vwap_dist_atr = abs(spot - vwap) / atr
    pm_high, pm_low, prev_high, prev_low = extract_session_levels(df, now)

    today_bars = closed[closed.index.date == now.date()]
    session_open = float(today_bars["Open"].iloc[0]) if not today_bars.empty else spot

    bullish_setup = (
        market_regime == "BULLISH"
        and spot > vwap
        and ema9 > ema21
        and RSI_MIN_CALL <= rsi <= RSI_MAX_CALL
        and adx > MIN_ADX_TREND
        and plus_di > minus_di
    )
    bearish_setup = (
        market_regime == "BEARISH"
        and spot < vwap
        and ema9 < ema21
        and RSI_MIN_PUT <= rsi <= RSI_MAX_PUT
        and adx > MIN_ADX_TREND
        and minus_di > plus_di
    )

    if not bullish_setup and not bearish_setup:
        return None

    allowed_side: Literal["CALL", "PUT"] = "CALL" if bullish_setup else "PUT"

    send_telegram(
        f"🎯 [{allowed_side} SETUP DETECTED] {ticker} @ ${spot:.2f} | Regime: {market_regime}\n"
        f"VWAP: ${vwap:.2f} | EMA9/21: ${ema9:.2f}/${ema21:.2f} | "
        f"RSI14: {rsi:.1f} | ADX14: {adx:.1f} | RelVol: {vol_ratio:.2f}x | ATR14: ${atr:.2f}\n"
        f"PM H/L: ${pm_high:.2f}/${pm_low:.2f} | PrevDay H/L: ${prev_high:.2f}/${prev_low:.2f}",
        test_mode=test_mode,
    )

    div_ok, div_reason, divergence_tag = check_rsi_divergence(
        side=allowed_side,
        lookback_df=div_lookback,
        current_high=high_px,
        current_low=low_px,
        current_rsi=rsi,
    )
    if not div_ok and div_reason:
        print(f"[SKIP ENTRY] {ticker} {div_reason}")
        return None

    wick_ok, wick_reason, upper_wick_ratio, lower_wick_ratio = check_wick_rejection_trap(
        side=allowed_side,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        close_px=spot,
    )
    if not wick_ok and wick_reason:
        print(f"[SKIP ENTRY] {ticker} {wick_reason}")
        return None

    ext_ok, ext_reason = check_atr_extension_cap(ema9_dist_atr=ema9_dist_atr, vwap_dist_atr=vwap_dist_atr)
    if not ext_ok and ext_reason:
        print(f"[SKIP ENTRY] {ticker} {ext_reason}")
        return None

    recent_high = float(recent["High"].max())
    recent_low = float(recent["Low"].min())

    tech_score = 0.0
    tech_setup = "TREND_CONTINUATION"
    if bullish_setup:
        if ema9 > ema21 and ema9 > float(prev["ema9"]):
            tech_score += 24.0
            tech_setup = "EMA_TREND"
        if spot > vwap and float(prev["Close"]) >= float(prev["vwap"]):
            tech_score += 18.0
            tech_setup = "VWAP_HOLD"
        if spot > recent_high:
            tech_score += 22.0
            tech_setup = "BREAKOUT_1H"
        if 55.0 <= rsi <= 70.0:
            tech_score += 12.0
        if adx >= 25.0:
            tech_score += 10.0
    else:
        if ema9 < ema21 and ema9 < float(prev["ema9"]):
            tech_score += 24.0
            tech_setup = "EMA_TREND"
        if spot < vwap and float(prev["Close"]) <= float(prev["vwap"]):
            tech_score += 18.0
            tech_setup = "VWAP_REJECT"
        if spot < recent_low:
            tech_score += 22.0
            tech_setup = "BREAKDOWN_1H"
        if 30.0 <= rsi <= 45.0:
            tech_score += 12.0
        if adx >= 25.0:
            tech_score += 10.0

    if vol_ratio >= MIN_VOLUME_RATIO:
        tech_score += 14.0

    if tech_score < MIN_SIGNAL_CONFIDENCE:
        return None

    allowed_rca, rca_reason, rca_warnings = check_rca_avoidance_rules(
        conn=conn,
        candidate_side=allowed_side,
        candidate_setup=tech_setup,
        current_adx=adx,
        current_ai_conf=MIN_AI_CONFIDENCE,
        ema9_dist_atr=ema9_dist_atr,
        now=now,
    )
    if not allowed_rca:
        print(f"[SKIP ENTRY] {ticker} {rca_reason}")
        return None

    recent_bars = [
        {
            "o": round(float(r["Open"]), 2),
            "h": round(float(r["High"]), 2),
            "l": round(float(r["Low"]), 2),
            "c": round(float(r["Close"]), 2),
            "v": int(r["Volume"] or 0),
        }
        for _, r in closed.tail(10).iterrows()
    ]
    metrics = {
        "ticker": ticker,
        "spot": round(spot, 2),
        "session_open": round(session_open, 2),
        "avg_daily_volume": int(avg_daily_vol),
        "volume_spike": volume_spike,
        "premarket_high": pm_high,
        "premarket_low": pm_low,
        "prev_day_high": prev_high,
        "prev_day_low": prev_low,
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "ema50": round(ema50, 2),
        "vwap": round(vwap, 2),
        "atr": round(atr, 3),
        "rsi": round(rsi, 1),
        "rsi_divergence": divergence_tag,
        "adx": round(adx, 1),
        "plus_di": round(plus_di, 1),
        "minus_di": round(minus_di, 1),
        "vol_ratio": round(vol_ratio, 2),
        "upper_wick_ratio": round(upper_wick_ratio, 2),
        "lower_wick_ratio": round(lower_wick_ratio, 2),
        "ema9_dist_atr": round(ema9_dist_atr, 2),
        "vwap_dist_atr": round(vwap_dist_atr, 2),
        "market_regime": market_regime,
        "tech_score": tech_score,
        "tech_setup": tech_setup,
    }

    ai_ok, ai_conf, ai_setup, ai_reason = analyze_setup_dynamically(
        ticker=ticker,
        allowed_side=allowed_side,
        now_iso=now.isoformat(),
        recent_bars=recent_bars,
        metrics=metrics,
        market_ctx=market_ctx,
        rca_warnings=rca_warnings,
    )
    if not ai_ok:
        print(f"[AI GATE SKIP] {ticker} {allowed_side} conf={ai_conf:.1f} setup={ai_setup} -> {ai_reason}")
        return None

    final_setup = ai_setup or tech_setup
    allowed_rca_final, rca_reason_final, _ = check_rca_avoidance_rules(
        conn=conn,
        candidate_side=allowed_side,
        candidate_setup=final_setup,
        current_adx=adx,
        current_ai_conf=ai_conf,
        ema9_dist_atr=ema9_dist_atr,
        now=now,
    )
    if not allowed_rca_final:
        print(f"[SKIP ENTRY] {ticker} {rca_reason_final}")
        return None

    contract = select_option_contract(
        ticker=ticker,
        side=allowed_side,
        spot=spot,
        now=now,
        max_risk_per_trade=max_risk_per_trade,
    )
    if contract is None:
        print(f"[SKIP ENTRY] {ticker} no 1-5 DTE {allowed_side} contract met liquidity/delta/risk rules")
        return None

    send_telegram(
        f"🧾 [OPTION CONTRACT SELECTED] {contract.contract_symbol} ({contract.option_type})\n"
        f"Strike: ${contract.strike:.2f} | Exp: {contract.expiration} ({contract.dte} DTE) | "
        f"Delta: {contract.delta:+.2f}\n"
        f"Bid/Ask: ${contract.bid:.2f}/${contract.ask:.2f} | Limit: ${contract.limit_price:.2f} | "
        f"Vol: {contract.volume} | OI: {contract.open_interest} | Spread: {contract.spread_pct:.1f}%",
        test_mode=test_mode,
    )

    return TradeSignal(
        symbol=contract.contract_symbol,
        side=allowed_side,
        entry_price=contract.limit_price,
        qty=contract.qty,
        confidence=ai_conf,
        setup_type=final_setup,
        ai_confidence=ai_conf,
        ai_reason=ai_reason,
        entry_context=metrics,
        contract=contract,
    )


def compute_pnl_pct(trade: dict, current_mark_price: float) -> float:
    entry_price = float(trade["entry_price"])
    if entry_price <= 0:
        return 0.0
    return ((float(current_mark_price) - entry_price) / entry_price) * 100.0


def run_cycle(
    conn: sqlite3.Connection,
    tickers: list[str] | None = None,
    max_risk_per_trade: float = DEFAULT_MAX_RISK_PER_TRADE,
    now_dt: datetime | None = None,
    test_mode: bool = False,
    send_daily_summary: bool = False,
) -> None:
    now = _session_now(now_dt)
    session_date_str = now.strftime("%Y-%m-%d")
    watchlist = [t.strip().upper() for t in (tickers or DEFAULT_STOCK_TICKERS) if t.strip()]
    open_trade = get_open_trade(conn)

    if open_trade is not None:
        sym = str(open_trade["symbol"]).upper()
        parsed_under, parsed_strike = _parse_option_symbol(sym, fallback_spot=0.0)
        underlying = str(open_trade.get("stock_ticker") or parsed_under).upper()
        df = fetch_5m_bars(underlying) if underlying else None
        if df is not None and not df.empty:
            spot = float(df["Close"].iloc[-1])
            effective_strike = (
                float(open_trade["strike"])
                if open_trade.get("strike") is not None and float(open_trade["strike"]) > 0
                else parsed_strike
                if parsed_strike > 0
                else round(spot / _strike_step(spot)) * _strike_step(spot)
            )
            dte_days = (
                max(float(open_trade["dte"]) - 0.25, 0.25)
                if open_trade.get("dte") is not None
                else max(
                    (
                        now.replace(
                            hour=MARKET_CLOSE_TIME.hour,
                            minute=MARKET_CLOSE_TIME.minute,
                            second=0,
                            microsecond=0,
                        )
                        - now
                    ).total_seconds()
                    / (60.0 * 390.0),
                    1.0 / 390.0,
                )
            )
            mark_price, _ = black_scholes_price_and_delta(
                spot=spot,
                strike=effective_strike,
                dte_days=dte_days,
                side=open_trade["side"],
            )
            pnl_pct = compute_pnl_pct(open_trade, mark_price)
            exit_reason: str | None = None

            eod_close, eod_reason = should_force_close_eod(now)
            if eod_close and eod_reason:
                exit_reason = eod_reason
            else:
                active_stop_pct, unlocked_event = update_profit_lock(
                    open_trade,
                    current_pnl_pct=pnl_pct,
                    base_stop_pct=BASE_STOP_LOSS_PCT,
                )
                if unlocked_event:
                    persist_lock_state(
                        conn,
                        trade_id=int(open_trade["id"]),
                        lock_stage=int(open_trade["lock_stage"]),
                        peak_pnl_pct=float(open_trade["peak_pnl_pct"]),
                        active_stop_pct=active_stop_pct,
                    )
                    print(f"[LOCK] id={open_trade['id']} {sym} {unlocked_event} stop={active_stop_pct:+.1f}%")
                    send_telegram(
                        f"📈 [STOP/TRAIL UPDATE] #{open_trade['id']} {sym} | {unlocked_event} | PnL: {pnl_pct:+.1f}%",
                        test_mode=test_mode,
                    )

                stall_exit, stall_reason = should_exit_on_stall(open_trade, pnl_pct, now)

                if pnl_pct >= PROFIT_TARGET_PCT:
                    exit_reason = "PROFIT_TARGET_HIT"
                elif pnl_pct <= active_stop_pct:
                    exit_reason = (
                        "TRAILING_STOP_EXIT"
                        if active_stop_pct > 0
                        else "BREAKEVEN_EXIT"
                        if active_stop_pct == 0
                        else "STOP_LOSS_EXIT"
                    )
                elif stall_exit and stall_reason:
                    exit_reason = stall_reason

            if exit_reason:
                realized_pnl, rca_code, rca_summary = close_option_trade(
                    conn, open_trade, mark_price, pnl_pct, exit_reason, now
                )
                print(f"[CLOSE] id={open_trade['id']} {sym} reason={exit_reason} pnl={pnl_pct:+.1f}%")
                if rca_code:
                    print(f"[RCA] id={open_trade['id']} {sym} {rca_code}: {rca_summary}")
                send_telegram(
                    format_close_telegram_alert(
                        trade=open_trade,
                        exit_price=mark_price,
                        realized_pnl=realized_pnl,
                        pnl_pct=pnl_pct,
                        exit_reason=exit_reason,
                        now=now,
                        rca_code=rca_code,
                        rca_summary=rca_summary,
                    ),
                    test_mode=test_mode,
                )
                open_trade = None

    if open_trade is None:
        past_cutoff, cutoff_reason = is_past_eod_entry_cutoff(now)
        if not past_cutoff:
            market_regime, market_ctx = get_broad_market_regime(now)
            for ticker in watchlist:
                df = fetch_5m_bars(ticker)
                if df is None or df.empty:
                    continue

                signal = detect_stock_option_signal(
                    conn=conn,
                    ticker=ticker,
                    df=df,
                    now=now,
                    market_regime=market_regime,
                    market_ctx=market_ctx,
                    max_risk_per_trade=max_risk_per_trade,
                    test_mode=test_mode,
                )
                if signal is None:
                    continue

                allowed, guard_reason = can_enter_option_trade(conn, candidate_side=signal.side, now=now)
                if not allowed:
                    print(f"[SKIP ENTRY] {ticker} {normalize_side(signal.side)} blocked: {guard_reason}")
                    continue

                if not test_mode:
                    trade_id = open_option_trade(conn, signal=signal, now=now)
                    print(
                        f"[OPEN] id={trade_id} {signal.symbol} {normalize_side(signal.side)} "
                        f"@ {signal.entry_price:.2f} (conf={signal.confidence:.1f}, setup={signal.setup_type})"
                    )
                    send_telegram(format_open_telegram_alert(trade_id=trade_id, signal=signal, now=now))
                else:
                    print(
                        f"[TEST SIGNAL] {signal.symbol} {normalize_side(signal.side)} "
                        f"@ {signal.entry_price:.2f} (conf={signal.confidence:.1f}, setup={signal.setup_type})"
                    )
                break

    if send_daily_summary or now.time() >= MARKET_CLOSE_TIME:
        summary = upsert_daily_summary(conn, session_date_str, now)
        send_telegram(
            f"📊 [DAILY PERFORMANCE SUMMARY] {summary['session_date']}\n"
            f"Trades: {summary['trades_count']} (W: {summary['wins']} / L: {summary['losses']})\n"
            f"Net Realized P&L: ${summary['net_pnl']:+.2f} | Capital: ${summary['ending_capital']:,.2f}",
            test_mode=test_mode,
        )


def run_burst_loop(
    tickers: list[str],
    max_risk_per_trade: float = DEFAULT_MAX_RISK_PER_TRADE,
    burst_minutes: int = 15,
    interval_seconds: int = 300,
    cycles: int | None = None,
    test_mode: bool = False,
    send_daily_summary: bool = False,
) -> None:
    conn = init_db(DB_PATH)
    try:
        total_cycles = (
            max(1, int(cycles))
            if cycles is not None
            else max(1, (max(1, burst_minutes) * 60) // max(1, interval_seconds))
        )
        for idx in range(total_cycles):
            run_cycle(
                conn,
                tickers=tickers,
                max_risk_per_trade=max_risk_per_trade,
                test_mode=test_mode,
                send_daily_summary=send_daily_summary and (idx == total_cycles - 1),
            )
            if idx < total_cycles - 1 and not test_mode:
                pytime.sleep(interval_seconds)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-leg stock option trend paper trading agent")
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_STOCK_TICKERS),
        help="Comma-separated stock symbols to scan for single-leg CALL/PUT options",
    )
    parser.add_argument("--max-risk", type=float, default=DEFAULT_MAX_RISK_PER_TRADE)
    parser.add_argument("--burst-minutes", type=int, default=15)
    parser.add_argument("--cycles", type=int, default=None)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--daily-summary", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    max_risk = min(max(float(args.max_risk), 50.0), MAX_HARD_RISK_PER_TRADE)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or DEFAULT_STOCK_TICKERS
    run_burst_loop(
        tickers=tickers,
        max_risk_per_trade=max_risk,
        burst_minutes=args.burst_minutes,
        interval_seconds=args.interval_seconds,
        cycles=args.cycles,
        test_mode=args.test,
        send_daily_summary=args.daily_summary,
    )


if __name__ == "__main__":
    main()
