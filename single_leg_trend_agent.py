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
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# --- Paths & Session Configuration ---
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "single_leg_trades.db"

SESSION_TZ = ZoneInfo("America/New_York")
EOD_NO_NEW_ENTRY_TIME = time(15, 30)
EOD_FORCE_CLOSE_TIME = time(15, 50)
MARKET_CLOSE_TIME = time(16, 0)

# --- Market, Technical Score & Risk Constants ---
UNDERLYING_TICKER = "^GSPC"
MIN_TECH_SCORE = 85.0
MIN_ADX_TREND = 20.0
RISK_FREE_RATE = 0.045
IMPLIED_VOL_DEFAULT = 0.16

BASE_STOP_LOSS_PCT = -20.0
PROFIT_TARGET_PCT = 50.0

BREAKEVEN_TRIGGER_PCT = 15.0
LOCK_PROFIT_TRIGGER_PCT = 25.0
LOCK_PROFIT_FLOOR_PCT = 10.0
TRAIL_STEP_PCT = 10.0

STALL_EXIT_MINUTES = 15.0
STALL_MIN_PNL_PCT = 5.0

MAX_CONSECUTIVE_LOSSES_PER_DAY = 2
SAME_DIRECTION_COOLDOWN_MINUTES = 30.0
MAX_TRADES_PER_DAY = 3


@dataclass
class TradeSignal:
    symbol: str
    side: str          # "CALL" or "PUT"
    entry_price: float
    qty: int = 1
    confidence: float = 0.0
    setup_type: str = "MOMENTUM_TREND"
    entry_context: dict = field(default_factory=dict)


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
    if s in {"CALL", "CE", "C"}:
        return "CALL"
    if s in {"PUT", "PE", "P"}:
        return "PUT"
    return s


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_option_price(
    spot: float,
    strike: float,
    dte_minutes: float,
    side: str,
    iv: float = IMPLIED_VOL_DEFAULT,
    rate: float = RISK_FREE_RATE,
) -> float:
    t = max(dte_minutes, 1.0) / (252.0 * 390.0)
    vol_sqrt_t = iv * math.sqrt(t)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (rate + 0.5 * iv * iv) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    if normalize_side(side) == "CALL":
        price = spot * _norm_cdf(d1) - strike * math.exp(-rate * t) * _norm_cdf(d2)
    else:
        price = strike * math.exp(-rate * t) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
    return round(max(price, 0.05), 2)


def _extract_strike_from_symbol(symbol: str, fallback_spot: float) -> float:
    digits = "".join(ch for ch in symbol if ch.isdigit())
    return float(digits) if digits else round(fallback_spot / 5.0) * 5


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            qty INTEGER NOT NULL DEFAULT 1,
            entry_price REAL NOT NULL,
            exit_price REAL,
            pnl REAL,
            pnl_pct REAL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            exit_reason TEXT,
            lock_stage INTEGER NOT NULL DEFAULT 0,
            active_stop_pct REAL NOT NULL DEFAULT -20.0,
            opened_at TEXT NOT NULL,
            closed_at TEXT,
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
            min_score_override REAL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    existing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(trades)").fetchall()
    }
    migrations = {
        "lock_stage": "ALTER TABLE trades ADD COLUMN lock_stage INTEGER NOT NULL DEFAULT 0",
        "active_stop_pct": f"ALTER TABLE trades ADD COLUMN active_stop_pct REAL NOT NULL DEFAULT {BASE_STOP_LOSS_PCT}",
        "opened_at": "ALTER TABLE trades ADD COLUMN opened_at TEXT",
        "closed_at": "ALTER TABLE trades ADD COLUMN closed_at TEXT",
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
    trade["active_stop_pct"] = (
        float(trade["active_stop_pct"])
        if trade.get("active_stop_pct") is not None
        else BASE_STOP_LOSS_PCT
    )
    return trade


def count_trades_opened_today(conn: sqlite3.Connection, now: datetime) -> int:
    today_date = now.date()
    rows = conn.execute("SELECT opened_at FROM trades WHERE opened_at IS NOT NULL").fetchall()
    return sum(
        1
        for r in rows
        if (dt := _parse_iso_dt(r["opened_at"])) is not None and dt.date() == today_date
    )


def should_force_close_eod(now: datetime) -> tuple[bool, str | None]:
    if now.time() >= EOD_FORCE_CLOSE_TIME:
        return True, f"EOD_FORCE_CLOSE ({now.strftime('%H:%M %Z')})"
    return False, None


def is_past_eod_entry_cutoff(now: datetime) -> tuple[bool, str | None]:
    if now.time() >= EOD_NO_NEW_ENTRY_TIME:
        return True, f"EOD_ENTRY_CUTOFF ({now.strftime('%H:%M %Z')})"
    return False, None


def can_enter_single_leg(
    conn: sqlite3.Connection,
    candidate_side: str,
    now: datetime,
) -> tuple[bool, str]:
    today_date = now.date()
    side = normalize_side(candidate_side)

    if count_trades_opened_today(conn, now) >= MAX_TRADES_PER_DAY:
        return False, f"DAILY_MAX_TRADES_REACHED ({MAX_TRADES_PER_DAY})"

    rows = conn.execute(
        """
        SELECT side, pnl, closed_at
        FROM trades
        WHERE status = 'CLOSED'
          AND closed_at IS NOT NULL
        ORDER BY closed_at ASC, id ASC
        """
    ).fetchall()

    consecutive_losses = 0
    last_loss_by_side: dict[str, datetime] = {}

    for r in rows:
        closed_dt = _parse_iso_dt(r["closed_at"])
        if closed_dt is None or closed_dt.date() != today_date:
            continue

        norm_side = normalize_side(r["side"])
        if float(r["pnl"] or 0.0) < 0:
            consecutive_losses += 1
            last_loss_by_side[norm_side] = closed_dt
        else:
            consecutive_losses = 0

    if consecutive_losses >= MAX_CONSECUTIVE_LOSSES_PER_DAY:
        return False, f"DAILY_STOP_2_CONSECUTIVE_LOSSES ({consecutive_losses})"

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

    ctx: dict = {}
    raw_ctx = trade.get("entry_context_json")
    if raw_ctx:
        try:
            ctx = json.loads(raw_ctx)
        except json.JSONDecodeError:
            ctx = {}

    spot = float(ctx.get("spot", 0.0))
    ema50 = float(ctx.get("ema50", 0.0))
    vwap = float(ctx.get("vwap", 0.0))
    adx = float(ctx.get("adx", 25.0))
    rsi = float(ctx.get("rsi", 50.0))
    ema9_dist_atr = float(ctx.get("ema9_dist_atr", 0.0))

    opened_dt = _parse_iso_dt(trade.get("opened_at")) or now
    held_mins = max((now - opened_dt).total_seconds() / 60.0, 0.0)

    if ema50 > 0 and vwap > 0 and spot > 0:
        if side == "CALL" and (spot < ema50 or spot < vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"CALL entered below trend anchor (spot={spot:.2f}, ema50={ema50:.2f}, vwap={vwap:.2f}).",
                60,
                None,
                None,
            )
        if side == "PUT" and (spot > ema50 or spot > vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"PUT entered above trend anchor (spot={spot:.2f}, ema50={ema50:.2f}, vwap={vwap:.2f}).",
                60,
                None,
                None,
            )

    if "TIME_STOP_STALL" in exit_reason or adx < 22.0:
        return (
            "CHOP_WHIPSAW_STALL",
            f"Stalled/whipsawed in low-momentum regime (ADX={adx:.1f}, exit={exit_reason}, pnl={pnl_pct:+.1f}%).",
            45,
            24.0,
            None,
        )

    if ema9_dist_atr > 1.35 or (side == "CALL" and rsi > 68.0) or (side == "PUT" and rsi < 32.0):
        return (
            "OVEREXTENDED_CHASE",
            f"Chased extended candle (dist_ema9={ema9_dist_atr:.2f} ATR, RSI={rsi:.1f}).",
            45,
            None,
            None,
        )

    if opened_dt.time() >= time(14, 30):
        return (
            "LATE_SESSION_THETA_DECAY",
            f"Late entry at {opened_dt.strftime('%H:%M')} suffered 0-DTE decay ({exit_reason}).",
            120,
            None,
            None,
        )

    return (
        "MOMENTUM_REVERSAL",
        f"{side} ({setup_type}) reversed after {held_mins:.1f}m ({exit_reason}, {pnl_pct:+.1f}%).",
        45,
        None,
        min(96.0, MIN_TECH_SCORE + 4.0),
    )


def record_trade_rca(
    conn: sqlite3.Connection,
    trade: dict,
    exit_reason: str,
    pnl_pct: float,
    now: datetime,
) -> tuple[str, str]:
    rca_code, rca_summary, cooldown_mins, adx_ovr, score_ovr = classify_failed_trade_rca(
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
            min_adx_override, min_score_override, created_at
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
            score_ovr,
            now.isoformat(),
        ),
    )
    conn.commit()
    return rca_code, rca_summary


def check_rca_avoidance_rules(
    conn: sqlite3.Connection,
    candidate_side: str,
    candidate_setup: str,
    current_adx: float,
    current_tech_score: float,
    ema9_dist_atr: float,
    now: datetime,
) -> tuple[bool, str, list[str]]:
    today_str = now.strftime("%Y-%m-%d")
    side = normalize_side(candidate_side)
    setup = (candidate_setup or "UNKNOWN").strip().upper()

    rows = conn.execute(
        """
        SELECT side, setup_type, rca_code, rca_summary, avoid_until,
               min_adx_override, min_score_override
        FROM rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        """,
        (today_str,),
    ).fetchall()

    warnings: list[str] = []
    required_adx = MIN_ADX_TREND
    required_score = MIN_TECH_SCORE

    for r in rows:
        r_side = normalize_side(r["side"] or "")
        r_setup = (r["setup_type"] or "UNKNOWN").upper()
        r_code = r["rca_code"]
        r_summary = r["rca_summary"]
        avoid_raw = r["avoid_until"]
        adx_ovr = r["min_adx_override"]
        score_ovr = r["min_score_override"]

        warnings.append(f"[{r_code}] {r_summary}")

        if adx_ovr is not None:
            required_adx = max(required_adx, float(adx_ovr))
        if score_ovr is not None:
            required_score = max(required_score, float(score_ovr))

        if r_code == "OVEREXTENDED_CHASE" and ema9_dist_atr > 1.15:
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

    if current_tech_score <= required_score:
        return (
            False,
            f"RCA_TECH_SCORE_FLOOR ({current_tech_score:.1f} <= {required_score:.1f})",
            warnings,
        )

    return True, "RCA_CLEAR", warnings


def update_profit_lock(
    trade: dict,
    current_pnl_pct: float,
    base_stop_pct: float = BASE_STOP_LOSS_PCT,
) -> tuple[float, str | None]:
    current_stage = int(trade.get("lock_stage") or 0)
    active_stop_pct = float(
        trade["active_stop_pct"]
        if trade.get("active_stop_pct") is not None
        else base_stop_pct
    )
    unlocked_event = None

    if current_pnl_pct >= LOCK_PROFIT_TRIGGER_PCT:
        extra_steps = int((current_pnl_pct - LOCK_PROFIT_TRIGGER_PCT) // TRAIL_STEP_PCT)
        target_stage = 2 + extra_steps
        target_floor_pct = LOCK_PROFIT_FLOOR_PCT + (extra_steps * TRAIL_STEP_PCT)

        if target_stage > current_stage:
            current_stage = target_stage
            active_stop_pct = max(active_stop_pct, target_floor_pct)
            unlocked_event = f"TRAIL_STAGE_{current_stage}_LOCK_+{target_floor_pct:.0f}%"

    elif current_pnl_pct >= BREAKEVEN_TRIGGER_PCT and current_stage < 1:
        current_stage = 1
        active_stop_pct = max(active_stop_pct, 0.0)
        unlocked_event = "BE_15_AT_0%"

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
    active_stop_pct: float,
) -> None:
    conn.execute(
        """
        UPDATE trades
        SET lock_stage = ?, active_stop_pct = ?
        WHERE id = ?
        """,
        (lock_stage, active_stop_pct, trade_id),
    )
    conn.commit()


def open_single_leg_trade(
    conn: sqlite3.Connection,
    signal: TradeSignal,
    now: datetime,
) -> int:
    side = normalize_side(signal.side)
    context_json = json.dumps(signal.entry_context or {}, separators=(",", ":"))
    cur = conn.execute(
        """
        INSERT INTO trades (
            symbol, side, qty, entry_price, status,
            lock_stage, active_stop_pct, opened_at,
            setup_type, entry_context_json
        )
        VALUES (?, ?, ?, ?, 'OPEN', 0, ?, ?, ?, ?)
        """,
        (
            signal.symbol,
            side,
            int(signal.qty),
            float(signal.entry_price),
            float(BASE_STOP_LOSS_PCT),
            now.isoformat(),
            signal.setup_type,
            context_json,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def close_single_leg_trade(
    conn: sqlite3.Connection,
    trade: dict,
    exit_price: float,
    pnl_pct: float,
    exit_reason: str,
    now: datetime,
) -> tuple[str | None, str | None]:
    entry_price = float(trade["entry_price"])
    qty = int(trade.get("qty") or 1)
    realized_pnl = (float(exit_price) - entry_price) * qty

    conn.execute(
        """
        UPDATE trades
        SET exit_price = ?,
            pnl = ?,
            pnl_pct = ?,
            status = 'CLOSED',
            exit_reason = ?,
            lock_stage = ?,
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
            float(trade.get("active_stop_pct") or BASE_STOP_LOSS_PCT),
            now.isoformat(),
            int(trade["id"]),
        ),
    )
    conn.commit()

    if realized_pnl < 0:
        return record_trade_rca(conn, trade, exit_reason=exit_reason, pnl_pct=pnl_pct, now=now)
    return None, None


def compute_chart_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    vol = out["Volume"].replace(0, np.nan).fillna(1.0)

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
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan).fillna(0.5)
    out["atr"] = atr

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    out["plus_di"] = (
        100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    )
    out["minus_di"] = (
        100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    )
    dx = (
        100.0
        * (out["plus_di"] - out["minus_di"]).abs()
        / (out["plus_di"] + out["minus_di"]).replace(0, np.nan)
    ).fillna(0.0)
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    return out


def compute_technical_score(
    ind: pd.DataFrame,
    session_open: float,
) -> tuple[float, str | None, str, dict]:
    """
    Deterministic 0-100 technical scoring engine.
    Returns (tech_score, side_or_none, setup_type, metrics_dict).
    """
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    recent = ind.iloc[-13:-1]

    spot = float(last["Close"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    vwap = float(last["vwap"])
    rsi = float(last["rsi"])
    atr = max(float(last["atr"]), 0.1)
    plus_di = float(last["plus_di"])
    minus_di = float(last["minus_di"])
    adx = float(last["adx"])
    ema9_dist_atr = abs(spot - ema9) / atr

    bullish_regime = (
        spot > ema50
        and ema21 >= ema50
        and spot > vwap
        and spot > session_open
        and plus_di > minus_di
        and adx >= MIN_ADX_TREND
    )
    bearish_regime = (
        spot < ema50
        and ema21 <= ema50
        and spot < vwap
        and spot < session_open
        and minus_di > plus_di
        and adx >= MIN_ADX_TREND
    )

    metrics = {
        "spot": round(spot, 2),
        "session_open": round(session_open, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "ema50": round(ema50, 2),
        "vwap": round(vwap, 2),
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "plus_di": round(plus_di, 1),
        "minus_di": round(minus_di, 1),
        "ema9_dist_atr": round(ema9_dist_atr, 2),
    }

    if not bullish_regime and not bearish_regime:
        return 0.0, None, "CHOP_OR_COUNTER_TREND", metrics

    recent_high = float(recent["High"].max())
    recent_low = float(recent["Low"].min())
    tech_score = 0.0
    setup_type = "TREND_CONTINUATION"

    if bullish_regime:
        side = "CALL"
        if ema9 > ema21 and ema9 > float(prev["ema9"]):
            tech_score += 28.0
            setup_type = "EMA_TREND"
        if spot > vwap and float(prev["Close"]) >= float(prev["vwap"]):
            tech_score += 22.0
            setup_type = "VWAP_HOLD"
        if spot > recent_high:
            tech_score += 25.0
            setup_type = "BREAKOUT_1H"
        if 55.0 <= rsi <= 72.0:
            tech_score += 15.0
        if adx >= 25.0:
            tech_score += 10.0
    else:
        side = "PUT"
        if ema9 < ema21 and ema9 < float(prev["ema9"]):
            tech_score += 28.0
            setup_type = "EMA_TREND"
        if spot < vwap and float(prev["Close"]) <= float(prev["vwap"]):
            tech_score += 22.0
            setup_type = "VWAP_REJECT"
        if spot < recent_low:
            tech_score += 25.0
            setup_type = "BREAKDOWN_1H"
        if 28.0 <= rsi <= 45.0:
            tech_score += 15.0
        if adx >= 25.0:
            tech_score += 10.0

    tech_score = min(100.0, round(tech_score, 1))
    metrics["tech_score"] = tech_score
    metrics["tech_setup"] = setup_type
    return tech_score, side, setup_type, metrics


def detect_moving_signal(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    now: datetime,
) -> TradeSignal | None:
    if len(df) < 55:
        return None

    ind = compute_chart_indicators(df)
    last = ind.iloc[-1]
    spot = float(last["Close"])
    atr = max(float(last["atr"]), 0.1)
    adx = float(last["adx"])
    ema9_dist_atr = abs(spot - float(last["ema9"])) / atr

    if ind.index.tzinfo is not None:
        today_bars = ind[ind.index.tz_convert(SESSION_TZ).date == now.date()]
    else:
        today_bars = ind[ind.index.date == now.date()]
    session_open = float(today_bars["Open"].iloc[0]) if not today_bars.empty else spot

    tech_score, allowed_side, setup_type, metrics = compute_technical_score(
        ind=ind,
        session_open=session_open,
    )

    if allowed_side is None:
        print(
            f"[TREND FILTER] Mixed/counter-trend regime "
            f"(spot={spot:.2f}, open={session_open:.2f}, ema50={metrics['ema50']:.2f}, "
            f"vwap={metrics['vwap']:.2f}, +DI={metrics['plus_di']:.1f}, -DI={metrics['minus_di']:.1f}, "
            f"ADX={adx:.1f}); skipping."
        )
        return None

    if tech_score <= MIN_TECH_SCORE:
        print(
            f"[TECH SCORE SKIP] {allowed_side} {setup_type} score={tech_score:.1f} "
            f"<= {MIN_TECH_SCORE:.1f} (spot={spot:.2f}, ADX={adx:.1f})"
        )
        return None

    allowed_rca, rca_reason, _ = check_rca_avoidance_rules(
        conn=conn,
        candidate_side=allowed_side,
        candidate_setup=setup_type,
        current_adx=adx,
        current_tech_score=tech_score,
        ema9_dist_atr=ema9_dist_atr,
        now=now,
    )
    if not allowed_rca:
        print(f"[SKIP ENTRY] {rca_reason}")
        return None

    atm_strike = round(spot / 5.0) * 5
    close_dt = now.replace(
        hour=MARKET_CLOSE_TIME.hour,
        minute=MARKET_CLOSE_TIME.minute,
        second=0,
        microsecond=0,
    )
    dte_mins = max((close_dt - now).total_seconds() / 60.0, 5.0)
    suffix = "C" if allowed_side == "CALL" else "P"
    premium = black_scholes_option_price(spot, atm_strike, dte_mins, allowed_side)

    return TradeSignal(
        symbol=f"SPX_{atm_strike}{suffix}",
        side=allowed_side,
        entry_price=premium,
        qty=1,
        confidence=tech_score,
        setup_type=setup_type,
        entry_context=metrics,
    )


def fetch_mark_and_signal(
    conn: sqlite3.Connection,
    open_trade: dict | None,
    now: datetime,
    test_mode: bool = False,
) -> tuple[float | None, TradeSignal | None]:
    _ = test_mode
    df = yf.download(
        UNDERLYING_TICKER,
        period="5d",
        interval="5m",
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        print("[WARN] Empty 5m candle data returned from yfinance.")
        return None, None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    spot = float(df["Close"].iloc[-1])
    if not np.isfinite(spot) or spot <= 0:
        print("[WARN] Non-finite spot price returned from yfinance.")
        return None, None

    close_dt = now.replace(
        hour=MARKET_CLOSE_TIME.hour,
        minute=MARKET_CLOSE_TIME.minute,
        second=0,
        microsecond=0,
    )
    dte_mins = max((close_dt - now).total_seconds() / 60.0, 1.0)

    if open_trade is not None:
        strike = _extract_strike_from_symbol(str(open_trade["symbol"]), spot)
        mark_price = black_scholes_option_price(
            spot=spot,
            strike=strike,
            dte_minutes=dte_mins,
            side=open_trade["side"],
        )
        return mark_price, None

    return None, detect_moving_signal(conn=conn, df=df, now=now)


def compute_pnl_pct(trade: dict, current_mark_price: float) -> float:
    entry_price = float(trade["entry_price"])
    if entry_price <= 0:
        return 0.0
    return ((float(current_mark_price) - entry_price) / entry_price) * 100.0


def run_cycle(conn: sqlite3.Connection, now_dt: datetime | None = None, test_mode: bool = False) -> None:
    now = _session_now(now_dt)
    open_trade = get_open_trade(conn)
    mark_price, signal = fetch_mark_and_signal(conn=conn, open_trade=open_trade, now=now, test_mode=test_mode)

    if open_trade is not None and mark_price is not None:
        pnl_pct = compute_pnl_pct(open_trade, mark_price)

        eod_close, eod_reason = should_force_close_eod(now)
        if eod_close and eod_reason:
            rca_code, rca_summary = close_single_leg_trade(
                conn, open_trade, mark_price, pnl_pct, eod_reason, now
            )
            print(f"[CLOSE] id={open_trade['id']} reason={eod_reason} pnl={pnl_pct:+.1f}%")
            if rca_code:
                print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
            open_trade = None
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
                    active_stop_pct=active_stop_pct,
                )
                print(f"[LOCK] id={open_trade['id']} {unlocked_event} stop={active_stop_pct:+.1f}%")

            stall_exit, stall_reason = should_exit_on_stall(open_trade, pnl_pct, now)

            if pnl_pct >= PROFIT_TARGET_PCT:
                rca_code, rca_summary = close_single_leg_trade(
                    conn, open_trade, mark_price, pnl_pct, "TARGET_HIT", now
                )
                print(f"[CLOSE] id={open_trade['id']} reason=TARGET_HIT pnl={pnl_pct:+.1f}%")
                if rca_code:
                    print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                open_trade = None
            elif pnl_pct <= active_stop_pct:
                exit_reason = (
                    "PROFIT_LOCK_EXIT"
                    if active_stop_pct > 0
                    else "BREAKEVEN_EXIT"
                    if active_stop_pct == 0
                    else "STOP_LOSS_EXIT"
                )
                rca_code, rca_summary = close_single_leg_trade(
                    conn, open_trade, mark_price, pnl_pct, exit_reason, now
                )
                print(f"[CLOSE] id={open_trade['id']} reason={exit_reason} pnl={pnl_pct:+.1f}%")
                if rca_code:
                    print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                open_trade = None
            elif stall_exit and stall_reason:
                rca_code, rca_summary = close_single_leg_trade(
                    conn, open_trade, mark_price, pnl_pct, stall_reason, now
                )
                print(f"[CLOSE] id={open_trade['id']} reason={stall_reason} pnl={pnl_pct:+.1f}%")
                if rca_code:
                    print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                open_trade = None

    if open_trade is not None:
        return

    past_cutoff, cutoff_reason = is_past_eod_entry_cutoff(now)
    if past_cutoff:
        print(f"[SKIP ENTRY] {cutoff_reason}")
        return

    if signal is None:
        return

    allowed, guard_reason = can_enter_single_leg(conn, candidate_side=signal.side, now=now)
    if not allowed:
        print(f"[SKIP ENTRY] {normalize_side(signal.side)} blocked: {guard_reason}")
        return

    if not test_mode:
        trade_id = open_single_leg_trade(conn, signal=signal, now=now)
        print(
            f"[OPEN] id={trade_id} {signal.symbol} {normalize_side(signal.side)} "
            f"@ {signal.entry_price} (tech_score={signal.confidence:.1f}, setup={signal.setup_type})"
        )
    else:
        print(
            f"[TEST SIGNAL] {signal.symbol} {normalize_side(signal.side)} "
            f"@ {signal.entry_price} (tech_score={signal.confidence:.1f}, setup={signal.setup_type})"
        )


def run_burst_loop(burst_minutes: int = 15, interval_seconds: int = 300, test_mode: bool = False) -> None:
    conn = init_db(DB_PATH)
    try:
        cycles = max(1, burst_minutes * 60 // max(1, interval_seconds))
        for idx in range(cycles):
            run_cycle(conn, test_mode=test_mode)
            if idx < cycles - 1 and not test_mode:
                pytime.sleep(interval_seconds)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-leg trend paper trading agent (no AI)")
    parser.add_argument("--burst-minutes", type=int, default=15)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    run_burst_loop(
        burst_minutes=args.burst_minutes,
        interval_seconds=args.interval_seconds,
        test_mode=args.test,
    )


if __name__ == "__main__":
    main()
