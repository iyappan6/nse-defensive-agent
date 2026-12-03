from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import time as pytime
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nse_intraday_trades.db"

NSE_TZ = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = time(9, 15)
NSE_NO_NEW_ENTRY_TIME = time(14, 45)
NSE_FORCE_CLOSE_TIME = time(15, 15)

DEFAULT_WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
    "LUPIN.NS",
    "ZYDUSLIFE.NS",
    "DRREDDY.NS",
    "ASHOKLEY.NS",
    "BAJAJ-AUTO.NS",
    "EICHERMOT.NS",
    "TVSMOTOR.NS",
]

STARTING_CAPITAL_INR = 100000.0
MAX_POSITION_PCT = 0.25
MAX_OPEN_POSITIONS = 3
NSE_MIN_ADX = 20.0
NSE_MIN_CONFIDENCE = 74.0
MIN_AI_CONFIDENCE = 80.0
STOP_LOSS_PCT = -1.5
TARGET_PCT = 3.0


@dataclass
class StockCandidate:
    symbol: str
    side: str          # "LONG" or "SHORT"
    price: float
    qty: int
    score: float
    setup_type: str
    metrics: dict = field(default_factory=dict)
    ai_confidence: float | None = None
    ai_reason: str | None = None


class NseStockAiAssessment(BaseModel):
    action: Literal["ENTER", "HOLD"] = Field(
        description="ENTER only when NSE trend, VWAP/EMA structure, and momentum align cleanly; otherwise HOLD."
    )
    confidence: float = Field(
        ge=0.0,
        le=100.0,
        description="0-100 setup quality score based on trend alignment, breakout/pullback quality, and low chop risk.",
    )
    risk_flag: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="HIGH if extended, choppy, or weak follow-through."
    )
    reason: str = Field(
        description="Concise 1-sentence explanation grounded strictly in the provided metrics."
    )


def _now_ist(now_dt: datetime | None = None) -> datetime:
    base = now_dt or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=NSE_TZ)
    return base.astimezone(NSE_TZ)


def _parse_ist(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(str(raw))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=NSE_TZ)
    return dt.astimezone(NSE_TZ)


def load_watchlist(path: Path = BASE_DIR / "watchlist.txt") -> list[str]:
    if not path.exists():
        return list(DEFAULT_WATCHLIST)
    symbols: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip().upper()
        if not item or item.startswith("#"):
            continue
        if not item.endswith(".NS") and not item.startswith("^"):
            item = f"{item}.NS"
        symbols.append(item)
    return symbols or list(DEFAULT_WATCHLIST)


def ensure_nse_ai_columns(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    if "ai_confidence" not in existing:
        conn.execute("ALTER TABLE trades ADD COLUMN ai_confidence REAL")
    if "ai_reason" not in existing:
        conn.execute("ALTER TABLE trades ADD COLUMN ai_reason TEXT")
    conn.commit()


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            qty INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            exit_price REAL,
            pnl REAL,
            pnl_pct REAL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            exit_reason TEXT,
            setup_type TEXT,
            confidence REAL,
            ai_confidence REAL,
            ai_reason TEXT,
            entry_context_json TEXT,
            rca_code TEXT,
            rca_summary TEXT,
            opened_at TEXT NOT NULL,
            closed_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS nse_rca_lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            setup_type TEXT NOT NULL,
            rca_code TEXT NOT NULL,
            rca_summary TEXT NOT NULL,
            avoid_until TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    ensure_nse_ai_columns(conn)
    return conn


def compute_nse_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    vol = out["Volume"].replace(0, np.nan).fillna(1.0)

    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema21"] = close.ewm(span=21, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()

    session_day = (
        out.index.tz_convert(NSE_TZ).date if out.index.tzinfo is not None else out.index.date
    )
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


def record_nse_stock_rca(
    conn: sqlite3.Connection,
    symbol: str,
    side: str,
    setup_type: str,
    exit_reason: str,
    pnl_pct: float,
    metrics: dict,
    now_ist: datetime,
) -> tuple[str, str]:
    spot = float(metrics.get("spot", 0.0))
    ema50 = float(metrics.get("ema50", 0.0))
    vwap = float(metrics.get("vwap", 0.0))
    adx = float(metrics.get("adx", 25.0))
    ema9_dist_atr = float(metrics.get("ema9_dist_atr", 0.0))

    if spot > 0 and ema50 > 0 and vwap > 0 and side == "LONG" and (spot < ema50 or spot < vwap):
        rca_code = "COUNTER_TREND_TRAP"
        rca_summary = f"{symbol} LONG below EMA50/VWAP (spot={spot:.2f}, ema50={ema50:.2f}, vwap={vwap:.2f})."
        cooldown_mins = 60
    elif "STALL" in (exit_reason or "").upper() or adx < 22.0:
        rca_code = "CHOP_WHIPSAW_STALL"
        rca_summary = f"{symbol} stalled/choppy (ADX={adx:.1f}, reason={exit_reason}, pnl={pnl_pct:+.1f}%)."
        cooldown_mins = 45
    elif ema9_dist_atr > 1.35:
        rca_code = "OVEREXTENDED_CHASE"
        rca_summary = f"{symbol} chased stretched move ({ema9_dist_atr:.2f} ATR from EMA9)."
        cooldown_mins = 45
    else:
        rca_code = "MOMENTUM_REVERSAL"
        rca_summary = f"{symbol} {side} ({setup_type}) reversed ({exit_reason}, {pnl_pct:+.1f}%)."
        cooldown_mins = 45

    avoid_until = (now_ist + timedelta(minutes=cooldown_mins)).isoformat()
    conn.execute(
        """
        INSERT INTO nse_rca_lessons (
            session_date, symbol, side, setup_type,
            rca_code, rca_summary, avoid_until, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_ist.strftime("%Y-%m-%d"),
            symbol,
            side,
            setup_type,
            rca_code,
            rca_summary,
            avoid_until,
            now_ist.isoformat(),
        ),
    )
    conn.commit()
    return rca_code, rca_summary


def can_trade_nse_stock_rca(
    conn: sqlite3.Connection,
    symbol: str,
    side: str,
    setup_type: str,
    ema9_dist_atr: float,
    now_ist: datetime,
) -> tuple[bool, str]:
    today_str = now_ist.strftime("%Y-%m-%d")
    rows = conn.execute(
        """
        SELECT symbol, side, setup_type, rca_code, avoid_until
        FROM nse_rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        """,
        (today_str,),
    ).fetchall()

    for r_sym, r_side, r_setup, r_code, avoid_raw in rows:
        avoid_dt = _parse_ist(avoid_raw)
        if r_code == "OVEREXTENDED_CHASE" and r_sym == symbol and ema9_dist_atr > 1.15:
            return False, f"RCA_BLOCK ({symbol} {r_code}: {ema9_dist_atr:.2f} ATR from EMA9)"
        if avoid_dt is not None and now_ist < avoid_dt and r_sym == symbol and (r_side == side or r_setup == setup_type):
            mins_left = (avoid_dt - now_ist).total_seconds() / 60.0
            return False, f"RCA_COOLDOWN ({symbol} {r_code}, {mins_left:.1f}m left)"

    return True, "RCA_CLEAR"


def score_nse_setup_with_ai(
    candidate: StockCandidate,
    now_ist: datetime,
    min_confidence: float = MIN_AI_CONFIDENCE,
) -> tuple[bool, float, str]:
    """
    Evaluates a technically qualified NSE candidate with Gemini.
    Returns (approved, ai_confidence, reason) and fails closed on errors or weak scores.
    """
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return False, 0.0, "GEMINI_API_KEY missing; fail-closed HOLD"

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        return False, 0.0, f"GenAI SDK unavailable ({exc}); fail-closed HOLD"

    prompt = (
        "You are a strict NSE intraday stock setup evaluator. "
        "Evaluate only the provided JSON setup and indicator metrics. "
        "Penalize extended candles, low momentum, or weak follow-through. "
        "Return action='HOLD' unless conviction is strong."
    )
    payload = json.dumps(
        {
            "symbol": candidate.symbol,
            "side": candidate.side,
            "setup_type": candidate.setup_type,
            "tech_score": candidate.score,
            "timestamp_ist": now_ist.isoformat(),
            "metrics": candidate.metrics,
        },
        separators=(",", ":"),
    )

    try:
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, payload],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=NseStockAiAssessment,
            ),
        )
        parsed: NseStockAiAssessment | None = getattr(resp, "parsed", None)
        if parsed is None:
            raw = (getattr(resp, "text", "") or "").strip()
            if not raw:
                return False, 0.0, "Empty Gemini response; fail-closed HOLD"
            parsed = NseStockAiAssessment.model_validate_json(raw)

        ai_conf = max(0.0, min(100.0, float(parsed.confidence)))
        if parsed.action != "ENTER":
            return False, ai_conf, f"AI_HOLD: {parsed.reason}"
        if parsed.risk_flag == "HIGH":
            return False, ai_conf, f"AI_HIGH_RISK: {parsed.reason}"
        if ai_conf < min_confidence:
            return False, ai_conf, f"AI_SCORE_LOW ({ai_conf:.1f} < {min_confidence:.1f}): {parsed.reason}"

        return True, ai_conf, parsed.reason
    except Exception as exc:
        return False, 0.0, f"AI_ERROR ({type(exc).__name__}): {exc}"


def evaluate_nse_stock_setup(
    conn: sqlite3.Connection,
    symbol: str,
    df: pd.DataFrame,
    now_ist: datetime,
    allow_short: bool = False,
) -> StockCandidate | None:
    if df is None or len(df) < 55:
        return None

    ind = compute_nse_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    recent = ind.iloc[-13:-1]

    spot = float(last["Close"])
    if spot <= 0:
        return None

    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    vwap = float(last["vwap"])
    rsi = float(last["rsi"])
    atr = max(float(last["atr"]), 0.25)
    plus_di = float(last["plus_di"])
    minus_di = float(last["minus_di"])
    adx = float(last["adx"])
    ema9_dist_atr = abs(spot - ema9) / atr

    today_bars = (
        ind[ind.index.tz_convert(NSE_TZ).date == now_ist.date()]
        if ind.index.tzinfo is not None
        else ind[ind.index.date == now_ist.date()]
    )
    session_open = float(today_bars["Open"].iloc[0]) if not today_bars.empty else spot

    bullish_trend = (
        spot > ema50
        and ema21 >= ema50
        and spot > vwap
        and spot > session_open
        and plus_di > minus_di
        and adx >= NSE_MIN_ADX
    )
    bearish_trend = (
        allow_short
        and spot < ema50
        and ema21 <= ema50
        and spot < vwap
        and spot < session_open
        and minus_di > plus_di
        and adx >= NSE_MIN_ADX
    )

    if not bullish_trend and not bearish_trend:
        return None

    score = 0.0
    setup_type = "TREND_CONTINUATION"
    side = "LONG" if bullish_trend else "SHORT"

    if bullish_trend:
        if ema9 > ema21 and ema9 > float(prev["ema9"]):
            score += 28.0
            setup_type = "EMA_TREND"
        if spot > vwap and float(prev["Close"]) >= float(prev["vwap"]):
            score += 22.0
            setup_type = "VWAP_HOLD"
        if spot > float(recent["High"].max()):
            score += 25.0
            setup_type = "BREAKOUT_1H"
        if 55.0 <= rsi <= 72.0:
            score += 15.0
        if adx >= 25.0:
            score += 10.0
    else:
        if ema9 < ema21 and ema9 < float(prev["ema9"]):
            score += 28.0
            setup_type = "EMA_TREND"
        if spot < vwap and float(prev["Close"]) <= float(prev["vwap"]):
            score += 22.0
            setup_type = "VWAP_REJECT"
        if spot < float(recent["Low"].min()):
            score += 25.0
            setup_type = "BREAKDOWN_1H"
        if 28.0 <= rsi <= 45.0:
            score += 15.0
        if adx >= 25.0:
            score += 10.0

    if score < NSE_MIN_CONFIDENCE:
        return None

    allowed_rca, rca_reason = can_trade_nse_stock_rca(
        conn=conn,
        symbol=symbol,
        side=side,
        setup_type=setup_type,
        ema9_dist_atr=ema9_dist_atr,
        now_ist=now_ist,
    )
    if not allowed_rca:
        print(f"[NSE SKIP] {rca_reason}")
        return None

    alloc_budget = STARTING_CAPITAL_INR * MAX_POSITION_PCT
    qty = max(1, int(alloc_budget // spot))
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

    return StockCandidate(
        symbol=symbol,
        side=side,
        price=round(spot, 2),
        qty=qty,
        score=round(score, 1),
        setup_type=setup_type,
        metrics=metrics,
    )


def manage_open_positions(
    conn: sqlite3.Connection,
    latest_prices: dict[str, tuple[float, dict]],
    now_ist: datetime,
) -> None:
    open_rows = conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC").fetchall()
    force_eod = now_ist.time() >= NSE_FORCE_CLOSE_TIME

    for row in open_rows:
        trade = dict(row)
        sym = trade["symbol"]
        if sym not in latest_prices:
            continue
        cur_price, cur_metrics = latest_prices[sym]
        entry_price = float(trade["entry_price"])
        qty = int(trade["qty"])
        side = trade["side"]

        pnl_pct = (
            ((cur_price - entry_price) / entry_price) * 100.0
            if side == "LONG"
            else ((entry_price - cur_price) / entry_price) * 100.0
        )
        realized_pnl = (
            (cur_price - entry_price) * qty
            if side == "LONG"
            else (entry_price - cur_price) * qty
        )

        exit_reason: str | None = None
        if force_eod:
            exit_reason = f"EOD_FORCE_CLOSE ({now_ist.strftime('%H:%M')} IST)"
        elif pnl_pct >= TARGET_PCT:
            exit_reason = "TARGET_HIT"
        elif pnl_pct <= STOP_LOSS_PCT:
            exit_reason = "STOP_LOSS_EXIT"

        if exit_reason:
            conn.execute(
                """
                UPDATE trades
                SET exit_price = ?, pnl = ?, pnl_pct = ?, status = 'CLOSED',
                    exit_reason = ?, closed_at = ?
                WHERE id = ?
                """,
                (cur_price, round(realized_pnl, 2), round(pnl_pct, 2), exit_reason, now_ist.isoformat(), int(trade["id"])),
            )
            conn.commit()
            print(f"[NSE CLOSE] #{trade['id']} {sym} {side} pnl={pnl_pct:+.2f}% ({exit_reason})")

            if realized_pnl < 0:
                ctx = cur_metrics
                if trade.get("entry_context_json"):
                    try:
                        ctx = {**json.loads(trade["entry_context_json"]), **cur_metrics}
                    except json.JSONDecodeError:
                        pass
                rca_code, rca_summary = record_nse_stock_rca(
                    conn=conn,
                    symbol=sym,
                    side=side,
                    setup_type=trade.get("setup_type") or "UNKNOWN",
                    exit_reason=exit_reason,
                    pnl_pct=pnl_pct,
                    metrics=ctx,
                    now_ist=now_ist,
                )
                print(f"[NSE RCA] #{trade['id']} {rca_code}: {rca_summary}")


def run_cycle(
    conn: sqlite3.Connection,
    symbols: list[str],
    now_dt: datetime | None = None,
    test_mode: bool = False,
) -> None:
    now_ist = _now_ist(now_dt)
    if not test_mode and (now_ist.time() < NSE_OPEN_TIME or now_ist.time() > time(15, 30)):
        print(f"[NSE SKIP] Outside NSE cash window ({now_ist.strftime('%H:%M')} IST)")
        return

    latest_prices: dict[str, tuple[float, dict]] = {}
    candidates: list[StockCandidate] = []

    for sym in symbols:
        df = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        ind = compute_nse_indicators(df)
        last = ind.iloc[-1]
        spot = float(last["Close"])
        atr = max(float(last["atr"]), 0.25)
        latest_prices[sym] = (
            spot,
            {
                "spot": round(spot, 2),
                "ema50": round(float(last["ema50"]), 2),
                "vwap": round(float(last["vwap"]), 2),
                "adx": round(float(last["adx"]), 1),
                "ema9_dist_atr": round(abs(spot - float(last["ema9"])) / atr, 2),
            },
        )

        cand = evaluate_nse_stock_setup(conn=conn, symbol=sym, df=df, now_ist=now_ist, allow_short=False)
        if cand is not None:
            candidates.append(cand)

    manage_open_positions(conn=conn, latest_prices=latest_prices, now_ist=now_ist)

    if now_ist.time() >= NSE_NO_NEW_ENTRY_TIME and not test_mode:
        print(f"[NSE SKIP ENTRY] Past entry cutoff ({now_ist.strftime('%H:%M')} IST)")
        return

    open_count = int(conn.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN'").fetchone()[0])
    open_syms = {
        r[0] for r in conn.execute("SELECT symbol FROM trades WHERE status = 'OPEN'").fetchall()
    }

    candidates.sort(key=lambda c: c.score, reverse=True)
    for cand in candidates:
        if open_count >= MAX_OPEN_POSITIONS or cand.symbol in open_syms:
            break

        ai_ok, ai_conf, ai_reason = score_nse_setup_with_ai(cand, now_ist=now_ist)
        if not ai_ok:
            print(f"[NSE AI SKIP] {cand.symbol} ai_conf={ai_conf:.1f} -> {ai_reason}")
            continue

        cand.ai_confidence = ai_conf
        cand.ai_reason = ai_reason

        if test_mode:
            print(
                f"[NSE TEST SIGNAL] {cand.symbol} {cand.side} qty={cand.qty} @ {cand.price} "
                f"(tech={cand.score}, ai_conf={ai_conf:.1f}, setup={cand.setup_type}) - {ai_reason}"
            )
            continue

        conn.execute(
            """
            INSERT INTO trades (
                symbol, side, qty, entry_price, status,
                setup_type, confidence, ai_confidence, ai_reason,
                entry_context_json, opened_at
            )
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?)
            """,
            (
                cand.symbol,
                cand.side,
                cand.qty,
                cand.price,
                cand.setup_type,
                cand.score,
                cand.ai_confidence,
                cand.ai_reason,
                json.dumps(cand.metrics, separators=(",", ":")),
                now_ist.isoformat(),
            ),
        )
        conn.commit()
        open_count += 1
        open_syms.add(cand.symbol)
        print(
            f"[NSE OPEN] {cand.symbol} {cand.side} qty={cand.qty} @ {cand.price} "
            f"(tech={cand.score}, ai_conf={ai_conf:.1f}, setup={cand.setup_type})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE Intraday Stock Agent")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    conn = init_db(DB_PATH)
    symbols = load_watchlist()
    try:
        for i in range(max(1, args.cycles)):
            run_cycle(conn=conn, symbols=symbols, test_mode=args.test)
            if i < args.cycles - 1 and not args.test:
                pytime.sleep(args.sleep_seconds)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
