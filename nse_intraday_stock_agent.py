from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import html
import json
import os
from pathlib import Path
import sqlite3
import time as pytime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nse_intraday_trades.db"

NSE_TZ = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = time(9, 15)
NSE_NO_NEW_ENTRY_TIME = time(14, 45)
NSE_FORCE_CLOSE_TIME = time(15, 15)
NSE_MARKET_CLOSE_TIME = time(15, 30)

# Private-sector NSE fallback universe (excludes PSUs)
NSE_FALLBACK_POOL = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "BHARTIARTL.NS", "KOTAKBANK.NS", "AXISBANK.NS", "LT.NS", "BAJFINANCE.NS",
    "BAJAJFINSV.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS", "MARUTI.NS",
    "M&M.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "TVSMOTOR.NS", "ASHOKLEY.NS",
    "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "LUPIN.NS", "ZYDUSLIFE.NS",
    "DIVISLAB.NS", "TITAN.NS", "KALYANKJIL.NS", "ASIANPAINT.NS", "ULTRACEMCO.NS",
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "TRENT.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
    "INDUSINDBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS", "CHOLAFIN.NS", "SHRIRAMFIN.NS",
    "HAVELLS.NS", "POLYCAB.NS", "DIXON.NS", "PERSISTENT.NS", "COFORGE.NS",
]

PSU_BLOCKLIST = {
    "SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS",
    "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "COALINDIA.NS", "IOC.NS",
    "BPCL.NS", "HINDPETRO.NS", "GAIL.NS", "BEL.NS", "HAL.NS",
    "BHEL.NS", "SAIL.NS", "NMDC.NS", "IRCTC.NS", "IRFC.NS", "RVNL.NS",
}

TOP_VOLUME_CANDIDATES = 15
MIN_RVOL = 1.35
MIN_INTRADAY_PCT = 0.8

STARTING_CAPITAL_INR = 100000.0
MAX_POSITION_PCT = 0.25
MAX_OPEN_POSITIONS = 3
NSE_MIN_ADX = 18.0
NSE_MIN_SCORE = 70.0
STOP_LOSS_PCT = -1.5
TARGET_PCT = 3.0

# Daily realized PnL win-lock & loss-cap rules (INR)
DAILY_WIN_TARGET_INR = 2000.0
DAILY_PROFIT_FLOOR_INR = 1000.0
DAILY_MAX_LOSS_INR = -2500.0


@dataclass
class StockCandidate:
    symbol: str
    side: str          # "LONG" or "SHORT"
    price: float
    qty: int
    score: float
    setup_type: str
    volume_tag: str = ""
    metrics: dict = field(default_factory=dict)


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


def send_telegram_message(text: str, timeout: float = 10.0) -> bool:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return False

    safe_text = (text or "").strip()
    if not safe_text:
        return False
    if len(safe_text) > 4096:
        safe_text = safe_text[:4093] + "..."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": safe_text, "parse_mode": "HTML"},
            timeout=timeout,
        )
        if not resp.ok:
            print(f"[TELEGRAM WARN] HTTP {resp.status_code}: {resp.text[:200]}")
            return False
        data = resp.json()
        if not data.get("ok"):
            print(f"[TELEGRAM WARN] API error: {data}")
            return False
        return True
    except Exception as exc:
        print(f"[TELEGRAM WARN] Failed ({type(exc).__name__}): {exc}")
        return False


def format_nse_open_alert(
    cand: StockCandidate,
    rca_warnings: list[str],
    now_ist: datetime,
    trade_id: int | None = None,
) -> str:
    esc = html.escape
    default_stop = (
        cand.price * (1.0 + STOP_LOSS_PCT / 100.0)
        if cand.side == "LONG"
        else cand.price * (1.0 - STOP_LOSS_PCT / 100.0)
    )
    stop_price = float(cand.metrics.get("locked_stop", default_stop))
    target_price = (
        cand.price * (1.0 + TARGET_PCT / 100.0)
        if cand.side == "LONG"
        else cand.price * (1.0 - TARGET_PCT / 100.0)
    )
    capital_allocated = cand.price * cand.qty

    id_tag = f" #{trade_id}" if trade_id is not None else ""
    rca_block = (
        "\n".join(f"• {esc(w)}" for w in rca_warnings[:3])
        if rca_warnings
        else "• None active today"
    )
    return (
        f"<b>NSE INTRADAY OPEN{esc(id_tag)}</b> ({esc(now_ist.strftime('%H:%M IST'))})\n"
        f"<b>Stock:</b> <code>{esc(cand.symbol)}</code> ({esc(cand.side)}) | "
        f"Qty: <code>{cand.qty}</code> @ ₹<code>{cand.price:.2f}</code>\n"
        f"<b>Capital:</b> ₹<code>{capital_allocated:,.2f}</code> | "
        f"<b>SL:</b> ₹<code>{stop_price:.2f}</code> ({STOP_LOSS_PCT:+.1f}%) | "
        f"<b>Target:</b> ₹<code>{target_price:.2f}</code> ({TARGET_PCT:+.1f}%)\n"
        f"<b>Setup:</b> <code>{esc(cand.setup_type)}</code> | Score: <b>{cand.score:.1f}</b> | "
        f"RVOL: <code>{cand.metrics.get('rvol', 0):.2f}x</code>\n"
        f"<b>Volume Spike:</b> {esc(cand.volume_tag or 'N/A')}\n"
        f"<b>RCA Warnings:</b>\n{rca_block}"
    )


def format_nse_win_lock_alert(
    trade_id: int,
    symbol: str,
    side: str,
    cur_price: float,
    peak_price: float,
    locked_stop: float,
    lock_stage: str,
    pnl_pct: float,
    now_ist: datetime,
) -> str:
    esc = html.escape
    return (
        f"<b>NSE WIN-LOCK UPGRADE</b> ({esc(now_ist.strftime('%H:%M IST'))})\n"
        f"<b>Trade #{trade_id}:</b> <code>{esc(symbol)}</code> ({esc(side)}) | "
        f"Stage: <code>{esc(lock_stage)}</code>\n"
        f"<b>Spot:</b> ₹<code>{cur_price:.2f}</code> (<code>{pnl_pct:+.2f}%</code>) | "
        f"<b>Peak:</b> ₹<code>{peak_price:.2f}</code> | "
        f"<b>New SL:</b> ₹<code>{locked_stop:.2f}</code>"
    )


def format_nse_close_alert(
    trade_id: int,
    symbol: str,
    side: str,
    pnl: float,
    pnl_pct: float,
    exit_reason: str,
    score: float | None,
    rca_code: str | None,
    rca_summary: str | None,
    active_rca_warnings: list[str],
    now_ist: datetime,
) -> str:
    esc = html.escape
    outcome = "PROFIT" if pnl >= 0 else "LOSS"
    score_str = f"{float(score):.1f}" if score is not None else "N/A"
    lines = [
        f"<b>NSE INTRADAY CLOSE [{outcome}]</b> ({esc(now_ist.strftime('%H:%M IST'))})",
        f"<b>Trade #{trade_id}:</b> <code>{esc(symbol)}</code> ({esc(side)}) | "
        f"Reason: <code>{esc(exit_reason)}</code>",
        f"<b>PnL:</b> ₹<code>{pnl:+.2f}</code> (<code>{pnl_pct:+.2f}%</code>) | "
        f"Score: <code>{score_str}</code>",
    ]
    if rca_code:
        lines.append(f"<b>RCA Recorded:</b> <code>{esc(rca_code)}</code> — {esc(rca_summary or '')}")
    if active_rca_warnings:
        warn_text = "\n".join(f"• {esc(w)}" for w in active_rca_warnings[:3])
        lines.append(f"<b>Active RCA Warnings:</b>\n{warn_text}")
    return "\n".join(lines)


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
        CREATE TABLE IF NOT EXISTS test_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            qty INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'TEST_PICK',
            setup_type TEXT,
            confidence REAL,
            entry_context_json TEXT,
            created_at TEXT NOT NULL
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
    return conn


def get_today_realized_pnl(conn: sqlite3.Connection, now_ist: datetime) -> float:
    today_prefix = now_ist.strftime("%Y-%m-%d")
    row = conn.execute(
        """
        SELECT COALESCE(SUM(pnl), 0.0)
        FROM trades
        WHERE status = 'CLOSED' AND closed_at LIKE ?
        """,
        (f"{today_prefix}%",),
    ).fetchone()
    return float(row[0] or 0.0)


def check_daily_win_lock_and_loss_cap(
    conn: sqlite3.Connection,
    now_ist: datetime,
) -> tuple[bool, bool, str]:
    realized_today = get_today_realized_pnl(conn, now_ist)
    if realized_today <= DAILY_MAX_LOSS_INR:
        return (
            False,
            True,
            f"DAILY_LOSS_CAP_REACHED (realized={realized_today:+.2f} <= {DAILY_MAX_LOSS_INR:+.2f})",
        )

    if realized_today >= DAILY_WIN_TARGET_INR:
        return (
            False,
            False,
            f"DAILY_WIN_LOCK_ACTIVE (realized={realized_today:+.2f} >= {DAILY_WIN_TARGET_INR:+.2f}; "
            f"floor={DAILY_PROFIT_FLOOR_INR:+.2f})",
        )

    return True, False, f"DAILY_OK (realized={realized_today:+.2f})"


def compute_win_lock_stop(
    side: str,
    entry_price: float,
    cur_price: float,
    peak_price: float,
    current_stop: float,
    current_stage: str,
    atr: float,
    cost_buffer_pct: float = 0.18,
) -> tuple[float, str, bool]:
    """
    Monotonically ratchets stop-loss upward (LONG) or downward (SHORT)
    to lock in intraday wins after covering trading costs, and triggers giveback exit
    if a strong winner surrenders >= 50% of its peak gain.
    Returns (new_stop, lock_stage, giveback_exit_triggered).
    """
    atr_safe = max(float(atr), entry_price * 0.002)
    stop = float(current_stop)
    stage = current_stage or "INITIAL_SL"

    if side == "LONG":
        peak_pnl_pct = ((peak_price - entry_price) / entry_price) * 100.0
        cur_pnl_pct = ((cur_price - entry_price) / entry_price) * 100.0

        if peak_pnl_pct >= 1.0:
            be_lock = entry_price * (1.0 + cost_buffer_pct / 100.0)
            if be_lock > stop:
                stop = be_lock
                stage = "WIN_LOCK_BREAKEVEN"

        if peak_pnl_pct >= 1.8:
            tier2_floor = entry_price * 1.01
            atr_trail = peak_price - (0.85 * atr_safe)
            ratcheted = max(tier2_floor, atr_trail)
            if ratcheted > stop:
                stop = ratcheted
                stage = "WIN_LOCK_TRAIL"

        if peak_pnl_pct >= 2.5:
            tier3_floor = entry_price * 1.016
            tight_trail = peak_price - (0.60 * atr_safe)
            ratcheted = max(tier3_floor, tight_trail)
            if ratcheted > stop:
                stop = ratcheted
                stage = "WIN_LOCK_TIGHT"

        giveback_exit = peak_pnl_pct >= 2.0 and cur_pnl_pct <= (0.5 * peak_pnl_pct)
        return round(stop, 2), stage, giveback_exit

    peak_pnl_pct = ((entry_price - peak_price) / entry_price) * 100.0
    cur_pnl_pct = ((entry_price - cur_price) / entry_price) * 100.0

    if peak_pnl_pct >= 1.0:
        be_lock = entry_price * (1.0 - cost_buffer_pct / 100.0)
        if be_lock < stop:
            stop = be_lock
            stage = "WIN_LOCK_BREAKEVEN"

    if peak_pnl_pct >= 1.8:
        tier2_floor = entry_price * 0.99
        atr_trail = peak_price + (0.85 * atr_safe)
        ratcheted = min(tier2_floor, atr_trail)
        if ratcheted < stop:
            stop = ratcheted
            stage = "WIN_LOCK_TRAIL"

    if peak_pnl_pct >= 2.5:
        tier3_floor = entry_price * 0.984
        tight_trail = peak_price + (0.60 * atr_safe)
        ratcheted = min(tier3_floor, tight_trail)
        if ratcheted < stop:
            stop = ratcheted
            stage = "WIN_LOCK_TIGHT"

    giveback_exit = peak_pnl_pct >= 2.0 and cur_pnl_pct <= (0.5 * peak_pnl_pct)
    return round(stop, 2), stage, giveback_exit


def get_today_rca_warnings(conn: sqlite3.Connection, now_ist: datetime, limit: int = 5) -> list[str]:
    today_str = now_ist.strftime("%Y-%m-%d")
    rows = conn.execute(
        """
        SELECT rca_code, rca_summary
        FROM nse_rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (today_str, limit),
    ).fetchall()
    return [f"[{r['rca_code']}] {r['rca_summary']}" for r in rows]


def fetch_nse_live_volume_gainers(limit: int = 25) -> dict[str, str]:
    tags: dict[str, str] = {}
    session = requests.Session()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/market-data/volume-gainers-spurts",
    }
    try:
        session.get("https://www.nseindia.com", headers=headers, timeout=8.0)
        resp = session.get(
            "https://www.nseindia.com/api/live-analysis-volume-gainers",
            headers=headers,
            timeout=10.0,
        )
        if not resp.ok:
            return tags
        payload = resp.json()
        rows = payload.get("data") if isinstance(payload, dict) else []
        if not isinstance(rows, list):
            return tags

        for row in rows[:limit]:
            raw_sym = str(row.get("symbol") or "").strip().upper()
            if not raw_sym:
                continue
            sym_ns = raw_sym if raw_sym.endswith(".NS") else f"{raw_sym}.NS"
            if sym_ns in PSU_BLOCKLIST:
                continue
            vol_mult = row.get("volumeMultiple") or row.get("changeInVol") or ""
            p_change = row.get("pChange") or ""
            tags[sym_ns] = f"NSE VolSpurt {vol_mult}x (chg {p_change}%)"
    except Exception as exc:
        print(f"[NSE API INFO] Falling back to batch yfinance RVOL scan ({type(exc).__name__}).")
    return tags


def fetch_high_volume_nse_data(
    open_symbols: list[str],
    top_n: int = TOP_VOLUME_CANDIDATES,
) -> tuple[dict[str, str], dict[str, pd.DataFrame]]:
    nse_live_tags = fetch_nse_live_volume_gainers(limit=25)
    pool = sorted((set(NSE_FALLBACK_POOL) | set(nse_live_tags.keys()) | set(open_symbols)) - PSU_BLOCKLIST)
    if not pool:
        return {}, {}

    raw = yf.download(
        tickers=pool,
        period="5d",
        interval="5m",
        group_by="ticker",
        progress=False,
        auto_adjust=False,
        threads=True,
    )
    if raw is None or raw.empty:
        print("[WARN] Empty 5m candle data returned from yfinance.")
        return {}, {}

    frames_by_symbol: dict[str, pd.DataFrame] = {}
    scored_movers: list[tuple[float, str, str]] = []

    for sym in pool:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in raw.columns.get_level_values(0):
                    continue
                df = raw[sym].dropna(subset=["Close"]).copy()
            else:
                df = raw.dropna(subset=["Close"]).copy()

            if df.empty or len(df) < 55:
                continue

            frames_by_symbol[sym] = df
            close = df["Close"]
            vol = df["Volume"].fillna(0.0)
            spot = float(close.iloc[-1])
            if spot < 50.0:
                continue

            idx_ist = df.index.tz_convert(NSE_TZ) if df.index.tzinfo else df.index
            today_df = df[idx_ist.date == idx_ist[-1].date()]
            if len(today_df) < 2:
                continue

            day_open = float(today_df["Open"].iloc[0])
            day_change_pct = ((spot - day_open) / max(day_open, 1e-6)) * 100.0
            today_cum_vol = float(today_df["Volume"].fillna(0.0).sum())

            recent_vol = float(vol.iloc[-3:].mean())
            baseline_vol = float(vol.iloc[-53:-3].replace(0, np.nan).mean() or 1.0)
            rvol = recent_vol / max(baseline_vol, 1.0)

            df.attrs["rvol"] = round(rvol, 2)
            df.attrs["day_change_pct"] = round(day_change_pct, 2)
            df.attrs["today_cum_vol"] = int(today_cum_vol)

            in_live_nse = sym in nse_live_tags
            if in_live_nse or (abs(day_change_pct) >= MIN_INTRADAY_PCT and rvol >= MIN_RVOL):
                rank = (abs(day_change_pct) * 12.0) + (min(rvol, 6.0) * 15.0) + (15.0 if in_live_nse else 0.0)
                tag = nse_live_tags.get(sym) or f"RVOL {rvol:.2f}x | Chg {day_change_pct:+.2f}% | Vol {int(today_cum_vol):,}"
                scored_movers.append((rank, sym, tag))
        except Exception:
            continue

    scored_movers.sort(key=lambda item: item[0], reverse=True)
    selected_tags: dict[str, str] = {}
    for _, sym, tag in scored_movers[:top_n]:
        selected_tags[sym] = tag

    print(
        f"[NSE VOLUME SCAN] pool={len(pool)} | valid_5m={len(frames_by_symbol)} | "
        f"live_nse_api={len(nse_live_tags)} | selected_high_vol={len(selected_tags)}"
    )
    return selected_tags, frames_by_symbol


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
) -> tuple[bool, str, list[str]]:
    today_str = now_ist.strftime("%Y-%m-%d")
    rows = conn.execute(
        """
        SELECT symbol, side, setup_type, rca_code, rca_summary, avoid_until
        FROM nse_rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        """,
        (today_str,),
    ).fetchall()

    warnings: list[str] = []
    for r_sym, r_side, r_setup, r_code, r_summary, avoid_raw in rows:
        warnings.append(f"[{r_code}] {r_summary}")
        avoid_dt = _parse_ist(avoid_raw)
        if r_code == "OVEREXTENDED_CHASE" and r_sym == symbol and ema9_dist_atr > 1.15:
            return False, f"RCA_BLOCK ({symbol} {r_code}: {ema9_dist_atr:.2f} ATR from EMA9)", warnings
        if avoid_dt is not None and now_ist < avoid_dt and r_sym == symbol and (r_side == side or r_setup == setup_type):
            mins_left = (avoid_dt - now_ist).total_seconds() / 60.0
            return False, f"RCA_COOLDOWN ({symbol} {r_code}, {mins_left:.1f}m left)", warnings

    return True, "RCA_CLEAR", warnings


def analyze_nse_intraday_candidate(
    conn: sqlite3.Connection,
    symbol: str,
    volume_tag: str,
    df: pd.DataFrame,
    now_ist: datetime,
    stats: dict[str, int],
    allow_short: bool = False,
) -> tuple[StockCandidate | None, list[str]]:
    if df is None or len(df) < 55:
        stats["insufficient_bars"] += 1
        return None, []

    ind = compute_nse_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]
    recent = ind.iloc[-13:-1]

    spot = float(last["Close"])
    if spot <= 0:
        stats["insufficient_bars"] += 1
        return None, []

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

    rvol = float(df.attrs.get("rvol", 1.0))
    day_change_pct = float(df.attrs.get("day_change_pct", 0.0))
    today_cum_vol = int(df.attrs.get("today_cum_vol", 0))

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
        and plus_di > minus_di
        and adx >= NSE_MIN_ADX
    )
    bearish_trend = (
        allow_short
        and spot < ema50
        and ema21 <= ema50
        and spot < vwap
        and minus_di > plus_di
        and adx >= NSE_MIN_ADX
    )

    if not bullish_trend and not bearish_trend:
        stats["regime_filtered"] += 1
        return None, []

    score = 0.0
    setup_type = "TREND_CONTINUATION"
    side = "LONG" if bullish_trend else "SHORT"

    if bullish_trend:
        if ema9 > ema21 and ema9 > float(prev["ema9"]):
            score += 24.0
            setup_type = "EMA_TREND"
        if spot > vwap and float(prev["Close"]) >= float(prev["vwap"]):
            score += 20.0
            setup_type = "VWAP_HOLD"
        if spot > float(recent["High"].max()):
            score += 22.0
            setup_type = "BREAKOUT_1H"
        if 52.0 <= rsi <= 74.0:
            score += 12.0
        if adx >= 23.0:
            score += 10.0
        if rvol >= 1.5:
            score += 12.0
        if spot > session_open:
            score += 5.0
        initial_stop = round(spot * (1.0 + STOP_LOSS_PCT / 100.0), 2)
    else:
        if ema9 < ema21 and ema9 < float(prev["ema9"]):
            score += 24.0
            setup_type = "EMA_TREND"
        if spot < vwap and float(prev["Close"]) <= float(prev["vwap"]):
            score += 20.0
            setup_type = "VWAP_REJECT"
        if spot < float(recent["Low"].min()):
            score += 22.0
            setup_type = "BREAKDOWN_1H"
        if 26.0 <= rsi <= 48.0:
            score += 12.0
        if adx >= 23.0:
            score += 10.0
        if rvol >= 1.5:
            score += 12.0
        if spot < session_open:
            score += 5.0
        initial_stop = round(spot * (1.0 - STOP_LOSS_PCT / 100.0), 2)

    score = min(100.0, score)
    if score < NSE_MIN_SCORE:
        stats["low_score"] += 1
        return None, []

    allowed_rca, rca_reason, rca_warnings = can_trade_nse_stock_rca(
        conn=conn,
        symbol=symbol,
        side=side,
        setup_type=setup_type,
        ema9_dist_atr=ema9_dist_atr,
        now_ist=now_ist,
    )
    if not allowed_rca:
        stats["rca_blocked"] += 1
        print(f"[NSE SKIP] {rca_reason}")
        return None, rca_warnings

    stats["qualified"] += 1
    alloc_budget = STARTING_CAPITAL_INR * MAX_POSITION_PCT
    qty = max(1, int(alloc_budget // spot))
    metrics = {
        "spot": round(spot, 2),
        "session_open": round(session_open, 2),
        "day_change_pct": round(day_change_pct, 2),
        "today_cum_vol": today_cum_vol,
        "rvol": round(rvol, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "ema50": round(ema50, 2),
        "vwap": round(vwap, 2),
        "rsi": round(rsi, 1),
        "adx": round(adx, 1),
        "plus_di": round(plus_di, 1),
        "minus_di": round(minus_di, 1),
        "ema9_dist_atr": round(ema9_dist_atr, 2),
        "volume_tag": volume_tag,
        "peak_price": round(spot, 2),
        "locked_stop": initial_stop,
        "win_lock_stage": "INITIAL_SL",
    }

    return (
        StockCandidate(
            symbol=symbol,
            side=side,
            price=round(spot, 2),
            qty=qty,
            score=round(score, 1),
            setup_type=setup_type,
            volume_tag=volume_tag,
            metrics=metrics,
        ),
        rca_warnings,
    )


def manage_open_positions(
    conn: sqlite3.Connection,
    latest_prices: dict[str, tuple[float, dict]],
    now_ist: datetime,
    force_daily_loss_flatten: bool = False,
    test_mode: bool = False,
) -> None:
    open_rows = conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC").fetchall()
    force_eod = now_ist.time() >= NSE_FORCE_CLOSE_TIME

    for row in open_rows:
        trade = dict(row)
        sym = trade["symbol"]
        entry_price = float(trade["entry_price"])
        qty = int(trade["qty"])
        side = trade["side"]

        ctx: dict = {}
        if trade.get("entry_context_json"):
            try:
                ctx = json.loads(trade["entry_context_json"])
            except json.JSONDecodeError:
                ctx = {}

        opened_dt = _parse_ist(trade.get("opened_at"))
        is_stale_prior_day = opened_dt is not None and opened_dt.date() < now_ist.date()

        if sym in latest_prices:
            cur_price, cur_metrics = latest_prices[sym]
            used_fallback_price = False
        elif force_eod or is_stale_prior_day or force_daily_loss_flatten:
            # Fallback to last recorded spot (or entry_price) so EOD square-off never leaves trades stuck OPEN
            cur_price = float(ctx.get("spot") or entry_price)
            cur_metrics = {}
            used_fallback_price = True
        else:
            continue

        atr = float(cur_metrics.get("atr", entry_price * 0.005))
        default_initial_stop = (
            entry_price * (1.0 + STOP_LOSS_PCT / 100.0)
            if side == "LONG"
            else entry_price * (1.0 - STOP_LOSS_PCT / 100.0)
        )
        prev_peak = float(ctx.get("peak_price", entry_price))
        prev_stop = float(ctx.get("locked_stop", default_initial_stop))
        prev_stage = str(ctx.get("win_lock_stage", "INITIAL_SL"))

        peak_price = max(prev_peak, cur_price) if side == "LONG" else min(prev_peak, cur_price)
        locked_stop, lock_stage, giveback_exit = compute_win_lock_stop(
            side=side,
            entry_price=entry_price,
            cur_price=cur_price,
            peak_price=peak_price,
            current_stop=prev_stop,
            current_stage=prev_stage,
            atr=atr,
        )

        ctx.update(
            {
                **cur_metrics,
                "spot": round(cur_price, 2),
                "peak_price": round(peak_price, 2),
                "locked_stop": locked_stop,
                "win_lock_stage": lock_stage,
            }
        )
        conn.execute(
            "UPDATE trades SET entry_context_json = ? WHERE id = ?",
            (json.dumps(ctx, separators=(",", ":")), int(trade["id"])),
        )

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

        hit_locked_stop = (cur_price <= locked_stop) if side == "LONG" else (cur_price >= locked_stop)

        exit_reason: str | None = None
        if is_stale_prior_day:
            exit_reason = "STALE_SESSION_FORCE_CLOSE"
        elif force_eod:
            suffix = "_FALLBACK_PX" if used_fallback_price else ""
            exit_reason = f"EOD_FORCE_CLOSE{suffix} ({now_ist.strftime('%H:%M')} IST)"
        elif force_daily_loss_flatten:
            exit_reason = "DAILY_LOSS_CAP_FLATTEN"
        elif pnl_pct >= TARGET_PCT:
            exit_reason = "TARGET_HIT"
        elif giveback_exit:
            exit_reason = f"WIN_LOCK_GIVEBACK ({lock_stage})"
        elif hit_locked_stop:
            exit_reason = f"{lock_stage}_EXIT" if lock_stage != "INITIAL_SL" else "STOP_LOSS_EXIT"

        if exit_reason:
            conn.execute(
                """
                UPDATE trades
                SET exit_price = ?, pnl = ?, pnl_pct = ?, status = 'CLOSED',
                    exit_reason = ?, closed_at = ?
                WHERE id = ?
                """,
                (
                    cur_price,
                    round(realized_pnl, 2),
                    round(pnl_pct, 2),
                    exit_reason,
                    now_ist.isoformat(),
                    int(trade["id"]),
                ),
            )
            conn.commit()
            print(
                f"[NSE CLOSE] #{trade['id']} {sym} {side} pnl={pnl_pct:+.2f}% "
                f"peak={peak_price:.2f} stop={locked_stop:.2f} ({exit_reason})"
            )

            rca_code: str | None = None
            rca_summary: str | None = None
            if realized_pnl < 0 and lock_stage == "INITIAL_SL" and not force_eod and not is_stale_prior_day:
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
                conn.execute(
                    "UPDATE trades SET rca_code = ?, rca_summary = ? WHERE id = ?",
                    (rca_code, rca_summary, int(trade["id"])),
                )
                conn.commit()
                print(f"[NSE RCA] #{trade['id']} {rca_code}: {rca_summary}")

            active_warnings = get_today_rca_warnings(conn=conn, now_ist=now_ist, limit=3)
            if not test_mode:
                send_telegram_message(
                    format_nse_close_alert(
                        trade_id=int(trade["id"]),
                        symbol=sym,
                        side=side,
                        pnl=round(realized_pnl, 2),
                        pnl_pct=round(pnl_pct, 2),
                        exit_reason=exit_reason,
                        score=trade.get("confidence"),
                        rca_code=rca_code,
                        rca_summary=rca_summary,
                        active_rca_warnings=active_warnings,
                        now_ist=now_ist,
                    )
                )
        else:
            conn.commit()
            if lock_stage != prev_stage:
                print(
                    f"[NSE WIN-LOCK] #{trade['id']} {sym} upgraded {prev_stage} -> {lock_stage} "
                    f"(spot={cur_price:.2f}, peak={peak_price:.2f}, stop={locked_stop:.2f})"
                )
                if not test_mode:
                    send_telegram_message(
                        format_nse_win_lock_alert(
                            trade_id=int(trade["id"]),
                            symbol=sym,
                            side=side,
                            cur_price=cur_price,
                            peak_price=peak_price,
                            locked_stop=locked_stop,
                            lock_stage=lock_stage,
                            pnl_pct=pnl_pct,
                            now_ist=now_ist,
                        )
                    )


def print_db_summary(conn: sqlite3.Connection, now_ist: datetime) -> None:
    open_rows = conn.execute(
        "SELECT id, symbol, side, qty, entry_price, setup_type, opened_at FROM trades WHERE status = 'OPEN' ORDER BY id ASC"
    ).fetchall()
    closed_today = conn.execute(
        """
        SELECT id, symbol, side, pnl, pnl_pct, exit_reason
        FROM trades
        WHERE status = 'CLOSED' AND closed_at LIKE ?
        ORDER BY id ASC
        """,
        (f"{now_ist.strftime('%Y-%m-%d')}%",),
    ).fetchall()
    test_rows = conn.execute(
        "SELECT id, symbol, side, qty, entry_price, confidence, setup_type, created_at FROM test_trades ORDER BY id DESC LIMIT 5"
    ).fetchall()
    realized_today = get_today_realized_pnl(conn, now_ist)
    rca_warnings = get_today_rca_warnings(conn, now_ist, limit=5)

    print(f"=== NSE DB SUMMARY ({now_ist.strftime('%Y-%m-%d %H:%M IST')}) ===")
    print(f"Today's Realized PnL: ₹{realized_today:+.2f}")
    print(f"Open Trades ({len(open_rows)}):")
    for r in open_rows:
        print(
            f"  #{r['id']} | {r['symbol']} {r['side']} qty={r['qty']} @ ₹{r['entry_price']:.2f} "
            f"[{r['setup_type']}] ({r['opened_at']})"
        )
    print(f"Closed Today ({len(closed_today)}):")
    for r in closed_today:
        print(
            f"  #{r['id']} | {r['symbol']} {r['side']} PnL=₹{r['pnl']:+.2f} ({r['pnl_pct']:+.2f}%) "
            f"[{r['exit_reason']}]"
        )
    print(f"Recent Test Picks ({len(test_rows)}):")
    for r in test_rows:
        print(
            f"  TEST#{r['id']} | {r['symbol']} {r['side']} qty={r['qty']} @ ₹{r['entry_price']:.2f} "
            f"(score={r['confidence']}, {r['setup_type']})"
        )
    print(f"Today's RCA Lessons ({len(rca_warnings)}):")
    for w in rca_warnings:
        print(f"  {w}")


def run_cycle(
    conn: sqlite3.Connection,
    now_dt: datetime | None = None,
    test_mode: bool = False,
) -> None:
    now_ist = _now_ist(now_dt)
    open_rows = conn.execute("SELECT symbol FROM trades WHERE status = 'OPEN'").fetchall()
    open_syms = [r[0] for r in open_rows]

    in_cash_window = NSE_OPEN_TIME <= now_ist.time() <= NSE_MARKET_CLOSE_TIME
    if not test_mode and not in_cash_window and not open_syms:
        print(f"[NSE SKIP] Outside NSE cash window ({now_ist.strftime('%H:%M')} IST) and no open trades.")
        return

    volume_tags, frames_by_symbol = fetch_high_volume_nse_data(
        open_symbols=open_syms,
        top_n=TOP_VOLUME_CANDIDATES,
    )

    latest_prices: dict[str, tuple[float, dict]] = {}
    for sym, df in frames_by_symbol.items():
        ind = compute_nse_indicators(df)
        last = ind.iloc[-1]
        spot = float(last["Close"])
        atr = max(float(last["atr"]), 0.25)
        latest_prices[sym] = (
            spot,
            {
                "spot": round(spot, 2),
                "atr": round(atr, 4),
                "ema50": round(float(last["ema50"]), 2),
                "vwap": round(float(last["vwap"]), 2),
                "adx": round(float(last["adx"]), 1),
                "ema9_dist_atr": round(abs(spot - float(last["ema9"])) / atr, 2),
            },
        )

    allow_new_entries, force_loss_flatten, daily_msg = check_daily_win_lock_and_loss_cap(conn, now_ist)
    print(f"[NSE DAILY GUARD] {daily_msg}")

    if open_syms:
        manage_open_positions(
            conn=conn,
            latest_prices=latest_prices,
            now_ist=now_ist,
            force_daily_loss_flatten=force_loss_flatten,
            test_mode=test_mode,
        )

    if not test_mode and not in_cash_window:
        print(f"[NSE SKIP ENTRY] Outside NSE cash window ({now_ist.strftime('%H:%M')} IST)")
        return

    if not frames_by_symbol:
        return

    if not allow_new_entries and not test_mode:
        print(f"[NSE SKIP ENTRY] {daily_msg}")
        return

    if now_ist.time() >= NSE_NO_NEW_ENTRY_TIME and not test_mode:
        print(f"[NSE SKIP ENTRY] Past entry cutoff ({now_ist.strftime('%H:%M')} IST)")
        return

    stats = {
        "qualified": 0,
        "regime_filtered": 0,
        "low_score": 0,
        "rca_blocked": 0,
        "insufficient_bars": 0,
    }
    qualified_candidates: list[tuple[StockCandidate, list[str]]] = []

    for sym, vol_tag in volume_tags.items():
        df = frames_by_symbol.get(sym)
        cand, rca_warnings = analyze_nse_intraday_candidate(
            conn=conn,
            symbol=symbol if False else sym,
            volume_tag=vol_tag,
            df=df,
            now_ist=now_ist,
            stats=stats,
            allow_short=False,
        )
        if cand is not None:
            qualified_candidates.append((cand, rca_warnings))

    print(
        f"[NSE SCAN SUMMARY] high_vol_pool={len(volume_tags)} | qualified={stats['qualified']} | "
        f"regime_filtered={stats['regime_filtered']} | low_score={stats['low_score']} | "
        f"rca_blocked={stats['rca_blocked']} | insufficient_bars={stats['insufficient_bars']}"
    )

    open_count = int(conn.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN'").fetchone()[0])
    active_open_syms = {
        r[0] for r in conn.execute("SELECT symbol FROM trades WHERE status = 'OPEN'").fetchall()
    }

    qualified_candidates.sort(key=lambda pair: pair[0].score, reverse=True)
    for cand, rca_warnings in qualified_candidates:
        if open_count >= MAX_OPEN_POSITIONS or cand.symbol in active_open_syms:
            break

        if test_mode:
            cur = conn.execute(
                """
                INSERT INTO test_trades (
                    symbol, side, qty, entry_price, status,
                    setup_type, confidence, entry_context_json, created_at
                )
                VALUES (?, ?, ?, ?, 'TEST_PICK', ?, ?, ?, ?)
                """,
                (
                    cand.symbol,
                    cand.side,
                    cand.qty,
                    cand.price,
                    cand.setup_type,
                    cand.score,
                    json.dumps(cand.metrics, separators=(",", ":")),
                    now_ist.isoformat(),
                ),
            )
            test_id = int(cur.lastrowid)
            conn.commit()
            print(
                f"[NSE TEST DB] TEST#{test_id} {cand.symbol} {cand.side} qty={cand.qty} @ ₹{cand.price:.2f} "
                f"(score={cand.score}, setup={cand.setup_type}, {cand.volume_tag})"
            )
            continue

        cur = conn.execute(
            """
            INSERT INTO trades (
                symbol, side, qty, entry_price, status,
                setup_type, confidence, entry_context_json, opened_at
            )
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)
            """,
            (
                cand.symbol,
                cand.side,
                cand.qty,
                cand.price,
                cand.setup_type,
                cand.score,
                json.dumps(cand.metrics, separators=(",", ":")),
                now_ist.isoformat(),
            ),
        )
        trade_id = int(cur.lastrowid)
        conn.commit()
        open_count += 1
        active_open_syms.add(cand.symbol)
        print(
            f"[NSE OPEN] #{trade_id} {cand.symbol} {cand.side} qty={cand.qty} @ ₹{cand.price:.2f} "
            f"(score={cand.score}, setup={cand.setup_type}, {cand.volume_tag})"
        )
        send_telegram_message(
            format_nse_open_alert(
                cand=cand,
                rca_warnings=rca_warnings,
                now_ist=now_ist,
                trade_id=trade_id,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="High-Volume NSE Intraday Stock Agent with Win-Lock")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--db-summary", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    conn = init_db(DB_PATH)
    try:
        if args.db_summary:
            print_db_summary(conn, _now_ist())
            return

        for i in range(max(1, args.cycles)):
            run_cycle(conn=conn, test_mode=args.test)
            if i < args.cycles - 1 and not args.test:
                pytime.sleep(args.sleep_seconds)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
