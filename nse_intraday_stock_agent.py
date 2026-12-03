from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import html
import json
import os
from pathlib import Path
import re
import sqlite3
import time as pytime
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import requests
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nse_intraday_trades.db"

NSE_TZ = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = time(9, 15)
NSE_NO_NEW_ENTRY_TIME = time(14, 45)
NSE_FORCE_CLOSE_TIME = time(15, 15)

GEMINI_MODEL = (os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()

# PSU exclusion list so AI discovery stays aligned with private-sector NSE stocks
PSU_BLOCKLIST = {
    "SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS",
    "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "COALINDIA.NS", "IOC.NS",
    "BPCL.NS", "HINDPETRO.NS", "GAIL.NS", "BEL.NS", "HAL.NS",
    "BHEL.NS", "SAIL.NS", "NMDC.NS", "IRCTC.NS", "IRFC.NS", "RVNL.NS",
}

STARTING_CAPITAL_INR = 100000.0
MAX_POSITION_PCT = 0.25
MAX_OPEN_POSITIONS = 3
NSE_MIN_ADX = 18.0
NSE_MIN_CONFIDENCE = 70.0
MIN_AI_CONFIDENCE = 75.0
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
    catalyst: str = ""
    metrics: dict = field(default_factory=dict)
    recent_bars: list[dict] = field(default_factory=list)
    ai_confidence: float | None = None
    ai_reason: str | None = None


class DiscoveredStock(BaseModel):
    symbol: str = Field(description="Exact Yahoo Finance NSE ticker ending in .NS, e.g. LUPIN.NS")
    catalyst: str = Field(description="Short reason why this stock is trending or seeing high volume today.")


class AiTrendingDiscoveryResponse(BaseModel):
    stocks: list[DiscoveredStock] = Field(default_factory=list)


class NseStockAiAssessment(BaseModel):
    action: Literal["ENTER", "HOLD"] = Field(
        description="ENTER only when NSE trend, catalyst/volume, and VWAP/EMA structure align cleanly; otherwise HOLD."
    )
    confidence: float = Field(
        ge=0.0,
        le=100.0,
        description="0-100 setup quality score based on trend alignment, catalyst strength, and low chop risk.",
    )
    risk_flag: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="HIGH if overextended, choppy, or weak follow-through."
    )
    reason: str = Field(
        description="Concise 1-sentence explanation grounded strictly in the provided metrics, bars, and catalyst."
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
    payload = {
        "chat_id": chat_id,
        "text": safe_text,
        "parse_mode": "HTML",
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if not resp.ok:
            print(f"[TELEGRAM WARN] HTTP {resp.status_code}: {resp.text[:200]}")
            return False
        data = resp.json()
        if not data.get("ok"):
            print(f"[TELEGRAM WARN] API error: {data}")
            return False
        return True
    except Exception as exc:
        print(f"[TELEGRAM WARN] Failed to send alert ({type(exc).__name__}): {exc}")
        return False


def format_nse_open_alert(
    cand: StockCandidate,
    rca_warnings: list[str],
    now_ist: datetime,
) -> str:
    esc = html.escape
    rca_block = (
        "\n".join(f"• {esc(w)}" for w in rca_warnings[:3])
        if rca_warnings
        else "• None active today"
    )
    return (
        f"<b>NSE INTRADAY OPEN</b> ({esc(now_ist.strftime('%H:%M IST'))})\n"
        f"<b>Stock:</b> <code>{esc(cand.symbol)}</code> ({esc(cand.side)}) | "
        f"Qty: <code>{cand.qty}</code> @ ₹<code>{cand.price:.2f}</code>\n"
        f"<b>Setup:</b> <code>{esc(cand.setup_type)}</code> | Tech: <code>{cand.score:.1f}</code> | "
        f"AI Conf: <b>{float(cand.ai_confidence or 0.0):.1f}%</b>\n"
        f"<b>AI Catalyst:</b> {esc(cand.catalyst or 'N/A')}\n"
        f"<b>AI Reason:</b> {esc(cand.ai_reason or 'N/A')}\n"
        f"<b>RCA Warnings:</b>\n{rca_block}"
    )


def format_nse_close_alert(
    trade_id: int,
    symbol: str,
    side: str,
    pnl: float,
    pnl_pct: float,
    exit_reason: str,
    ai_confidence: float | None,
    catalyst: str,
    rca_code: str | None,
    rca_summary: str | None,
    active_rca_warnings: list[str],
    now_ist: datetime,
) -> str:
    esc = html.escape
    outcome = "PROFIT" if pnl >= 0 else "LOSS"
    ai_str = f"{float(ai_confidence):.1f}%" if ai_confidence is not None else "N/A"
    lines = [
        f"<b>NSE INTRADAY CLOSE [{outcome}]</b> ({esc(now_ist.strftime('%H:%M IST'))})",
        f"<b>Trade #{trade_id}:</b> <code>{esc(symbol)}</code> ({esc(side)}) | "
        f"Reason: <code>{esc(exit_reason)}</code>",
        f"<b>PnL:</b> ₹<code>{pnl:+.2f}</code> (<code>{pnl_pct:+.2f}%</code>) | "
        f"AI Conf: <code>{ai_str}</code>",
        f"<b>AI Catalyst:</b> {esc(catalyst or 'N/A')}",
    ]
    if rca_code:
        lines.append(f"<b>RCA Recorded:</b> <code>{esc(rca_code)}</code> — {esc(rca_summary or '')}")
    if active_rca_warnings:
        warn_text = "\n".join(f"• {esc(w)}" for w in active_rca_warnings[:3])
        lines.append(f"<b>Active RCA Warnings:</b>\n{warn_text}")
    return "\n".join(lines)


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


def get_today_rca_warnings(conn: sqlite3.Connection, now_ist: datetime, limit: int = 5) -> list[str]:
    today_str = now_ist.strftime("%Y-%m-%d")
    rows = conn.execute(
        """
        SELECT symbol, rca_code, rca_summary, avoid_until
        FROM nse_rca_lessons
        WHERE session_date = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (today_str, limit),
    ).fetchall()
    return [f"[{r['rca_code']}] {r['rca_summary']}" for r in rows]


def _extract_json_block(text: str) -> str:
    cleaned = (text or "").strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1)
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        return cleaned[brace_start : brace_end + 1]
    return cleaned


def discover_trending_nse_stocks_with_ai(
    now_ist: datetime,
    max_stocks: int = 12,
) -> dict[str, str]:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("[AI DISCOVERY SKIP] GEMINI_API_KEY missing; cannot discover trending stocks.")
        return {}

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        print(f"[AI DISCOVERY SKIP] GenAI SDK unavailable: {exc}")
        return {}

    date_str = now_ist.strftime("%Y-%m-%d")
    time_str = now_ist.strftime("%H:%M IST")

    prompt = (
        f"Search live Indian stock market data for NSE India top gainers, volume buzzers, "
        f"and intraday breakout stocks on {date_str} around {time_str}. "
        f"Identify up to {max_stocks} liquid private-sector NSE stocks (exclude PSU / government-owned companies like SBI, NTPC, ONGC, HAL, BEL, Coal India, IRCTC, RVNL) "
        f"showing strong intraday upward momentum, volume spurts, or positive news catalysts today. "
        f"Return ONLY raw JSON in this exact format with no extra commentary:\n"
        f'{{"stocks": [{{"symbol": "TICKER.NS", "catalyst": "short reason"}}]}}'
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
            ),
        )
        raw_text = (getattr(response, "text", "") or "").strip()
        if not raw_text:
            print("[AI DISCOVERY] Empty response from Gemini Search grounding.")
            return {}

        parsed = AiTrendingDiscoveryResponse.model_validate_json(_extract_json_block(raw_text))
        discovered: dict[str, str] = {}
        for item in parsed.stocks:
            sym = item.symbol.strip().upper()
            if not sym:
                continue
            if not sym.endswith(".NS"):
                sym = f"{sym}.NS"
            if sym in PSU_BLOCKLIST:
                continue
            discovered[sym] = item.catalyst.strip() or "AI live search trending mover"

        print(f"[AI DISCOVERY] Found {len(discovered)} trending NSE stocks: {list(discovered.keys())}")
        return discovered

    except Exception as exc:
        print(f"[AI DISCOVERY ERROR] {type(exc).__name__}: {exc}")
        return {}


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


def select_and_score_candidate_with_ai(
    candidate: StockCandidate,
    rca_warnings: list[str],
    now_ist: datetime,
    min_confidence: float = MIN_AI_CONFIDENCE,
) -> tuple[bool, float, str]:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return False, 0.0, "GEMINI_API_KEY missing; fail-closed HOLD"

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        return False, 0.0, f"GenAI SDK unavailable ({exc}); fail-closed HOLD"

    prompt = (
        "You are a strict NSE intraday stock selector. "
        "Evaluate only the provided JSON metrics, live catalyst, recent 5m bars, and today's RCA failure lessons. "
        "Penalize overextended candles, choppy pullbacks, or patterns matching recent RCA failures. "
        "Set action='ENTER' only for high-conviction intraday trend continuation."
    )
    payload = json.dumps(
        {
            "symbol": candidate.symbol,
            "side": candidate.side,
            "setup_type": candidate.setup_type,
            "catalyst": candidate.catalyst,
            "tech_score": candidate.score,
            "timestamp_ist": now_ist.isoformat(),
            "metrics": candidate.metrics,
            "today_rca_lessons": rca_warnings[:3],
            "recent_5m_bars": candidate.recent_bars[-8:],
        },
        separators=(",", ":"),
    )

    try:
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, payload],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NseStockAiAssessment,
                thinking_config=types.ThinkingConfig(thinking_level="low"),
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
        return False, 0.0, f"AI_ERROR_FAIL_CLOSED ({type(exc).__name__}): {exc}"


def evaluate_nse_stock_setup(
    conn: sqlite3.Connection,
    symbol: str,
    catalyst: str,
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

    vol = df["Volume"].fillna(0.0)
    rvol = float(vol.iloc[-3:].mean()) / max(float(vol.iloc[-53:-3].replace(0, np.nan).mean() or 1.0), 1.0)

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
            score += 25.0
            setup_type = "EMA_TREND"
        if spot > vwap and float(prev["Close"]) >= float(prev["vwap"]):
            score += 20.0
            setup_type = "VWAP_HOLD"
        if spot > float(recent["High"].max()):
            score += 22.0
            setup_type = "BREAKOUT_1H"
        if 52.0 <= rsi <= 74.0:
            score += 13.0
        if adx >= 23.0:
            score += 10.0
        if rvol >= 1.3:
            score += 10.0
        if spot > session_open:
            score += 5.0
    else:
        if ema9 < ema21 and ema9 < float(prev["ema9"]):
            score += 25.0
            setup_type = "EMA_TREND"
        if spot < vwap and float(prev["Close"]) <= float(prev["vwap"]):
            score += 20.0
            setup_type = "VWAP_REJECT"
        if spot < float(recent["Low"].min()):
            score += 22.0
            setup_type = "BREAKDOWN_1H"
        if 26.0 <= rsi <= 48.0:
            score += 13.0
        if adx >= 23.0:
            score += 10.0
        if rvol >= 1.3:
            score += 10.0
        if spot < session_open:
            score += 5.0

    score = min(100.0, score)
    if score < NSE_MIN_CONFIDENCE:
        stats["low_tech_score"] += 1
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
        "catalyst": catalyst,
    }
    recent_bars = [
        {
            "o": round(float(r["Open"]), 2),
            "h": round(float(r["High"]), 2),
            "l": round(float(r["Low"]), 2),
            "c": round(float(r["Close"]), 2),
            "v": int(r["Volume"] or 0),
        }
        for _, r in ind.tail(8).iterrows()
    ]

    return (
        StockCandidate(
            symbol=symbol,
            side=side,
            price=round(spot, 2),
            qty=qty,
            score=round(score, 1),
            setup_type=setup_type,
            catalyst=catalyst,
            metrics=metrics,
            recent_bars=recent_bars,
        ),
        rca_warnings,
    )


def manage_open_positions(
    conn: sqlite3.Connection,
    latest_prices: dict[str, tuple[float, dict]],
    now_ist: datetime,
    test_mode: bool = False,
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
            ctx: dict = dict(cur_metrics)
            if trade.get("entry_context_json"):
                try:
                    ctx = {**json.loads(trade["entry_context_json"]), **cur_metrics}
                except json.JSONDecodeError:
                    pass
            catalyst = str(ctx.get("catalyst") or "AI-discovered intraday setup")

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
            print(f"[NSE CLOSE] #{trade['id']} {sym} {side} pnl={pnl_pct:+.2f}% ({exit_reason})")

            rca_code: str | None = None
            rca_summary: str | None = None
            if realized_pnl < 0:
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
                        ai_confidence=trade.get("ai_confidence"),
                        catalyst=catalyst,
                        rca_code=rca_code,
                        rca_summary=rca_summary,
                        active_rca_warnings=active_warnings,
                        now_ist=now_ist,
                    )
                )


def run_cycle(
    conn: sqlite3.Connection,
    now_dt: datetime | None = None,
    test_mode: bool = False,
) -> None:
    now_ist = _now_ist(now_dt)
    if not test_mode and (now_ist.time() < NSE_OPEN_TIME or now_ist.time() > time(15, 30)):
        print(f"[NSE SKIP] Outside NSE cash window ({now_ist.strftime('%H:%M')} IST)")
        return

    open_rows = conn.execute("SELECT symbol FROM trades WHERE status = 'OPEN'").fetchall()
    open_syms = [r[0] for r in open_rows]

    ai_catalysts = discover_trending_nse_stocks_with_ai(now_ist=now_ist, max_stocks=12)
    all_symbols = sorted(set(ai_catalysts.keys()) | set(open_syms))
    if not all_symbols:
        return

    raw = yf.download(
        tickers=all_symbols,
        period="5d",
        interval="5m",
        group_by="ticker",
        progress=False,
        auto_adjust=False,
        threads=True,
    )
    if raw is None or raw.empty:
        print("[WARN] Empty 5m candle data returned from yfinance for AI-discovered symbols.")
        return

    frames_by_symbol: dict[str, pd.DataFrame] = {}
    latest_prices: dict[str, tuple[float, dict]] = {}

    for sym in all_symbols:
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
        except Exception:
            continue

    manage_open_positions(conn=conn, latest_prices=latest_prices, now_ist=now_ist, test_mode=test_mode)

    if now_ist.time() >= NSE_NO_NEW_ENTRY_TIME and not test_mode:
        print(f"[NSE SKIP ENTRY] Past entry cutoff ({now_ist.strftime('%H:%M')} IST)")
        return

    stats = {
        "qualified": 0,
        "regime_filtered": 0,
        "low_tech_score": 0,
        "rca_blocked": 0,
        "insufficient_bars": 0,
    }
    qualified_candidates: list[tuple[StockCandidate, list[str]]] = []

    for sym, catalyst in ai_catalysts.items():
        df = frames_by_symbol.get(sym)
        cand, rca_warnings = evaluate_nse_stock_setup(
            conn=conn,
            symbol=sym,
            catalyst=catalyst,
            df=df,
            now_ist=now_ist,
            stats=stats,
            allow_short=False,
        )
        if cand is not None:
            qualified_candidates.append((cand, rca_warnings))

    print(
        f"[NSE SCAN SUMMARY] ai_discovered={len(ai_catalysts)} | qualified={stats['qualified']} | "
        f"regime_filtered={stats['regime_filtered']} | low_tech_score={stats['low_tech_score']} | "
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

        ai_ok, ai_conf, ai_reason = select_and_score_candidate_with_ai(
            candidate=cand,
            rca_warnings=rca_warnings,
            now_ist=now_ist,
        )
        if not ai_ok:
            print(f"[NSE AI SKIP] {cand.symbol} ai_conf={ai_conf:.1f} -> {ai_reason}")
            continue

        cand.ai_confidence = ai_conf
        cand.ai_reason = ai_reason

        if test_mode:
            print(
                f"[NSE TEST SIGNAL] {cand.symbol} {cand.side} qty={cand.qty} @ {cand.price} "
                f"(tech={cand.score}, ai_conf={ai_conf:.1f}, setup={cand.setup_type}, "
                f"catalyst={cand.catalyst!r}) - {ai_reason}"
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
        active_open_syms.add(cand.symbol)
        print(
            f"[NSE OPEN] {cand.symbol} {cand.side} qty={cand.qty} @ {cand.price} "
            f"(tech={cand.score}, ai_conf={ai_conf:.1f}, setup={cand.setup_type}, "
            f"catalyst={cand.catalyst!r})"
        )
        send_telegram_message(format_nse_open_alert(cand=cand, rca_warnings=rca_warnings, now_ist=now_ist))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Discovered NSE Intraday Stock Agent")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    conn = init_db(DB_PATH)
    try:
        for i in range(max(1, args.cycles)):
            run_cycle(conn=conn, test_mode=args.test)
            if i < args.cycles - 1 and not args.test:
                pytime.sleep(args.sleep_seconds)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
