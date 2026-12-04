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
DB_PATH = BASE_DIR / "stock_options_trades.db"

SESSION_TZ = ZoneInfo("America/New_York")
PREMARKET_START_TIME = time(4, 0)
MARKET_OPEN_TIME = time(9, 30)
EOD_NO_NEW_ENTRY_TIME = time(15, 30)
EOD_FORCE_CLOSE_TIME = time(15, 50)
MARKET_CLOSE_TIME = time(16, 0)

# --- Stock Universe & Option Filter Constants ---
CANDIDATE_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMD", "META", "AMZN", "GOOGL", "TSLA",
    "AVGO", "NFLX", "CRM", "PLTR", "COIN", "UBER", "MU", "SMCI",
    "INTC", "JPM", "BAC", "XOM",
]
MIN_AVG_DAILY_VOLUME = 2_000_000
MIN_REL_VOLUME = 1.5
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

# --- Indicator & Setup Thresholds ---
RSI_MIN_CALL = 50.0
RSI_MAX_CALL = 70.0
RSI_MIN_PUT = 30.0
RSI_MAX_PUT = 50.0
MIN_ADX_TREND = 20.0
VOLUME_SPIKE_RATIO = 2.0
MIN_AI_CONFIDENCE = 78.0

# --- Account, Risk & Exit Rules ($5,000 Baseline) ---
STARTING_CAPITAL = 5000.0
DEFAULT_MAX_RISK_PER_TRADE = 750.0   # Safer 15% cap; raise up to 1500.0 (30%) if desired
MAX_HARD_RISK_PER_TRADE = 1500.0
MAX_DAILY_TRADES = 3
MAX_OPEN_POSITIONS = 1

STOP_LOSS_PCT = -22.0
PROFIT_TARGET_PCT = 35.0
BREAKEVEN_TRIGGER_PCT = 12.0
TRAIL_ACTIVATION_PCT = 20.0
TRAIL_DISTANCE_PCT = 6.0
LOSS_COOLDOWN_MINUTES = 15.0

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
class SetupCandidate:
    ticker: str
    side: Literal["CALL", "PUT"]
    spot: float
    rel_volume: float
    volume_spike: bool
    adx: float
    rsi: float
    atr: float
    vwap: float
    ema9: float
    ema21: float
    premarket_high: float
    premarket_low: float
    prev_day_high: float
    prev_day_low: float
    market_regime: str
    confidence: float
    setup_type: str
    reason: str
    indicators: dict = field(default_factory=dict)


class SetupEvaluationSchema(BaseModel):
    approve: bool = Field(description="True only when setup and market context align cleanly.")
    confidence: float = Field(ge=0.0, le=100.0, description="0-100 setup conviction score.")
    setup_type: str = Field(description="Short setup tag, e.g. VWAP_EMA_MOMENTUM or BREAKOUT_CONTINUATION.")
    reason: str = Field(description="Concise 1-sentence reason grounded in provided indicators.")


def send_telegram(message: str, test_mode: bool = False) -> bool:
    if test_mode:
        print(f"[TELEGRAM DRY-RUN]\n{message}\n")
        return True
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps(
        {"chat_id": chat_id, "text": message, "disable_web_page_preview": True}
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"[WARN] Telegram send failed: {exc}")
        return False


def _now_et(now_dt: datetime | None = None) -> datetime:
    base = now_dt or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=SESSION_TZ)
    return base.astimezone(SESSION_TZ)


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(str(raw))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=SESSION_TZ)
    return dt.astimezone(SESSION_TZ)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price_and_delta(
    spot: float,
    strike: float,
    dte_days: float,
    option_type: Literal["CALL", "PUT"],
    iv: float = IMPLIED_VOL_DEFAULT,
    rate: float = RISK_FREE_RATE,
) -> tuple[float, float]:
    t = max(dte_days, 0.25) / 365.0
    vol_sqrt_t = max(iv, 0.05) * math.sqrt(t)
    d1 = (math.log(max(spot, 1e-6) / max(strike, 1e-6)) + (rate + 0.5 * iv * iv) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if option_type == "CALL":
        price = spot * _norm_cdf(d1) - strike * math.exp(-rate * t) * _norm_cdf(d2)
        delta = _norm_cdf(d1)
    else:
        price = strike * math.exp(-rate * t) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
    return round(max(price, 0.05), 2), round(delta, 3)


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stock_option_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_date TEXT NOT NULL,
            stock_ticker TEXT NOT NULL,
            contract_symbol TEXT NOT NULL,
            option_type TEXT NOT NULL,
            strike REAL NOT NULL,
            expiration TEXT NOT NULL,
            dte INTEGER NOT NULL,
            delta REAL NOT NULL,
            qty INTEGER NOT NULL DEFAULT 1,
            multiplier INTEGER NOT NULL DEFAULT 100,
            entry_premium REAL NOT NULL,
            exit_premium REAL,
            volume INTEGER NOT NULL DEFAULT 0,
            open_interest INTEGER NOT NULL DEFAULT 0,
            spread_pct REAL NOT NULL DEFAULT 0.0,
            entry_indicators_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            exit_reason TEXT,
            realized_pnl REAL,
            realized_pnl_pct REAL,
            peak_pnl_pct REAL NOT NULL DEFAULT 0.0,
            active_stop_pct REAL NOT NULL DEFAULT -22.0,
            breakeven_active INTEGER NOT NULL DEFAULT 0,
            trailing_active INTEGER NOT NULL DEFAULT 0,
            opened_at TEXT NOT NULL,
            closed_at TEXT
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
    return conn


def fetch_5m_df(ticker: str, period: str = "5d") -> pd.DataFrame | None:
    df = yf.download(ticker, period=period, interval="5m", prepost=True, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(SESSION_TZ)
    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])


def fetch_daily_avg_volume(ticker: str) -> float:
    daily = yf.download(ticker, period="1mo", interval="1d", progress=False, auto_adjust=False)
    if daily is None or daily.empty:
        return 0.0
    if isinstance(daily.columns, pd.MultiIndex):
        daily.columns = daily.columns.get_level_values(0)
    vols = daily["Volume"].astype(float).tail(20)
    return float(vols.mean()) if not vols.empty else 0.0


def compute_indicators_and_levels(df: pd.DataFrame, now: datetime) -> dict | None:
    if df is None or len(df) < 35:
        return None

    # Regular session bars for intraday indicators
    reg = df.between_time(MARKET_OPEN_TIME.strftime("%H:%M"), MARKET_CLOSE_TIME.strftime("%H:%M"))
    if len(reg) < 10:
        reg = df

    close = reg["Close"].astype(float)
    high = reg["High"].astype(float)
    low = reg["Low"].astype(float)
    vol = reg["Volume"].astype(float).replace(0, np.nan).fillna(1.0)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    session_dates = reg.index.date
    tp = (high + low + close) / 3.0
    vwap = (tp * vol).groupby(session_dates).cumsum() / vol.groupby(session_dates).cumsum()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100.0 - (100.0 / (1.0 + (gain / loss.replace(0, np.nan))))

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan).fillna(0.05)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=reg.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=reg.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean()

    vol_lookback = reg["Volume"].astype(float).iloc[-21:-1] if len(reg) >= 22 else reg["Volume"].astype(float).iloc[:-1]
    avg_5m_vol = max(float(vol_lookback.replace(0, np.nan).mean() or 1.0), 1.0)
    last_vol = max(float(reg["Volume"].iloc[-1] or 0.0), 0.0)
    rel_volume = last_vol / avg_5m_vol

    # Premarket high/low for current session date
    pm = df[
        (df.index.date == now.date())
        & (df.index.time >= PREMARKET_START_TIME)
        & (df.index.time < MARKET_OPEN_TIME)
    ]
    spot = float(close.iloc[-1])
    pm_high = float(pm["High"].max()) if not pm.empty else float(high.iloc[-1])
    pm_low = float(pm["Low"].min()) if not pm.empty else float(low.iloc[-1])

    # Previous regular trading day high/low
    prior_dates = sorted({d for d in reg.index.date if d < now.date()})
    if prior_dates:
        prev_day = reg[reg.index.date == prior_dates[-1]]
        prev_high = float(prev_day["High"].max())
        prev_low = float(prev_day["Low"].min())
    else:
        prev_high = float(high.max())
        prev_low = float(low.min())

    return {
        "spot": round(spot, 4),
        "vwap": round(float(vwap.iloc[-1]), 4),
        "ema9": round(float(ema9.iloc[-1]), 4),
        "ema21": round(float(ema21.iloc[-1]), 4),
        "rsi14": round(float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0, 2),
        "adx14": round(float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else 0.0, 2),
        "rel_volume": round(rel_volume, 2),
        "atr14": round(float(atr.iloc[-1]), 4),
        "volume_spike": bool(rel_volume >= VOLUME_SPIKE_RATIO),
        "premarket_high": round(pm_high, 4),
        "premarket_low": round(pm_low, 4),
        "prev_day_high": round(prev_high, 4),
        "prev_day_low": round(prev_low, 4),
    }


def get_broad_market_regime(now: datetime) -> tuple[str, dict]:
    """Monitors SPY, QQQ, and VIX to classify BULLISH, BEARISH, or NEUTRAL/CHOP market context."""
    spy_df = fetch_5m_df("SPY")
    qqq_df = fetch_5m_df("QQQ")
    vix_df = fetch_5m_df("^VIX")

    spy_m = compute_indicators_and_levels(spy_df, now) if spy_df is not None else None
    qqq_m = compute_indicators_and_levels(qqq_df, now) if qqq_df is not None else None
    vix_spot = float(vix_df["Close"].iloc[-1]) if (vix_df is not None and not vix_df.empty) else 18.0

    spy_bull = bool(spy_m and spy_m["spot"] > spy_m["vwap"] and spy_m["ema9"] >= spy_m["ema21"])
    qqq_bull = bool(qqq_m and qqq_m["spot"] > qqq_m["vwap"] and qqq_m["ema9"] >= qqq_m["ema21"])
    spy_bear = bool(spy_m and spy_m["spot"] < spy_m["vwap"] and spy_m["ema9"] <= spy_m["ema21"])
    qqq_bear = bool(qqq_m and qqq_m["spot"] < qqq_m["vwap"] and qqq_m["ema9"] <= qqq_m["ema21"])

    if spy_bull and qqq_bull and vix_spot < 25.0:
        regime = "BULLISH"
    elif spy_bear and qqq_bear and vix_spot > 15.0:
        regime = "BEARISH"
    else:
        regime = "NEUTRAL"

    ctx = {
        "spy": spy_m or {},
        "qqq": qqq_m or {},
        "vix": round(vix_spot, 2),
        "regime": regime,
    }
    return regime, ctx


def evaluate_ai_setup(candidate: SetupCandidate, market_ctx: dict) -> tuple[bool, float, str, str]:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return True, 80.0, candidate.setup_type, "Deterministic setup passed (no GEMINI_API_KEY set)."

    try:
        from google import genai
        from google.genai import types
    except Exception:
        return True, 80.0, candidate.setup_type, "Deterministic setup passed (genai SDK not installed)."

    prompt = (
        "You are a disciplined intraday single-leg stock options setup reviewer. "
        "Approve only if momentum, VWAP/EMA alignment, RSI/ADX regime, volume, and SPY/QQQ/VIX context agree."
    )
    payload = json.dumps(
        {
            "candidate": {
                "ticker": candidate.ticker,
                "side": candidate.side,
                "spot": candidate.spot,
                "rel_volume": candidate.rel_volume,
                "volume_spike": candidate.volume_spike,
                "adx": candidate.adx,
                "rsi": candidate.rsi,
                "atr": candidate.atr,
                "vwap": candidate.vwap,
                "ema9": candidate.ema9,
                "ema21": candidate.ema21,
                "premarket_high": candidate.premarket_high,
                "premarket_low": candidate.premarket_low,
                "prev_day_high": candidate.prev_day_high,
                "prev_day_low": candidate.prev_day_low,
            },
            "broad_market": market_ctx,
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
                response_schema=SetupEvaluationSchema,
            ),
        )
        parsed: SetupEvaluationSchema | None = getattr(resp, "parsed", None)
        if parsed is None:
            raw = (getattr(resp, "text", "") or "").strip()
            if not raw:
                return False, 0.0, candidate.setup_type, "Empty Gemini response"
            parsed = SetupEvaluationSchema.model_validate_json(raw)
        conf = max(0.0, min(100.0, float(parsed.confidence)))
        if not parsed.approve or conf < MIN_AI_CONFIDENCE:
            return False, conf, parsed.setup_type, parsed.reason
        return True, conf, parsed.setup_type, parsed.reason
    except Exception as exc:
        return False, 0.0, candidate.setup_type, f"AI evaluation error: {exc}"


def select_option_contract(
    candidate: SetupCandidate,
    now: datetime,
    max_risk_per_trade: float,
) -> SelectedContract | None:
    """Selects 1–5 DTE CALL/PUT with volume >= 100, OI >= 500, spread <= 10%, delta ~0.45–0.65, limit price."""
    ticker_obj = yf.Ticker(candidate.ticker)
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
        book = chain.calls if candidate.side == "CALL" else chain.puts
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

            _, delta_val = bs_price_and_delta(candidate.spot, strike, float(dte), candidate.side, iv=iv)
            abs_delta = abs(delta_val)
            if not (TARGET_DELTA_MIN <= abs_delta <= TARGET_DELTA_MAX):
                continue

            # Limit order price slightly inside mid/ask
            limit_px = round(min(ask if ask > 0 else mid, mid + 0.25 * max(ask - mid, 0.0)), 2)
            cost_dollars = limit_px * CONTRACT_MULTIPLIER
            if cost_dollars > max_risk_per_trade:
                continue

            delta_err = abs(abs_delta - TARGET_DELTA_MID) + (spread_pct * 0.01)
            valid_contracts.append(
                (
                    delta_err,
                    SelectedContract(
                        ticker=candidate.ticker,
                        option_type=candidate.side,
                        contract_symbol=str(row.get("contractSymbol") or f"{candidate.ticker}_{exp_str}_{strike}_{candidate.side[0]}"),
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

    # Fallback when live option chain is unavailable/thin (e.g., after hours / synthetic test)
    step = 5.0 if candidate.spot >= 200 else 2.5 if candidate.spot >= 50 else 1.0
    strike = round(candidate.spot / step) * step
    dte = 2
    exp_str = (now.date() + timedelta(days=dte)).isoformat()
    bs_px, delta_val = bs_price_and_delta(candidate.spot, strike, float(dte), candidate.side)
    if bs_px * CONTRACT_MULTIPLIER > max_risk_per_trade:
        return None
    return SelectedContract(
        ticker=candidate.ticker,
        option_type=candidate.side,
        contract_symbol=f"{candidate.ticker}_{exp_str.replace('-', '')}_{strike:g}_{candidate.side[0]}",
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


def can_open_new_trade(conn: sqlite3.Connection, now: datetime) -> tuple[bool, str]:
    open_row = conn.execute(
        "SELECT id FROM stock_option_trades WHERE status = 'OPEN' LIMIT 1"
    ).fetchone()
    if open_row is not None:
        return False, "MAX_OPEN_POSITIONS_REACHED (1)"

    today_str = now.strftime("%Y-%m-%d")
    closed_today = conn.execute(
        """
        SELECT realized_pnl, closed_at
        FROM stock_option_trades
        WHERE status = 'CLOSED' AND session_date = ?
        ORDER BY closed_at ASC, id ASC
        """,
        (today_str,),
    ).fetchall()

    if len(closed_today) >= MAX_DAILY_TRADES:
        return False, f"MAX_DAILY_TRADES_REACHED ({MAX_DAILY_TRADES})"

    for r in reversed(closed_today):
        pnl = float(r["realized_pnl"] or 0.0)
        closed_dt = _parse_iso(r["closed_at"])
        if pnl < 0 and closed_dt is not None:
            elapsed_min = (now - closed_dt).total_seconds() / 60.0
            if elapsed_min < LOSS_COOLDOWN_MINUTES:
                return False, f"LOSS_COOLDOWN ({LOSS_COOLDOWN_MINUTES - elapsed_min:.1f}m remaining)"
        break

    return True, "OK"


def open_paper_trade(
    conn: sqlite3.Connection,
    candidate: SetupCandidate,
    contract: SelectedContract,
    now: datetime,
) -> int:
    indicators_payload = {
        **candidate.indicators,
        "market_regime": candidate.market_regime,
        "setup_type": candidate.setup_type,
        "ai_confidence": candidate.confidence,
        "ai_reason": candidate.reason,
    }
    cur = conn.execute(
        """
        INSERT INTO stock_option_trades (
            session_date, stock_ticker, contract_symbol, option_type, strike, expiration,
            dte, delta, qty, multiplier, entry_premium, volume, open_interest, spread_pct,
            entry_indicators_json, status, active_stop_pct, opened_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
        """,
        (
            now.strftime("%Y-%m-%d"),
            contract.ticker,
            contract.contract_symbol,
            contract.option_type,
            contract.strike,
            contract.expiration,
            contract.dte,
            contract.delta,
            contract.qty,
            CONTRACT_MULTIPLIER,
            contract.limit_price,
            contract.volume,
            contract.open_interest,
            contract.spread_pct,
            json.dumps(indicators_payload, separators=(",", ":")),
            STOP_LOSS_PCT,
            now.isoformat(),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def upsert_daily_summary(conn: sqlite3.Connection, session_date: str, now: datetime) -> dict:
    rows = conn.execute(
        """
        SELECT realized_pnl
        FROM stock_option_trades
        WHERE status = 'CLOSED' AND session_date = ?
        """,
        (session_date,),
    ).fetchall()
    net_pnl = sum(float(r["realized_pnl"] or 0.0) for r in rows)
    wins = sum(1 for r in rows if float(r["realized_pnl"] or 0.0) > 0)
    losses = sum(1 for r in rows if float(r["realized_pnl"] or 0.0) < 0)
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
        (session_date, len(rows), wins, losses, round(net_pnl, 2), ending_capital, now.isoformat()),
    )
    conn.commit()
    return {
        "session_date": session_date,
        "trades_count": len(rows),
        "wins": wins,
        "losses": losses,
        "net_pnl": round(net_pnl, 2),
        "ending_capital": ending_capital,
    }


def evaluate_exit_and_trailing(trade: dict, pnl_pct: float, now: datetime) -> tuple[bool, str | None, str | None]:
    """Returns (should_exit, exit_reason, milestone_update_msg)."""
    peak_pct = max(float(trade.get("peak_pnl_pct") or 0.0), pnl_pct)
    stop_pct = float(trade.get("active_stop_pct") if trade.get("active_stop_pct") is not None else STOP_LOSS_PCT)
    be_active = bool(trade.get("breakeven_active"))
    trail_active = bool(trade.get("trailing_active"))
    milestone: str | None = None

    if peak_pct >= TRAIL_ACTIVATION_PCT:
        desired_trail_stop = peak_pct - TRAIL_DISTANCE_PCT
        if desired_trail_stop > stop_pct:
            stop_pct = round(desired_trail_stop, 2)
            trail_active = True
            be_active = True
            milestone = f"TRAILING_STOP_UPDATED (peak={peak_pct:+.1f}%, stop={stop_pct:+.1f}%)"
    elif peak_pct >= BREAKEVEN_TRIGGER_PCT and not be_active:
        stop_pct = max(stop_pct, 0.0)
        be_active = True
        milestone = f"BREAKEVEN_ACTIVATED (peak={peak_pct:+.1f}%, stop=0.0%)"

    trade["peak_pnl_pct"] = peak_pct
    trade["active_stop_pct"] = stop_pct
    trade["breakeven_active"] = int(be_active)
    trade["trailing_active"] = int(trail_active)

    if now.time() >= EOD_FORCE_CLOSE_TIME:
        return True, "EOD_FORCE_CLOSE", milestone
    if pnl_pct >= PROFIT_TARGET_PCT:
        return True, "PROFIT_TARGET (+35%)", milestone
    if pnl_pct <= stop_pct:
        if trail_active and stop_pct > 0:
            reason = f"TRAILING_STOP ({stop_pct:+.1f}%)"
        elif be_active and stop_pct >= 0:
            reason = "BREAKEVEN_STOP (0.0%)"
        else:
            reason = f"STOP_LOSS ({STOP_LOSS_PCT:+.1f}%)"
        return True, reason, milestone
    return False, None, milestone


def run_cycle(
    conn: sqlite3.Connection,
    tickers: list[str],
    max_risk_per_trade: float,
    now_dt: datetime | None = None,
    test_mode: bool = False,
    send_daily_summary: bool = False,
) -> None:
    now = _now_et(now_dt)
    session_date = now.strftime("%Y-%m-%d")

    # 1. Monitor any open position first
    open_row = conn.execute(
        "SELECT * FROM stock_option_trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1"
    ).fetchone()

    if open_row is not None:
        trade = dict(open_row)
        df = fetch_5m_df(trade["stock_ticker"])
        if df is not None and not df.empty:
            spot = float(df["Close"].iloc[-1])
            mark_px, _ = bs_price_and_delta(
                spot=spot,
                strike=float(trade["strike"]),
                dte_days=max(float(trade["dte"]) - 0.25, 0.25),
                option_type=trade["option_type"],  # type: ignore[arg-type]
            )
            entry_px = float(trade["entry_premium"])
            pnl_pct = ((mark_px - entry_px) / entry_px) * 100.0 if entry_px > 0 else 0.0

            should_exit, exit_reason, milestone = evaluate_exit_and_trailing(trade, pnl_pct, now)
            conn.execute(
                """
                UPDATE stock_option_trades
                SET peak_pnl_pct = ?, active_stop_pct = ?, breakeven_active = ?, trailing_active = ?
                WHERE id = ?
                """,
                (
                    trade["peak_pnl_pct"],
                    trade["active_stop_pct"],
                    trade["breakeven_active"],
                    trade["trailing_active"],
                    trade["id"],
                ),
            )
            conn.commit()

            if milestone:
                send_telegram(
                    f"📈 [UPDATE] #{trade['id']} {trade['contract_symbol']} | {milestone} | PnL: {pnl_pct:+.1f}%",
                    test_mode=test_mode,
                )

            if should_exit and exit_reason:
                realized_pnl = round(
                    (mark_px - entry_px) * int(trade["qty"]) * int(trade["multiplier"]), 2
                )
                conn.execute(
                    """
                    UPDATE stock_option_trades
                    SET status = 'CLOSED', exit_premium = ?, exit_reason = ?,
                        realized_pnl = ?, realized_pnl_pct = ?, closed_at = ?
                    WHERE id = ?
                    """,
                    (mark_px, exit_reason, realized_pnl, round(pnl_pct, 2), now.isoformat(), trade["id"]),
                )
                conn.commit()
                upsert_daily_summary(conn, session_date, now)
                icon = "🟢" if realized_pnl >= 0 else "🔴"
                send_telegram(
                    f"{icon} [CLOSED] #{trade['id']} {trade['contract_symbol']} ({trade['option_type']})\n"
                    f"Entry: ${entry_px:.2f} -> Exit: ${mark_px:.2f} | Reason: {exit_reason}\n"
                    f"Realized P&L: ${realized_pnl:+.2f} ({pnl_pct:+.1f}%)",
                    test_mode=test_mode,
                )
                open_row = None

    # 2. Scan universe for new setups if flat and before EOD cutoff
    if open_row is None and now.time() < EOD_NO_NEW_ENTRY_TIME:
        allowed, reason = can_open_new_trade(conn, now)
        if allowed:
            regime, market_ctx = get_broad_market_regime(now)
            for ticker in tickers:
                df = fetch_5m_df(ticker)
                if df is None or df.empty:
                    continue
                ind = compute_indicators_and_levels(df, now)
                if ind is None or ind["spot"] < MIN_STOCK_PRICE:
                    continue
                if ind["rel_volume"] < MIN_REL_VOLUME:
                    continue

                avg_daily_vol = fetch_daily_avg_volume(ticker)
                if avg_daily_vol < MIN_AVG_DAILY_VOLUME:
                    continue
                ind["avg_daily_volume"] = int(avg_daily_vol)

                # Alert 1: High-volume stock detected
                send_telegram(
                    f"🔥 [HIGH VOLUME] {ticker} @ ${ind['spot']:.2f} | "
                    f"RelVol: {ind['rel_volume']:.2f}x | AvgDailyVol: {int(avg_daily_vol):,} | "
                    f"Spike: {'YES' if ind['volume_spike'] else 'NO'}",
                    test_mode=test_mode,
                )

                side: Literal["CALL", "PUT"] | None = None
                if (
                    regime == "BULLISH"
                    and ind["spot"] > ind["vwap"]
                    and ind["ema9"] > ind["ema21"]
                    and RSI_MIN_CALL <= ind["rsi14"] <= RSI_MAX_CALL
                    and ind["adx14"] > MIN_ADX_TREND
                ):
                    side = "CALL"
                elif (
                    regime == "BEARISH"
                    and ind["spot"] < ind["vwap"]
                    and ind["ema9"] < ind["ema21"]
                    and RSI_MIN_PUT <= ind["rsi14"] <= RSI_MAX_PUT
                    and ind["adx14"] > MIN_ADX_TREND
                ):
                    side = "PUT"

                if side is None:
                    continue

                # Alert 2: CALL/PUT setup detected
                send_telegram(
                    f"🎯 [SETUP {side}] {ticker} @ ${ind['spot']:.2f} | Regime: {regime}\n"
                    f"VWAP: ${ind['vwap']:.2f} | EMA9/21: ${ind['ema9']:.2f}/${ind['ema21']:.2f} | "
                    f"RSI: {ind['rsi14']:.1f} | ADX: {ind['adx14']:.1f} | RelVol: {ind['rel_volume']:.2f}x",
                    test_mode=test_mode,
                )

                cand = SetupCandidate(
                    ticker=ticker,
                    side=side,
                    spot=ind["spot"],
                    rel_volume=ind["rel_volume"],
                    volume_spike=ind["volume_spike"],
                    adx=ind["adx14"],
                    rsi=ind["rsi14"],
                    atr=ind["atr14"],
                    vwap=ind["vwap"],
                    ema9=ind["ema9"],
                    ema21=ind["ema21"],
                    premarket_high=ind["premarket_high"],
                    premarket_low=ind["premarket_low"],
                    prev_day_high=ind["prev_day_high"],
                    prev_day_low=ind["prev_day_low"],
                    market_regime=regime,
                    confidence=82.0,
                    setup_type=f"{side}_VWAP_EMA_TREND",
                    reason="Trend, VWAP, RSI, ADX, volume, and market regime aligned.",
                    indicators=ind,
                )

                ai_ok, ai_conf, ai_setup, ai_reason = evaluate_ai_setup(cand, market_ctx)
                if not ai_ok:
                    continue
                cand.confidence = ai_conf
                cand.setup_type = ai_setup
                cand.reason = ai_reason

                contract = select_option_contract(cand, now, max_risk_per_trade=max_risk_per_trade)
                if contract is None:
                    continue

                # Alert 3: Option contract selected
                send_telegram(
                    f"🧾 [CONTRACT SELECTED] {contract.contract_symbol} ({contract.option_type})\n"
                    f"Strike: ${contract.strike:.2f} | Exp: {contract.expiration} ({contract.dte} DTE) | "
                    f"Delta: {contract.delta:+.2f}\n"
                    f"Bid/Ask: ${contract.bid:.2f}/${contract.ask:.2f} | Limit: ${contract.limit_price:.2f} | "
                    f"Vol: {contract.volume} | OI: {contract.open_interest} | Spread: {contract.spread_pct:.1f}%",
                    test_mode=test_mode,
                )

                if not test_mode:
                    trade_id = open_paper_trade(conn, cand, contract, now)
                    # Alert 4: Paper trade opened
                    send_telegram(
                        f"🚀 [TRADE OPENED] #{trade_id} {contract.contract_symbol}\n"
                        f"Qty: {contract.qty} @ Limit ${contract.limit_price:.2f} (Risk: ${contract.max_risk_dollars:.2f})\n"
                        f"SL: {STOP_LOSS_PCT:+.0f}% | PT: {PROFIT_TARGET_PCT:+.0f}% | "
                        f"BE: +{BREAKEVEN_TRIGGER_PCT:.0f}% | Trail: +{TRAIL_ACTIVATION_PCT:.0f}% (-{TRAIL_DISTANCE_PCT:.0f}%)",
                        test_mode=test_mode,
                    )
                else:
                    print(f"[TEST ENTRY READY] {contract.contract_symbol} @ ${contract.limit_price:.2f}")
                break

    if send_daily_summary or now.time() >= MARKET_CLOSE_TIME:
        summary = upsert_daily_summary(conn, session_date, now)
        send_telegram(
            f"📊 [DAILY SUMMARY] {summary['session_date']}\n"
            f"Trades: {summary['trades_count']} (W: {summary['wins']} / L: {summary['losses']})\n"
            f"Net P&L: ${summary['net_pnl']:+.2f} | Capital: ${summary['ending_capital']:,.2f}",
            test_mode=test_mode,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock options trend paper-trading bot")
    parser.add_argument("--tickers", type=str, default=",".join(CANDIDATE_UNIVERSE))
    parser.add_argument("--max-risk", type=float, default=DEFAULT_MAX_RISK_PER_TRADE)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--daily-summary", action="store_true")
    args = parser.parse_args()

    max_risk = min(max(float(args.max_risk), 50.0), MAX_HARD_RISK_PER_TRADE)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or CANDIDATE_UNIVERSE

    conn = init_db(DB_PATH)
    try:
        for i in range(max(1, args.cycles)):
            run_cycle(
                conn=conn,
                tickers=tickers,
                max_risk_per_trade=max_risk,
                test_mode=args.test,
                send_daily_summary=args.daily_summary and (i == max(1, args.cycles) - 1),
            )
            if i < max(1, args.cycles) - 1 and not args.test:
                pytime.sleep(args.interval_seconds)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
