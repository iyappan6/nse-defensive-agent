import datetime as dt
import html
import math
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    from nsepython import nse_optionchain_scalar, nsefetch, option_chain as nse_option_chain
    NSE_LIB_MODE = "nsepython"
except ImportError:
    try:
        from nsepythonserver import (  # type: ignore
            nse_optionchain_scalar,
            nsefetch,
            option_chain as nse_option_chain,
        )
        NSE_LIB_MODE = "nsepythonserver"
    except ImportError:
        nse_option_chain = None
        nse_optionchain_scalar = None
        nsefetch = None
        NSE_LIB_MODE = None


# ==========================================
# CONFIGURATION & RISK PARAMETERS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "nifty_trades.db"

CAPITAL_INR = 200_000.0
RISK_PER_TRADE_PCT = 0.015          # 1.5% max risk per trade
MAX_DAILY_LOSS_PCT = 0.030          # 3.0% hard daily loss cap
NIFTY_LOT_SIZE = 65                 # Update whenever NSE revises lot size
MIN_TRADE_SCORE = 72                # Minimum score (0-100) to trigger trade signal
ATR_EXTENSION_CAP = 1.75            # Max ATR multiple distance from VWAP

COOLDOWN_MINUTES_AFTER_SL = 30      # Mandatory cooldown after a stop-loss exit
TIME_STOP_MINUTES = 20              # Exit stagnant open trades after 20 minutes
EOD_SQUAREOFF_TIME = dt.time(15, 15)  # 3:15 PM IST mandatory intraday square-off
EST_OPTION_DELTA = 0.60             # Approximate Delta for 1-strike ITM options
EST_OPTION_BUY_RATE = 150.0         # Fallback per-share/unit buy rate (INR)


@dataclass
class OptionChainContext:
    pcr: Optional[float] = None
    max_call_oi_strike: Optional[int] = None
    max_put_oi_strike: Optional[int] = None
    atm_iv: Optional[float] = None
    source: str = "fallback"


@dataclass
class TradeRecommendation:
    timestamp: str
    spot: float
    vix: float
    regime: str                 # TRENDING_BULL, TRENDING_BEAR, CHOPPY_RANGE
    action: str                 # BUY_CE, BUY_PE, IRON_CONDOR, NO_TRADE
    strategy: str
    strike: Optional[int]
    score: int
    max_score: int = 100
    entry_note: str = ""
    sl_index_level: Optional[float] = None
    target_index_level: Optional[float] = None
    est_option_sl_pts: Optional[float] = None
    est_buy_rate: float = EST_OPTION_BUY_RATE
    max_risk_inr: float = 0.0
    suggested_lots: int = 0
    blocked_by: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ==========================================
# 0. SQLITE STORE, LOSS CAP & SL COOLDOWN
# ==========================================
def _ensure_trades_rate_columns(conn: sqlite3.Connection) -> None:
    """Ensure buy_rate and close_rate columns exist on trades table."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    if "buy_rate" not in cols:
        conn.execute("ALTER TABLE trades ADD COLUMN buy_rate REAL DEFAULT 0.0")
    if "close_rate" not in cols:
        conn.execute("ALTER TABLE trades ADD COLUMN close_rate REAL")


def init_db(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluated_at TEXT NOT NULL,
                trading_date TEXT NOT NULL,
                spot REAL NOT NULL,
                vix REAL NOT NULL,
                regime TEXT NOT NULL,
                action TEXT NOT NULL,
                strategy TEXT NOT NULL,
                strike INTEGER,
                score INTEGER NOT NULL,
                suggested_lots INTEGER NOT NULL,
                max_risk_inr REAL NOT NULL,
                blocked_by TEXT,
                entry_note TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                opened_at TEXT NOT NULL,
                closed_at TEXT,
                status TEXT NOT NULL DEFAULT 'OPEN',
                exit_reason TEXT,
                action TEXT NOT NULL,
                strategy TEXT NOT NULL,
                strike INTEGER,
                lots INTEGER NOT NULL,
                entry_spot REAL NOT NULL,
                exit_spot REAL,
                buy_rate REAL DEFAULT 0.0,
                close_rate REAL,
                sl_index_level REAL,
                target_index_level REAL,
                pnl_inr REAL DEFAULT 0.0
            )
            """
        )
        _ensure_trades_rate_columns(conn)
        conn.commit()


def _parse_ist_timestamp(ts_str: str) -> Optional[dt.datetime]:
    if not ts_str:
        return None
    try:
        parsed = pd.Timestamp(ts_str)
        if parsed.tzinfo is None:
            return parsed.tz_localize("Asia/Kolkata").to_pydatetime()
        return parsed.tz_convert("Asia/Kolkata").to_pydatetime()
    except Exception:
        return None


def check_daily_cap_and_sl_cooldown(
    now_ist: dt.datetime,
    db_path: Path = DB_PATH,
    cooldown_minutes: int = COOLDOWN_MINUTES_AFTER_SL,
    max_daily_loss_inr: float = CAPITAL_INR * MAX_DAILY_LOSS_PCT,
) -> Optional[str]:
    """Daily trade cap removed; enforces daily loss cap and post-SL cooldown."""
    init_db(db_path)
    trade_date = now_ist.strftime("%Y-%m-%d")

    with sqlite3.connect(db_path) as conn:
        realized_pnl = conn.execute(
            "SELECT COALESCE(SUM(pnl_inr), 0.0) FROM trades WHERE trade_date = ? AND status = 'CLOSED'",
            (trade_date,),
        ).fetchone()[0]
        if realized_pnl <= -abs(max_daily_loss_inr):
            return f"Daily loss cap hit (Realized P&L: ₹{realized_pnl:,.0f} <= -₹{max_daily_loss_inr:,.0f})."

        last_sl_row = conn.execute(
            """
            SELECT closed_at FROM trades
            WHERE trade_date = ? AND status = 'CLOSED' AND exit_reason = 'SL' AND closed_at IS NOT NULL
            ORDER BY id DESC LIMIT 1
            """,
            (trade_date,),
        ).fetchone()

    if last_sl_row and last_sl_row[0]:
        sl_dt = _parse_ist_timestamp(last_sl_row[0])
        if sl_dt is not None:
            elapsed_mins = (now_ist - sl_dt).total_seconds() / 60.0
            if elapsed_mins < cooldown_minutes:
                remaining = math.ceil(cooldown_minutes - elapsed_mins)
                return f"Post-SL cooldown active ({remaining} min remaining of {cooldown_minutes}-min lock)."

    return None


def log_signal_and_trade(rec: TradeRecommendation, db_path: Path = DB_PATH) -> Optional[int]:
    init_db(db_path)
    now_dt = _parse_ist_timestamp(rec.timestamp) or dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    trade_date = now_dt.strftime("%Y-%m-%d")
    opened_at = now_dt.isoformat()

    trade_id: Optional[int] = None
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO signals (
                evaluated_at, trading_date, spot, vix, regime, action, strategy,
                strike, score, suggested_lots, max_risk_inr, blocked_by, entry_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                opened_at,
                trade_date,
                rec.spot,
                rec.vix,
                rec.regime,
                rec.action,
                rec.strategy,
                rec.strike,
                rec.score,
                rec.suggested_lots,
                rec.max_risk_inr,
                rec.blocked_by,
                rec.entry_note,
            ),
        )
        if rec.action != "NO_TRADE" and rec.blocked_by is None and rec.suggested_lots > 0:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    trade_date, opened_at, status, action, strategy, strike,
                    lots, entry_spot, buy_rate, sl_index_level, target_index_level, pnl_inr
                ) VALUES (?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, 0.0)
                """,
                (
                    trade_date,
                    opened_at,
                    rec.action,
                    rec.strategy,
                    rec.strike,
                    rec.suggested_lots,
                    rec.spot,
                    rec.est_buy_rate,
                    rec.sl_index_level,
                    rec.target_index_level,
                ),
            )
            trade_id = cur.lastrowid
        conn.commit()
    return trade_id


def close_trade(
    trade_id: int,
    exit_spot: float,
    exit_reason: str,
    pnl_inr: float,
    buy_rate: Optional[float] = None,
    close_rate: Optional[float] = None,
    closed_at_ist: Optional[dt.datetime] = None,
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    ts = (closed_at_ist or dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE trades
            SET status = 'CLOSED', closed_at = ?, exit_spot = ?,
                buy_rate = COALESCE(?, buy_rate), close_rate = COALESCE(?, close_rate),
                exit_reason = ?, pnl_inr = ?
            WHERE id = ?
            """,
            (ts, exit_spot, buy_rate, close_rate, exit_reason, pnl_inr, trade_id),
        )
        conn.commit()


# ==========================================
# 1. POSITION MONITOR (SL, TARGET, TIME, EOD)
# ==========================================
def _estimate_option_rates(
    action: str,
    entry_spot: float,
    exit_spot: float,
    buy_rate: float = EST_OPTION_BUY_RATE,
    delta: float = EST_OPTION_DELTA,
) -> Tuple[float, float]:
    """Return (buy_rate, close_rate) per share/unit."""
    effective_buy = buy_rate if buy_rate and buy_rate > 0 else EST_OPTION_BUY_RATE
    if action == "BUY_CE":
        opt_move = (exit_spot - entry_spot) * delta
    elif action == "BUY_PE":
        opt_move = (entry_spot - exit_spot) * delta
    else:
        opt_move = 0.0
    close_rate = max(0.05, round(effective_buy + opt_move, 2))
    return round(effective_buy, 2), close_rate


def format_close_telegram_message(
    trade_row: Dict,
    exit_spot: float,
    exit_reason: str,
    buy_rate: float,
    close_rate: float,
    pnl_inr: float,
    closed_at_str: str,
) -> str:
    esc = html.escape
    icon = "✅" if pnl_inr >= 0 else "🛑"
    strike_label = (
        f"{trade_row['strike']} {'CE' if trade_row['action'] == 'BUY_CE' else 'PE'}"
        if trade_row.get("strike") and trade_row["action"] in ("BUY_CE", "BUY_PE")
        else (str(trade_row["strike"]) if trade_row.get("strike") else "")
    )

    lines = [
        f"{icon} <b>NIFTY TRADE CLOSED</b> | Trade #{trade_row['id']}",
        f"🕒 <code>{esc(closed_at_str)}</code>",
        f"🎯 Action: <b>{esc(trade_row['action'])}</b> {esc(strike_label)} ({trade_row['lots']} lot(s))",
        f"📌 Exit Reason: <b>{esc(exit_reason)}</b>",
        f"💵 Buy Rate: <b>₹{buy_rate:.2f}</b> | Closing Rate: <b>₹{close_rate:.2f}</b>",
        f"📈 Spot: <code>{float(trade_row['entry_spot']):.2f}</code> -&gt; <code>{exit_spot:.2f}</code>",
        f"💰 Est. P&amp;L: <b>₹{pnl_inr:+,.0f}</b>",
    ]
    return "\n".join(lines)


def monitor_open_trades(
    spot: float,
    now_ist: Optional[dt.datetime] = None,
    db_path: Path = DB_PATH,
    time_stop_minutes: int = TIME_STOP_MINUTES,
    squareoff_time: dt.time = EOD_SQUAREOFF_TIME,
    send_tg: bool = True,
) -> List[Dict]:
    init_db(db_path)
    ist_tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now_dt = now_ist or dt.datetime.now(ist_tz)
    now_dt = now_dt.replace(tzinfo=ist_tz) if now_dt.tzinfo is None else now_dt.astimezone(ist_tz)

    closed_summaries: List[Dict] = []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        open_trades = conn.execute(
            "SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC"
        ).fetchall()

    for row in open_trades:
        trade = dict(row)
        action = trade["action"]
        entry_spot = float(trade["entry_spot"])
        raw_buy_rate = float(trade.get("buy_rate") or EST_OPTION_BUY_RATE)
        sl_lvl = trade["sl_index_level"]
        tgt_lvl = trade["target_index_level"]
        lots = int(trade["lots"])

        exit_reason: Optional[str] = None

        if sl_lvl is not None:
            sl_val = float(sl_lvl)
            if (action == "BUY_CE" and spot <= sl_val) or (action == "BUY_PE" and spot >= sl_val):
                exit_reason = "SL"

        if exit_reason is None and tgt_lvl is not None:
            tgt_val = float(tgt_lvl)
            if (action == "BUY_CE" and spot >= tgt_val) or (action == "BUY_PE" and spot <= tgt_val):
                exit_reason = "TARGET"

        if exit_reason is None and now_dt.time() >= squareoff_time:
            exit_reason = "EOD_SQUARE_OFF"

        if exit_reason is None:
            opened_dt = _parse_ist_timestamp(trade["opened_at"])
            if opened_dt is not None and (now_dt - opened_dt).total_seconds() / 60.0 >= time_stop_minutes:
                exit_reason = "TIME_STOP"

        if exit_reason is not None:
            b_rate, c_rate = _estimate_option_rates(
                action=action,
                entry_spot=entry_spot,
                exit_spot=spot,
                buy_rate=raw_buy_rate,
            )
            pnl_inr = round((c_rate - b_rate) * lots * NIFTY_LOT_SIZE, 2)
            closed_at_iso = now_dt.isoformat()

            close_trade(
                trade_id=int(trade["id"]),
                exit_spot=round(spot, 2),
                exit_reason=exit_reason,
                pnl_inr=pnl_inr,
                buy_rate=b_rate,
                close_rate=c_rate,
                closed_at_ist=now_dt,
                db_path=db_path,
            )

            msg = format_close_telegram_message(
                trade_row=trade,
                exit_spot=round(spot, 2),
                exit_reason=exit_reason,
                buy_rate=b_rate,
                close_rate=c_rate,
                pnl_inr=pnl_inr,
                closed_at_str=closed_at_iso,
            )
            if send_tg:
                send_telegram_message(msg)

            closed_summaries.append({
                "trade_id": int(trade["id"]),
                "exit_reason": exit_reason,
                "exit_spot": round(spot, 2),
                "buy_rate": b_rate,
                "close_rate": c_rate,
                "pnl_inr": pnl_inr,
                "closed_at": closed_at_iso,
                "telegram_message": msg,
            })

    return closed_summaries


# ==========================================
# 2. DATA FETCHERS (NSEPYTHON + YFINANCE)
# ==========================================
def _fetch_nse_live_spot_and_vix() -> Tuple[Optional[float], Optional[float]]:
    if NSE_LIB_MODE is None or nsefetch is None:
        return None, None
    spot_val: Optional[float] = None
    vix_val: Optional[float] = None
    try:
        payload = nsefetch("https://www.nseindia.com/api/allIndices")
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        for row in rows:
            idx_name = str(row.get("index") or row.get("indexName") or "").strip().upper()
            last_price = row.get("last")
            if last_price is None:
                continue
            if idx_name == "NIFTY 50":
                spot_val = float(last_price)
            elif idx_name in ("INDIA VIX", "INDIAVIX"):
                vix_val = float(last_price)
    except Exception:
        pass
    return spot_val, vix_val


def fetch_nifty_and_vix() -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fetch 5m candles & daily history via yfinance, overlaying live NSE spot/VIX before indicators."""
    df_5m = yf.download("^NSEI", period="5d", interval="5m", progress=False, auto_adjust=False)
    df_1d = yf.download("^NSEI", period="30d", interval="1d", progress=False, auto_adjust=False)
    vix_df = yf.download("^INDIAVIX", period="5d", interval="15m", progress=False, auto_adjust=False)

    for df in (df_5m, df_1d, vix_df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    if df_5m.empty or df_1d.empty:
        raise RuntimeError("Failed to fetch Nifty OHLC data from yfinance.")

    if df_5m.index.tz is None:
        df_5m.index = df_5m.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        df_5m.index = df_5m.index.tz_convert("Asia/Kolkata")

    yf_vix = float(vix_df["Close"].dropna().iloc[-1]) if not vix_df.empty else 13.5
    nse_spot, nse_vix = _fetch_nse_live_spot_and_vix()

    if nse_spot is not None and nse_spot > 0:
        last_idx = df_5m.index[-1]
        df_5m.loc[last_idx, "Close"] = nse_spot
        df_5m.loc[last_idx, "High"] = max(float(df_5m.loc[last_idx, "High"]), nse_spot)
        df_5m.loc[last_idx, "Low"] = min(float(df_5m.loc[last_idx, "Low"]), nse_spot)

    current_vix = nse_vix if (nse_vix is not None and nse_vix > 0) else yf_vix
    return df_5m, df_1d, float(current_vix)


def _parse_nse_option_chain_payload(data: dict, spot: float, source_label: str) -> Optional[OptionChainContext]:
    if not isinstance(data, dict) or "records" not in data:
        return None
    records = data["records"].get("data", [])
    expiries = data["records"].get("expiryDates", [])
    if not records or not expiries:
        return None

    nearest_expiry = expiries[0]
    total_ce_oi, total_pe_oi = 0, 0
    max_ce_oi, max_ce_strike = -1, None
    max_pe_oi, max_pe_strike = -1, None
    atm_strike = int(round(spot / 50.0) * 50)
    atm_iv = None

    for row in records:
        if row.get("expiryDate") != nearest_expiry:
            continue
        strike = int(row["strikePrice"])
        ce = row.get("CE") or {}
        pe = row.get("PE") or {}
        ce_oi = int(ce.get("openInterest") or 0)
        pe_oi = int(pe.get("openInterest") or 0)

        total_ce_oi += ce_oi
        total_pe_oi += pe_oi
        if ce_oi > max_ce_oi:
            max_ce_oi, max_ce_strike = ce_oi, strike
        if pe_oi > max_pe_oi:
            max_pe_oi, max_pe_strike = pe_oi, strike

        if strike == atm_strike:
            ce_iv = float(ce.get("impliedVolatility") or 0.0)
            pe_iv = float(pe.get("impliedVolatility") or 0.0)
            if ce_iv > 0 and pe_iv > 0:
                atm_iv = round((ce_iv + pe_iv) / 2.0, 2)

    pcr: Optional[float] = round(total_pe_oi / total_ce_oi, 2) if total_ce_oi > 0 else None
    if pcr is None and NSE_LIB_MODE is not None and nse_optionchain_scalar is not None:
        try:
            _, scalar_pcr, _ = nse_optionchain_scalar("NIFTY")
            if scalar_pcr is not None:
                pcr = round(float(scalar_pcr), 2)
        except Exception:
            pass

    return OptionChainContext(
        pcr=pcr,
        max_call_oi_strike=max_ce_strike,
        max_put_oi_strike=max_pe_strike,
        atm_iv=atm_iv,
        source=source_label,
    )


def fetch_nse_option_chain(spot: float) -> OptionChainContext:
    if NSE_LIB_MODE is not None and nse_option_chain is not None:
        try:
            oc_data = nse_option_chain("NIFTY")
            parsed = _parse_nse_option_chain_payload(oc_data, spot, f"{NSE_LIB_MODE}_live")
            if parsed is not None:
                return parsed
        except Exception:
            pass

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }
    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=5)
        resp = session.get(
            "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY",
            headers=headers,
            timeout=6,
        )
        parsed = _parse_nse_option_chain_payload(resp.json(), spot, "nse_session_live")
        if parsed is not None:
            return parsed
    except Exception:
        pass

    return OptionChainContext(source="unavailable")


# ==========================================
# 3. INDICATORS, TRAP & BREAKOUT FILTERS
# ==========================================
def _count_vwap_crosses(closes: pd.Series, vwaps: pd.Series, atr_series: pd.Series) -> int:
    if len(closes) < 2:
        return 0
    states: List[str] = []
    for c, v, a in zip(closes.tolist(), vwaps.tolist(), atr_series.tolist()):
        band = max(1.5, 0.08 * float(a if pd.notna(a) and a > 0 else 15.0))
        if c > v + band:
            states.append("ABOVE")
        elif c < v - band:
            states.append("BELOW")
        else:
            states.append("NEUTRAL")

    resolved: List[str] = []
    last_dir: Optional[str] = None
    for s in states:
        if s in ("ABOVE", "BELOW"):
            last_dir = s
            resolved.append(s)
        elif last_dir is not None:
            resolved.append(last_dir)

    if len(resolved) < 2:
        return 0
    return sum(1 for i in range(1, len(resolved)) if resolved[i] != resolved[i - 1])


def _is_near_round_strike(price: float, tolerance: float = 15.0) -> Tuple[bool, int]:
    nearest_50 = int(round(price / 50.0) * 50)
    nearest_100 = int(round(price / 100.0) * 100)
    if abs(price - nearest_100) <= tolerance:
        return True, nearest_100
    if abs(price - nearest_50) <= tolerance:
        return True, nearest_50
    return False, nearest_50


def detect_reversal_or_counter_trend_trap(
    df_5m: pd.DataFrame,
    rsi_5m: pd.Series,
    spot: float,
    pdh: float,
    pdl: float,
    lookback: int = 6,
) -> Dict:
    near_round, round_strike = _is_near_round_strike(spot, tolerance=15.0)
    near_pdh = abs(spot - pdh) <= 20.0
    near_pdl = abs(spot - pdl) <= 20.0
    at_key_level = near_pdh or near_pdl or near_round

    level_labels: List[str] = []
    if near_pdh:
        level_labels.append(f"PDH ({pdh:.1f})")
    if near_pdl:
        level_labels.append(f"PDL ({pdl:.1f})")
    if near_round:
        level_labels.append(f"Round Strike {round_strike}")
    level_desc = ", ".join(level_labels) if level_labels else "key level"

    last = df_5m.iloc[-1]
    bar_high, bar_low = float(last["High"]), float(last["Low"])
    bar_open, bar_close = float(last["Open"]), float(last["Close"])
    bar_range = max(bar_high - bar_low, 0.01)

    upper_wick_ratio = (bar_high - max(bar_open, bar_close)) / bar_range
    lower_wick_ratio = (min(bar_open, bar_close) - bar_low) / bar_range

    bearish_div = False
    bullish_div = False
    if len(df_5m) >= lookback and len(rsi_5m) >= lookback:
        recent_highs = df_5m["High"].iloc[-lookback:]
        recent_lows = df_5m["Low"].iloc[-lookback:]
        recent_rsi = rsi_5m.iloc[-lookback:]

        prev_high = float(recent_highs.iloc[:-1].max())
        prev_high_rsi = float(recent_rsi.loc[recent_highs.iloc[:-1].idxmax()])
        if float(recent_highs.iloc[-1]) > prev_high and float(recent_rsi.iloc[-1]) < (prev_high_rsi - 1.5) and (near_pdh or near_round):
            bearish_div = True

        prev_low = float(recent_lows.iloc[:-1].min())
        prev_low_rsi = float(recent_rsi.loc[recent_lows.iloc[:-1].idxmin()])
        if float(recent_lows.iloc[-1]) < prev_low and float(recent_rsi.iloc[-1]) > (prev_low_rsi + 1.5) and (near_pdl or near_round):
            bullish_div = True

    bull_trap = at_key_level and (
        (upper_wick_ratio >= 0.45 and spot <= max(pdh, round_strike if near_round else spot) + 10.0)
        or bearish_div
    )
    bear_trap = at_key_level and (
        (lower_wick_ratio >= 0.45 and spot >= min(pdl, round_strike if near_round else spot) - 10.0)
        or bullish_div
    )

    trap_reasons: List[str] = []
    penalty = 0
    if bearish_div:
        penalty += 18
        trap_reasons.append(f"Bearish RSI divergence near {level_desc}.")
    elif bull_trap and upper_wick_ratio >= 0.45:
        penalty += 12
        trap_reasons.append(f"Upper rejection wick ({upper_wick_ratio:.0%}) near {level_desc}.")

    if bullish_div:
        penalty += 18
        trap_reasons.append(f"Bullish RSI divergence near {level_desc}.")
    elif bear_trap and lower_wick_ratio >= 0.45:
        penalty += 12
        trap_reasons.append(f"Lower rejection wick ({lower_wick_ratio:.0%}) near {level_desc}.")

    return {
        "upper_wick_ratio": round(upper_wick_ratio, 2),
        "lower_wick_ratio": round(lower_wick_ratio, 2),
        "bearish_rsi_divergence": bearish_div,
        "bullish_rsi_divergence": bullish_div,
        "bull_trap": bull_trap,
        "bear_trap": bear_trap,
        "trap_penalty": min(25, penalty),
        "trap_reasons": trap_reasons,
    }


def confirm_breakout_follow_through_or_retest(
    df_5m: pd.DataFrame,
    level: float,
    direction: str,
    atr_5m: float,
) -> Dict:
    if len(df_5m) < 2:
        return {"confirmed_full": False, "confirmation_type": "NONE", "detail": "Insufficient bars."}

    buf = max(1.0, 0.05 * float(atr_5m if atr_5m > 0 else 15.0))
    retest_band = max(4.0, 0.25 * float(atr_5m if atr_5m > 0 else 15.0))
    closes, lows, highs = df_5m["Close"], df_5m["Low"], df_5m["High"]

    recent_start = max(1, len(df_5m) - 4)
    break_idx: Optional[int] = None
    for i in range(len(df_5m) - 1, recent_start - 1, -1):
        c_curr, c_prev = float(closes.iloc[i]), float(closes.iloc[i - 1])
        if direction == "BULL" and c_curr > level + buf and c_prev <= level + buf * 2:
            break_idx = i
            break
        if direction == "BEAR" and c_curr < level - buf and c_prev >= level - buf * 2:
            break_idx = i
            break

    if break_idx is None:
        return {"confirmed_full": False, "confirmation_type": "NONE", "detail": f"No fresh {direction} breakout past {level:.1f}."}

    if break_idx < len(df_5m) - 1:
        post_closes = closes.iloc[break_idx + 1 :]
        if direction == "BULL":
            if all(float(c) > level - buf for c in post_closes) and float(post_closes.iloc[-1]) > float(closes.iloc[break_idx]):
                return {"confirmed_full": True, "confirmation_type": "FOLLOW_THROUGH", "detail": f"Follow-through above {level:.1f}."}
        else:
            if all(float(c) < level + buf for c in post_closes) and float(post_closes.iloc[-1]) < float(closes.iloc[break_idx]):
                return {"confirmed_full": True, "confirmation_type": "FOLLOW_THROUGH", "detail": f"Follow-through below {level:.1f}."}

        last_close = float(closes.iloc[-1])
        if direction == "BULL":
            if any(float(lo) <= level + retest_band for lo in lows.iloc[break_idx + 1 :]) and last_close > level - buf:
                return {"confirmed_full": True, "confirmation_type": "RETEST_HOLD", "detail": f"Retested & held above {level:.1f}."}
        else:
            if any(float(hi) >= level - retest_band for hi in highs.iloc[break_idx + 1 :]) and last_close < level + buf:
                return {"confirmed_full": True, "confirmation_type": "RETEST_HOLD", "detail": f"Retested & held below {level:.1f}."}

    return {
        "confirmed_full": False,
        "confirmation_type": "INITIAL_CLOSE_ONLY",
        "detail": f"Breakout close past {level:.1f}—awaiting follow-through or retest hold.",
    }


def compute_indicators(df_5m: pd.DataFrame, df_1d: pd.DataFrame) -> Dict:
    df_15m = df_5m.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()

    c5, h5, l5 = df_5m["Close"], df_5m["High"], df_5m["Low"]
    ema9_5m = c5.ewm(span=9, adjust=False).mean()
    ema20_5m = c5.ewm(span=20, adjust=False).mean()

    delta = c5.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi_5m = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    c15, h15, l15 = df_15m["Close"], df_15m["High"], df_15m["Low"]
    ema20_15m = c15.ewm(span=20, adjust=False).mean()
    ema50_15m = c15.ewm(span=50, adjust=False).mean()

    tr15 = pd.concat([h15 - l15, (h15 - c15.shift(1)).abs(), (l15 - c15.shift(1)).abs()], axis=1).max(axis=1)
    atr14_15m = tr15.ewm(alpha=1 / 14, adjust=False).mean()

    up_move, down_move = h15.diff(), -l15.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df_15m.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14_15m
    minus_di = 100 * pd.Series(minus_dm, index=df_15m.index).ewm(alpha=1 / 14, adjust=False).mean() / atr14_15m
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    adx14_15m = dx.ewm(alpha=1 / 14, adjust=False).mean()

    n_chop = 14
    chop_15m = 100 * np.log10(
        tr15.rolling(n_chop).sum() / (h15.rolling(n_chop).max() - l15.rolling(n_chop).min()).replace(0, np.nan)
    ) / np.log10(n_chop)

    er_5m = ((c5 - c5.shift(12)).abs() / c5.diff().abs().rolling(12).sum().replace(0, np.nan)).fillna(0)

    latest_date = df_5m.index[-1].date()
    today_df = df_5m[df_5m.index.date == latest_date].copy()
    if len(today_df) < 3:
        prev_date = sorted(set(df_5m.index.date))[-2]
        today_df = df_5m[df_5m.index.date == prev_date].copy()

    tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3.0
    vol = today_df["Volume"].replace(0, 1.0)
    today_df["VWAP"] = (tp * vol).cumsum() / vol.cumsum()

    or_slice = today_df[
        (today_df.index.strftime("%H:%M") >= "09:15")
        & (today_df.index.strftime("%H:%M") < "09:30")
    ]
    if or_slice.empty:
        or_slice = today_df.iloc[:3]

    or_high = float(or_slice["High"].max())
    or_low = float(or_slice["Low"].min())
    session_open = float(today_df["Open"].iloc[0])
    or_width_pct = ((or_high - or_low) / max(session_open, 1.0)) * 100.0

    tr5 = pd.concat([h5 - l5, (h5 - c5.shift(1)).abs(), (l5 - c5.shift(1)).abs()], axis=1).max(axis=1)
    atr5_series = tr5.ewm(alpha=1 / 14, adjust=False).mean()
    atr5_now = float(atr5_series.iloc[-1])
    atr5_avg = float(tr5.tail(100).mean())

    vwap_crosses = _count_vwap_crosses(today_df["Close"], today_df["VWAP"], atr5_series.loc[today_df.index])

    completed_days = df_1d[df_1d.index.date < today_df.index[-1].date()]
    prev_day = completed_days.iloc[-1]
    pdh, pdl, pdc = float(prev_day["High"]), float(prev_day["Low"]), float(prev_day["Close"])
    adr14 = float((completed_days["High"] - completed_days["Low"]).tail(14).mean())

    spot = float(today_df["Close"].iloc[-1])
    vwap_now = float(today_df["VWAP"].iloc[-1])
    session_high, session_low = float(today_df["High"].max()), float(today_df["Low"].min())

    trap_info = detect_reversal_or_counter_trend_trap(
        df_5m=today_df,
        rsi_5m=rsi_5m.loc[today_df.index],
        spot=spot,
        pdh=pdh,
        pdl=pdl,
        lookback=6,
    )

    pdh_bull_conf = confirm_breakout_follow_through_or_retest(today_df, pdh, "BULL", atr5_now)
    pdl_bear_conf = confirm_breakout_follow_through_or_retest(today_df, pdl, "BEAR", atr5_now)
    orh_bull_conf = confirm_breakout_follow_through_or_retest(today_df, or_high, "BULL", atr5_now)
    orl_bear_conf = confirm_breakout_follow_through_or_retest(today_df, or_low, "BEAR", atr5_now)

    out = {
        "timestamp": str(today_df.index[-1]),
        "spot": spot,
        "session_open": session_open,
        "session_high": session_high,
        "session_low": session_low,
        "vwap": vwap_now,
        "ema9_5m": float(ema9_5m.iloc[-1]),
        "ema20_5m": float(ema20_5m.iloc[-1]),
        "rsi_5m": float(rsi_5m.iloc[-1]),
        "ema20_15m": float(ema20_15m.iloc[-1]),
        "ema50_15m": float(ema50_15m.iloc[-1]),
        "adx14_15m": float(adx14_15m.iloc[-1]),
        "chop_15m": float(chop_15m.iloc[-1]),
        "er_5m": float(er_5m.iloc[-1]),
        "atr5_now": atr5_now,
        "atr_ratio": atr5_now / max(atr5_avg, 0.01),
        "vwap_dist_atr": abs(spot - vwap_now) / max(atr5_now, 1.0),
        "or_high": or_high,
        "or_low": or_low,
        "or_width_pct": or_width_pct,
        "vwap_crosses": vwap_crosses,
        "pdh": pdh,
        "pdl": pdl,
        "pdc": pdc,
        "adr14": adr14,
        "pdh_bull_conf": pdh_bull_conf,
        "pdl_bear_conf": pdl_bear_conf,
        "orh_bull_conf": orh_bull_conf,
        "orl_bear_conf": orl_bear_conf,
    }
    out.update(trap_info)
    return out


# ==========================================
# 4. STRATEGY PICKER, SCORER & GUARDRAILS
# ==========================================
def _score_breakout_trigger(
    conf: Dict,
    full_points: int,
    partial_points: int,
    label: str,
    reasons: List[str],
    warnings: List[str],
) -> int:
    if conf["confirmation_type"] == "NONE":
        return 0
    if conf["confirmed_full"]:
        reasons.append(f"{label}: {conf['detail']} (+{full_points} pts)")
        return full_points
    warnings.append(f"{label}: {conf['detail']} (+{partial_points}/{full_points} partial pts)")
    return partial_points


def evaluate_and_score_trade(
    ind: Dict,
    vix: float,
    oc: OptionChainContext,
    capital: float = CAPITAL_INR,
    risk_pct: float = RISK_PER_TRADE_PCT,
    lot_size: int = NIFTY_LOT_SIZE,
    db_path: Path = DB_PATH,
) -> TradeRecommendation:
    score = 0
    reasons: List[str] = []
    warnings: List[str] = []
    max_risk_inr = round(capital * risk_pct, 2)

    spot, vwap = ind["spot"], ind["vwap"]
    adx, chop, er = ind["adx14_15m"], ind["chop_15m"], ind["er_5m"]

    chop_flags = sum([
        adx < 20,
        chop > 61.8,
        er < 0.28,
        ind["atr_ratio"] < 0.75,
        ind["vwap_crosses"] >= 3,
        ind["or_width_pct"] < 0.35 or ind["or_width_pct"] > 1.20,
        vix < 13.0,
        oc.pcr is not None and 0.90 <= oc.pcr <= 1.10,
    ])

    bull_bias = (spot > vwap) and (ind["ema9_5m"] > ind["ema20_5m"]) and (spot > ind["ema20_15m"])
    bear_bias = (spot < vwap) and (ind["ema9_5m"] < ind["ema20_5m"]) and (spot < ind["ema20_15m"])

    if chop_flags >= 3 or (not bull_bias and not bear_bias):
        regime = "CHOPPY_RANGE"
        range_score = 40
        if chop > 61.8:
            range_score += 15
            reasons.append(f"Chop Index {chop:.1f} > 61.8.")
        if adx < 20:
            range_score += 15
            reasons.append(f"15m ADX {adx:.1f} < 20.")
        if ind["vwap_crosses"] >= 3:
            range_score += 10
            reasons.append(f"VWAP crosses: {ind['vwap_crosses']}.")
        if oc.pcr is not None and 0.90 <= oc.pcr <= 1.10:
            range_score += 10
            reasons.append(f"Balanced PCR ({oc.pcr}).")
        if 12.5 <= vix <= 17.5:
            range_score += 10
            reasons.append(f"VIX {vix:.2f} in range-selling band.")
        elif vix < 12.0:
            warnings.append(f"Low VIX ({vix:.2f})—skip if net credit < 20% of spread width.")

        atm = int(round(spot / 50.0) * 50)
        call_wall = oc.max_call_oi_strike or (atm + 200)
        put_wall = oc.max_put_oi_strike or (atm - 200)
        final_score = min(100, range_score)

        if final_score >= MIN_TRADE_SCORE and vix >= 12.0:
            action = "IRON_CONDOR"
            strategy = f"Short Iron Condor ({call_wall} CE / {put_wall} PE + 150pt Wings)"
            entry_note = "Limit near mid; exit at 50% max profit or 1.5x credit SL."
            lots = max(1, int(max_risk_inr / (150 * 0.75 * lot_size)))
        else:
            action = "NO_TRADE"
            strategy = "Sit in Cash (Chop / Low-Credit Trap)"
            entry_note = "Avoid single-leg buying; stand aside."
            lots = 0

        rec = TradeRecommendation(
            timestamp=ind["timestamp"],
            spot=round(spot, 2),
            vix=round(vix, 2),
            regime=regime,
            action=action,
            strategy=strategy,
            strike=atm,
            score=final_score,
            entry_note=entry_note,
            sl_index_level=round(call_wall if bull_bias else put_wall, 2),
            target_index_level=round(vwap, 2),
            est_buy_rate=EST_OPTION_BUY_RATE,
            max_risk_inr=max_risk_inr,
            suggested_lots=lots,
            reasons=reasons,
            warnings=warnings,
        )
    else:
        is_bull = bull_bias
        regime = "TRENDING_BULL" if is_bull else "TRENDING_BEAR"
        atm_strike = int(round(spot / 50.0) * 50)
        selected_strike = (atm_strike - 50) if is_bull else (atm_strike + 50)

        # 1. Regime & Trend Strength (25 pts)
        if adx >= 25:
            score += 12
            reasons.append(f"Strong 15m ADX ({adx:.1f} >= 25).")
        elif adx >= 20:
            score += 7
            reasons.append(f"Moderate 15m ADX ({adx:.1f}).")
        if chop < 45:
            score += 7
            reasons.append(f"Low Chop Index ({chop:.1f}).")
        elif chop <= 55:
            score += 4
        if er >= 0.45:
            score += 6
            reasons.append(f"Efficiency Ratio {er:.2f}.")
        elif er >= 0.30:
            score += 3

        # 2. Multi-Timeframe Alignment (25 pts)
        score += 15
        reasons.append(f"Spot ({spot:.1f}) aligned with VWAP ({vwap:.1f}) & EMAs.")
        if (is_bull and spot > ind["ema50_15m"]) or (not is_bull and spot < ind["ema50_15m"]):
            score += 10
            reasons.append("15m 50 EMA aligned.")

        # 3. Breakout / Pullback Trigger with Follow-Through or Retest Hold (20 pts)
        pd_conf = ind["pdh_bull_conf"] if is_bull else ind["pdl_bear_conf"]
        or_conf = ind["orh_bull_conf"] if is_bull else ind["orl_bear_conf"]
        pd_label = "PDH Breakout" if is_bull else "PDL Breakdown"
        or_label = "15m ORB Bull" if is_bull else "15m ORB Bear"

        strategy = "VWAP + 9/20 EMA Trend Continuation"
        if pd_conf["confirmation_type"] != "NONE":
            score += _score_breakout_trigger(pd_conf, 20, 12, pd_label, reasons, warnings)
            strategy = f"{pd_label} ({pd_conf['confirmation_type']})"
        elif or_conf["confirmation_type"] != "NONE" and 0.40 <= ind["or_width_pct"] <= 1.0:
            score += _score_breakout_trigger(or_conf, 18, 11, or_label, reasons, warnings)
            strategy = f"{or_label} ({or_conf['confirmation_type']})"
        elif abs(spot - ind["ema20_5m"]) <= ind["atr5_now"] * 0.8:
            score += 16
            strategy = "VWAP + 9/20 EMA Trend Pullback"
            reasons.append("Pullback near 5m 20 EMA in trend.")
        else:
            score += 9
            warnings.append("No fresh confirmed breakout or EMA pullback trigger.")

        # 4. Momentum, VIX & Trap Penalties (15 pts + trap deductions)
        rsi = ind["rsi_5m"]
        if (is_bull and 55 <= rsi <= 72) or (not is_bull and 28 <= rsi <= 45):
            score += 8
            reasons.append(f"RSI ({rsi:.1f}) in momentum zone.")
        else:
            warnings.append(f"RSI ({rsi:.1f}) outside ideal momentum band.")

        if 13.0 <= vix <= 19.5:
            score += 7
            reasons.append(f"VIX {vix:.2f} favorable.")
        elif vix > 20.0:
            score += 3
            warnings.append(f"High VIX ({vix:.2f})—cut size 30-50% for IV crush risk.")

        if ind["vwap_dist_atr"] > ATR_EXTENSION_CAP:
            score -= 15
            warnings.append(f"ATR Extension ({ind['vwap_dist_atr']:.2f}x > {ATR_EXTENSION_CAP}x from VWAP).")

        if is_bull and (ind["bull_trap"] or ind["bearish_rsi_divergence"]):
            score -= ind["trap_penalty"]
            warnings.extend(ind["trap_reasons"])
        elif not is_bull and (ind["bear_trap"] or ind["bullish_rsi_divergence"]):
            score -= ind["trap_penalty"]
            warnings.extend(ind["trap_reasons"])

        # 5. Option Chain (15 pts)
        if oc.source == "nse_live" and oc.pcr is not None:
            if (is_bull and oc.pcr >= 1.15) or (not is_bull and oc.pcr <= 0.80):
                score += 10
                reasons.append(f"PCR ({oc.pcr}) supports {regime}.")
            else:
                score += 4
            wall = oc.max_call_oi_strike if is_bull else oc.max_put_oi_strike
            if wall and abs(wall - spot) >= 120:
                score += 5
                reasons.append(f"OI wall at {wall} leaves >= 120 pts room.")
            elif wall:
                warnings.append(f"Nearby OI wall at {wall}.")
        else:
            score += 8

        score = max(0, min(100, score))
        index_risk_pts = max(ind["atr5_now"] * 1.2, 20.0)
        sl_level = round(spot - index_risk_pts if is_bull else spot + index_risk_pts, 2)
        target_level = round(spot + (2.0 * index_risk_pts) if is_bull else spot - (2.0 * index_risk_pts), 2)
        est_option_sl_pts = max(12.0, round(index_risk_pts * EST_OPTION_DELTA, 1))
        suggested_lots = int(math.floor(max_risk_inr / (est_option_sl_pts * lot_size)))

        if score >= MIN_TRADE_SCORE and suggested_lots >= 1:
            action = "BUY_CE" if is_bull else "BUY_PE"
            entry_note = (
                f"Buy Rate ~₹{EST_OPTION_BUY_RATE:.2f} | Limit near mid | Est. SL ~{est_option_sl_pts} pts | "
                f"1:2 Target | Time stop {TIME_STOP_MINUTES}m | Square off by 3:15 PM IST."
            )
        else:
            action = "NO_TRADE"
            entry_note = f"Score {score}/100 below {MIN_TRADE_SCORE} or risk cap exceeded—stand aside."
            suggested_lots = 0

        rec = TradeRecommendation(
            timestamp=ind["timestamp"],
            spot=round(spot, 2),
            vix=round(vix, 2),
            regime=regime,
            action=action,
            strategy=strategy,
            strike=selected_strike,
            score=score,
            entry_note=entry_note,
            sl_index_level=sl_level,
            target_index_level=target_level,
            est_option_sl_pts=est_option_sl_pts,
            est_buy_rate=EST_OPTION_BUY_RATE,
            max_risk_inr=max_risk_inr,
            suggested_lots=suggested_lots,
            reasons=reasons,
            warnings=warnings,
        )

    if rec.action != "NO_TRADE":
        now_ist = _parse_ist_timestamp(rec.timestamp) or dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        block_reason = check_daily_cap_and_sl_cooldown(now_ist, db_path=db_path)
        if block_reason:
            rec.blocked_by = block_reason
            rec.action = "NO_TRADE"
            rec.suggested_lots = 0
            rec.warnings.append(f"Blocked: {block_reason}")
            rec.entry_note = f"Signal suppressed — {block_reason}"

    return rec


# ==========================================
# 5. TELEGRAM, CONTINUOUS GUARD & RUNNER
# ==========================================
def format_telegram_message(rec: TradeRecommendation, trade_id: Optional[int] = None) -> str:
    esc = html.escape
    badge = "🟢" if rec.action in ("BUY_CE", "IRON_CONDOR") else ("🔴" if rec.action == "BUY_PE" else "⚪")
    trade_tag = f" | Trade #{trade_id}" if trade_id is not None else ""

    lines = [
        f"{badge} <b>NIFTY OPTIONS RADAR</b>{esc(trade_tag)}",
        f"🕒 <code>{esc(rec.timestamp)}</code>",
        f"📊 Spot: <b>{rec.spot:.2f}</b> | VIX: <b>{rec.vix:.2f}</b> | Regime: <code>{esc(rec.regime)}</code>",
        f"🎯 Action: <b>{esc(rec.action)}</b> | Score: <b>{rec.score}/{rec.max_score}</b>",
        f"🧭 Strategy: {esc(rec.strategy)}",
    ]
    if rec.strike:
        opt_suffix = " CE" if rec.action == "BUY_CE" else (" PE" if rec.action == "BUY_PE" else "")
        lines.append(f"📍 Strike: <b>{rec.strike}{esc(opt_suffix)}</b>")
    if rec.suggested_lots > 0:
        qty = rec.suggested_lots * NIFTY_LOT_SIZE
        lines.append(
            f"📦 Size: <b>{rec.suggested_lots} lot(s)</b> ({qty} qty) | Buy Rate: <b>₹{rec.est_buy_rate:.2f}</b> | "
            f"Max Risk: <b>₹{rec.max_risk_inr:,.0f}</b>"
        )
        lines.append(f"🛑 Index SL: <code>{rec.sl_index_level}</code> | 🎯 Target: <code>{rec.target_index_level}</code>")

    lines.append(f"📝 {esc(rec.entry_note)}")
    if rec.reasons:
        lines.append("\n<b>Checks Passed:</b>")
        for r in rec.reasons[:4]:
            lines.append(f"• {esc(r)}")
    if rec.warnings:
        lines.append("\n<b>Guardrails / Notes:</b>")
        for w in rec.warnings[:3]:
            lines.append(f"• {esc(w)}")
    return "\n".join(lines)


def send_telegram_message(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=8,
        )
        return resp.ok
    except Exception:
        return False


def has_open_trades(db_path: Path = DB_PATH) -> bool:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN'").fetchone()[0]
    return count > 0


def fetch_fast_live_spot(fallback_spot: float) -> float:
    nse_spot, _ = _fetch_nse_live_spot_and_vix()
    if nse_spot is not None and nse_spot > 0:
        return float(nse_spot)
    try:
        fast_df = yf.download("^NSEI", period="1d", interval="1m", progress=False, auto_adjust=False)
        if isinstance(fast_df.columns, pd.MultiIndex):
            fast_df.columns = fast_df.columns.get_level_values(0)
        if not fast_df.empty:
            return float(fast_df["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return fallback_spot


def run_nifty_scanner(send_tg: bool = True) -> Tuple[TradeRecommendation, str]:
    df_5m, df_1d, vix = fetch_nifty_and_vix()
    ind = compute_indicators(df_5m, df_1d)

    now_ist = _parse_ist_timestamp(ind["timestamp"]) or dt.datetime.now(
        dt.timezone(dt.timedelta(hours=5, minutes=30))
    )
    closed_trades = monitor_open_trades(
        spot=ind["spot"],
        now_ist=now_ist,
        send_tg=send_tg,
    )
    for item in closed_trades:
        print(
            f"[CLOSED] Trade #{item['trade_id']} | Reason: {item['exit_reason']} | "
            f"Buy: ₹{item['buy_rate']:.2f} -> Close: ₹{item['close_rate']:.2f} | "
            f"Est. P&L: ₹{item['pnl_inr']:+,.0f}"
        )

    oc = fetch_nse_option_chain(ind["spot"])
    rec = evaluate_and_score_trade(ind, vix, oc)
    trade_id = log_signal_and_trade(rec)
    tg_msg = format_telegram_message(rec, trade_id=trade_id)

    if send_tg:
        send_telegram_message(tg_msg)

    print("=" * 66)
    print(f"NIFTY OPTIONS RADAR | {rec.timestamp} | DB: {DB_PATH.name}")
    print(f"Spot: {rec.spot} | India VIX: {rec.vix} | Regime: {rec.regime}")
    print(f"DECISION: {rec.action} (Score: {rec.score}/{rec.max_score}) | Trade ID: {trade_id}")
    print(f"STRATEGY: {rec.strategy} | Strike: {rec.strike} | Lots: {rec.suggested_lots}")
    print(f"NOTE    : {rec.entry_note}")
    if rec.reasons:
        print("PASSED  :", " | ".join(rec.reasons))
    if rec.warnings:
        print("WARNINGS:", " | ".join(rec.warnings))
    print("-" * 66)
    print(tg_msg)
    print("=" * 66)
    return rec, tg_msg


def run_continuous_trade_guard(
    poll_interval_sec: int = 15,
    max_watch_seconds: int = 750,
    send_tg: bool = True,
) -> None:
    run_started = time.monotonic()
    rec, _ = run_nifty_scanner(send_tg=send_tg)
    last_spot = rec.spot

    if not has_open_trades():
        print("No OPEN trades in SQLite; exiting fast-watch loop immediately.")
        return

    ist_tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    deadline = run_started + max_watch_seconds
    print(
        f"OPEN trade detected — starting continuous SL/Target guard "
        f"(every {poll_interval_sec}s, max total runtime {max_watch_seconds}s)..."
    )

    while time.monotonic() < deadline:
        if not has_open_trades():
            print("All OPEN trades closed; stopping fast-watch loop.")
            break

        remaining = deadline - time.monotonic()
        if remaining <= 2.0:
            break
        time.sleep(min(poll_interval_sec, remaining))

        now_ist = dt.datetime.now(ist_tz)
        if now_ist.time() > dt.time(15, 30):
            break

        live_spot = fetch_fast_live_spot(last_spot)
        last_spot = live_spot
        closed_items = monitor_open_trades(
            spot=live_spot,
            now_ist=now_ist,
            send_tg=send_tg,
        )
        for item in closed_items:
            print(
                f"[FAST-GUARD CLOSED] Trade #{item['trade_id']} | Reason: {item['exit_reason']} | "
                f"Buy: ₹{item['buy_rate']:.2f} -> Close: ₹{item['close_rate']:.2f} | "
                f"Est. P&L: ₹{item['pnl_inr']:+,.0f}"
            )


if __name__ == "__main__":
    run_continuous_trade_guard(poll_interval_sec=15, max_watch_seconds=750, send_tg=True)
