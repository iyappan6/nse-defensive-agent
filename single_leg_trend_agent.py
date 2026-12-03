from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
import json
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
DB_PATH = BASE_DIR / "single_leg_stock_trades.db"

SESSION_TZ = ZoneInfo("America/New_York")
SCAN_WINDOW_START = time(9, 45)
SCAN_WINDOW_END = time(10, 0)
EOD_NO_NEW_ENTRY_TIME = time(15, 30)
EOD_FORCE_CLOSE_TIME = time(15, 50)

DEFAULT_SCAN_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "TSLA", "AMD", "AVGO", "JPM",
    "UNH", "XOM", "COST", "NFLX", "CRM",
    "PLTR", "COIN", "SMCI", "MU", "INTC",
    "BAC", "GS", "BA", "DIS", "UBER",
]

TOP_UNUSUAL_STOCKS = 20
MIN_CONTRACT_VOLUME = 500
MIN_VOL_OI_RATIO = 1.25

# --- Capital, Technical Score & Risk Constants ---
STARTING_CAPITAL = 100000.0
MAX_POSITION_PCT = 0.20
MIN_TECH_SCORE = 85.0
MIN_ADX_TREND = 20.0

BASE_STOP_LOSS_PCT = -1.5
PROFIT_TARGET_PCT = 3.0

BREAKEVEN_TRIGGER_PCT = 1.0
LOCK_PROFIT_TRIGGER_PCT = 1.8
LOCK_PROFIT_FLOOR_PCT = 0.8
TRAIL_STEP_PCT = 0.6

STALL_EXIT_MINUTES = 45.0
STALL_MIN_PNL_PCT = 0.5

MAX_CONSECUTIVE_LOSSES_PER_DAY = 2
SAME_SYMBOL_COOLDOWN_MINUTES = 30.0
MAX_TRADES_PER_DAY = 3


@dataclass
class UnusualContractPick:
    symbol: str
    opt_side: str          # "CALL" or "PUT"
    contract_symbol: str
    strike: float
    expiry: str
    contract_volume: int
    open_interest: int
    vol_oi_ratio: float
    quote_side: str        # "ASK_AGGRESSIVE", "BID_AGGRESSIVE", "MIDPOINT", or "UNKNOWN"
    bid: float
    ask: float
    last_price: float
    stock_chg_pct: float
    stock_rvol: float
    unusual_score: float


@dataclass
class StockTradeSignal:
    symbol: str
    side: str              # "LONG" or "SHORT"
    entry_price: float
    qty: int = 1
    confidence: float = 0.0
    setup_type: str = "UNUSUAL_FLOW_TREND"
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
    if s in {"LONG", "BUY", "CALL", "CE"}:
        return "LONG"
    if s in {"SHORT", "SELL", "PUT", "PE"}:
        return "SHORT"
    return s


def classify_quote_side(last_price: float, bid: float, ask: float) -> str:
    """Checks whether prints lean toward ASK (buyer-initiated), BID (seller-initiated), or MIDPOINT."""
    if bid <= 0 or ask <= 0 or ask < bid or last_price <= 0:
        return "UNKNOWN"
    spread = ask - bid
    if spread == 0:
        return "MIDPOINT"
    mid = (bid + ask) / 2.0
    if last_price >= ask - (0.20 * spread):
        return "ASK_AGGRESSIVE"
    if last_price <= bid + (0.20 * spread):
        return "BID_AGGRESSIVE"
    if abs(last_price - mid) <= (0.20 * spread):
        return "MIDPOINT"
    return "ASK_AGGRESSIVE" if last_price > mid else "BID_AGGRESSIVE"


def _top_contracts_from_df(
    df_opt: pd.DataFrame,
    symbol: str,
    opt_side: str,
    expiry: str,
    stock_chg_pct: float,
    stock_rvol: float,
) -> list[UnusualContractPick]:
    """Filters single-leg high-volume contracts and ranks them by unusual volume/OI activity."""
    if df_opt is None or df_opt.empty:
        return []

    picks: list[UnusualContractPick] = []
    for _, row in df_opt.iterrows():
        vol_raw = row.get("volume", 0)
        oi_raw = row.get("openInterest", 0)
        vol = int(vol_raw) if pd.notna(vol_raw) else 0
        oi = int(oi_raw) if pd.notna(oi_raw) and int(oi_raw) > 0 else 0

        if vol < MIN_CONTRACT_VOLUME:
            continue

        vol_oi = round(vol / max(oi, 1), 2)
        if oi > 0 and vol_oi < MIN_VOL_OI_RATIO:
            continue

        bid = float(row.get("bid", 0.0) or 0.0)
        ask = float(row.get("ask", 0.0) or 0.0)
        last_p = float(row.get("lastPrice", 0.0) or 0.0)
        if ask > 0 and bid > 0 and (ask - bid) > max(0.35 * ((bid + ask) / 2.0), 1.50):
            # Skip wide multi-leg/illiquid quotes that fail clean single-leg execution check
            continue

        q_side = classify_quote_side(last_p, bid, ask)
        agg_bonus = 20.0 if q_side in {"ASK_AGGRESSIVE", "BID_AGGRESSIVE"} else 8.0
        u_score = round(min(100.0, (min(vol_oi, 10.0) * 12.0) + (min(vol / 1000.0, 25.0) * 1.4) + agg_bonus), 1)

        picks.append(
            UnusualContractPick(
                symbol=symbol,
                opt_side=opt_side,
                contract_symbol=str(row.get("contractSymbol") or ""),
                strike=float(row.get("strike") or 0.0),
                expiry=expiry,
                contract_volume=vol,
                open_interest=oi,
                vol_oi_ratio=vol_oi,
                quote_side=q_side,
                bid=round(bid, 2),
                ask=round(ask, 2),
                last_price=round(last_p, 2),
                stock_chg_pct=stock_chg_pct,
                stock_rvol=stock_rvol,
                unusual_score=u_score,
            )
        )

    picks.sort(key=lambda p: (p.contract_volume, p.vol_oi_ratio), reverse=True)
    return picks


def scan_unusual_options_activity(
    universe: list[str],
    now: datetime,
    top_n_stocks: int = TOP_UNUSUAL_STOCKS,
) -> dict[str, dict]:
    """
    Scans universe for top 20 stocks with unusual options volume, identifies highest-volume
    single-leg Calls and Puts, classifies bid/ask/midpoint prints, and compares stock move/RVOL.
    """
    in_opening_window = SCAN_WINDOW_START <= now.time() <= SCAN_WINDOW_END
    window_tag = "OPENING_0945_1000_ET" if in_opening_window else "INTRADAY_RECHECK"

    raw_5m = yf.download(
        tickers=sorted(set(s.upper() for s in universe)),
        period="5d",
        interval="5m",
        group_by="ticker",
        progress=False,
        auto_adjust=False,
        threads=True,
    )

    stock_flow_rows: list[tuple[float, str, dict]] = []
    for sym in sorted(set(s.upper() for s in universe)):
        try:
            if raw_5m is None or raw_5m.empty:
                continue
            if isinstance(raw_5m.columns, pd.MultiIndex):
                if sym not in raw_5m.columns.get_level_values(0):
                    continue
                df_5m = raw_5m[sym].dropna(subset=["Close"]).copy()
            else:
                df_5m = raw_5m.dropna(subset=["Close"]).copy()

            if df_5m.empty or len(df_5m) < 20:
                continue

            spot = float(df_5m["Close"].iloc[-1])
            if not np.isfinite(spot) or spot <= 0:
                continue

            idx_est = df_5m.index.tz_convert(SESSION_TZ) if df_5m.index.tzinfo else df_5m.index
            today_df = df_5m[idx_est.date == now.date()]
            day_open = float(today_df["Open"].iloc[0]) if not today_df.empty else float(df_5m["Open"].iloc[-1])
            stock_chg_pct = round(((spot - day_open) / max(day_open, 1e-6)) * 100.0, 2)

            vol_s = df_5m["Volume"].fillna(0.0)
            recent_v = float(vol_s.iloc[-3:].mean())
            base_v = float(vol_s.iloc[-53:-3].replace(0, np.nan).mean() or 1.0)
            stock_rvol = round(recent_v / max(base_v, 1.0), 2)

            tk = yf.Ticker(sym)
            exps = list(tk.options or ())
            if not exps:
                continue

            chosen_exp = exps[0]
            for exp_s in exps:
                d_days = (datetime.strptime(exp_s, "%Y-%m-%d").date() - now.date()).days
                if 0 <= d_days <= 14:
                    chosen_exp = exp_s
                    break

            chain = tk.option_chain(chosen_exp)
            call_picks = _top_contracts_from_df(
                chain.calls, sym, "CALL", chosen_exp, stock_chg_pct, stock_rvol
            )
            put_picks = _top_contracts_from_df(
                chain.puts, sym, "PUT", chosen_exp, stock_chg_pct, stock_rvol
            )

            all_picks = call_picks + put_picks
            if not all_picks:
                continue

            total_unusual_vol = sum(p.contract_volume for p in all_picks)
            top_call = call_picks[0] if call_picks else None
            top_put = put_picks[0] if put_picks else None
            best_contract = max(all_picks, key=lambda p: (p.contract_volume, p.vol_oi_ratio))

            flow_score = float(total_unusual_vol) * max(best_contract.vol_oi_ratio, 1.0) * (1.0 + min(abs(stock_chg_pct), 10.0) * 0.1)
            stock_flow_rows.append(
                (
                    flow_score,
                    sym,
                    {
                        "window": window_tag,
                        "spot": round(spot, 2),
                        "stock_chg_pct": stock_chg_pct,
                        "stock_rvol": stock_rvol,
                        "total_unusual_vol": total_unusual_vol,
                        "top_call": top_call.__dict__ if top_call else None,
                        "top_put": top_put.__dict__ if top_put else None,
                        "best_contract": best_contract,
                        "df_5m": df_5m,
                    },
                )
            )
        except Exception:
            continue

    stock_flow_rows.sort(key=lambda item: item[0], reverse=True)
    top_20 = stock_flow_rows[:top_n_stocks]

    result: dict[str, dict] = {}
    print(f"[UOA SCAN {window_tag} @ {now.strftime('%H:%M %Z')}] Top {len(top_20)} unusual options stocks:")
    for rank, (_, sym, info) in enumerate(top_20, start=1):
        bc: UnusualContractPick = info["best_contract"]
        result[sym] = info
        print(
            f"  #{rank:02d} {sym} | Spot={info['spot']:.2f} ({info['stock_chg_pct']:+.2f}%, RVOL={info['stock_rvol']:.2f}x) | "
            f"Top {bc.opt_side}: {bc.contract_symbol} Vol={bc.contract_volume} OI={bc.open_interest} "
            f"(V/OI={bc.vol_oi_ratio:.2f}x, {bc.quote_side} @ {bc.last_price:.2f} [{bc.bid:.2f}/{bc.ask:.2f}])"
        )
    return result


# ==========================================
# 2. SQLITE LEDGER & RCA AVOIDANCE TABLES
# ==========================================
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
            active_stop_pct REAL NOT NULL DEFAULT -1.5,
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
            symbol TEXT NOT NULL,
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


def can_enter_single_leg_stock(
    conn: sqlite3.Connection,
    symbol: str,
    candidate_side: str,
    now: datetime,
) -> tuple[bool, str]:
    today_date = now.date()
    side = normalize_side(candidate_side)

    if count_trades_opened_today(conn, now) >= MAX_TRADES_PER_DAY:
        return False, f"DAILY_MAX_TRADES_REACHED ({MAX_TRADES_PER_DAY})"

    rows = conn.execute(
        """
        SELECT symbol, side, pnl, closed_at
        FROM trades
        WHERE status = 'CLOSED'
          AND closed_at IS NOT NULL
        ORDER BY closed_at ASC, id ASC
        """
    ).fetchall()

    consecutive_losses = 0
    last_loss_key: dict[tuple[str, str], datetime] = {}

    for r in rows:
        closed_dt = _parse_iso_dt(r["closed_at"])
        if closed_dt is None or closed_dt.date() != today_date:
            continue

        norm_side = normalize_side(r["side"])
        sym = str(r["symbol"] or "").upper()
        if float(r["pnl"] or 0.0) < 0:
            consecutive_losses += 1
            last_loss_key[(sym, norm_side)] = closed_dt
        else:
            consecutive_losses = 0

    if consecutive_losses >= MAX_CONSECUTIVE_LOSSES_PER_DAY:
        return False, f"DAILY_STOP_2_CONSECUTIVE_LOSSES ({consecutive_losses})"

    last_dt = last_loss_key.get((symbol.upper(), side))
    if last_dt is not None:
        elapsed_mins = (now - last_dt).total_seconds() / 60.0
        if elapsed_mins < SAME_SYMBOL_COOLDOWN_MINUTES:
            remaining = SAME_SYMBOL_COOLDOWN_MINUTES - elapsed_mins
            return False, f"SAME_STOCK_COOLDOWN ({symbol} {side}, {remaining:.1f}m left)"

    return True, "ALLOWED"


def classify_failed_trade_rca(
    trade: dict,
    exit_reason: str,
    pnl_pct: float,
    now: datetime,
) -> tuple[str, str, int, float | None, float | None]:
    sym = str(trade.get("symbol") or "").upper()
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
        if side == "LONG" and (spot < ema50 or spot < vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"{sym} LONG below trend anchor (spot={spot:.2f}, ema50={ema50:.2f}, vwap={vwap:.2f}).",
                60,
                None,
                None,
            )
        if side == "SHORT" and (spot > ema50 or spot > vwap):
            return (
                "COUNTER_TREND_TRAP",
                f"{sym} SHORT above trend anchor (spot={spot:.2f}, ema50={ema50:.2f}, vwap={vwap:.2f}).",
                60,
                None,
                None,
            )

    if "TIME_STOP_STALL" in exit_reason or adx < 22.0:
        return (
            "CHOP_WHIPSAW_STALL",
            f"{sym} stalled/whipsawed in low-momentum regime (ADX={adx:.1f}, exit={exit_reason}, pnl={pnl_pct:+.1f}%).",
            45,
            24.0,
            None,
        )

    if ema9_dist_atr > 1.35 or (side == "LONG" and rsi > 70.0) or (side == "SHORT" and rsi < 30.0):
        return (
            "OVEREXTENDED_CHASE",
            f"{sym} chased extended candle (dist_ema9={ema9_dist_atr:.2f} ATR, RSI={rsi:.1f}).",
            45,
            None,
            None,
        )

    return (
        "MOMENTUM_REVERSAL",
        f"{sym} {side} ({setup_type}) reversed after {held_mins:.1f}m ({exit_reason}, {pnl_pct:+.1f}%).",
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
            trade_id, session_date, symbol, side, setup_type,
            rca_code, rca_summary, avoid_until,
            min_adx_override, min_score_override, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(trade["id"]),
            now.strftime("%Y-%m-%d"),
            str(trade.get("symbol") or "").upper(),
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
    symbol: str,
    candidate_side: str,
    candidate_setup: str,
    current_adx: float,
    current_tech_score: float,
    ema9_dist_atr: float,
    now: datetime,
) -> tuple[bool, str, list[str]]:
    today_str = now.strftime("%Y-%m-%d")
    sym = symbol.upper()
    side = normalize_side(candidate_side)
    setup = (candidate_setup or "UNKNOWN").strip().upper()

    rows = conn.execute(
        """
        SELECT symbol, side, setup_type, rca_code, rca_summary, avoid_until,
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
        r_sym = str(r["symbol"] or "").upper()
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

        if r_sym == sym and r_code == "OVEREXTENDED_CHASE" and ema9_dist_atr > 1.15:
            return (
                False,
                f"RCA_BLOCK ({sym} {r_code}): stretched {ema9_dist_atr:.2f} ATR from EMA9",
                warnings,
            )

        avoid_dt = _parse_iso_dt(avoid_raw)
        if avoid_dt is not None and now < avoid_dt:
            if r_sym == sym and (r_side == side or (r_setup and r_setup == setup)):
                mins_left = (avoid_dt - now).total_seconds() / 60.0
                return (
                    False,
                    f"RCA_COOLDOWN ({sym} {r_code} on {r_side}/{r_setup}, {mins_left:.1f}m left)",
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


def detect_reversal_or_counter_trend_trap(
    side: str,
    spot: float,
    prev_close: float,
    ema9: float,
    prev_ema9: float,
    ema21: float,
    ema50: float,
    vwap: float,
    rsi: float,
    prev_rsi: float,
    adx: float,
    plus_di: float,
    minus_di: float,
    ema9_dist_atr: float,
) -> tuple[bool, str]:
    s = normalize_side(side)

    if s == "LONG":
        if spot < ema50 or spot < vwap:
            return True, f"COUNTER_TREND_TRAP (LONG below EMA50={ema50:.2f} or VWAP={vwap:.2f})"
        if ema21 < ema50 and adx >= MIN_ADX_TREND:
            return True, f"COUNTER_TREND_TRAP (EMA21={ema21:.2f} < EMA50={ema50:.2f}, ADX={adx:.1f})"
        if adx >= 22.0 and minus_di > plus_di:
            return True, f"COUNTER_TREND_TRAP (ADX={adx:.1f} with -DI={minus_di:.1f} > +DI={plus_di:.1f})"
        if rsi >= 70.0 and rsi < prev_rsi:
            return True, f"MOMENTUM_REVERSAL (RSI rolled over at {rsi:.1f} from {prev_rsi:.1f})"
        if spot < ema9 and prev_close >= prev_ema9 and ema9_dist_atr > 1.1:
            return True, f"MOMENTUM_REVERSAL (lost EMA9 after {ema9_dist_atr:.2f} ATR stretch)"

    elif s == "SHORT":
        if spot > ema50 or spot > vwap:
            return True, f"COUNTER_TREND_TRAP (SHORT above EMA50={ema50:.2f} or VWAP={vwap:.2f})"
        if ema21 > ema50 and adx >= MIN_ADX_TREND:
            return True, f"COUNTER_TREND_TRAP (EMA21={ema21:.2f} > EMA50={ema50:.2f}, ADX={adx:.1f})"
        if adx >= 22.0 and plus_di > minus_di:
            return True, f"COUNTER_TREND_TRAP (ADX={adx:.1f} with +DI={plus_di:.1f} > -DI={minus_di:.1f})"
        if rsi <= 30.0 and rsi > prev_rsi:
            return True, f"MOMENTUM_REVERSAL (RSI hooked up at {rsi:.1f} from {prev_rsi:.1f})"
        if spot > ema9 and prev_close <= prev_ema9 and ema9_dist_atr > 1.1:
            return True, f"MOMENTUM_REVERSAL (reclaimed EMA9 after {ema9_dist_atr:.2f} ATR drop)"

    return False, "CLEAR"


# ==========================================
# 3. PROFIT LOCK, STALL EXIT & TRADE EXECUTION
# ==========================================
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
            unlocked_event = f"TRAIL_STAGE_{current_stage}_LOCK_+{target_floor_pct:.1f}%"

    elif current_pnl_pct >= BREAKEVEN_TRIGGER_PCT and current_stage < 1:
        current_stage = 1
        active_stop_pct = max(active_stop_pct, 0.0)
        unlocked_event = "BE_1_0_AT_0%"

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
        return True, f"TIME_STOP_STALL_{int(STALL_EXIT_MINUTES)}M ({current_pnl_pct:+.2f}%)"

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
    signal: StockTradeSignal,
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
            signal.symbol.upper(),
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
    side = normalize_side(trade.get("side") or "")
    realized_pnl = (
        (float(exit_price) - entry_price) * qty
        if side == "LONG"
        else (entry_price - float(exit_price)) * qty
    )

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
            round(float(realized_pnl), 2),
            round(float(pnl_pct), 2),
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


# ==========================================
# 4. TECHNICAL SCORE & SIGNAL EVALUATION
# ==========================================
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
    preferred_side: str | None = None,
) -> tuple[float, str | None, str, dict]:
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

    if preferred_side == "LONG" and not bullish_regime:
        return 0.0, None, "FLOW_REGIME_MISMATCH", metrics
    if preferred_side == "SHORT" and not bearish_regime:
        return 0.0, None, "FLOW_REGIME_MISMATCH", metrics
    if not bullish_regime and not bearish_regime:
        return 0.0, None, "CHOP_OR_COUNTER_TREND", metrics

    recent_high = float(recent["High"].max())
    recent_low = float(recent["Low"].min())
    tech_score = 0.0
    setup_type = "UNUSUAL_FLOW_TREND"

    if bullish_regime:
        side = "LONG"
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
        side = "SHORT"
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


def detect_stock_signal_from_uoa(
    conn: sqlite3.Connection,
    symbol: str,
    flow_info: dict,
    now: datetime,
) -> StockTradeSignal | None:
    df_5m = flow_info.get("df_5m")
    if df_5m is None or len(df_5m) < 55:
        return None

    best_c: UnusualContractPick = flow_info["best_contract"]
    preferred_side = "LONG" if best_c.opt_side == "CALL" else "SHORT"

    ind = compute_chart_indicators(df_5m)
    last = ind.iloc[-1]
    prev = ind.iloc[-2]

    spot = float(last["Close"])
    if not np.isfinite(spot) or spot <= 0:
        return None

    prev_close = float(prev["Close"])
    ema9 = float(last["ema9"])
    prev_ema9 = float(prev["ema9"])
    ema21 = float(last["ema21"])
    ema50 = float(last["ema50"])
    vwap = float(last["vwap"])
    rsi = float(last["rsi"])
    prev_rsi = float(prev["rsi"])
    atr = max(float(last["atr"]), 0.1)
    plus_di = float(last["plus_di"])
    minus_di = float(last["minus_di"])
    adx = float(last["adx"])
    ema9_dist_atr = abs(spot - ema9) / atr

    today_bars = (
        ind[ind.index.tz_convert(SESSION_TZ).date == now.date()]
        if ind.index.tzinfo is not None
        else ind[ind.index.date == now.date()]
    )
    session_open = float(today_bars["Open"].iloc[0]) if not today_bars.empty else spot

    tech_score, allowed_side, setup_type, metrics = compute_technical_score(
        ind=ind,
        session_open=session_open,
        preferred_side=preferred_side,
    )
    if allowed_side is None:
        return None

    is_trap, trap_reason = detect_reversal_or_counter_trend_trap(
        side=allowed_side,
        spot=spot,
        prev_close=prev_close,
        ema9=ema9,
        prev_ema9=prev_ema9,
        ema21=ema21,
        ema50=ema50,
        vwap=vwap,
        rsi=rsi,
        prev_rsi=prev_rsi,
        adx=adx,
        plus_di=plus_di,
        minus_di=minus_di,
        ema9_dist_atr=ema9_dist_atr,
    )
    if is_trap:
        print(f"[TRAP SKIP] {symbol} {allowed_side} {setup_type}: {trap_reason}")
        return None

    if tech_score <= MIN_TECH_SCORE:
        return None

    allowed_rca, rca_reason, _ = check_rca_avoidance_rules(
        conn=conn,
        symbol=symbol,
        candidate_side=allowed_side,
        candidate_setup=setup_type,
        current_adx=adx,
        current_tech_score=tech_score,
        ema9_dist_atr=ema9_dist_atr,
        now=now,
    )
    if not allowed_rca:
        print(f"[SKIP ENTRY] {symbol} {rca_reason}")
        return None

    metrics.update(
        {
            "contract_symbol": best_c.contract_symbol,
            "opt_side": best_c.opt_side,
            "contract_volume": best_c.contract_volume,
            "open_interest": best_c.open_interest,
            "vol_oi_ratio": best_c.vol_oi_ratio,
            "quote_side": best_c.quote_side,
            "stock_chg_pct": flow_info["stock_chg_pct"],
            "stock_rvol": flow_info["stock_rvol"],
        }
    )

    qty = max(1, int((STARTING_CAPITAL * MAX_POSITION_PCT) // spot))
    return StockTradeSignal(
        symbol=symbol.upper(),
        side=allowed_side,
        entry_price=round(spot, 2),
        qty=qty,
        confidence=tech_score,
        setup_type=setup_type,
        entry_context=metrics,
    )


def compute_pnl_pct(trade: dict, current_price: float) -> float:
    entry_price = float(trade["entry_price"])
    if entry_price <= 0:
        return 0.0
    side = normalize_side(trade.get("side") or "")
    if side == "SHORT":
        return ((entry_price - float(current_price)) / entry_price) * 100.0
    return ((float(current_price) - entry_price) / entry_price) * 100.0


def run_cycle(
    conn: sqlite3.Connection,
    symbols: list[str],
    now_dt: datetime | None = None,
    test_mode: bool = False,
) -> None:
    now = _session_now(now_dt)
    open_trade = get_open_trade(conn)
    uoa_map = scan_unusual_options_activity(universe=symbols, now=now, top_n_stocks=TOP_UNUSUAL_STOCKS)

    if open_trade is not None:
        sym = str(open_trade["symbol"]).upper()
        info = uoa_map.get(sym)
        df_open = info["df_5m"] if info and info.get("df_5m") is not None else None
        if df_open is None:
            raw_one = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False)
            if raw_one is not None and not raw_one.empty:
                if isinstance(raw_one.columns, pd.MultiIndex):
                    raw_one.columns = raw_one.columns.get_level_values(0)
                df_open = raw_one.dropna(subset=["Close"])

        if df_open is not None and len(df_open) >= 55:
            ind_open = compute_chart_indicators(df_open)
            last_b = ind_open.iloc[-1]
            prev_b = ind_open.iloc[-2]
            mark_price = float(last_b["Close"])
            pnl_pct = compute_pnl_pct(open_trade, mark_price)

            atr_b = max(float(last_b["atr"]), 0.1)
            dist_b = abs(mark_price - float(last_b["ema9"])) / atr_b
            is_trap_open, raw_trap_reason = detect_reversal_or_counter_trend_trap(
                side=open_trade["side"],
                spot=mark_price,
                prev_close=float(prev_b["Close"]),
                ema9=float(last_b["ema9"]),
                prev_ema9=float(prev_b["ema9"]),
                ema21=float(last_b["ema21"]),
                ema50=float(last_b["ema50"]),
                vwap=float(last_b["vwap"]),
                rsi=float(last_b["rsi"]),
                prev_rsi=float(prev_b["rsi"]),
                adx=float(last_b["adx"]),
                plus_di=float(last_b["plus_di"]),
                minus_di=float(last_b["minus_di"]),
                ema9_dist_atr=dist_b,
            )
            trap_exit = is_trap_open and (pnl_pct > 0.0 or int(open_trade.get("lock_stage") or 0) > 0)
            trap_reason = f"TRAP_OR_REVERSAL_EXIT ({raw_trap_reason})"

            eod_close, eod_reason = should_force_close_eod(now)
            if eod_close and eod_reason:
                rca_code, rca_summary = close_single_leg_trade(
                    conn, open_trade, mark_price, pnl_pct, eod_reason, now
                )
                print(f"[CLOSE] id={open_trade['id']} {sym} reason={eod_reason} pnl={pnl_pct:+.2f}%")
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
                    print(f"[LOCK] id={open_trade['id']} {sym} {unlocked_event} stop={active_stop_pct:+.2f}%")

                stall_exit, stall_reason = should_exit_on_stall(open_trade, pnl_pct, now)

                if pnl_pct >= PROFIT_TARGET_PCT:
                    rca_code, rca_summary = close_single_leg_trade(
                        conn, open_trade, mark_price, pnl_pct, "TARGET_HIT", now
                    )
                    print(f"[CLOSE] id={open_trade['id']} {sym} reason=TARGET_HIT pnl={pnl_pct:+.2f}%")
                    if rca_code:
                        print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                    open_trade = None
                elif trap_exit:
                    rca_code, rca_summary = close_single_leg_trade(
                        conn, open_trade, mark_price, pnl_pct, trap_reason, now
                    )
                    print(f"[CLOSE] id={open_trade['id']} {sym} reason={trap_reason} pnl={pnl_pct:+.2f}%")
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
                    print(f"[CLOSE] id={open_trade['id']} {sym} reason={exit_reason} pnl={pnl_pct:+.2f}%")
                    if rca_code:
                        print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                    open_trade = None
                elif stall_exit and stall_reason:
                    rca_code, rca_summary = close_single_leg_trade(
                        conn, open_trade, mark_price, pnl_pct, stall_reason, now
                    )
                    print(f"[CLOSE] id={open_trade['id']} {sym} reason={stall_reason} pnl={pnl_pct:+.2f}%")
                    if rca_code:
                        print(f"[RCA] id={open_trade['id']} {rca_code}: {rca_summary}")
                    open_trade = None

    if open_trade is not None:
        return

    past_cutoff, cutoff_reason = is_past_eod_entry_cutoff(now)
    if past_cutoff and not test_mode:
        print(f"[SKIP ENTRY] {cutoff_reason}")
        return

    candidates: list[StockTradeSignal] = []
    for sym, info in uoa_map.items():
        sig = detect_stock_signal_from_uoa(conn=conn, symbol=sym, flow_info=info, now=now)
        if sig is not None:
            candidates.append(sig)

    candidates.sort(key=lambda s: s.confidence, reverse=True)
    for signal in candidates:
        allowed, guard_reason = can_enter_single_leg_stock(
            conn=conn, symbol=signal.symbol, candidate_side=signal.side, now=now
        )
        if not allowed:
            print(f"[SKIP ENTRY] {signal.symbol} {signal.side} blocked: {guard_reason}")
            continue

        if test_mode:
            print(
                f"[TEST SIGNAL] {signal.symbol} {signal.side} qty={signal.qty} "
                f"@ {signal.entry_price} (tech_score={signal.confidence:.1f}, setup={signal.setup_type})"
            )
            return

        trade_id = open_single_leg_trade(conn, signal=signal, now=now)
        print(
            f"[OPEN] id={trade_id} {signal.symbol} {signal.side} qty={signal.qty} "
            f"@ {signal.entry_price} (tech_score={signal.confidence:.1f}, setup={signal.setup_type})"
        )
        return


def run_burst_loop(
    symbols: list[str],
    burst_minutes: int = 15,
    interval_seconds: int = 300,
    test_mode: bool = False,
) -> None:
    conn = init_db(DB_PATH)
    try:
        cycles = max(1, burst_minutes * 60 // max(1, interval_seconds))
        for idx in range(cycles):
            run_cycle(conn, symbols=symbols, test_mode=test_mode)
            if idx < cycles - 1 and not test_mode:
                pytime.sleep(interval_seconds)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unusual-options-driven single-leg stock paper trading agent (no AI)"
    )
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SCAN_UNIVERSE)
    parser.add_argument("--burst-minutes", type=int, default=15)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if os.environ.get("DRY_RUN") == "true":
        args.test = True

    run_burst_loop(
        symbols=args.symbols,
        burst_minutes=args.burst_minutes,
        interval_seconds=args.interval_seconds,
        test_mode=args.test,
    )


if __name__ == "__main__":
    main()
