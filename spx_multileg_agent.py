import argparse
import base64
import html
import json
import math
import os
import sqlite3
import time as pytime
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import mplfinance as mpf
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION & CAPITAL PROTECTION LIMITS
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "spx_trades.db")
CHART_PATH = os.path.join(BASE_DIR, "spx_multileg_chart.png")
EST = ZoneInfo("America/New_York")
MARKET_CLOSE_TIME = time(16, 0)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

STARTING_CAPITAL = 5000.0
MAX_RISK_PER_TRADE_PCT = 0.30
MAX_RISK_PER_TRADE_USD = STARTING_CAPITAL * MAX_RISK_PER_TRADE_PCT
SPX_WING_WIDTH = 10.0
CONTRACT_MULTIPLIER = 100.0
FIXED_CONTRACTS = 1
FEE_PER_LEG_ROUNDTRIP = 1.45

MAX_TRADES_PER_DAY = 15
POST_SL_COOLDOWN_MINS = 15
OPEN_TRADE_POLL_SECS = 60

ENTRY_START = time(9, 40)
ENTRY_CUTOFF = time(15, 50)
FORCE_EXIT_TIME = time(15, 50)

DEBIT_TARGET_PCT = 0.35
DEBIT_SL_PCT = 0.22
BREAKEVEN_LOCK_PCT = 0.12
TRAIL_TRIGGER_PCT = 0.20
TRAIL_STEP_PCT = 0.06

CREDIT_TARGET_DECAY_PCT = 0.50
CREDIT_SL_MULT = 2.0
CREDIT_BE_DECAY_PCT = 0.25
CREDIT_BE_LOCK_DECAY_PCT = 0.05

STOP_OUT_REASONS = ("DEBIT_STOP_OR_TRAIL", "CREDIT_STOP_OR_BE")


@dataclass
class SPXSignal:
    strategy: str
    is_debit: bool
    regime: str
    confidence: int
    rationale: str
    spot: float
    vix: float
    dte: int
    exp_date: str | None
    contract_symbol: str
    short_put: float | None
    long_put: float | None
    short_call: float | None
    long_call: float | None
    entry_price: float
    max_risk_usd: float


# ==========================================
# DATABASE INITIALIZATION & STATE QUERIES
# ==========================================
def init_db():
    existed = os.path.exists(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            exit_time TEXT,
            strategy TEXT NOT NULL,
            is_debit INTEGER NOT NULL,
            regime TEXT NOT NULL,
            confidence INTEGER NOT NULL,
            rationale TEXT,
            dte INTEGER NOT NULL,
            exp_date TEXT,
            contract_symbol TEXT NOT NULL,
            spot_entry REAL NOT NULL,
            spot_exit REAL,
            vix_entry REAL NOT NULL,
            short_put REAL,
            long_put REAL,
            short_call REAL,
            long_call REAL,
            contracts INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            exit_price REAL,
            best_low_credit REAL,
            peak_debit_price REAL,
            peak_profit_pct REAL DEFAULT 0.0,
            stop_price REAL NOT NULL,
            be_locked INTEGER DEFAULT 0,
            max_risk_usd REAL NOT NULL,
            fees_usd REAL DEFAULT 0.0,
            pnl_usd REAL DEFAULT 0.0,
            equity_after REAL,
            status TEXT NOT NULL,
            exit_reason TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS trade_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER NOT NULL,
            event_time TEXT NOT NULL,
            event_type TEXT NOT NULL,
            spot REAL NOT NULL,
            option_price REAL NOT NULL,
            stop_price REAL NOT NULL,
            pnl_usd REAL NOT NULL,
            equity_snapshot REAL NOT NULL,
            note TEXT,
            FOREIGN KEY (trade_id) REFERENCES paper_trades(id)
        )
    """)
    cur.execute("PRAGMA table_info(paper_trades)")
    cols = {row[1] for row in cur.fetchall()}
    if "exp_date" not in cols:
        cur.execute("ALTER TABLE paper_trades ADD COLUMN exp_date TEXT")
    if "equity_after" not in cols:
        cur.execute("ALTER TABLE paper_trades ADD COLUMN equity_after REAL")
    if "be_locked" not in cols:
        cur.execute("ALTER TABLE paper_trades ADD COLUMN be_locked INTEGER DEFAULT 0")
    conn.commit()

    cur.execute("SELECT COUNT(*), COALESCE(SUM(CASE WHEN status = 'OPEN' THEN 1 ELSE 0 END), 0) FROM paper_trades")
    total_trades, open_trades = cur.fetchone()
    open_rows = cur.execute(
        "SELECT id, strategy, entry_time, entry_price FROM paper_trades WHERE status = 'OPEN' ORDER BY id ASC"
    ).fetchall()
    conn.close()

    open_summary = (
        ", ".join(f"#{r[0]} {r[1]} @ ${r[3]:.2f} ({r[2]})" for r in open_rows) if open_rows else "none"
    )
    print(
        f"[DB] path={DB_PATH} | existed={existed} | total_trades={total_trades} "
        f"| open_trades={open_trades} [{open_summary}]"
    )


def get_capital_snapshot(unrealized_pnl: float = 0.0) -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS realized_pnl FROM paper_trades WHERE status = 'CLOSED'")
    realized_pnl = float(cur.fetchone()["realized_pnl"])

    cur.execute("SELECT COALESCE(SUM(max_risk_usd), 0.0) AS open_risk, COUNT(*) AS open_cnt FROM paper_trades WHERE status = 'OPEN'")
    open_row = cur.fetchone()
    open_risk = float(open_row["open_risk"])
    open_cnt = int(open_row["open_cnt"])
    conn.close()

    equity = round(STARTING_CAPITAL + realized_pnl, 2)
    live_equity = round(equity + unrealized_pnl, 2)
    available_cash = round(equity - open_risk, 2)
    return {
        "starting": round(STARTING_CAPITAL, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "equity": equity,
        "live_equity": live_equity,
        "open_risk": round(open_risk, 2),
        "available_cash": available_cash,
        "open_cnt": open_cnt,
    }


def format_capital_line(unrealized_pnl: float = 0.0) -> str:
    cap = get_capital_snapshot(unrealized_pnl=unrealized_pnl)
    if cap["open_cnt"] > 0:
        return (
            f"Capital: <b>${cap['live_equity']:.2f}</b> "
            f"(Closed: ${cap['equity']:.2f} | Open P&amp;L: ${cap['unrealized_pnl']:+.2f} | Avail: ${cap['available_cash']:.2f})"
        )
    return (
        f"Capital: <b>${cap['equity']:.2f}</b> "
        f"(Start: ${cap['starting']:.2f} | Net P&amp;L: ${cap['realized_pnl']:+.2f})"
    )


def log_trade_event(
    conn: sqlite3.Connection,
    trade_id: int,
    now_est: datetime,
    event_type: str,
    spot: float,
    option_price: float,
    stop_price: float,
    pnl_usd: float,
    equity_snapshot: float,
    note: str = "",
):
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO trade_events (
            trade_id, event_time, event_type, spot, option_price, stop_price, pnl_usd, equity_snapshot, note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            trade_id,
            now_est.strftime("%Y-%m-%d %H:%M:%S"),
            event_type,
            round(spot, 2),
            round(option_price, 2),
            round(stop_price, 2),
            round(pnl_usd, 2),
            round(equity_snapshot, 2),
            note,
        ),
    )


def get_account_state(today_str: str, now_est: datetime) -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS total_pnl FROM paper_trades WHERE status = 'CLOSED'")
    total_pnl = float(cur.fetchone()["total_pnl"])

    cur.execute(
        "SELECT COUNT(*) AS cnt FROM paper_trades WHERE trade_date = ?",
        (today_str,),
    )
    trades_today = int(cur.fetchone()["cnt"])

    cur.execute(
        """
        SELECT id, exit_time, exit_reason
        FROM paper_trades
        WHERE trade_date = ? AND status = 'CLOSED' AND exit_time IS NOT NULL
        ORDER BY id DESC LIMIT 1
        """,
        (today_str,),
    )
    last_closed = cur.fetchone()
    in_cooldown = False
    cooldown_left_mins = 0.0
    cooldown_until_str = ""
    if last_closed and last_closed["exit_reason"] in STOP_OUT_REASONS:
        try:
            exit_dt = datetime.strptime(f"{today_str} {last_closed['exit_time']}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=EST)
            cooldown_end_dt = exit_dt + timedelta(minutes=POST_SL_COOLDOWN_MINS)
            remaining_secs = (cooldown_end_dt - now_est).total_seconds()
            if remaining_secs > 0:
                in_cooldown = True
                cooldown_left_mins = round(remaining_secs / 60.0, 2)
                cooldown_until_str = cooldown_end_dt.strftime("%H:%M:%S EST")
        except Exception:
            pass

    cur.execute("SELECT * FROM paper_trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
    open_trade = cur.fetchone()
    conn.close()

    return {
        "equity": round(STARTING_CAPITAL + total_pnl, 2),
        "trades_today": trades_today,
        "in_cooldown": in_cooldown,
        "cooldown_left_mins": cooldown_left_mins,
        "cooldown_until_str": cooldown_until_str,
        "last_stop_trade_id": int(last_closed["id"]) if last_closed and last_closed["exit_reason"] in STOP_OUT_REASONS else None,
        "open_trade": dict(open_trade) if open_trade else None,
    }


def get_win_stats() -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
            COUNT(*) AS closed_count,
            SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN pnl_usd <= 0 THEN 1 ELSE 0 END) AS losses,
            COALESCE(SUM(pnl_usd), 0.0) AS net_pnl
        FROM paper_trades
        WHERE status = 'CLOSED'
        """
    )
    row = cur.fetchone()
    conn.close()
    closed = int(row["closed_count"] or 0)
    wins = int(row["wins"] or 0)
    losses = int(row["losses"] or 0)
    net_pnl = float(row["net_pnl"] or 0.0)
    win_rate = (wins / closed * 100.0) if closed > 0 else 0.0
    return {
        "closed": closed,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "net_pnl": round(net_pnl, 2),
    }


def get_exit_reason_stats() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
            COALESCE(exit_reason, 'UNKNOWN') AS reason,
            COUNT(*) AS cnt,
            SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS wins,
            COALESCE(SUM(pnl_usd), 0.0) AS pnl
        FROM paper_trades
        WHERE status = 'CLOSED'
        GROUP BY COALESCE(exit_reason, 'UNKNOWN')
        ORDER BY cnt DESC, reason ASC
        """
    )
    rows = cur.fetchall()
    conn.close()
    out = []
    for r in rows:
        cnt = int(r["cnt"] or 0)
        wins = int(r["wins"] or 0)
        wr = round((wins / cnt * 100.0), 1) if cnt > 0 else 0.0
        out.append({
            "reason": str(r["reason"]),
            "count": cnt,
            "wins": wins,
            "win_rate": wr,
            "pnl": round(float(r["pnl"] or 0.0), 2),
        })
    return out


# ==========================================
# TELEGRAM & CHARTING
# ==========================================
def send_telegram_message(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=15,
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"[WARN] Telegram sendMessage failed: {exc}")


def send_telegram_photo(photo_path: str, caption: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    if not os.path.exists(photo_path):
        send_telegram_message(caption)
        return
    try:
        with open(photo_path, "rb") as img:
            resp = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                files={"photo": img},
                timeout=20,
            )
            resp.raise_for_status()
    except Exception as exc:
        print(f"[WARN] Telegram sendPhoto failed ({exc}); sending text fallback.")
        send_telegram_message(caption)


def generate_chart(
    df: pd.DataFrame,
    title: str,
    spot: float,
    sp: float | None = None,
    lp: float | None = None,
    sc: float | None = None,
    lc: float | None = None,
) -> str | None:
    try:
        plot_df = df.tail(60).copy()
        if plot_df.empty or len(plot_df) < 5:
            return None
        if not isinstance(plot_df.index, pd.DatetimeIndex):
            plot_df.index = pd.to_datetime(plot_df.index)
        if plot_df.index.tz is not None:
            plot_df.index = plot_df.index.tz_convert(EST).tz_localize(None)

        ema9 = plot_df["Close"].ewm(span=9, adjust=False).mean()
        ema21 = plot_df["Close"].ewm(span=21, adjust=False).mean()
        addplots = [
            mpf.make_addplot(ema9, color="#00e5ff", width=1.0),
            mpf.make_addplot(ema21, color="#ff9100", width=1.2),
        ]
        if "VWAP" in plot_df.columns and plot_df["VWAP"].notna().any():
            addplots.append(mpf.make_addplot(plot_df["VWAP"], color="#d500f9", width=1.1, linestyle="--"))

        hlines_vals, hlines_colors, hlines_styles = [], [], []
        for lvl, col, sty in [
            (lp, "#2ca02c", "--"),
            (sp, "#98df8a", "-."),
            (sc, "#ff9896", "-."),
            (lc, "#d62728", "--"),
            (spot, "#ffd54f", ":"),
        ]:
            if lvl is not None and not math.isnan(lvl):
                hlines_vals.append(float(lvl))
                hlines_colors.append(col)
                hlines_styles.append(sty)

        hlines_arg = (
            dict(hlines=hlines_vals, colors=hlines_colors, linestyle=hlines_styles, linewidths=1.0, alpha=0.85)
            if hlines_vals
            else None
        )
        style_cfg = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mpf.make_marketcolors(up="#26a69a", down="#ef5350", edge="inherit", wick="inherit"),
        )
        mpf.plot(
            plot_df,
            type="candle",
            style=style_cfg,
            addplot=addplots,
            hlines=hlines_arg,
            volume=False,
            title=title,
            ylabel="SPX",
            figsize=(10, 5.5),
            savefig=dict(fname=CHART_PATH, dpi=150, bbox_inches="tight"),
        )
        return CHART_PATH
    except Exception as exc:
        print(f"[WARN] Chart generation failed: {exc}")
        return None


# ==========================================
# MARKET DATA, INDICATORS & ^SPX CHAIN (1-5 DTE)
# ==========================================
def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    return out.dropna(subset=["Close"])


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    close = out["Close"].astype(float)
    vol = out["Volume"].astype(float) if "Volume" in out.columns else pd.Series(0.0, index=out.index)

    out["EMA_9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA_21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    plus_dm = high.diff().where(lambda x: (x > (-low.diff())) & (x > 0), 0.0)
    minus_dm = (-low.diff()).where(lambda x: ((-low.diff()) > high.diff()) & ((-low.diff()) > 0), 0.0)
    atr14 = tr.rolling(14).mean().replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.rolling(14).mean() / atr14)
    minus_di = 100.0 * (minus_dm.rolling(14).mean() / atr14)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    out["ADX_14"] = dx.rolling(14).mean().fillna(20.0)

    tp = (high + low + close) / 3.0
    if isinstance(out.index, pd.DatetimeIndex):
        est_idx = out.index.tz_convert(EST) if out.index.tz is not None else out.index.tz_localize(EST)
        day_keys = est_idx.strftime("%Y-%m-%d")
    else:
        day_keys = pd.Series("day", index=out.index)

    if float(vol.sum()) > 0:
        pv = tp * vol
        out["VWAP"] = pv.groupby(day_keys).cumsum() / vol.groupby(day_keys).cumsum().replace(0.0, np.nan)
    else:
        out["VWAP"] = tp.groupby(day_keys).expanding().mean().reset_index(level=0, drop=True)
    out["VWAP"] = out["VWAP"].fillna(close)
    return out


def fetch_market_and_vix() -> tuple[pd.DataFrame, float, str]:
    spx_raw = _clean_yf_df(yf.download("^GSPC", period="3d", interval="5m", progress=False))
    source = "^GSPC"
    if spx_raw.empty or len(spx_raw) < 25:
        spy_raw = _clean_yf_df(yf.download("SPY", period="3d", interval="5m", progress=False))
        if spy_raw.empty:
            return pd.DataFrame(), 16.5, "NONE"
        spx_raw = spy_raw.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col in spx_raw.columns:
                spx_raw[col] = spx_raw[col].astype(float) * 10.0
        source = "SPY_10X_FAILOVER"

    vix_raw = _clean_yf_df(yf.download("^VIX", period="2d", interval="1d", progress=False))
    vix = float(vix_raw["Close"].iloc[-1]) if not vix_raw.empty else 16.5
    return compute_indicators(spx_raw), round(vix, 2), source


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def intraday_time_to_expiry_years(
    dte: int, exp_str: str | None = None, now_est: datetime | None = None
) -> float:
    ref_now = now_est or datetime.now(EST)
    if exp_str:
        try:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            exp_dt = datetime.combine(exp_date, MARKET_CLOSE_TIME, tzinfo=EST)
        except Exception:
            exp_dt = datetime.combine((ref_now + timedelta(days=max(dte, 1))).date(), MARKET_CLOSE_TIME, tzinfo=EST)
    else:
        exp_dt = datetime.combine((ref_now + timedelta(days=max(dte, 1))).date(), MARKET_CLOSE_TIME, tzinfo=EST)

    remaining_secs = max(60.0, (exp_dt - ref_now).total_seconds())
    return remaining_secs / (365.0 * 24.0 * 3600.0)


def bs_price(
    spot: float,
    strike: float,
    dte: int,
    iv: float,
    opt_type: str,
    r: float = 0.042,
    exp_str: str | None = None,
    now_est: datetime | None = None,
) -> float:
    t_years = intraday_time_to_expiry_years(dte=dte, exp_str=exp_str, now_est=now_est)
    sigma = max(iv, 0.08)
    if opt_type.upper() == "P" and strike < spot:
        sigma *= 1.12
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt_type.upper() == "C":
        val = spot * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2)
    else:
        val = strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
    return round(max(0.05, val), 2)


def select_expiry_1_to_5_dte(now_est: datetime) -> tuple[str | None, int]:
    try:
        tk = yf.Ticker("^SPX")
        exps = list(tk.options or [])
    except Exception:
        exps = []

    today_date = now_est.date()
    for exp_str in exps:
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = (exp_dt - today_date).days
            if 1 <= dte <= 5:
                return exp_str, dte
        except Exception:
            continue

    for offset in range(1, 6):
        cand = today_date + timedelta(days=offset)
        if cand.weekday() < 5:
            return cand.strftime("%Y-%m-%d"), offset
    return (today_date + timedelta(days=1)).strftime("%Y-%m-%d"), 1


def _lookup_chain_mid(calls_df: pd.DataFrame, puts_df: pd.DataFrame, strike: float, opt_type: str) -> float | None:
    df = calls_df if opt_type == "C" else puts_df
    if df is None or df.empty or "strike" not in df.columns:
        return None
    matches = df[np.isclose(df["strike"].astype(float), float(strike), atol=0.01)]
    if matches.empty:
        return None
    row = matches.iloc[0]
    bid = float(row.get("bid", 0.0) or 0.0)
    ask = float(row.get("ask", 0.0) or 0.0)
    if bid > 0 and ask >= bid:
        return round(0.5 * (bid + ask), 2)
    last = float(row.get("lastPrice", 0.0) or 0.0)
    return round(last, 2) if last > 0 else None


def get_option_quote(
    spot: float,
    vix: float,
    dte: int,
    exp_str: str | None,
    strike: float,
    opt_type: str,
    chain_cache: dict,
    now_est: datetime | None = None,
) -> tuple[float, bool]:
    cache_key = exp_str or f"dte_{dte}"
    if cache_key not in chain_cache and exp_str:
        try:
            tk = yf.Ticker("^SPX")
            ch = tk.option_chain(exp_str)
            chain_cache[cache_key] = (ch.calls, ch.puts)
        except Exception:
            chain_cache[cache_key] = (pd.DataFrame(), pd.DataFrame())

    calls_df, puts_df = chain_cache.get(cache_key, (pd.DataFrame(), pd.DataFrame()))
    live_mid = _lookup_chain_mid(calls_df, puts_df, strike, opt_type)
    if live_mid is not None and live_mid > 0:
        return live_mid, False

    fallback_px = bs_price(spot, strike, dte, vix / 100.0, opt_type, exp_str=exp_str, now_est=now_est)
    return fallback_px, True


def price_ten_point_structure(
    strategy: str,
    spot: float,
    vix: float,
    dte: int,
    exp_str: str | None,
    sp: float | None,
    lp: float | None,
    sc: float | None,
    lc: float | None,
    now_est: datetime | None = None,
) -> tuple[float, bool]:
    cache: dict = {}
    used_fallback = False

    def q(k: float | None, t: str) -> float:
        nonlocal used_fallback
        if k is None:
            return 0.0
        px, fb = get_option_quote(spot, vix, dte, exp_str, k, t, cache, now_est=now_est)
        if fb:
            used_fallback = True
        return px

    if strategy == "BULL_CALL_SPREAD":
        return round(max(0.05, q(lc, "C") - q(sc, "C")), 2), used_fallback
    if strategy == "BEAR_PUT_SPREAD":
        return round(max(0.05, q(lp, "P") - q(sp, "P")), 2), used_fallback
    if strategy == "BULL_PUT_SPREAD":
        return round(max(0.05, q(sp, "P") - q(lp, "P")), 2), used_fallback
    if strategy == "BEAR_CALL_SPREAD":
        return round(max(0.05, q(sc, "C") - q(lc, "C")), 2), used_fallback
    if strategy == "IRON_CONDOR":
        put_cr = q(sp, "P") - q(lp, "P")
        call_cr = q(sc, "C") - q(lc, "C")
        return round(max(0.05, put_cr + call_cr), 2), used_fallback
    return 0.0, used_fallback


# ==========================================
# REGIME CLASSIFICATION, AI GATE & SIGNAL BUILDER
# ==========================================
def format_leg_breakdown(
    sp: float | None,
    lp: float | None,
    sc: float | None,
    lc: float | None,
    closing: bool = False,
) -> str:
    open_sell, open_buy = ("BUY TO CLOSE", "SELL TO CLOSE") if closing else ("SELL", "BUY")
    legs: list[str] = []
    if sc is not None:
        legs.append(f"{open_sell} {sc:.0f} CALL")
    if lc is not None:
        legs.append(f"{open_buy} {lc:.0f} CALL")
    if sp is not None:
        legs.append(f"{open_sell} {sp:.0f} PUT")
    if lp is not None:
        legs.append(f"{open_buy} {lp:.0f} PUT")
    return " | ".join(legs) if legs else "N/A"


def evaluate_gemini_signal(
    candidate_strategy: str,
    regime: str,
    spot: float,
    vix: float,
    ema9: float,
    ema21: float,
    vwap: float,
    rsi14: float,
    adx14: float,
    chart_path: str | None,
) -> tuple[str, int, str]:
    default_conf = 78 if adx14 >= 22 else 74
    default_note = f"Deterministic {regime} ({candidate_strategy}) with ADX {adx14:.1f}, RSI {rsi14:.1f}."
    if not GEMINI_API_KEY:
        return candidate_strategy, default_conf, default_note

    allowed = ["BULL_CALL_SPREAD", "BEAR_PUT_SPREAD", "BULL_PUT_SPREAD", "BEAR_CALL_SPREAD", "IRON_CONDOR"]
    prompt = (
        "Evaluate this 10-point SPX multi-leg options setup using technicals and the attached 5-minute chart.\n"
        f"Deterministic Candidate: {candidate_strategy} | Regime: {regime}\n"
        f"Spot: {spot:.2f} | VWAP: {vwap:.2f} | EMA_9: {ema9:.2f} | EMA_21: {ema21:.2f} | RSI_14: {rsi14:.1f} | ADX_14: {adx14:.1f} | VIX: {vix:.2f}\n"
        f"Choose one strategy from {allowed} (or keep {candidate_strategy}), confidence 0-100, and concise rationale."
    )
    parts: list[dict] = [{"text": prompt}]
    if chart_path and os.path.exists(chart_path):
        try:
            with open(chart_path, "rb") as f:
                parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(f.read()).decode("utf-8")}})
        except Exception:
            pass

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "strategy": {"type": "STRING", "enum": allowed},
                    "confidence": {"type": "INTEGER"},
                    "rationale": {"type": "STRING"},
                },
                "required": ["strategy", "confidence", "rationale"],
            },
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=20)
        resp.raise_for_status()
        raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw)
        strat = parsed["strategy"] if parsed["strategy"] in allowed else candidate_strategy
        conf = max(0, min(100, int(parsed["confidence"])))
        rat = str(parsed["rationale"]).strip()[:200]
        return strat, conf, rat
    except Exception as exc:
        print(f"[WARN] Gemini evaluation fallback ({exc}).")
        return candidate_strategy, default_conf, default_note


def round_to_5(val: float) -> float:
    return round(val / 5.0) * 5.0


def build_spx_signal(df: pd.DataFrame, vix: float, equity: float, now_est: datetime) -> SPXSignal | None:
    last = df.iloc[-1]
    spot = float(last["Close"])
    ema9 = float(last["EMA_9"])
    ema21 = float(last["EMA_21"])
    vwap = float(last["VWAP"])
    rsi14 = float(last["RSI_14"])
    adx14 = float(last["ADX_14"])

    if adx14 >= 24.0 and spot > vwap and ema9 > ema21 and rsi14 >= 53.0:
        regime = "BULL_TREND"
        candidate_strategy = "BULL_CALL_SPREAD"
    elif adx14 >= 24.0 and spot < vwap and ema9 < ema21 and rsi14 <= 47.0:
        regime = "BEAR_TREND"
        candidate_strategy = "BEAR_PUT_SPREAD"
    elif adx14 < 22.0 and abs(spot - vwap) / spot < 0.004 and 42.0 <= rsi14 <= 58.0:
        regime = "RANGE_BOUND"
        candidate_strategy = "IRON_CONDOR"
    elif spot >= vwap and ema9 >= ema21:
        regime = "MODERATE_BULL"
        candidate_strategy = "BULL_PUT_SPREAD"
    elif spot < vwap and ema9 <= ema21:
        regime = "MODERATE_BEAR"
        candidate_strategy = "BEAR_CALL_SPREAD"
    else:
        regime = "CHOP_NEUTRAL"
        candidate_strategy = "IRON_CONDOR"

    chart_file = generate_chart(df, f"SPX Setup ({candidate_strategy} | {regime})", spot)
    strategy, confidence, rationale = evaluate_gemini_signal(
        candidate_strategy, regime, spot, vix, ema9, ema21, vwap, rsi14, adx14, chart_file
    )

    is_debit = strategy in ("BULL_CALL_SPREAD", "BEAR_PUT_SPREAD")
    atm = round_to_5(spot)
    w = SPX_WING_WIDTH
    sp = lp = sc = lc = None

    if strategy == "BULL_CALL_SPREAD":
        lc, sc = atm, atm + w
    elif strategy == "BEAR_PUT_SPREAD":
        lp, sp = atm, atm - w
    elif strategy == "BULL_PUT_SPREAD":
        sp, lp = round_to_5(spot - 15.0), round_to_5(spot - 15.0 - w)
    elif strategy == "BEAR_CALL_SPREAD":
        sc, lc = round_to_5(spot + 15.0), round_to_5(spot + 15.0 + w)
    elif strategy == "IRON_CONDOR":
        offset = 20.0 if vix < 22.0 else 30.0
        sp, lp = round_to_5(spot - offset), round_to_5(spot - offset - w)
        sc, lc = round_to_5(spot + offset), round_to_5(spot + offset + w)

    exp_str, dte = select_expiry_1_to_5_dte(now_est)
    entry_price, used_fallback = price_ten_point_structure(
        strategy, spot, vix, dte, exp_str, sp, lp, sc, lc, now_est=now_est
    )

    if is_debit:
        max_risk_per_contract = entry_price * CONTRACT_MULTIPLIER
    else:
        max_risk_per_contract = max(100.0, (w - entry_price) * CONTRACT_MULTIPLIER)

    risk_cap = min(MAX_RISK_PER_TRADE_USD, equity * MAX_RISK_PER_TRADE_PCT)
    if max_risk_per_contract > risk_cap:
        print(f"[SKIP] Max risk ${max_risk_per_contract:.2f} exceeds 30% cap (${risk_cap:.2f}).")
        return None

    tag = f"SPXW_CAL_{exp_str or dte}" if used_fallback else f"SPX_{exp_str or dte}"
    legs_text = format_leg_breakdown(sp, lp, sc, lc, closing=False)

    stage1_caption = (
        f"<b>[Stage 1 Setup] {html.escape(strategy)}</b> (<code>{html.escape(regime)}</code>)\n"
        f"Spot: <b>{spot:.2f}</b> | VIX: <b>{vix:.2f}</b> | DTE: <b>{dte}</b> (<code>{html.escape(tag)}</code>)\n"
        f"Legs: <code>{html.escape(legs_text)}</code>\n"
        f"VWAP: {vwap:.2f} | EMA9/21: {ema9:.2f}/{ema21:.2f} | RSI: {rsi14:.1f} | ADX: {adx14:.1f}\n"
        f"Conf: <b>{confidence}%</b> | Est {'Debit' if is_debit else 'Credit'}: <b>${entry_price:.2f}</b> | Risk: <b>${max_risk_per_contract:.2f}</b>\n"
        f"{format_capital_line()}\n"
        f"<i>{html.escape(rationale)}</i>"
    )
    if chart_file:
        send_telegram_photo(chart_file, stage1_caption)
    else:
        send_telegram_message(stage1_caption)

    return SPXSignal(
        strategy=strategy,
        is_debit=is_debit,
        regime=regime,
        confidence=confidence,
        rationale=rationale,
        spot=round(spot, 2),
        vix=vix,
        dte=dte,
        exp_date=exp_str,
        contract_symbol=tag,
        short_put=sp,
        long_put=lp,
        short_call=sc,
        long_call=lc,
        entry_price=entry_price,
        max_risk_usd=round(max_risk_per_contract, 2),
    )


# ==========================================
# OPEN TRADE MONITORING & EXIT RULES
# ==========================================
def manage_open_trade(trade: dict, df: pd.DataFrame, spot: float, vix: float, now_est: datetime):
    trade_id = trade["id"]
    strategy = trade["strategy"]
    is_debit = bool(trade["is_debit"])
    entry_price = float(trade["entry_price"])
    prev_stop = float(trade["stop_price"])
    stop_price = prev_stop
    be_locked = int(trade.get("be_locked") or 0)
    contracts = int(trade["contracts"])
    sp, lp, sc, lc = trade["short_put"], trade["long_put"], trade["short_call"], trade["long_call"]
    dte = int(trade["dte"])
    exp_str = trade.get("exp_date")

    current_price, used_fallback = price_ten_point_structure(
        strategy, spot, vix, dte, exp_str, sp, lp, sc, lc, now_est=now_est
    )
    t_yrs = intraday_time_to_expiry_years(dte=dte, exp_str=exp_str, now_est=now_est)
    rem_days = round(t_yrs * 365.0, 2)
    peak_profit_pct = float(trade["peak_profit_pct"] or 0.0)
    best_low_credit = float(trade["best_low_credit"] if trade["best_low_credit"] is not None else entry_price)
    peak_debit_price = float(trade["peak_debit_price"] if trade["peak_debit_price"] is not None else entry_price)

    exit_reason = None

    if is_debit:
        peak_debit_price = max(peak_debit_price, current_price)
        profit_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
        peak_profit_pct = max(peak_profit_pct, profit_pct)

        if peak_profit_pct >= BREAKEVEN_LOCK_PCT:
            if stop_price < entry_price:
                stop_price = entry_price
                be_locked = 1

        if peak_profit_pct >= TRAIL_TRIGGER_PCT:
            trail_pct_floor = peak_profit_pct - TRAIL_STEP_PCT
            trail_stop = round(entry_price * (1.0 + trail_pct_floor), 2)
            stop_price = max(stop_price, trail_stop)

        if profit_pct >= DEBIT_TARGET_PCT:
            exit_reason = "DEBIT_TARGET_35PCT"
        elif current_price <= stop_price:
            exit_reason = "DEBIT_BREAKEVEN_EXIT" if (be_locked == 1 and abs(stop_price - entry_price) < 0.01) else "DEBIT_STOP_OR_TRAIL"
        prog_str = f"P={profit_pct*100:+.1f}% (Tgt +{DEBIT_TARGET_PCT*100:.0f}%)"
    else:
        best_low_credit = min(best_low_credit, current_price)
        decay_pct = (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
        best_decay_pct = (entry_price - best_low_credit) / entry_price if entry_price > 0 else 0.0
        peak_profit_pct = max(peak_profit_pct, decay_pct)

        locked_stop = round(entry_price * (1.0 - CREDIT_BE_LOCK_DECAY_PCT), 2)
        if best_decay_pct >= CREDIT_BE_DECAY_PCT:
            if stop_price > locked_stop:
                stop_price = locked_stop
                be_locked = 1

        if decay_pct >= CREDIT_TARGET_DECAY_PCT:
            exit_reason = "CREDIT_TARGET_50PCT_DECAY"
        elif current_price >= stop_price:
            exit_reason = "CREDIT_BREAKEVEN_EXIT" if (be_locked == 1 and abs(stop_price - locked_stop) < 0.01) else "CREDIT_STOP_OR_BE"
        prog_str = f"Decay={decay_pct*100:+.1f}% (Tgt +{CREDIT_TARGET_DECAY_PCT*100:.0f}%)"

    if exit_reason is None and now_est.time() >= FORCE_EXIT_TIME:
        exit_reason = "SESSION_CUTOFF_1550"

    raw_points = (current_price - entry_price) if is_debit else (entry_price - current_price)
    est_gross_pnl = round(raw_points * CONTRACT_MULTIPLIER * contracts, 2)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE paper_trades
        SET best_low_credit = ?, peak_debit_price = ?, peak_profit_pct = ?, stop_price = ?, be_locked = ?
        WHERE id = ?
        """,
        (best_low_credit, peak_debit_price, round(peak_profit_pct, 4), round(stop_price, 2), be_locked, trade_id),
    )

    if exit_reason:
        legs = (2 if sp is not None else 0) + (2 if sc is not None else 0)
        fees_usd = round(legs * FEE_PER_LEG_ROUNDTRIP * contracts, 2)
        pnl_usd = round(raw_points * CONTRACT_MULTIPLIER * contracts - fees_usd, 2)

        cur.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) FROM paper_trades WHERE status = 'CLOSED'")
        prior_realized = float(cur.fetchone()[0])
        new_equity = round(STARTING_CAPITAL + prior_realized + pnl_usd, 2)

        cur.execute(
            """
            UPDATE paper_trades
            SET exit_time = ?, spot_exit = ?, exit_price = ?, fees_usd = ?, pnl_usd = ?, equity_after = ?, status = 'CLOSED', exit_reason = ?
            WHERE id = ?
            """,
            (now_est.strftime("%H:%M:%S"), round(spot, 2), current_price, fees_usd, pnl_usd, new_equity, exit_reason, trade_id),
        )
        log_trade_event(
            conn,
            trade_id,
            now_est,
            "CLOSED",
            spot,
            current_price,
            stop_price,
            pnl_usd,
            new_equity,
            note=f"{exit_reason} | fees=${fees_usd:.2f} | remDTE={rem_days}",
        )
        conn.commit()
        conn.close()

        stats = get_win_stats()
        reason_stats = get_exit_reason_stats()
        reason_line = next((r for r in reason_stats if r["reason"] == exit_reason), None)
        reason_wr_str = (
            f"Reason Win Rate (<code>{html.escape(exit_reason)}</code>): <b>{reason_line['win_rate']}%</b> "
            f"({reason_line['wins']}/{reason_line['count']}, ${reason_line['pnl']:+.2f})"
            if reason_line
            else ""
        )
        closing_legs = format_leg_breakdown(sp, lp, sc, lc, closing=True)

        msg = (
            f"<b>[CLOSED by multileg #{trade_id}] {html.escape(strategy)}</b> — <code>{html.escape(exit_reason)}</code>\n"
            f"Action: <code>{html.escape(closing_legs)}</code>\n"
            f"Spot: {trade['spot_entry']:.2f} -> <b>{spot:.2f}</b> | Price: ${entry_price:.2f} -> <b>${current_price:.2f}</b>\n"
            f"Net P&amp;L: <b>${pnl_usd:+.2f}</b> (Fees: ${fees_usd:.2f})\n"
            f"{format_capital_line()}\n"
            f"Win Stats: <b>{stats['wins']}W / {stats['losses']}L</b> ({stats['win_rate']}%) | Cum P&amp;L: <b>${stats['net_pnl']:+.2f}</b>\n"
            f"{reason_wr_str}"
        )
        print(f"[CLOSED #{trade_id}] {exit_reason} | NetPnL=${pnl_usd:+.2f} | Equity=${new_equity:.2f}")
        send_telegram_message(msg)
    else:
        cap = get_capital_snapshot(unrealized_pnl=est_gross_pnl)
        ev_type = "SL_UPDATE" if round(stop_price, 2) != round(prev_stop, 2) else "POLL_UPDATE"
        log_trade_event(
            conn,
            trade_id,
            now_est,
            ev_type,
            spot,
            current_price,
            stop_price,
            est_gross_pnl,
            cap["live_equity"],
            note=f"stop {prev_stop:.2f}->{stop_price:.2f} | remDTE={rem_days} | bs={used_fallback}",
        )
        conn.commit()
        conn.close()
        print(
            f"[HOLD_OPEN #{trade_id}] {strategy} (new trades blocked until closed) | Spot={spot:.2f} "
            f"| Px=${current_price:.2f} (entry ${entry_price:.2f}) | Stop=${stop_price:.2f} (BE={be_locked}) "
            f"| {prog_str} | remDTE={rem_days}d | EstGross=${est_gross_pnl:+.2f} | LiveCap=${cap['live_equity']:.2f}"
        )


def open_new_trade(signal: SPXSignal, today_str: str, now_est: datetime):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    cur = conn.cursor()
    stop_price = round(signal.entry_price * (1.0 - DEBIT_SL_PCT), 2) if signal.is_debit else round(signal.entry_price * CREDIT_SL_MULT, 2)
    cur.execute(
        """
        INSERT INTO paper_trades (
            trade_date, entry_time, strategy, is_debit, regime, confidence, rationale,
            dte, exp_date, contract_symbol, spot_entry, vix_entry, short_put, long_put, short_call, long_call,
            contracts, entry_price, best_low_credit, peak_debit_price, stop_price, be_locked, max_risk_usd, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'OPEN')
        """,
        (
            today_str,
            now_est.strftime("%H:%M:%S"),
            signal.strategy,
            int(signal.is_debit),
            signal.regime,
            signal.confidence,
            signal.rationale,
            signal.dte,
            signal.exp_date,
            signal.contract_symbol,
            signal.spot,
            signal.vix,
            signal.short_put,
            signal.long_put,
            signal.short_call,
            signal.long_call,
            FIXED_CONTRACTS,
            signal.entry_price,
            signal.entry_price,
            signal.entry_price,
            stop_price,
            signal.max_risk_usd,
        ),
    )
    trade_id = cur.lastrowid
    cap = get_capital_snapshot()
    log_trade_event(
        conn,
        trade_id,
        now_est,
        "OPENED",
        signal.spot,
        signal.entry_price,
        stop_price,
        0.0,
        cap["equity"],
        note=f"{signal.strategy} | {signal.contract_symbol}",
    )
    conn.commit()
    conn.close()

    legs_text = format_leg_breakdown(signal.short_put, signal.long_put, signal.short_call, signal.long_call, closing=False)
    stage2_msg = (
        f"<b>[Stage 2 OPEN multileg #{trade_id}] {html.escape(signal.strategy)}</b>\n"
        f"Contract: <code>{html.escape(signal.contract_symbol)}</code> ({signal.dte} DTE) | Qty: <b>{FIXED_CONTRACTS}</b>\n"
        f"Legs: <code>{html.escape(legs_text)}</code>\n"
        f"Entry {'Debit' if signal.is_debit else 'Credit'}: <b>${signal.entry_price:.2f}</b> | Stop: <b>${stop_price:.2f}</b> | Max Risk: <b>${signal.max_risk_usd:.2f}</b>\n"
        f"{format_capital_line()}"
    )
    print(f"[OPENED #{trade_id}] {signal.strategy} @ ${signal.entry_price:.2f} (Risk=${signal.max_risk_usd:.2f} | Cap=${cap['equity']:.2f})")
    send_telegram_message(stage2_msg)


def run_cycle(test_mode: bool = False):
    init_db()
    now_est = datetime.now(EST)
    today_str = now_est.strftime("%Y-%m-%d")

    if not test_mode and now_est.weekday() >= 5:
        print("[IDLE] Weekend — market closed.")
        return

    df, vix, data_src = fetch_market_and_vix()
    if df.empty:
        print("[ERROR] Market data unavailable.")
        return

    spot = float(df["Close"].iloc[-1])
    state = get_account_state(today_str, now_est)

    if state["open_trade"] is not None:
        manage_open_trade(state["open_trade"], df, spot, vix, now_est)
        return

    if not test_mode and not (ENTRY_START <= now_est.time() <= ENTRY_CUTOFF):
        print(
            f"[IDLE] Outside entry hours ({now_est.strftime('%H:%M')} EST; "
            f"window {ENTRY_START.strftime('%H:%M')}-{ENTRY_CUTOFF.strftime('%H:%M')})."
        )
        return

    if not test_mode and state["trades_today"] >= MAX_TRADES_PER_DAY:
        print(f"[CAP_BLOCK] Daily trade limit reached ({state['trades_today']}/{MAX_TRADES_PER_DAY} on {today_str}).")
        return

    if not test_mode and state["in_cooldown"]:
        print(
            f"[COOLDOWN_BLOCK] Post-SL cooldown active after trade #{state['last_stop_trade_id']}: "
            f"{state['cooldown_left_mins']}m left (until {state['cooldown_until_str']}; "
            f"trades_today={state['trades_today']}/{MAX_TRADES_PER_DAY})."
        )
        return

    print(
        f"[SCAN] Source={data_src} | Spot={spot:.2f} | VIX={vix:.2f} | Equity=${state['equity']:.2f} "
        f"| TradesToday={state['trades_today']}/{MAX_TRADES_PER_DAY} | TestMode={test_mode}"
    )
    signal = build_spx_signal(df, vix, state["equity"], now_est)
    if signal:
        open_new_trade(signal, today_str, now_est)


def run_burst(duration_mins: int = 10, test_mode: bool = False):
    deadline = datetime.now(EST) + timedelta(minutes=duration_mins)
    while True:
        run_cycle(test_mode=test_mode)
        init_db()
        now_est = datetime.now(EST)
        state = get_account_state(now_est.strftime("%Y-%m-%d"), now_est)
        if state["open_trade"] is not None:
            pytime.sleep(OPEN_TRADE_POLL_SECS)
        elif now_est < deadline:
            pytime.sleep(min(OPEN_TRADE_POLL_SECS, max(1, int((deadline - now_est).total_seconds()))))
        else:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPX 1-5 DTE 10-Point Multi-Leg Paper Agent")
    parser.add_argument("--burst", type=int, default=0, help="Run loop in minutes polling open trades every 60s")
    parser.add_argument("--test", action="store_true", help="Run a single scan bypassing time/cooldown/cap gates")
    args = parser.parse_args()
    if args.test:
        run_cycle(test_mode=True)
    elif args.burst > 0:
        run_burst(duration_mins=args.burst, test_mode=False)
    else:
        run_cycle(test_mode=False)
