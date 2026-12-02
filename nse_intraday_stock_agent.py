import io
import os
import math
import time
import sqlite3
import argparse
from pathlib import Path
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION & CAPITAL GUARDRAILS
# ==========================================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SEND_HOLD_ALERTS = os.getenv("SEND_HOLD_ALERTS", "false").lower() == "true"

IST = ZoneInfo("Asia/Kolkata")
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "intraday_stock_trades.db")
WATCHLIST_PATH = BASE_DIR / "watchlist.txt"

STARTING_CAPITAL = 100000.0
INTRADAY_LEVERAGE = 5.0
RISK_PER_TRADE_PCT = 0.01
REWARD_RISK_RATIO = 2.0
MIN_STOCK_PRICE = 50.0

TRAIL_TRIGGER_PCT = 0.008       # Trigger Win-and-Win lock at +0.8% favorable move
TRAIL_LOCK_RATIO = 0.65         # Lock 65% of peak favorable move

MAX_TRADES_PER_DAY = 2
MAX_CONSECUTIVE_LOSSES = 2      # Raise required score by +8 after 2 consecutive daily losses
MAX_DAILY_LOSS_PCT = 0.02       # Stop new entries for the day after -2.0% realized loss
POST_SL_COOLDOWN_MINS = 30
EST_COST_PCT = 0.0008           # ~0.08% round-trip STT/brokerage/slippage buffer
MIN_SCAN_SCORE = 74             # High-conviction score gate
ENTRY_CUTOFF_TIME = dt_time(14, 30)

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

BROAD_PRIVATE_UNIVERSE = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "INDUSINDBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS", "YESBANK.NS", "BANDHANBNK.NS",
    "KARURVYSYA.NS", "CUB.NS", "RBLBANK.NS", "AUBANK.NS",
    "TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTIM.NS", "PERSISTENT.NS",
    "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "LUPIN.NS", "AUROPHARMA.NS", "TORNTPHARM.NS",
    "M&M.NS", "TMPV.NS", "TMCV.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "ASHOKLEY.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "SBILIFE.NS", "HDFCLIFE.NS", "ICICIGI.NS",
    "LT.NS", "ULTRACEMCO.NS", "GRASIM.NS", "TITAN.NS", "ASIANPAINT.NS", "TRENT.NS",
]

PSU_EXCLUSIONS = {
    "SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS", "INDIANB.NS", "BANKINDIA.NS",
    "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "COALINDIA.NS", "BPCL.NS", "IOC.NS", "HINDPETRO.NS",
    "GAIL.NS", "BEL.NS", "HAL.NS", "BHEL.NS", "SAIL.NS", "NMDC.NS", "IRCTC.NS", "RVNL.NS", "PFC.NS", "RECLTD.NS",
}


# ==========================================
# 2. DYNAMIC UNIVERSE & TELEGRAM HELPERS
# ==========================================
def get_daily_candidate_pool() -> list[str]:
    pool = []
    if WATCHLIST_PATH.exists():
        for line in WATCHLIST_PATH.read_text(encoding="utf-8").splitlines():
            raw = line.strip().upper()
            if not raw or raw.startswith("#"):
                continue
            sym = raw if raw.endswith(".NS") else f"{raw}.NS"
            if sym not in PSU_EXCLUSIONS and not sym.startswith("^"):
                pool.append(sym)

    for sym in BROAD_PRIVATE_UNIVERSE:
        if sym not in PSU_EXCLUSIONS and not sym.startswith("^"):
            pool.append(sym)

    return list(dict.fromkeys(pool))


def send_telegram(msg: str, photo_bytes: bytes = None):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg, flush=True)
        return

    base_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
    if photo_bytes:
        try:
            resp = requests.post(
                f"{base_url}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": msg[:1020], "parse_mode": "HTML"},
                files={"photo": ("nse_daily_pick.png", photo_bytes, "image/png")},
                timeout=15,
            )
            resp.raise_for_status()
            return
        except Exception as e:
            print(f"sendPhoto failed ({e}); falling back to sendMessage.", flush=True)

    try:
        resp = requests.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg[:4090],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=12,
        )
        resp.raise_for_status()
    except Exception as e:
        print(f"sendMessage failed: {e}", flush=True)


# ==========================================
# 3. SQLITE LEDGER & CAPITAL GUARDRAILS
# ==========================================
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS stock_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                exit_timestamp TEXT,
                symbol TEXT,
                side TEXT,
                qty INTEGER,
                entry_price REAL,
                peak_price REAL,
                stop_loss REAL,
                target_price REAL,
                exit_price REAL,
                pnl REAL,
                status TEXT,
                exit_reason TEXT,
                setup_trigger TEXT,
                chart_pattern TEXT,
                confirmations INTEGER,
                score INTEGER
            )
        """)


def get_virtual_balance() -> float:
    with sqlite3.connect(DB_PATH) as conn:
        realized = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) FROM stock_trades WHERE status = 'CLOSED'"
        ).fetchone()[0]
    return round(STARTING_CAPITAL + float(realized or 0.0), 2)


def get_open_trade() -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM stock_trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def get_daily_locked_symbol() -> str | None:
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT symbol FROM stock_trades WHERE timestamp LIKE ? ORDER BY id ASC LIMIT 1",
            (f"{today_prefix}%",),
        ).fetchone()
    return row[0] if row else None


def check_capital_guardrails() -> tuple[bool, str, int]:
    """Enforces daily trade cap, post-SL cooldown, daily max loss, and loss-streak throttle."""
    today_prefix = datetime.now(IST).strftime("%Y-%m-%d")
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        today_all = conn.execute(
            "SELECT * FROM stock_trades WHERE timestamp LIKE ? ORDER BY id ASC",
            (f"{today_prefix}%",),
        ).fetchall()

    if len(today_all) >= MAX_TRADES_PER_DAY:
        return False, f"Daily trade limit reached ({len(today_all)}/{MAX_TRADES_PER_DAY}).", MIN_SCAN_SCORE

    today_closed = [r for r in today_all if r["status"] == "CLOSED"]
    today_pnl = sum(float(r["pnl"] or 0.0) for r in today_closed)
    max_loss_rupees = -(STARTING_CAPITAL * MAX_DAILY_LOSS_PCT)
    if today_pnl <= max_loss_rupees:
        return False, f"Daily max loss reached (₹{today_pnl:+,.2f} <= ₹{max_loss_rupees:,.2f}).", MIN_SCAN_SCORE

    if today_closed:
        last_closed = today_closed[-1]
        is_sl_loss = (last_closed["pnl"] is not None and float(last_closed["pnl"]) < 0) or (
            "STOP LOSS" in (last_closed["exit_reason"] or "")
        )
        if is_sl_loss and last_closed["exit_timestamp"]:
            raw_ts = last_closed["exit_timestamp"].replace(" IST", "")
            last_exit_dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            elapsed_mins = (datetime.now(IST) - last_exit_dt).total_seconds() / 60.0
            if elapsed_mins < POST_SL_COOLDOWN_MINS:
                rem = int(math.ceil(POST_SL_COOLDOWN_MINS - elapsed_mins))
                return False, f"Post-SL cooldown active ({rem}m remaining).", MIN_SCAN_SCORE

    consec_losses = 0
    for r in reversed(today_closed):
        if float(r["pnl"] or 0.0) < 0:
            consec_losses += 1
        else:
            break

    eff_min_score = MIN_SCAN_SCORE + 8 if consec_losses >= MAX_CONSECUTIVE_LOSSES else MIN_SCAN_SCORE
    return True, f"OK (eff_min_score={eff_min_score})", eff_min_score


def log_open_trade(
    symbol: str, side: str, qty: int, entry_price: float,
    stop_loss: float, target_price: float, setup_trigger: str,
    chart_pattern: str, confirmations: int, score: int
) -> int:
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("""
            INSERT INTO stock_trades (
                timestamp, symbol, side, qty, entry_price, peak_price,
                stop_loss, target_price, status, setup_trigger,
                chart_pattern, confirmations, score
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)
        """, (
            now_str, symbol, side, qty, entry_price, entry_price,
            stop_loss, target_price, setup_trigger, chart_pattern, confirmations, score
        ))
        return cur.lastrowid


def update_trailing_levels(trade_id: int, peak_price: float, stop_loss: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE stock_trades SET peak_price = ?, stop_loss = ? WHERE id = ?",
            (peak_price, stop_loss, trade_id),
        )


def log_close_trade(trade_id: int, exit_price: float, pnl: float, reason: str):
    now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            UPDATE stock_trades
            SET exit_timestamp = ?, exit_price = ?, pnl = ?, status = 'CLOSED', exit_reason = ?
            WHERE id = ?
        """, (now_str, round(exit_price, 2), round(pnl, 2), reason, trade_id))


# ==========================================
# 4. CHART PATTERNS, INDICATORS & RANKING
# ==========================================
def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def detect_chart_pattern(df: pd.DataFrame, lookback: int = 24) -> dict:
    sub = df.tail(lookback)
    if len(sub) < 12:
        return {"pattern": "NONE", "bias": "NEUTRAL", "bonus": 0}

    half = len(sub) // 2
    first_half, second_half = sub.iloc[:half], sub.iloc[half:]

    h1, h2 = float(first_half["High"].max()), float(second_half["High"].max())
    l1, l2 = float(first_half["Low"].min()), float(second_half["Low"].min())
    close_now = float(sub["Close"].iloc[-1])

    flat_res = abs(h2 - h1) / max(h1, 1.0) <= 0.0035
    flat_sup = abs(l2 - l1) / max(l1, 1.0) <= 0.0035
    rising_lows = l2 > l1 * 1.0005
    falling_highs = h2 < h1 * 0.9995

    if flat_res and rising_lows:
        bias = "BULLISH" if close_now >= h2 * 0.998 else "NEUTRAL"
        return {"pattern": "ASCENDING_TRIANGLE", "bias": bias, "bonus": 12 if bias == "BULLISH" else 6}

    if flat_sup and falling_highs:
        bias = "BEARISH" if close_now <= l2 * 1.002 else "NEUTRAL"
        return {"pattern": "DESCENDING_TRIANGLE", "bias": bias, "bonus": 12 if bias == "BEARISH" else 6}

    if falling_highs and rising_lows:
        if close_now > h2:
            return {"pattern": "SYMMETRICAL_TRIANGLE_BREAKOUT_UP", "bias": "BULLISH", "bonus": 14}
        if close_now < l2:
            return {"pattern": "SYMMETRICAL_TRIANGLE_BREAKDOWN_DN", "bias": "BEARISH", "bonus": 14}
        return {"pattern": "SYMMETRICAL_TRIANGLE_COIL", "bias": "NEUTRAL", "bonus": 5}

    if abs(l2 - l1) / max(l1, 1.0) <= 0.003 and close_now > float(sub["Close"].iloc[-3]):
        return {"pattern": "DOUBLE_BOTTOM", "bias": "BULLISH", "bonus": 10}

    if abs(h2 - h1) / max(h1, 1.0) <= 0.003 and close_now < float(sub["Close"].iloc[-3]):
        return {"pattern": "DOUBLE_TOP", "bias": "BEARISH", "bonus": 10}

    return {"pattern": "NONE", "bias": "NEUTRAL", "bonus": 0}


def prepare_stock_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty or len(raw_df) < 35:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[needed].dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 35:
        return None

    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = (100 - (100 / (1 + (gain / loss.replace(0, np.nan))))).fillna(50.0)

    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ADX_14"] = compute_adx(df, period=14)
    if "Volume" in df.columns:
        df["VOL_SMA_20"] = df["Volume"].rolling(20).mean().fillna(df["Volume"])
    else:
        df["Volume"] = 1.0
        df["VOL_SMA_20"] = 1.0

    return df


def analyze_single_stock(symbol: str, df: pd.DataFrame) -> dict | None:
    df = df.copy()
    df["trade_date"] = df.index.date
    dates = sorted(df["trade_date"].unique())
    latest_date = dates[-1]
    prev_df = df[df["trade_date"] == dates[-2]] if len(dates) >= 2 else df
    today_df = df[df["trade_date"] == latest_date]

    pdh = round(float(prev_df["High"].max()), 2)
    pdl = round(float(prev_df["Low"].min()), 2)
    pdc = round(float(prev_df["Close"].iloc[-1]), 2)

    orb_window = today_df[(today_df.index.time >= dt_time(9, 15)) & (today_df.index.time < dt_time(9, 30))]
    orb_ready = len(orb_window) >= 3
    orb_high = round(float(orb_window["High"].max()), 2) if orb_ready else round(float(today_df["High"].max()), 2)
    orb_low = round(float(orb_window["Low"].min()), 2) if orb_ready else round(float(today_df["Low"].min()), 2)

    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    if spot < MIN_STOCK_PRICE:
        return None

    e9 = float(latest["EMA_9"])
    e21 = float(latest["EMA_21"])
    rsi = float(latest["RSI_14"])
    adx = float(latest["ADX_14"])
    atr = max(float(latest["ATR_14"]), spot * 0.0025)
    vol_ratio = float(latest["Volume"]) / max(float(latest["VOL_SMA_20"]), 1.0)
    day_chg_pct = round(((spot - pdc) / max(pdc, 0.01)) * 100.0, 2)

    # Extension & extreme gap guard to avoid chasing overstretched moves
    overextended = abs(spot - e9) > (1.5 * atr) or abs(day_chg_pct) > 3.0

    df_15m = df[["Open", "High", "Low", "Close"]].resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    e9_15 = float(df_15m["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
    e21_15 = float(df_15m["Close"].ewm(span=21, adjust=False).mean().iloc[-1])

    pat = detect_chart_pattern(df)
    side = "HOLD"
    trigger = "NONE"
    score = 0
    confirmations = 0

    if not overextended and spot > e9 > e21 and e9_15 > e21_15 and 53.0 <= rsi <= 74.0 and adx >= 18.0:
        score = 54
        if orb_ready and spot > orb_high:
            score += 14
            trigger = "ORB_BREAKOUT_LONG"
            confirmations += 1
        elif spot > pdh:
            score += 14
            trigger = "PDH_BREAKOUT_LONG"
            confirmations += 1
        else:
            trigger = "EMA_TREND_LONG"

        if pat["bias"] == "BULLISH":
            score += pat["bonus"]
            trigger = pat["pattern"]
            confirmations += 1
        if vol_ratio >= 1.25:
            score += 10
            confirmations += 1
        if adx >= 24.0:
            score += 6
        if day_chg_pct >= 0.5:
            score += 5

        if confirmations >= 2:
            side = "BUY"

    elif not overextended and spot < e9 < e21 and e9_15 < e21_15 and 26.0 <= rsi <= 47.0 and adx >= 18.0:
        score = 54
        if orb_ready and spot < orb_low:
            score += 14
            trigger = "ORB_BREAKDOWN_SHORT"
            confirmations += 1
        elif spot < pdl:
            score += 14
            trigger = "PDL_BREAKDOWN_SHORT"
            confirmations += 1
        else:
            trigger = "EMA_TREND_SHORT"

        if pat["bias"] == "BEARISH":
            score += pat["bonus"]
            trigger = pat["pattern"]
            confirmations += 1
        if vol_ratio >= 1.25:
            score += 10
            confirmations += 1
        if adx >= 24.0:
            score += 6
        if day_chg_pct <= -0.5:
            score += 5

        if confirmations >= 2:
            side = "SHORT"

    return {
        "symbol": symbol,
        "side": side,
        "setup_trigger": trigger,
        "chart_pattern": pat["pattern"],
        "confirmations": confirmations,
        "score": min(int(score), 100),
        "spot_price": spot,
        "day_chg_pct": day_chg_pct,
        "atr_14": round(atr, 2),
        "adx_14": round(adx, 1),
        "rsi_14": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "pdh": pdh,
        "pdl": pdl,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_ready": orb_ready,
        "df": df,
    }


def discover_best_daily_stock(tickers: list[str], locked_symbol: str = None) -> tuple[dict | None, list[dict]]:
    scan_list = [locked_symbol] if (locked_symbol and locked_symbol in tickers) else tickers
    raw = yf.download(scan_list, period="5d", interval="5m", group_by="ticker", progress=False, threads=True)
    if raw is None or raw.empty:
        return None, []

    candidates = []
    for sym in scan_list:
        try:
            sub = raw[sym] if (len(scan_list) > 1 and sym in raw.columns.get_level_values(0)) else raw
            df = prepare_stock_df(sub)
            if df is None:
                continue
            info = analyze_single_stock(sym, df)
            if info:
                candidates.append(info)
        except Exception as e:
            print(f"[Discovery Skip] {sym}: {e}", flush=True)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return (candidates[0] if candidates else None), candidates


def generate_stock_chart(info: dict) -> bytes:
    plot_df = info["df"].tail(60).copy()
    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.2),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.2),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI (14)", ylim=(15, 85)),
    ]
    hlines = [info["pdh"], info["pdl"]]
    colors = ["#0f9d58", "#db4437"]
    if info["orb_ready"]:
        hlines.extend([info["orb_high"], info["orb_low"]])
        colors.extend(["#00838f", "#6a1b9a"])

    fig, _ = mpf.plot(
        plot_df,
        type="candle",
        style="yahoo",
        title=f"Daily Pick: {info['symbol']} (5m) | {info['chart_pattern']} | Score: {info['score']}",
        addplot=apds,
        panel_ratios=(3.5, 1.2),
        hlines=dict(hlines=hlines, colors=colors, linestyle="--", linewidths=1.0),
        returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ==========================================
# 5. INTRA-BAR TARGET + WIN-AND-WIN EXIT
# ==========================================
def evaluate_open_trade(trade: dict):
    symbol = trade["symbol"]
    raw = yf.download(symbol, period="2d", interval="5m", progress=False)
    df = prepare_stock_df(raw)
    if df is None or df.empty:
        print(f"Unable to refresh live bar for {symbol}.", flush=True)
        return

    latest = df.iloc[-1]
    spot_now = round(float(latest["Close"]), 2)
    bar_high = round(float(latest["High"]), 2)
    bar_low = round(float(latest["Low"]), 2)

    side = trade["side"].upper()
    entry_price = float(trade["entry_price"])
    target_price = float(trade["target_price"])
    stop_loss = float(trade["stop_loss"])
    qty = int(trade["qty"])
    now_ist = datetime.now(IST)
    exit_reason = None
    exit_price = spot_now

    if side == "BUY":
        favorable_spot = max(spot_now, bar_high)
        peak_price = max(float(trade.get("peak_price") or entry_price), favorable_spot)
        gain_pct = (peak_price - entry_price) / max(entry_price, 0.01)

        if gain_pct >= TRAIL_TRIGGER_PCT:
            locked_sl = round(entry_price + ((peak_price - entry_price) * TRAIL_LOCK_RATIO), 2)
            if locked_sl > stop_loss:
                stop_loss = locked_sl

        if favorable_spot >= target_price:
            exit_reason = "TARGET PROFIT HIT 🎯"
            exit_price = max(spot_now, target_price)
        elif min(spot_now, bar_low) <= stop_loss:
            exit_reason = "WIN-AND-WIN PROFIT LOCK 🔒" if stop_loss > entry_price else "STOP LOSS HIT 🛑"
            exit_price = stop_loss
        elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
            exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"
            exit_price = spot_now

        gross_pnl = (exit_price - entry_price) * qty
        pnl_pct = ((exit_price - entry_price) / max(entry_price, 0.01)) * 100.0
    else:
        favorable_spot = min(spot_now, bar_low)
        peak_price = min(float(trade.get("peak_price") or entry_price), favorable_spot)
        gain_pct = (entry_price - peak_price) / max(entry_price, 0.01)

        if gain_pct >= TRAIL_TRIGGER_PCT:
            locked_sl = round(entry_price - ((entry_price - peak_price) * TRAIL_LOCK_RATIO), 2)
            if locked_sl < stop_loss:
                stop_loss = locked_sl

        if favorable_spot <= target_price:
            exit_reason = "TARGET PROFIT HIT 🎯"
            exit_price = min(spot_now, target_price)
        elif max(spot_now, bar_high) >= stop_loss:
            exit_reason = "WIN-AND-WIN PROFIT LOCK 🔒" if stop_loss < entry_price else "STOP LOSS HIT 🛑"
            exit_price = stop_loss
        elif now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 20):
            exit_reason = "INTRADAY EOD SQUARE-OFF ⏰"
            exit_price = spot_now

        gross_pnl = (entry_price - exit_price) * qty
        pnl_pct = ((entry_price - exit_price) / max(entry_price, 0.01)) * 100.0

    est_fees = (entry_price + exit_price) * qty * EST_COST_PCT
    pnl = round(gross_pnl - est_fees, 2)

    if exit_reason:
        log_close_trade(trade["id"], exit_price, pnl, exit_reason)
        new_bal = get_virtual_balance()
        icon = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{icon} <b>[NSE DAILY PICK - CLOSED]</b>\n"
            f"<b>Stock:</b> {symbol} ({side}) | <b>Reason:</b> {exit_reason}\n"
            f"<b>Entry:</b> ₹{entry_price:.2f} | <b>Exit:</b> ₹{exit_price:.2f} ({pnl_pct:+.2f}%)\n"
            f"<b>Qty:</b> {qty} | <b>Net P&amp;L (after ~0.08% est. cost):</b> ₹{pnl:+,.2f}\n"
            f"<b>Updated Virtual Balance:</b> ₹{new_bal:,.2f}"
        )
        print(msg, flush=True)
        send_telegram(msg)
    else:
        update_trailing_levels(trade["id"], peak_price, stop_loss)
        hold_msg = (
            f"📊 Holding {symbol} ({side}) | Entry: ₹{entry_price:.2f} | Now: ₹{spot_now:.2f} "
            f"| Target: ₹{target_price:.2f} | SL: ₹{stop_loss:.2f}"
        )
        print(hold_msg, flush=True)
        if SEND_HOLD_ALERTS:
            send_telegram(hold_msg)


# ==========================================
# 6. SINGLE CYCLE & BURST LOOP
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    now_ist = datetime.now(IST)
    print(f"\n[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] DB: {DB_PATH}", flush=True)

    open_trade = get_open_trade()
    if open_trade and not test_mode:
        evaluate_open_trade(open_trade)
        return True

    eff_min_score = MIN_SCAN_SCORE
    if not test_mode:
        if now_ist.weekday() >= 5:
            return False
        if now_ist.time() < dt_time(9, 15) or now_ist.time() >= dt_time(15, 25):
            return False
        if now_ist.time() < dt_time(9, 30):
            print("Waiting for 09:30 AM IST ORB completion.", flush=True)
            return True
        if now_ist.time() >= ENTRY_CUTOFF_TIME:
            print("Past 02:30 PM IST entry cutoff.", flush=True)
            return False

        can_trade, guard_msg, eff_min_score = check_capital_guardrails()
        if not can_trade:
            print(f"Blocked: {guard_msg}", flush=True)
            return False

    pool = get_daily_candidate_pool()
    locked_sym = get_daily_locked_symbol()
    top, ranked = discover_best_daily_stock(pool, locked_symbol=locked_sym)
    if not top:
        print("No valid intraday stock candidates found today.", flush=True)
        return True

    print(
        f"Daily Pick: {top['symbol']} | Side: {top['side']} | Score: {top['score']} (Req {eff_min_score}) "
        f"| Conf: {top['confirmations']} | Pat: {top['chart_pattern']} | Spot: ₹{top['spot_price']}",
        flush=True,
    )

    if test_mode:
        chart_bytes = generate_stock_chart(top)
        top_lines = "\n".join(
            f"• {c['symbol']}: {c['side']} (Score {c['score']}, Conf {c['confirmations']}, "
            f"Pat {c['chart_pattern']}, ₹{c['spot_price']}, ADX {c['adx_14']})"
            for c in ranked[:5]
        )
        msg = (
            f"🧪 <b>[NSE DAILY DYNAMIC STOCK SCAN]</b>\n"
            f"<b>Top Daily Pick:</b> {top['symbol']} ({top['side']} | Score: {top['score']} / Req {eff_min_score})\n"
            f"<b>Pattern:</b> {top['chart_pattern']} | <b>Confirmations:</b> {top['confirmations']}\n"
            f"<b>Trigger:</b> {top['setup_trigger']} | <b>Spot:</b> ₹{top['spot_price']}\n\n"
            f"<b>Top 5 Ranked Today:</b>\n{top_lines}"
        )
        send_telegram(msg, photo_bytes=chart_bytes)
        return False

    if top["side"] in ("BUY", "SHORT") and top["score"] >= eff_min_score and top["confirmations"] >= 2:
        balance = get_virtual_balance()
        entry_price = top["spot_price"]
        stop_dist = round(max(top["atr_14"] * 1.5, entry_price * 0.005), 2)

        if top["side"] == "BUY":
            stop_loss = round(entry_price - stop_dist, 2)
            target_price = round(entry_price + (stop_dist * REWARD_RISK_RATIO), 2)
        else:
            stop_loss = round(entry_price + stop_dist, 2)
            target_price = round(entry_price - (stop_dist * REWARD_RISK_RATIO), 2)

        risk_rupees = balance * RISK_PER_TRADE_PCT
        qty_by_risk = int(risk_rupees // max(stop_dist, 0.5))
        max_qty_margin = int((balance * INTRADAY_LEVERAGE * 0.85) // max(entry_price, 1.0))
        qty = max(1, min(qty_by_risk, max_qty_margin))

        log_open_trade(
            symbol=top["symbol"],
            side=top["side"],
            qty=qty,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_price=target_price,
            setup_trigger=top["setup_trigger"],
            chart_pattern=top["chart_pattern"],
            confirmations=top["confirmations"],
            score=top["score"],
        )

        chart_bytes = generate_stock_chart(top)
        msg = (
            f"🟢 <b>[NSE DAILY PICK - {top['side']} PLACED]</b>\n"
            f"<b>Stock:</b> {top['symbol']} | <b>Setup:</b> {top['setup_trigger']} (Score: {top['score']} / Req {eff_min_score})\n"
            f"<b>Pattern:</b> {top['chart_pattern']} | <b>Confirmations:</b> {top['confirmations']}\n"
            f"<b>Entry:</b> ₹{entry_price:.2f} | <b>Qty:</b> {qty} shares\n"
            f"<b>Target (1:2 RR):</b> ₹{target_price:.2f} | <b>Stop-Loss:</b> ₹{stop_loss:.2f}\n"
            f"<b>Day Move:</b> {top['day_chg_pct']:+.2f}% | <b>ADX:</b> {top['adx_14']} | <b>Vol:</b> {top['vol_ratio']}x"
        )
        print(msg, flush=True)
        send_telegram(msg, photo_bytes=chart_bytes)

    return True


def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    while True:
        try:
            keep_going = run_single_cycle(test_mode=False)
        except Exception as e:
            print(f"[ERROR] Cycle failed: {e}", flush=True)
            keep_going = True

        if not keep_going:
            break

        has_open = get_open_trade() is not None
        now_ist = datetime.now(IST)
        if has_open:
            sleep_secs = OPEN_TRADE_POLL_SECS
        else:
            elapsed_in_bar = (now_ist.minute % 5) * 60 + now_ist.second
            sleep_secs = max(ENTRY_SCAN_BAR_SECS - elapsed_in_bar + 3, 15)

        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NSE Daily Dynamic Stock Intraday Paper Trading Agent")
    parser.add_argument("--test", action="store_true", help="Run a single daily discovery scan")
    parser.add_argument("--burst-minutes", type=int, default=15, help="Burst duration in minutes")
    args = parser.parse_args()

    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
