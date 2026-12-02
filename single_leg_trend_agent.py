import io
import os
import html
import json
import time
import socket
import sqlite3
import argparse
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from scipy.stats import norm
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

socket.setdefaulttimeout(15)

# ==========================================
# 1. CONFIGURATION ($5,000 VIRTUAL CAPITAL)
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0
MAX_LONG_PREMIUM_USD = 1250.0      # Max $1,250 (25% of $5k) per single-leg BUY_CALL / BUY_PUT
MAX_CSP_COLLATERAL_USD = 4000.0    # Max $4,000 (80% of $5k) per single-leg SHORT_PUT (stocks <= $40)
MAX_CSP_STOCK_PRICE = 40.0
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# Minimum AI confidence level required to open a trade (0-100)
MIN_AI_CONFIDENCE = 65

# Focused 10-Stock High-Liquidity Watchlist (Prevents GitHub Actions Yahoo 429 rate-limits)
WATCHLIST_STOCKS = [
    "AMD", "DELL", "NVDA", "TSLA", "PLTR", "AAPL", "META", "INTC", "SOFI", "F"
]

MIN_DTE = 2
MAX_DTE = 16
TARGET_LONG_DELTA = 0.32
TARGET_SHORT_DELTA = 0.22
MAX_DELTA_DEVIATION = 0.16

# Asymmetric Risk Management (Wins +35% vs -20% Stop + +12% Breakeven Lock)
LONG_TARGET_PCT = 0.35
LONG_SL_PCT = 0.20
BREAKEVEN_LOCK_PCT = 0.12
TRAIL_TRIGGER_PCT = 0.20
TRAIL_STEP_PCT = 0.06

SHORT_TARGET_DECAY_PCT = 0.50
SHORT_SL_MULT = 2.00

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 15
DB_PATH = "single_leg_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ==========================================
# 2. TELEGRAM & YFINANCE HELPERS
# ==========================================
def esc(text) -> str:
    return html.escape(str(text), quote=False) if text is not None else ""

def flatten_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is not None and not df.empty and isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df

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
                files={"photo": ("single_leg_chart.png", photo_bytes, "image/png")},
                timeout=15,
            )
            resp.raise_for_status()
            if len(msg) > 1020:
                send_telegram(msg, photo_bytes=None)
            return
        except Exception as e:
            print(f"sendPhoto fallback ({e})", flush=True)

    for chunk in [msg[i:i + 3900] for i in range(0, len(msg), 3900)]:
        try:
            requests.post(
                f"{base_url}/sendMessage",
                json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True},
                timeout=12,
            ).raise_for_status()
        except Exception as e:
            print(f"sendMessage failed: {e}", flush=True)

# ==========================================
# 3. SQLITE VIRTUAL LEDGER ($5,000 ACCOUNT)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            exit_timestamp TEXT,
            ticker TEXT,
            contract_symbol TEXT,
            trend_regime TEXT,
            action TEXT,
            side TEXT,
            opt_type TEXT,
            strike REAL,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            entry_price REAL,
            peak_price REAL,
            stop_loss REAL,
            target_price REAL,
            capital_required_usd REAL,
            breakeven_price REAL,
            iv_pct REAL,
            delta REAL,
            theta REAL,
            preexit_alerted INTEGER DEFAULT 0,
            exit_price REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            ai_confidence INTEGER,
            ai_reasoning TEXT
        )
    """)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    if "ai_confidence" not in cols:
        conn.execute("ALTER TABLE trades ADD COLUMN ai_confidence INTEGER")
    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    realized = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'").fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_locked_capital() -> float:
    conn = sqlite3.connect(DB_PATH)
    locked = conn.execute("SELECT COALESCE(SUM(capital_required_usd), 0) FROM trades WHERE status = 'OPEN'").fetchone()[0]
    conn.close()
    return round(float(locked), 2)

def get_win_stats() -> tuple[int, int, float]:
    conn = sqlite3.connect(DB_PATH)
    total, wins = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0) FROM trades WHERE status = 'CLOSED'"
    ).fetchone()
    conn.close()
    return int(wins), int(total), (round((wins / total) * 100.0, 1) if total > 0 else 0.0)

def get_open_trades() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC").fetchall()]
    conn.close()
    return rows

def can_trade_ticker(ticker: str) -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    if c.execute("SELECT COUNT(*) FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",)).fetchone()[0] >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily cap ({MAX_TRADES_PER_DAY}) reached"

    if c.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN' AND ticker = ?", (ticker,)).fetchone()[0] > 0:
        conn.close()
        return False, f"Already open on {ticker}"

    last = c.execute(
        "SELECT exit_timestamp, pnl_usd FROM trades WHERE status = 'CLOSED' AND timestamp LIKE ? ORDER BY id DESC LIMIT 1",
        (f"{today_prefix}%",),
    ).fetchone()
    conn.close()

    if last and last["exit_timestamp"] and (last["pnl_usd"] or 0) < 0:
        last_dt = datetime.strptime(last["exit_timestamp"].replace(" EST", "").replace(" EDT", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=EST)
        elapsed = (datetime.now(EST) - last_dt).total_seconds() / 60.0
        if elapsed < POST_SL_COOLDOWN_MINS:
            return False, f"Cooldown ({int(POST_SL_COOLDOWN_MINS - elapsed)}m left)"

    return True, "OK"

# ==========================================
# 4. TECHNICAL TREND ENGINE (RATE-LIMIT SAFE)
# ==========================================
def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up, down = high.diff(), -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    return dx.ewm(alpha=1 / period, adjust=False).mean()

def evaluate_ticker_trend(ticker: str) -> tuple[dict, pd.DataFrame]:
    tk = yf.Ticker(ticker)
    df = tk.history(period="5d", interval="5m")
    if df is None or df.empty:
        raise ValueError(f"Yahoo returned empty 5m history for {ticker}")

    df = flatten_yf_df(df)
    df.index = df.index.tz_localize("UTC").tz_convert(EST) if df.index.tz is None else df.index.tz_convert(EST)
    df["trade_date"] = df.index.date
    dates = sorted(df["trade_date"].unique())
    pdc = float(df[df["trade_date"] == dates[-2]]["Close"].iloc[-1]) if len(dates) >= 2 else float(df["Close"].iloc[0])

    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, 1.0)
    df["VWAP"] = (tp * vol).groupby(df["trade_date"]).cumsum() / vol.groupby(df["trade_date"]).cumsum()
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss)))
    df["ADX_14"] = compute_adx(df, period=14)

    df = df.dropna(subset=["EMA_9", "EMA_21", "RSI_14", "ADX_14"])
    latest = df.iloc[-1]
    spot = round(float(latest["Close"]), 2)
    vwap = round(float(latest["VWAP"]), 2)
    e9, e21 = float(latest["EMA_9"]), float(latest["EMA_21"])
    adx = round(float(latest["ADX_14"]), 1)
    rsi = round(float(latest["RSI_14"]), 1)
    chg_pct = round(((spot - pdc) / pdc) * 100.0, 2)

    if spot > vwap and e9 > e21 and rsi <= 78:
        regime = "UPTREND"
        action = "BUY_CALL"
        score = abs(chg_pct) * 4.0 + adx + 15.0
    elif spot < vwap and e9 < e21 and rsi >= 22:
        regime = "DOWNTREND"
        action = "BUY_PUT"
        score = abs(chg_pct) * 4.0 + adx + 15.0
    elif spot <= MAX_CSP_STOCK_PRICE and rsi <= 52:
        regime = "CSP_SUPPORT"
        action = "SHORT_PUT"
        score = 25.0 + (52.0 - rsi)
    else:
        regime = "CHOP_NO_TREND"
        action = "HOLD"
        score = 0.0

    snap = {
        "ticker": ticker,
        "spot_price": spot,
        "day_change_pct": chg_pct,
        "vwap": vwap,
        "ema_9": round(e9, 2),
        "ema_21": round(e21, 2),
        "rsi_14": rsi,
        "adx_14": adx,
        "regime": regime,
        "action": action,
        "score": round(score, 1),
    }
    return snap, df

def render_chart(df: pd.DataFrame, snap: dict) -> bytes:
    plot_df = df.tail(60).copy()
    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.2),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.2),
        mpf.make_addplot(plot_df["VWAP"], panel=0, color="#e91e63", linestyle="--", width=1.2),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI", ylim=(10, 90)),
        mpf.make_addplot(plot_df["ADX_14"], panel=2, color="#212121", width=1.2, ylabel="ADX"),
    ]
    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"{snap['ticker']} ({snap['day_change_pct']:+.1f}%) | Spot: ${snap['spot_price']} | {snap['action']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2),
        figratio=(11, 7), datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. SINGLE-LEG CONTRACT PLANNER & VALIDATOR
# ==========================================
def bs_delta_theta(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str, is_short: bool) -> tuple[float, float]:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.18)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    if opt_type == "CALL":
        delta = norm.cdf(d1)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / 365.0
    else:
        delta = norm.cdf(d1) - 1.0
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / 365.0
    mult = -1.0 if is_short else 1.0
    return round(float(mult * delta), 3), round(float(mult * theta), 3)

def resolve_mark_price(row: pd.Series) -> tuple[float, float, float]:
    bid = float(row["bid"]) if pd.notna(row.get("bid")) and float(row["bid"]) > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row.get("ask")) and float(row["ask"]) > 0 else 0.0
    last = float(row["lastPrice"]) if pd.notna(row.get("lastPrice")) and float(row["lastPrice"]) > 0 else 0.0
    if bid > 0.03 and ask > bid:
        return round(bid, 2), round(ask, 2), round((bid + ask) / 2.0, 2)
    if last > 0.05:
        return round(last * 0.96, 2), round(last * 1.04, 2), round(last, 2)
    raise ValueError("No valid option quote")

def plan_and_validate_single_leg(ticker: str, spot: float, action: str) -> dict:
    tk = yf.Ticker(ticker)
    exps = list(tk.options or ())
    if not exps:
        raise ValueError(f"Yahoo returned empty options chain for {ticker}")

    today = datetime.now(EST).date()
    valid_exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in exps]
    valid_exps = [(e, d) for e, d in valid_exps if MIN_DTE <= d <= MAX_DTE]
    if not valid_exps:
        raise ValueError(f"No expiry in {MIN_DTE}-{MAX_DTE} DTE")

    chosen_exp, chosen_dte = min(valid_exps, key=lambda x: abs(x[1] - 5))
    is_short = action == "SHORT_PUT"
    opt_type = "CALL" if action == "BUY_CALL" else "PUT"
    side = "SELL" if is_short else "BUY"

    if is_short and spot > MAX_CSP_STOCK_PRICE:
        raise ValueError(f"{ticker} (${spot}) > ${MAX_CSP_STOCK_PRICE} CSP limit")

    chain = tk.option_chain(chosen_exp)
    df = chain.calls.copy() if opt_type == "CALL" else chain.puts.copy()
    df["est_price"] = np.where(
        (df["bid"].fillna(0) > 0.03) & (df["ask"].fillna(0) > df["bid"].fillna(0)),
        (df["bid"] + df["ask"]) / 2.0,
        df["lastPrice"].fillna(0),
    )
    candidates = df[df["est_price"] > 0.10].copy()
    if is_short:
        candidates = candidates[candidates["strike"] < spot * 0.99]
    else:
        candidates = candidates[candidates["est_price"] * CONTRACT_MULTIPLIER <= MAX_LONG_PREMIUM_USD]

    if candidates.empty:
        raise ValueError(f"No single-leg {opt_type} <= ${MAX_LONG_PREMIUM_USD:.0f}")

    target_delta = TARGET_SHORT_DELTA if is_short else TARGET_LONG_DELTA
    best_row, best_diff = None, 999.0
    for _, r in candidates.iterrows():
        iv_raw = r.get("impliedVolatility")
        iv = float(iv_raw) * 100.0 if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else 38.0
        d, _ = bs_delta_theta(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=is_short)
        diff = abs(abs(d) - target_delta)
        if diff <= MAX_DELTA_DEVIATION and diff < best_diff:
            best_diff, best_row = diff, r

    if best_row is None:
        raise ValueError(f"No {opt_type} near {target_delta:.2f} Delta")

    bid, ask, mid = resolve_mark_price(best_row)
    iv_raw = best_row.get("impliedVolatility")
    iv_pct = round(float(iv_raw) * 100.0, 1) if (pd.notna(iv_raw) and float(iv_raw) > 0.05) else 38.0
    strike = float(best_row["strike"])
    delta, theta = bs_delta_theta(spot, strike, chosen_dte, iv_pct, opt_type, is_short=is_short)

    if is_short:
        cap_req = round(strike * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_CSP_COLLATERAL_USD:
            raise ValueError(f"Collateral ${cap_req:,.2f} > ${MAX_CSP_COLLATERAL_USD:,.2f}")
        breakeven = round(strike - mid, 2)
        target_price = round(max(mid * (1.0 - SHORT_TARGET_DECAY_PCT), 0.03), 2)
        stop_loss = round(mid * SHORT_SL_MULT, 2)
    else:
        cap_req = round(mid * CONTRACT_MULTIPLIER * NUM_CONTRACTS, 2)
        if cap_req > MAX_LONG_PREMIUM_USD:
            raise ValueError(f"Cost ${cap_req:,.2f} > ${MAX_LONG_PREMIUM_USD:,.2f}")
        breakeven = round(strike + mid, 2) if opt_type == "CALL" else round(strike - mid, 2)
        target_price = round(mid * (1.0 + LONG_TARGET_PCT), 2)
        stop_loss = round(mid * (1.0 - LONG_SL_PCT), 2)

    return {
        "contract_symbol": str(best_row["contractSymbol"]),
        "side": side,
        "opt_type": opt_type,
        "strike": strike,
        "expiry_date": chosen_exp,
        "dte": chosen_dte,
        "bid": bid,
        "ask": ask,
        "entry_price": mid,
        "target_price": target_price,
        "stop_loss": stop_loss,
        "capital_required_usd": cap_req,
        "breakeven_price": breakeven,
        "iv_pct": iv_pct,
        "delta": delta,
        "theta": theta,
    }

# ==========================================
# 6. SINGLE GEMINI CALL -> CONFIDENCE LEVEL ONLY
# ==========================================
class AIConfidenceScore(BaseModel):
    ai_confidence: int = Field(ge=0, le=100, description="Confidence score from 0 to 100 for this setup")
    thesis: str = Field(description="1-sentence single-leg trend thesis")

def score_candidate_with_ai(snap: dict, chart_bytes: bytes) -> AIConfidenceScore:
    fallback_conf = int(min(92, max(65, round(snap["score"]))))
    if not client:
        return AIConfidenceScore(
            ai_confidence=fallback_conf,
            thesis=f"Technical {snap['regime']} confirmed (GEMINI_API_KEY unset).",
        )

    prompt = (
        f"Score this single-leg {snap['action']} setup on {snap['ticker']} from 0 to 100 "
        f"(Spot ${snap['spot_price']}, {snap['day_change_pct']:+.1f}%, VWAP ${snap['vwap']}, ADX {snap['adx_14']}, RSI {snap['rsi_14']}).\n"
        "Calibration: 80-95 = strong clean trend; 65-79 = valid setup with minor pullback/noise; below 65 = broken trend or reversal.\n"
        "Return ONLY ai_confidence (0-100) and a 1-sentence thesis."
    )
    for model_name in FALLBACK_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=AIConfidenceScore,
                    temperature=0.1,
                ),
            )
            return AIConfidenceScore.model_validate_json(resp.text)
        except Exception as e:
            print(f"[AI score {model_name}]: {e}", flush=True)

    return AIConfidenceScore(
        ai_confidence=fallback_conf,
        thesis=f"Technical {snap['regime']} confirmed (AI fallback).",
    )

# ==========================================
# 7. POSITION MONITOR & MAIN EXECUTION
# ==========================================
def evaluate_open_trades():
    for tr in get_open_trades():
        try:
            chain = yf.Ticker(tr["ticker"]).option_chain(tr["expiry_date"])
            df = chain.calls if tr["opt_type"] == "CALL" else chain.puts
            m = df[df["contractSymbol"] == tr["contract_symbol"]]
            row = m.iloc[0] if not m.empty else df.loc[(df["strike"] - tr["strike"]).abs().idxmin()]
            _, _, curr = resolve_mark_price(row)
        except Exception:
            continue

        entry = tr["entry_price"]
        is_short = tr["side"] == "SELL"
        sl = tr["stop_loss"]
        target = tr["target_price"]
        exit_reason = None

        if is_short:
            best_low = min(tr["peak_price"], curr)
            if curr < tr["peak_price"]:
                if (entry - best_low) / entry >= 0.25 and sl > entry:
                    sl = entry
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (best_low, sl, tr["id"]))
                conn.commit()
                conn.close()
            pnl_usd = (entry - curr) * tr["contracts"] * CONTRACT_MULTIPLIER
            pnl_pct = ((entry - curr) / entry) * 100.0
            if curr <= target:
                exit_reason = "50% DECAY TARGET HIT 🎯"
            elif curr >= sl:
                exit_reason = "BREAKEVEN EXIT 🛡️" if sl == entry else "STOP LOSS HIT 🛑"
        else:
            peak = max(tr["peak_price"], curr)
            if curr > tr["peak_price"]:
                gain = (peak - entry) / entry
                if gain >= TRAIL_TRIGGER_PCT:
                    new_sl = round(peak * (1.0 - TRAIL_STEP_PCT), 2)
                    if new_sl > sl:
                        sl = new_sl
                elif gain >= BREAKEVEN_LOCK_PCT and sl < entry:
                    sl = entry
                conn = sqlite3.connect(DB_PATH)
                conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (peak, sl, tr["id"]))
                conn.commit()
                conn.close()
            pnl_usd = (curr - entry) * tr["contracts"] * CONTRACT_MULTIPLIER
            pnl_pct = ((curr - entry) / entry) * 100.0
            if curr >= target:
                exit_reason = "+35% TREND TARGET HIT 🎯"
            elif curr <= sl:
                exit_reason = "TRAILING LOCK 🔒" if sl > entry else ("BREAKEVEN EXIT 🛡️" if sl == entry else "STOP LOSS HIT (-20%) 🛑")

        if exit_reason:
            now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M:%S EST")
            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                "UPDATE trades SET exit_timestamp = ?, exit_price = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ? WHERE id = ?",
                (now_str, curr, round(pnl_usd, 2), exit_reason, tr["id"]),
            )
            conn.commit()
            conn.close()
            bal = get_virtual_balance()
            wins, total, rate = get_win_stats()
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[SINGLE-LEG CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Contract:</b> <code>{esc(tr['contract_symbol'])}</code> ({esc(tr['action'])})\n"
                f"<b>Reason:</b> <b>{esc(exit_reason)}</b> | <b>P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.1f}%)</b>\n"
                f"<b>Win Rate:</b> <b>{rate}%</b> ({wins}/{total}) | <b>Balance:</b> <b>${bal:,.2f}</b>"
            )

def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running Rate-Limit-Safe Single-Leg Agent (test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5 or now_est.time() < dt_time(9, 40) or now_est.time() >= dt_time(15, 50):
            return False

    ranked = []
    errors = []
    for sym in WATCHLIST_STOCKS:
        if not test_mode:
            ok, reason = can_trade_ticker(sym)
            if not ok:
                errors.append(f"• {sym}: {reason}")
                continue
        try:
            snap, df = evaluate_ticker_trend(sym)
            if snap["action"] != "HOLD":
                ranked.append((snap["score"], snap, df))
            else:
                errors.append(f"• {sym} (${snap['spot_price']}, {snap['day_change_pct']:+.1f}%): Chop/No Trend")
            time.sleep(0.8)  # Jitter prevents GitHub Actions Yahoo 429 blocks
        except Exception as e:
            errors.append(f"• {sym}: Fetch error ({e})")

    ranked.sort(key=lambda x: x[0], reverse=True)

    for score, snap, df in ranked:
        ticker = snap["ticker"]
        try:
            plan = plan_and_validate_single_leg(ticker, snap["spot_price"], snap["action"])
            chart_bytes = render_chart(df, snap)
            ai_res = score_candidate_with_ai(snap, chart_bytes)

            if ai_res.ai_confidence < MIN_AI_CONFIDENCE:
                errors.append(f"• {ticker}: AI Confidence {ai_res.ai_confidence}% < {MIN_AI_CONFIDENCE}% ({ai_res.thesis})")
                print(f"[{ticker}] Skipped: AI Confidence {ai_res.ai_confidence}% < {MIN_AI_CONFIDENCE}%", flush=True)
                continue

            price_lbl = "Credit" if plan["side"] == "SELL" else "Debit"
            pre_msg = (
                f"⏳ <b>[STAGE 1: SINGLE-LEG PLAN — {esc(ticker)} ({snap['day_change_pct']:+.1f}%)]</b>\n"
                f"<b>Trend:</b> {esc(snap['regime'])} | <b>AI Confidence:</b> <b>{ai_res.ai_confidence}%</b> | <b>Contract:</b> <b>{esc(plan['side'])} 1x {esc(plan['contract_symbol'])}</b> (${plan['strike']:.2f} {esc(plan['opt_type'])}, {plan['dte']} DTE)\n"
                f"<b>Entry Mid:</b> <b>${plan['entry_price']:.2f}</b> | <b>Target:</b> ${plan['target_price']:.2f} | <b>Stop:</b> ${plan['stop_loss']:.2f}\n"
                f"<b>Capital:</b> ${plan['capital_required_usd']:,.2f} | <b>Greeks:</b> Δ {plan['delta']:+.3f}, Θ {plan['theta']:+.3f}/d\n"
                f"<b>Thesis:</b> {esc(ai_res.thesis)}"
            )
            print(pre_msg, flush=True)
            send_telegram(pre_msg, photo_bytes=chart_bytes)

            if test_mode:
                return False

            free_cash = round(get_virtual_balance() - get_locked_capital(), 2)
            if plan["capital_required_usd"] > free_cash:
                errors.append(f"• {ticker}: Needs ${plan['capital_required_usd']:,.2f} > free ${free_cash:,.2f}")
                continue

            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO trades (
                    timestamp, ticker, contract_symbol, trend_regime, action, side, opt_type,
                    strike, expiry_date, dte, contracts, entry_price, peak_price, stop_loss,
                    target_price, capital_required_usd, breakeven_price, iv_pct, delta, theta,
                    status, ai_confidence, ai_reasoning
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """, (
                now_est.strftime("%Y-%m-%d %H:%M:%S EST"), ticker, plan["contract_symbol"],
                snap["regime"], snap["action"], plan["side"], plan["opt_type"],
                plan["strike"], plan["expiry_date"], plan["dte"], NUM_CONTRACTS, plan["entry_price"],
                plan["entry_price"], plan["stop_loss"], plan["target_price"], plan["capital_required_usd"],
                plan["breakeven_price"], plan["iv_pct"], plan["delta"], plan["theta"], ai_res.ai_confidence, ai_res.thesis
            ))
            trade_id = cur.lastrowid
            conn.commit()
            conn.close()

            send_telegram(
                f"🟢 <b>[STAGE 2: SINGLE-LEG OPENED — ID #{trade_id}]</b>\n"
                f"<b>Contract:</b> <code>{esc(plan['contract_symbol'])}</code> ({esc(plan['side'])} {esc(plan['opt_type'])}) | <b>AI Confidence:</b> <b>{ai_res.ai_confidence}%</b>\n"
                f"<b>Fill ({price_lbl}):</b> <b>${plan['entry_price']:.2f}</b> | <b>Target:</b> ${plan['target_price']:.2f} | <b>Stop:</b> ${plan['stop_loss']:.2f}"
            )
            return True
        except Exception as e:
            errors.append(f"• {ticker} ({snap['action']}): {e}")
            print(f"[{ticker}] Plan skipped: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    if test_mode or (now_est.minute % 30) < 5:
        wins, total, rate = get_win_stats()
        send_telegram(
            f"📡 <b>[SINGLE-LEG DIAGNOSTIC REPORT ({elapsed}s)]</b>\n"
            f"<b>API Key Set:</b> {bool(GEMINI_API_KEY)} | <b>Win Rate:</b> <b>{rate}%</b> ({wins}/{total}) | <b>Free Cash:</b> ${get_virtual_balance() - get_locked_capital():,.2f}\n"
            f"<b>Scan Details:</b>\n" + ("\n".join(errors[:8]) if errors else "• No setups found.")
        )
    return True

def run_burst_loop(burst_minutes: int = 15):
    deadline = time.monotonic() + (burst_minutes * 60) - 20
    while True:
        try:
            if not run_single_cycle(test_mode=False):
                break
        except Exception as e:
            print(f"[ERROR] {e}", flush=True)
        has_open = len(get_open_trades()) > 0
        now_est = datetime.now(EST)
        sleep_secs = OPEN_TRADE_POLL_SECS if has_open else max(ENTRY_SCAN_BAR_SECS - ((now_est.minute % 5) * 60 + now_est.second) + 3, 15)
        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnostic-First Single-Leg Stock Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--burst-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)b
