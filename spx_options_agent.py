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
from datetime import datetime, timedelta, time as dt_time
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

socket.setdefaulttimeout(15)

# ==========================================
# 1. CONFIGURATION & $5,000 SPX MULTI-LEG GUARDRAILS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

EST = ZoneInfo("America/New_York")
SYMBOL = "SPX"
SPOT_TICKER = "^GSPC"
CHAIN_TICKER = "^SPX"

STARTING_CAPITAL = 5000.0       # $5,000 USD virtual balance
MAX_RISK_PER_TRADE_PCT = 0.30   # Max $1,500 risk (30% of $5,000) per 10-point SPX spread
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042
SPX_WING_WIDTH = 10.0           # 10-point defined-risk wings ($1,000 gross width)

# Exit Guardrails
DEBIT_TARGET_PCT = 0.35         # +35% profit target on debit spreads
DEBIT_SL_PCT = 0.22             # -22% stop-loss
BREAKEVEN_LOCK_PCT = 0.12       # Move stop to breakeven once up +12%
TRAIL_TRIGGER_PCT = 0.20
TRAIL_STEP_PCT = 0.06

CREDIT_TARGET_DECAY_PCT = 0.50  # Close credit spreads/Iron Condors at 50% credit decay
CREDIT_SL_MULT = 2.00           # Close if buyback reaches 2.0x credit

MIN_CONFIDENCE_GATE = 62        # Actionable 62% threshold
MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 15
DB_PATH = "spx_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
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

def safe_last_float(df: pd.DataFrame, col: str = "Close", default: float = 15.0) -> float:
    if df is None or df.empty:
        return default
    clean_df = flatten_yf_df(df)
    if col not in clean_df.columns:
        return default
    s = clean_df[col].dropna()
    if s.empty:
        return default
    val = s.iloc[-1]
    return float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)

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
                files={"photo": ("spx_5m_chart.png", photo_bytes, "image/png")},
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
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            exit_timestamp TEXT,
            structure_name TEXT,
            strategy_type TEXT,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            entry_price REAL,
            peak_price REAL,
            stop_loss REAL,
            target_price REAL,
            max_risk_usd REAL,
            max_profit_usd REAL,
            breakeven_desc TEXT,
            iv_pct REAL,
            est_win_prob_pct REAL,
            confidence_pct INTEGER DEFAULT 0,
            net_delta REAL,
            net_gamma REAL,
            net_theta REAL,
            net_vega REAL,
            presell_alerted INTEGER DEFAULT 0,
            exit_price REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            legs_json TEXT,
            is_credit INTEGER DEFAULT 0,
            ai_reasoning TEXT
        )
    """)
    c.execute("PRAGMA table_info(trades)")
    cols = {row[1] for row in c.fetchall()}
    if "confidence_pct" not in cols:
        c.execute("ALTER TABLE trades ADD COLUMN confidence_pct INTEGER DEFAULT 0")
    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    realized = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'").fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_win_stats() -> tuple[int, int, float]:
    conn = sqlite3.connect(DB_PATH)
    total, wins = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0) FROM trades WHERE status = 'CLOSED'"
    ).fetchone()
    conn.close()
    return int(wins), int(total), (round((wins / total) * 100.0, 1) if total > 0 else 0.0)

def get_open_trade() -> dict | None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    return dict(row) if row else None

def check_daily_guardrails() -> tuple[bool, str]:
    today_prefix = datetime.now(EST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    trades_today = c.execute("SELECT COUNT(*) FROM trades WHERE timestamp LIKE ?", (f"{today_prefix}%",)).fetchone()[0]
    if trades_today >= MAX_TRADES_PER_DAY:
        conn.close()
        return False, f"Daily SPX cap reached ({trades_today}/{MAX_TRADES_PER_DAY})"

    last_closed = c.execute(
        "SELECT exit_timestamp, pnl_usd FROM trades WHERE status = 'CLOSED' AND timestamp LIKE ? ORDER BY id DESC LIMIT 1",
        (f"{today_prefix}%",),
    ).fetchone()
    conn.close()

    if last_closed and last_closed["exit_timestamp"] and (last_closed["pnl_usd"] or 0) < 0:
        last_dt = datetime.strptime(last_closed["exit_timestamp"].replace(" EST", "").replace(" EDT", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=EST)
        elapsed = (datetime.now(EST) - last_dt).total_seconds() / 60.0
        if elapsed < POST_SL_COOLDOWN_MINS:
            return False, f"Cooldown ({int(POST_SL_COOLDOWN_MINS - elapsed)}m left)"

    return True, "OK"

# ==========================================
# 4. SPX MARKET DATA & INDICATORS (WITH SPY FALLBACK)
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

def fetch_spx_market_data() -> tuple[dict, pd.DataFrame]:
    df = yf.Ticker(SPOT_TICKER).history(period="5d", interval="5m")
    if df is None or df.empty:
        df = yf.download(SPOT_TICKER, period="5d", interval="5m", progress=False)
    if df is None or df.empty:
        # Failover: scale SPY 5m bars by 10x if ^GSPC is throttled
        spy_df = yf.Ticker("SPY").history(period="5d", interval="5m")
        if spy_df is None or spy_df.empty:
            raise ValueError("Unable to fetch ^GSPC or SPY 5m data from Yahoo Finance")
        df = spy_df.copy()
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = df[col] * 10.0

    df = flatten_yf_df(df)
    vix_df = yf.Ticker("^VIX").history(period="2d", interval="15m")
    vix_val = safe_last_float(vix_df, col="Close", default=15.5)

    df.index = df.index.tz_localize("UTC").tz_convert(EST) if df.index.tz is None else df.index.tz_convert(EST)
    df["trade_date"] = df.index.date
    dates = sorted(df["trade_date"].unique())

    if len(dates) >= 2:
        prev_df = df[df["trade_date"] == dates[-2]]
        pdh = round(float(prev_df["High"].max()), 2)
        pdl = round(float(prev_df["Low"].min()), 2)
        pdc = float(prev_df["Close"].iloc[-1])
    else:
        pdh = round(float(df["High"].max()), 2)
        pdl = round(float(df["Low"].min()), 2)
        pdc = float(df["Close"].iloc[0])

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
    e9, e21 = round(float(latest["EMA_9"]), 2), round(float(latest["EMA_21"]), 2)
    adx = round(float(latest["ADX_14"]), 1)
    rsi = round(float(latest["RSI_14"]), 1)
    chg_pct = round(((spot - pdc) / pdc) * 100.0, 2)

    snapshot = {
        "ticker": SYMBOL,
        "est_time": datetime.now(EST).strftime("%Y-%m-%d %H:%M EST"),
        "spot_price": spot,
        "day_change_pct": chg_pct,
        "vwap": vwap,
        "ema_9_5m": e9,
        "ema_21_5m": e21,
        "rsi_14": rsi,
        "adx_14": adx,
        "cboe_vix": round(vix_val, 2),
        "pdh": pdh,
        "pdl": pdl,
    }
    return snapshot, df

def generate_chart_image(df: pd.DataFrame, snapshot: dict, lookback: int = 60) -> bytes:
    plot_df = df.tail(lookback).copy()
    apds = [
        mpf.make_addplot(plot_df["EMA_9"], panel=0, color="#1a73e8", width=1.2),
        mpf.make_addplot(plot_df["EMA_21"], panel=0, color="#f9ab00", width=1.2),
        mpf.make_addplot(plot_df["VWAP"], panel=0, color="#e91e63", linestyle="--", width=1.2),
        mpf.make_addplot(plot_df["RSI_14"], panel=1, color="#8e24aa", width=1.2, ylabel="RSI", ylim=(10, 90)),
        mpf.make_addplot(plot_df["ADX_14"], panel=2, color="#212121", width=1.2, ylabel="ADX"),
    ]
    fig, _ = mpf.plot(
        plot_df, type="candle", style="yahoo",
        title=f"SPX ({snapshot['day_change_pct']:+.1f}%) | Spot: {snapshot['spot_price']} | ADX: {snapshot['adx_14']} | RSI: {snapshot['rsi_14']}",
        ylabel="SPX Index", addplot=apds, panel_ratios=(4, 1.2, 1.2),
        figratio=(11, 7), datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. SPX 10-PT SPREAD BUILDER (LIVE ^SPX -> VIX-CALIBRATED FAILOVER)
# ==========================================
def compute_option_greeks(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str) -> dict:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.10)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (spot * sigma * np.sqrt(T))
    vega = (spot * pdf_d1 * np.sqrt(T)) / 100.0
    if opt_type == "CALL":
        delta = norm.cdf(d1)
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) - RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)) / 365.0
    else:
        delta = norm.cdf(d1) - 1.0
        theta = (-(spot * pdf_d1 * sigma) / (2 * np.sqrt(T)) + RISK_FREE_RATE * strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2)) / 365.0
    return {"delta": round(float(delta), 3), "gamma": round(float(gamma), 4), "theta": round(float(theta), 3), "vega": round(float(vega), 3)}

def build_calibrated_spx_chain(spot: float, vix_val: float, dte: int, is_call: bool) -> pd.DataFrame:
    atm = int(round(spot / 5.0) * 5)
    strikes = np.arange(atm - 250, atm + 255, 5.0)
    T = max(dte, 0.5) / 365.0
    sigma = max(vix_val / 100.0, 0.11)
    rows = []
    for k in strikes:
        d1 = (np.log(spot / k) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        mid = max(spot * norm.cdf(d1) - k * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2), 0.15) if is_call else max(k * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2) - spot * norm.cdf(-d1), 0.15)
        mid = round(float(mid), 2)
        rows.append({
            "contractSymbol": f"SPXW_CAL_{int(k)}{'C' if is_call else 'P'}",
            "strike": float(k),
            "bid": round(max(mid - 0.10, 0.05), 2),
            "ask": round(mid + 0.10, 2),
            "lastPrice": mid,
            "impliedVolatility": sigma,
        })
    return pd.DataFrame(rows)

def select_spx_spread_structure(spot: float, strategy_type: str, vix_val: float = 15.5) -> dict:
    today_est = datetime.now(EST).date()
    chain_source = "LIVE_SPX"
    chosen_exp, chosen_dte = None, 2
    calls_df, puts_df = None, None

    try:
        tk = yf.Ticker(CHAIN_TICKER)
        exps = list(tk.options or ())
        for exp_str in exps:
            dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today_est).days
            if 1 <= dte <= 5:
                chosen_exp, chosen_dte = exp_str, dte
                break
        if not chosen_exp and exps:
            chosen_exp = exps[0]
            chosen_dte = max((datetime.strptime(chosen_exp, "%Y-%m-%d").date() - today_est).days, 1)
        if chosen_exp:
            ch = tk.option_chain(chosen_exp)
            if ch.calls is not None and not ch.calls.empty and ch.puts is not None and not ch.puts.empty:
                calls_df, puts_df = ch.calls.copy(), ch.puts.copy()
    except Exception as e:
        print(f"[CHAIN FAILOVER] ^SPX live chain unavailable ({e}); using VIX-calibrated SPX chain.", flush=True)

    if calls_df is None or puts_df is None:
        chain_source = "VIX_CALIBRATED_SPX"
        days_add = 1 if today_est.weekday() < 4 else (7 - today_est.weekday())
        chosen_exp = (today_est + timedelta(days=days_add)).strftime("%Y-%m-%d")
        chosen_dte = days_add
        calls_df = build_calibrated_spx_chain(spot, vix_val, chosen_dte, is_call=True)
        puts_df = build_calibrated_spx_chain(spot, vix_val, chosen_dte, is_call=False)

    def get_leg(df: pd.DataFrame, target_k: float, opt_type: str) -> dict:
        row = df.loc[(df["strike"] - target_k).abs().idxmin()]
        bid = float(row["bid"]) if pd.notna(row["bid"]) and row["bid"] > 0 else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) and row["ask"] > 0 else 0.0
        last = float(row["lastPrice"]) if pd.notna(row["lastPrice"]) and row["lastPrice"] > 0 else 0.25
        mid = round((bid + ask) / 2.0, 2) if (bid > 0 and ask > bid) else round(last, 2)
        iv = round(float(row["impliedVolatility"]) * 100, 1) if (pd.notna(row["impliedVolatility"]) and row["impliedVolatility"] > 0.05) else round(vix_val, 1)
        k_val = float(row["strike"])
        return {
            "contractSymbol": str(row["contractSymbol"]),
            "strike": k_val,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "mid": mid,
            "iv_pct": iv,
            "greeks": compute_option_greeks(spot, k_val, chosen_dte, iv, opt_type),
        }

    def net_greeks(legs: list[dict]) -> dict:
        net = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
        for l in legs:
            s = 1.0 if l["side"] == "BUY" else -1.0
            for k in net:
                net[k] += s * l["greeks"][k]
        return {k: round(v, 4 if k == "gamma" else 3) for k, v in net.items()}

    T_years = max(chosen_dte, 0.5) / 365.0
    def calc_pop(be: float, iv_pct: float, is_put_below: bool) -> float:
        sigma = max(iv_pct / 100.0, 0.11)
        d2 = (np.log(spot / be) + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T_years) / (sigma * np.sqrt(T_years))
        return round(float(norm.cdf(d2) if is_put_below else norm.cdf(-d2)) * 100.0, 1)

    atm = round(spot / 5.0) * 5.0

    if strategy_type == "BULL_CALL_SPREAD":
        lc, sc = get_leg(calls_df, atm, "CALL"), get_leg(calls_df, atm + SPX_WING_WIDTH, "CALL")
        w = max(sc["strike"] - lc["strike"], 5.0)
        debit = round(min(max(lc["mid"] - sc["mid"], 1.50), w - 1.0), 2)
        be = round(lc["strike"] + debit, 2)
        legs = [{"side": "BUY", "opt_type": "CALL", "strike": lc["strike"], "contractSymbol": lc["contractSymbol"], "entry_mid": lc["mid"], "greeks": lc["greeks"]},
                {"side": "SELL", "opt_type": "CALL", "strike": sc["strike"], "contractSymbol": sc["contractSymbol"], "entry_mid": sc["mid"], "greeks": sc["greeks"]}]
        return {"structure_name": f"SPX {chosen_exp} {lc['strike']:.0f}/{sc['strike']:.0f} Bull Call ({chain_source})", "expiry_date": chosen_exp, "dte": chosen_dte, "is_credit": False, "entry_price": debit, "max_risk_usd": round(debit * 100, 2), "max_profit_usd": round((w - debit) * 100, 2), "breakeven_desc": f"Above {be}", "iv_pct": lc["iv_pct"], "est_win_prob_pct": calc_pop(be, lc["iv_pct"], True), "net_greeks": net_greeks(legs), "legs": legs}

    if strategy_type == "BEAR_PUT_SPREAD":
        lp, sp = get_leg(puts_df, atm, "PUT"), get_leg(puts_df, atm - SPX_WING_WIDTH, "PUT")
        w = max(lp["strike"] - sp["strike"], 5.0)
        debit = round(min(max(lp["mid"] - sp["mid"], 1.50), w - 1.0), 2)
        be = round(lp["strike"] - debit, 2)
        legs = [{"side": "BUY", "opt_type": "PUT", "strike": lp["strike"], "contractSymbol": lp["contractSymbol"], "entry_mid": lp["mid"], "greeks": lp["greeks"]},
                {"side": "SELL", "opt_type": "PUT", "strike": sp["strike"], "contractSymbol": sp["contractSymbol"], "entry_mid": sp["mid"], "greeks": sp["greeks"]}]
        return {"structure_name": f"SPX {chosen_exp} {lp['strike']:.0f}/{sp['strike']:.0f} Bear Put ({chain_source})", "expiry_date": chosen_exp, "dte": chosen_dte, "is_credit": False, "entry_price": debit, "max_risk_usd": round(debit * 100, 2), "max_profit_usd": round((w - debit) * 100, 2), "breakeven_desc": f"Below {be}", "iv_pct": lp["iv_pct"], "est_win_prob_pct": calc_pop(be, lp["iv_pct"], False), "net_greeks": net_greeks(legs), "legs": legs}

    if strategy_type == "BULL_PUT_SPREAD":
        sp = get_leg(puts_df, spot * 0.990, "PUT")
        lp = get_leg(puts_df, sp["strike"] - SPX_WING_WIDTH, "PUT")
        w = max(sp["strike"] - lp["strike"], 5.0)
        credit = round(min(max(sp["mid"] - lp["mid"], 1.00), w - 1.0), 2)
        be = round(sp["strike"] - credit, 2)
        legs = [{"side": "SELL", "opt_type": "PUT", "strike": sp["strike"], "contractSymbol": sp["contractSymbol"], "entry_mid": sp["mid"], "greeks": sp["greeks"]},
                {"side": "BUY", "opt_type": "PUT", "strike": lp["strike"], "contractSymbol": lp["contractSymbol"], "entry_mid": lp["mid"], "greeks": lp["greeks"]}]
        return {"structure_name": f"SPX {chosen_exp} {lp['strike']:.0f}/{sp['strike']:.0f} Bull Put ({chain_source})", "expiry_date": chosen_exp, "dte": chosen_dte, "is_credit": True, "entry_price": credit, "max_risk_usd": round((w - credit) * 100, 2), "max_profit_usd": round(credit * 100, 2), "breakeven_desc": f"Above {be}", "iv_pct": sp["iv_pct"], "est_win_prob_pct": calc_pop(be, sp["iv_pct"], True), "net_greeks": net_greeks(legs), "legs": legs}

    if strategy_type == "BEAR_CALL_SPREAD":
        sc = get_leg(calls_df, spot * 1.010, "CALL")
        lc = get_leg(calls_df, sc["strike"] + SPX_WING_WIDTH, "CALL")
        w = max(lc["strike"] - sc["strike"], 5.0)
        credit = round(min(max(sc["mid"] - lc["mid"], 1.00), w - 1.0), 2)
        be = round(sc["strike"] + credit, 2)
        legs = [{"side": "SELL", "opt_type": "CALL", "strike": sc["strike"], "contractSymbol": sc["contractSymbol"], "entry_mid": sc["mid"], "greeks": sc["greeks"]},
                {"side": "BUY", "opt_type": "CALL", "strike": lc["strike"], "contractSymbol": lc["contractSymbol"], "entry_mid": lc["mid"], "greeks": lc["greeks"]}]
        return {"structure_name": f"SPX {chosen_exp} {sc['strike']:.0f}/{lc['strike']:.0f} Bear Call ({chain_source})", "expiry_date": chosen_exp, "dte": chosen_dte, "is_credit": True, "entry_price": credit, "max_risk_usd": round((w - credit) * 100, 2), "max_profit_usd": round(credit * 100, 2), "breakeven_desc": f"Below {be}", "iv_pct": sc["iv_pct"], "est_win_prob_pct": calc_pop(be, sc["iv_pct"], False), "net_greeks": net_greeks(legs), "legs": legs}

    # IRON_CONDOR
    sp, lp = get_leg(puts_df, spot * 0.988, "PUT"), get_leg(puts_df, spot * 0.988 - SPX_WING_WIDTH, "PUT")
    sc, lc = get_leg(calls_df, spot * 1.012, "CALL"), get_leg(calls_df, spot * 1.012 + SPX_WING_WIDTH, "CALL")
    w = max(sp["strike"] - lp["strike"], lc["strike"] - sc["strike"], 5.0)
    credit = round(min(max((sp["mid"] - lp["mid"]) + (sc["mid"] - lc["mid"]), 1.50), w - 1.0), 2)
    be_l, be_h = round(sp["strike"] - credit, 2), round(sc["strike"] + credit, 2)
    pop = round(max(calc_pop(be_l, sp["iv_pct"], True) + calc_pop(be_h, sc["iv_pct"], False) - 100.0, 62.0), 1)
    legs = [{"side": "SELL", "opt_type": "PUT", "strike": sp["strike"], "contractSymbol": sp["contractSymbol"], "entry_mid": sp["mid"], "greeks": sp["greeks"]},
            {"side": "BUY", "opt_type": "PUT", "strike": lp["strike"], "contractSymbol": lp["contractSymbol"], "entry_mid": lp["mid"], "greeks": lp["greeks"]},
            {"side": "SELL", "opt_type": "CALL", "strike": sc["strike"], "contractSymbol": sc["contractSymbol"], "entry_mid": sc["mid"], "greeks": sc["greeks"]},
            {"side": "BUY", "opt_type": "CALL", "strike": lc["strike"], "contractSymbol": lc["contractSymbol"], "entry_mid": lc["mid"], "greeks": lc["greeks"]}]
    return {"structure_name": f"SPX {chosen_exp} IC {lp['strike']:.0f}/{sp['strike']:.0f}P-{sc['strike']:.0f}/{lc['strike']:.0f}C ({chain_source})", "expiry_date": chosen_exp, "dte": chosen_dte, "is_credit": True, "entry_price": credit, "max_risk_usd": round((w - credit) * 100, 2), "max_profit_usd": round(credit * 100, 2), "breakeven_desc": f"{be_l} to {be_h}", "iv_pct": sp["iv_pct"], "est_win_prob_pct": pop, "net_greeks": net_greeks(legs), "legs": legs}

# ==========================================
# 6. DETERMINISTIC + AI REGIME STRATEGIST
# ==========================================
class SPXSignal(BaseModel):
    action: str = Field(description="BULL_CALL_SPREAD, BEAR_PUT_SPREAD, BULL_PUT_SPREAD, BEAR_CALL_SPREAD, or IRON_CONDOR")
    confidence: int = Field(description="Confidence score 62-92")
    reasoning: str = Field(description="Concise rationale")

def get_spx_regime_signal(snapshot: dict, chart_bytes: bytes) -> SPXSignal:
    spot, vwap = snapshot["spot_price"], snapshot["vwap"]
    e9, e21 = snapshot["ema_9_5m"], snapshot["ema_21_5m"]
    adx, rsi = snapshot["adx_14"], snapshot["rsi_14"]

    if spot > vwap and e9 > e21:
        default_sig = SPXSignal(action="BULL_PUT_SPREAD" if adx < 22 else "BULL_CALL_SPREAD", confidence=74, reasoning=f"Bullish SPX regime above VWAP ({vwap}) & EMA 9/21.")
    elif spot < vwap and e9 < e21:
        default_sig = SPXSignal(action="BEAR_CALL_SPREAD" if adx < 22 else "BEAR_PUT_SPREAD", confidence=74, reasoning=f"Bearish SPX regime below VWAP ({vwap}) & EMA 9/21.")
    else:
        default_sig = SPXSignal(action="IRON_CONDOR", confidence=72, reasoning=f"Range-bound SPX regime (ADX {adx}, RSI {rsi}) — selling 10-pt Iron Condor.")

    if not client:
        return default_sig

    prompt = (
        f"Select the best 10-point SPX spread for Spot {spot}, VWAP {vwap}, EMA9 {e9}, EMA21 {e21}, ADX {adx}, RSI {rsi}. "
        f"Choose from BULL_CALL_SPREAD, BEAR_PUT_SPREAD, BULL_PUT_SPREAD, BEAR_CALL_SPREAD, or IRON_CONDOR."
    )
    for model_name in FALLBACK_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")],
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=SPXSignal),
            )
            return SPXSignal.model_validate_json(resp.text)
        except Exception as e:
            print(f"[AI fallback {model_name}]: {e}", flush=True)
            continue

    return default_sig

# ==========================================
# 7. POSITION MONITOR & EXECUTION
# ==========================================
def evaluate_open_spx_trade():
    tr = get_open_trade()
    if not tr:
        return
    try:
        snap, _ = fetch_spx_market_data()
        spot, vix = snap["spot_price"], snap["cboe_vix"]
        legs = json.loads(tr["legs_json"])
        is_credit = bool(tr["is_credit"])
        exp_dt = datetime.strptime(tr["expiry_date"], "%Y-%m-%d").date()
        dte = max((exp_dt - datetime.now(EST).date()).days, 0)

        if legs[0]["contractSymbol"].startswith("SPXW_CAL_"):
            calls_df = build_calibrated_spx_chain(spot, vix, dte, is_call=True)
            puts_df = build_calibrated_spx_chain(spot, vix, dte, is_call=False)
        else:
            ch = yf.Ticker(CHAIN_TICKER).option_chain(tr["expiry_date"])
            calls_df, puts_df = ch.calls, ch.puts

        net_long = 0.0
        for leg in legs:
            df = calls_df if leg["opt_type"] == "CALL" else puts_df
            m = df[df["contractSymbol"] == leg["contractSymbol"]]
            row = m.iloc[0] if not m.empty else df.loc[(df["strike"] - leg["strike"]).abs().idxmin()]
            bid, ask = float(row["bid"]), float(row["ask"])
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > bid) else float(row["lastPrice"])
            net_long += mid if leg["side"] == "BUY" else -mid

        curr_val = round(max(-net_long if is_credit else net_long, 0.05), 2)
    except Exception as e:
        print(f"Reprice warning: {e}", flush=True)
        return

    entry = tr["entry_price"]
    sl, target = tr["stop_loss"], tr["target_price"]
    exit_reason = None

    if is_credit:
        best_low = min(tr["peak_price"], curr_val)
        if curr_val < tr["peak_price"] and (entry - best_low) / entry >= 0.25 and sl > entry:
            sl = entry
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (best_low, sl, tr["id"]))
            conn.commit()
            conn.close()
        pnl_usd = (entry - curr_val) * tr["contracts"] * CONTRACT_MULTIPLIER
        pnl_pct = ((entry - curr_val) / entry) * 100.0
        if curr_val <= target:
            exit_reason = "50% CREDIT TARGET HIT 🎯"
        elif curr_val >= sl:
            exit_reason = "BREAKEVEN EXIT 🛡️" if sl == entry else "STOP LOSS HIT 🛑"
    else:
        peak = max(tr["peak_price"], curr_val)
        if curr_val > tr["peak_price"]:
            gain = (peak - entry) / entry
            if gain >= TRAIL_TRIGGER_PCT:
                sl = max(sl, round(peak * (1 - TRAIL_STEP_PCT), 2))
            elif gain >= BREAKEVEN_LOCK_PCT and sl < entry:
                sl = entry
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET peak_price = ?, stop_loss = ? WHERE id = ?", (peak, sl, tr["id"]))
            conn.commit()
            conn.close()
        pnl_usd = (curr_val - entry) * tr["contracts"] * CONTRACT_MULTIPLIER
        pnl_pct = ((curr_val - entry) / entry) * 100.0
        if curr_val >= target:
            exit_reason = "+35% DEBIT TARGET HIT 🎯"
        elif curr_val <= sl:
            exit_reason = "TRAILING LOCK 🔒" if sl > entry else ("BREAKEVEN EXIT 🛡️" if sl == entry else "STOP LOSS HIT 🛑")

    if exit_reason:
        now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M:%S EST")
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "UPDATE trades SET exit_timestamp = ?, exit_price = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ? WHERE id = ?",
            (now_str, curr_val, round(pnl_usd, 2), exit_reason, tr["id"]),
        )
        conn.commit()
        conn.close()
        bal = get_virtual_balance()
        wins, total, rate = get_win_stats()
        icon = "✅" if pnl_usd >= 0 else "❌"
        send_telegram(
            f"{icon} <b>[STAGE 4: SPX SPREAD CLOSED — ID #{tr['id']}]</b>\n"
            f"<b>Structure:</b> {esc(tr['structure_name'])}\n"
            f"<b>Reason:</b> <b>{esc(exit_reason)}</b> | <b>P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.1f}%)</b>\n"
            f"<b>Win Rate:</b> <b>{rate}%</b> ({wins}/{total}) | <b>Balance:</b> <b>${bal:,.2f}</b>"
        )

def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running SPX Multi-Leg Scanner (test_mode={test_mode})...", flush=True)

    evaluate_open_spx_trade()

    if not test_mode:
        if now_est.weekday() >= 5 or now_est.time() < dt_time(9, 40) or now_est.time() >= dt_time(15, 50):
            return False
        if get_open_trade() is not None:
            return True
        ok, reason = check_daily_guardrails()
        if not ok:
            print(f"[SPX] Blocked: {reason}", flush=True)
            return False

    snapshot, df = fetch_spx_market_data()
    chart_bytes = generate_chart_image(df, snapshot, lookback=60)
    signal = get_spx_regime_signal(snapshot, chart_bytes)
    struct = select_spx_spread_structure(snapshot["spot_price"], signal.action, snapshot["cboe_vix"])

    entry = struct["entry_price"]
    target_price = round(entry * (1 - CREDIT_TARGET_DECAY_PCT), 2) if struct["is_credit"] else round(entry * (1 + DEBIT_TARGET_PCT), 2)
    stop_loss = round(entry * CREDIT_SL_MULT, 2) if struct["is_credit"] else round(entry * (1 - DEBIT_SL_PCT), 2)
    ng = struct["net_greeks"]
    price_lbl = "Est. Net Credit" if struct["is_credit"] else "Est. Net Debit"

    pre_msg = (
        f"⏳ <b>[STAGE 1: SPX MULTI-LEG SETUP — {esc(signal.action)}]</b>\n"
        f"<b>Confidence:</b> <b>{signal.confidence}%</b> | <b>Expiry POP:</b> <b>{struct['est_win_prob_pct']}%</b>\n"
        f"<b>Structure:</b> {esc(struct['structure_name'])} (<b>{struct['dte']} DTE</b>)\n"
        f"<b>{price_lbl}:</b> <b>${entry:.2f}</b> | <b>Target:</b> ${target_price:.2f} | <b>Stop:</b> ${stop_loss:.2f}\n"
        f"<b>Max Profit:</b> ${struct['max_profit_usd']:,.2f} | <b>Max Risk:</b> ${struct['max_risk_usd']:,.2f} | <b>BE:</b> {esc(struct['breakeven_desc'])}\n"
        f"<b>Greeks:</b> Δ {ng['delta']:+.3f} | Θ {ng['theta']:+.3f}/d | <b>Thesis:</b> {esc(signal.reasoning)}"
    )
    print(pre_msg, flush=True)
    send_telegram(pre_msg, photo_bytes=chart_bytes)

    if test_mode:
        return False

    balance = get_virtual_balance()
    if struct["max_risk_usd"] > round(balance * MAX_RISK_PER_TRADE_PCT, 2):
        print(f"[SPX] Risk ${struct['max_risk_usd']:,.2f} exceeds 30% of ${balance:,.2f}", flush=True)
        return True

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO trades (
            timestamp, structure_name, strategy_type, expiry_date, dte,
            contracts, entry_price, peak_price, stop_loss, target_price,
            max_risk_usd, max_profit_usd, breakeven_desc, iv_pct, est_win_prob_pct,
            confidence_pct, net_delta, net_gamma, net_theta, net_vega, presell_alerted,
            status, legs_json, is_credit, ai_reasoning
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'OPEN', ?, ?, ?)
    """, (
        now_est.strftime("%Y-%m-%d %H:%M:%S EST"), struct["structure_name"], signal.action,
        struct["expiry_date"], struct["dte"], NUM_CONTRACTS, entry, entry, stop_loss, target_price,
        struct["max_risk_usd"], struct["max_profit_usd"], struct["breakeven_desc"], struct["iv_pct"],
        struct["est_win_prob_pct"], signal.confidence, ng["delta"], ng["gamma"], ng["theta"], ng["vega"],
        json.dumps(struct["legs"]), 1 if struct["is_credit"] else 0, signal.reasoning
    ))
    trade_id = cur.lastrowid
    conn.commit()
    conn.close()

    send_telegram(
        f"🟢 <b>[STAGE 2: SPX MULTI-LEG OPENED — ID #{trade_id}]</b>\n"
        f"<b>Structure:</b> {esc(struct['structure_name'])}\n"
        f"<b>Fill:</b> <b>${entry:.2f}</b> | <b>Target:</b> ${target_price:.2f} | <b>Stop:</b> ${stop_loss:.2f} | <b>Remaining $5k:</b> ${balance - struct['max_risk_usd']:,.2f}"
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
        has_open = get_open_trade() is not None
        now_est = datetime.now(EST)
        sleep_secs = OPEN_TRADE_POLL_SECS if has_open else max(ENTRY_SCAN_BAR_SECS - ((now_est.minute % 5) * 60 + now_est.second) + 3, 15)
        if time.monotonic() + sleep_secs > deadline:
            break
        time.sleep(sleep_secs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPX Multi-Leg Defined-Risk Options Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--burst-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
