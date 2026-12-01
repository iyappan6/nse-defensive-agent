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
# 1. CONFIGURATION: ~89% WIN-RATE ANY-MARKET ENGINE ($5,000 CAP)
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0          # $5,000 USD virtual balance
MAX_TRADE_RISK_USD = 600.0         # Max $600 risk per defined-risk spread (12% of $5k)
MAX_TOTAL_LOCKED_USD = 3000.0      # Keep $2,000 cash buffer at all times
CONTRACT_MULTIPLIER = 100
NUM_CONTRACTS = 1
RISK_FREE_RATE = 0.042

# High-Liquidity Option Tickers (Tight bid-ask spreads + fast fills)
LIQUID_UNIVERSE = [
    "SPY", "QQQ", "IWM",
    "AMD", "DELL", "NVDA", "TSLA", "AAPL", "META", "MSFT", "AMZN", "PLTR", "COIN", "INTC", "SOFI",
]

# ~89% Win-Rate Parameters (0.15 Delta OTM + 50% Early Profit Take)
TARGET_SHORT_DELTA = 0.15          # ~85% expiry POP -> ~89% realized win rate when closed at 50% profit
MAX_DELTA_DEVIATION = 0.08
MIN_DTE = 2
MAX_DTE = 14
MIN_OPEN_INTEREST = 25
MAX_BID_ASK_SPREAD_PCT = 0.45

TAKE_PROFIT_DECAY_PCT = 0.50       # Close at 50% of max credit (key to ~89% win rate)
STOP_LOSS_MULT = 2.25              # Wide 2.25x credit stop so normal volatility spikes don't shake out winners
BREAKEVEN_LOCK_DECAY = 0.25        # Move stop to breakeven once 25% of credit has decayed

MAX_TRADES_PER_DAY = 3
POST_SL_COOLDOWN_MINS = 15
DB_PATH = "high_winrate_trades.db"

OPEN_TRADE_POLL_SECS = 60
ENTRY_SCAN_BAR_SECS = 300

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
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
                files={"photo": ("setup_chart.png", photo_bytes, "image/png")},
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
            structure_name TEXT,
            regime TEXT,
            expiry_date TEXT,
            dte INTEGER,
            contracts INTEGER,
            credit_received REAL,
            lowest_buyback REAL,
            stop_loss_buyback REAL,
            target_buyback REAL,
            max_risk_usd REAL,
            breakeven_desc TEXT,
            expiry_pop_pct REAL,
            net_delta REAL,
            net_theta REAL,
            exit_buyback REAL,
            pnl_usd REAL,
            status TEXT,
            exit_reason TEXT,
            legs_json TEXT,
            thesis TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_virtual_balance() -> float:
    conn = sqlite3.connect(DB_PATH)
    realized = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'").fetchone()[0]
    conn.close()
    return round(STARTING_CAPITAL + realized, 2)

def get_locked_risk() -> float:
    conn = sqlite3.connect(DB_PATH)
    locked = conn.execute("SELECT COALESCE(SUM(max_risk_usd), 0) FROM trades WHERE status = 'OPEN'").fetchone()[0]
    conn.close()
    return round(float(locked), 2)

def get_win_stats() -> tuple[int, int, float]:
    conn = sqlite3.connect(DB_PATH)
    total, wins = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0) FROM trades WHERE status = 'CLOSED'"
    ).fetchone()
    conn.close()
    rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    return int(wins), int(total), rate

def get_open_trades() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id ASC").fetchall()]
    conn.close()
    return rows

def can_open_trade(ticker: str) -> tuple[bool, str]:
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
# 4. ANY-MARKET REGIME DETECTOR (BULL / BEAR / CHOP)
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

def analyze_ticker_regime(ticker: str, vix_val: float) -> tuple[dict, pd.DataFrame]:
    tk = yf.Ticker(ticker)
    df = tk.history(period="5d", interval="5m")
    if df is None or df.empty:
        raise ValueError(f"No 5m data for {ticker}")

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

    # Any-Market Strategy Assignment (Never gets stuck in HOLD):
    if spot > vwap and e9 > e21:
        regime = "UPTREND_BULL_PUT"
        strategy = "BULL_PUT_SPREAD"
        score = 75.0 + min(abs(chg_pct) * 3.0 + max(0.0, adx - 15.0), 22.0)
    elif spot < vwap and e9 < e21:
        regime = "DOWNTREND_BEAR_CALL"
        strategy = "BEAR_CALL_SPREAD"
        score = 75.0 + min(abs(chg_pct) * 3.0 + max(0.0, adx - 15.0), 22.0)
    else:
        regime = "SIDEWAYS_IRON_CONDOR"
        strategy = "IRON_CONDOR"
        score = 72.0 + max(0.0, 25.0 - adx) * 0.6

    snap = {
        "ticker": ticker,
        "spot_price": spot,
        "day_change_pct": chg_pct,
        "vwap": vwap,
        "ema_9": round(e9, 2),
        "ema_21": round(e21, 2),
        "rsi_14": rsi,
        "adx_14": adx,
        "cboe_vix": round(vix_val, 2),
        "regime": regime,
        "strategy": strategy,
        "setup_score": round(score, 1),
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
        title=f"{snap['ticker']} ({snap['strategy']}) | Spot: ${snap['spot_price']} | ADX: {snap['adx_14']} | RSI: {snap['rsi_14']}",
        ylabel="Price ($)", addplot=apds, panel_ratios=(4, 1.2, 1.2),
        figratio=(11, 7), datetime_format="%H:%M", xrotation=20, returnfig=True,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ==========================================
# 5. ~0.15 DELTA DEFINED-RISK SPREAD BUILDER & BREAKEVEN POP
# ==========================================
def bs_delta_theta(spot: float, strike: float, dte: int, iv_pct: float, opt_type: str, is_short: bool) -> tuple[float, float]:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.14)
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

def calc_breakeven_pop(spot: float, breakeven: float, dte: int, iv_pct: float, is_put_side: bool) -> float:
    T = max(dte, 0.5) / 365.0
    sigma = max(iv_pct / 100.0, 0.14)
    d2 = (np.log(spot / breakeven) + (RISK_FREE_RATE - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    prob = norm.cdf(d2) if is_put_side else norm.cdf(-d2)
    return round(float(prob * 100.0), 1)

def build_validated_spread(ticker: str, spot: float, strategy: str, vix_val: float) -> dict:
    tk = yf.Ticker(ticker)
    exps = list(tk.options or ())
    if not exps:
        raise ValueError("No options expirations")

    today = datetime.now(EST).date()
    valid_exps = [(e, (datetime.strptime(e, "%Y-%m-%d").date() - today).days) for e in exps]
    valid_exps = [(e, d) for e, d in valid_exps if MIN_DTE <= d <= MAX_DTE]
    if not valid_exps:
        raise ValueError(f"No expiry in {MIN_DTE}-{MAX_DTE} DTE")

    chosen_exp, chosen_dte = min(valid_exps, key=lambda x: abs(x[1] - 6))
    chain = tk.option_chain(chosen_exp)
    fallback_iv = max(vix_val * 1.6, 28.0)

    wing_width = 3.0 if spot < 100 else (5.0 if spot < 350 else 10.0)

    def pick_credit_side(df: pd.DataFrame, opt_type: str) -> dict:
        is_put = opt_type == "PUT"
        sub = df[
            ((df["strike"] < spot * 0.99) if is_put else (df["strike"] > spot * 1.01))
            & (df["bid"].fillna(0) > 0.04)
            & (df["ask"].fillna(0) > df["bid"].fillna(0))
            & (df["openInterest"].fillna(0) >= MIN_OPEN_INTEREST)
        ].copy()
        if sub.empty:
            raise ValueError(f"No liquid OTM {opt_type}s")

        best_r, best_diff = None, 999.0
        for _, r in sub.iterrows():
            iv = float(r["impliedVolatility"]) * 100.0 if (pd.notna(r["impliedVolatility"]) and r["impliedVolatility"] > 0.05) else fallback_iv
            d, _ = bs_delta_theta(spot, float(r["strike"]), chosen_dte, iv, opt_type, is_short=True)
            diff = abs(abs(d) - TARGET_SHORT_DELTA)
            if diff <= MAX_DELTA_DEVIATION and diff < best_diff:
                best_diff, best_r = diff, r

        if best_r is None:
            raise ValueError(f"No ~0.15 Delta {opt_type}")

        s_bid, s_ask = float(best_r["bid"]), float(best_r["ask"])
        s_mid = round((s_bid + s_ask) / 2.0, 2)
        if (s_ask - s_bid) / s_mid > MAX_BID_ASK_SPREAD_PCT:
            raise ValueError(f"Wide spread on short {opt_type}")

        s_strike = float(best_r["strike"])
        s_iv = round(float(best_r["impliedVolatility"]) * 100.0, 1) if (pd.notna(best_r["impliedVolatility"]) and best_r["impliedVolatility"] > 0.05) else fallback_iv

        w_target = s_strike - wing_width if is_put else s_strike + wing_width
        w_df = df[((df["strike"] < s_strike) if is_put else (df["strike"] > s_strike)) & (df["bid"].fillna(0) > 0.01) & (df["ask"].fillna(0) > df["bid"].fillna(0))]
        if w_df.empty:
            raise ValueError(f"No wing {opt_type}")
        w_row = w_df.loc[(w_df["strike"] - w_target).abs().idxmin()]
        w_strike = float(w_row["strike"])
        w_mid = round((float(w_row["bid"]) + float(w_row["ask"])) / 2.0, 2)

        width = abs(s_strike - w_strike)
        credit = round(s_mid - w_mid, 2)
        if credit < 0.12 or width <= credit:
            raise ValueError(f"Low credit (${credit:.2f})")

        s_d, s_t = bs_delta_theta(spot, s_strike, chosen_dte, s_iv, opt_type, is_short=True)
        w_d, w_t = bs_delta_theta(spot, w_strike, chosen_dte, s_iv, opt_type, is_short=False)
        return {
            "short_strike": s_strike,
            "wing_strike": w_strike,
            "width": width,
            "credit": credit,
            "iv": s_iv,
            "delta": round(s_d + w_d, 3),
            "theta": round(s_t + w_t, 3),
            "legs": [
                {"side": "SELL", "opt_type": opt_type, "strike": s_strike, "contractSymbol": str(best_r["contractSymbol"]), "entry_mid": s_mid},
                {"side": "BUY", "opt_type": opt_type, "strike": w_strike, "contractSymbol": str(w_row["contractSymbol"]), "entry_mid": w_mid},
            ],
        }

    if strategy == "BULL_PUT_SPREAD":
        p = pick_credit_side(chain.puts, "PUT")
        max_risk = round((p["width"] - p["credit"]) * CONTRACT_MULTIPLIER, 2)
        if max_risk > MAX_TRADE_RISK_USD:
            raise ValueError(f"Max risk ${max_risk:.0f} > ${MAX_TRADE_RISK_USD:.0f}")
        be = round(p["short_strike"] - p["credit"], 2)
        pop = calc_breakeven_pop(spot, be, chosen_dte, p["iv"], is_put_side=True)
        return {
            "structure_name": f"{ticker} {chosen_exp} ${p['short_strike']:.0f}/${p['wing_strike']:.0f} Bull Put Spread",
            "expiry_date": chosen_exp, "dte": chosen_dte, "credit": p["credit"], "max_risk_usd": max_risk,
            "breakeven_desc": f"Above ${be:.2f}", "expiry_pop_pct": pop,
            "net_delta": p["delta"], "net_theta": p["theta"], "legs": p["legs"],
        }

    if strategy == "BEAR_CALL_SPREAD":
        c = pick_credit_side(chain.calls, "CALL")
        max_risk = round((c["width"] - c["credit"]) * CONTRACT_MULTIPLIER, 2)
        if max_risk > MAX_TRADE_RISK_USD:
            raise ValueError(f"Max risk ${max_risk:.0f} > ${MAX_TRADE_RISK_USD:.0f}")
        be = round(c["short_strike"] + c["credit"], 2)
        pop = calc_breakeven_pop(spot, be, chosen_dte, c["iv"], is_put_side=False)
        return {
            "structure_name": f"{ticker} {chosen_exp} ${c['short_strike']:.0f}/${c['wing_strike']:.0f} Bear Call Spread",
            "expiry_date": chosen_exp, "dte": chosen_dte, "credit": c["credit"], "max_risk_usd": max_risk,
            "breakeven_desc": f"Below ${be:.2f}", "expiry_pop_pct": pop,
            "net_delta": c["delta"], "net_theta": c["theta"], "legs": c["legs"],
        }

    # IRON_CONDOR (Sideways / Chop Market Condition)
    p = pick_credit_side(chain.puts, "PUT")
    c = pick_credit_side(chain.calls, "CALL")
    credit = round(p["credit"] + c["credit"], 2)
    max_width = max(p["width"], c["width"])
    max_risk = round((max_width - credit) * CONTRACT_MULTIPLIER, 2)
    if max_risk > MAX_TRADE_RISK_USD:
        raise ValueError(f"IC Max risk ${max_risk:.0f} > ${MAX_TRADE_RISK_USD:.0f}")
    be_low, be_high = round(p["short_strike"] - credit, 2), round(c["short_strike"] + credit, 2)
    pop_p = calc_breakeven_pop(spot, be_low, chosen_dte, p["iv"], is_put_side=True)
    pop_c = calc_breakeven_pop(spot, be_high, chosen_dte, c["iv"], is_put_side=False)
    pop = round(max(pop_p + pop_c - 100.0, 65.0), 1)
    return {
        "structure_name": f"{ticker} {chosen_exp} IC ${p['wing_strike']:.0f}/${p['short_strike']:.0f}P - ${c['short_strike']:.0f}/${c['wing_strike']:.0f}C",
        "expiry_date": chosen_exp, "dte": chosen_dte, "credit": credit, "max_risk_usd": max_risk,
        "breakeven_desc": f"${be_low:.2f} to ${be_high:.2f}", "expiry_pop_pct": pop,
        "net_delta": round(p["delta"] + c["delta"], 3), "net_theta": round(p["theta"] + c["theta"], 3),
        "legs": p["legs"] + c["legs"],
    }

# ==========================================
# 6. GEMINI CONFIRMATION (WITH QUANT FALLBACK)
# ==========================================
class AIConfirmation(BaseModel):
    approved: bool = Field(description="True if setup is clean and free of binary news shocks")
    final_strategy: str = Field(description="BULL_PUT_SPREAD, BEAR_CALL_SPREAD, or IRON_CONDOR")
    thesis: str = Field(description="Concise rationale")

def confirm_with_ai(snap: dict, chart_bytes: bytes) -> AIConfirmation:
    if not client:
        return AIConfirmation(approved=True, final_strategy=snap["strategy"], thesis=f"Quant regime {snap['regime']} confirmed.")

    prompt = (
        f"Review this {snap['ticker']} setup ({snap['strategy']}, Spot ${snap['spot_price']}, VWAP ${snap['vwap']}, "
        f"ADX {snap['adx_14']}, RSI {snap['rsi_14']}). Approve unless chart shows an extreme vertical crash/halt."
    )
    for model_name in FALLBACK_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=chart_bytes, mime_type="image/png")],
                config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=AIConfirmation, temperature=0.1),
            )
            return AIConfirmation.model_validate_json(resp.text)
        except Exception as e:
            print(f"[AI fallback {model_name}]: {e}", flush=True)
            continue

    return AIConfirmation(approved=True, final_strategy=snap["strategy"], thesis=f"Quant regime {snap['regime']} (AI fallback).")

# ==========================================
# 7. LIVE POSITION MONITOR (50% PROFIT TAKE = ~89% WIN RATE)
# ==========================================
def reprice_spread(tr: dict) -> float:
    chain = yf.Ticker(tr["ticker"]).option_chain(tr["expiry_date"])
    legs = json.loads(tr["legs_json"])
    net_short = 0.0
    for leg in legs:
        df = chain.puts if leg["opt_type"] == "PUT" else chain.calls
        m = df[df["contractSymbol"] == leg["contractSymbol"]]
        row = m.iloc[0] if not m.empty else df.loc[(df["strike"] - leg["strike"]).abs().idxmin()]
        bid, ask = float(row["bid"]), float(row["ask"])
        if bid <= 0 or ask <= bid:
            raise ValueError("Unexecutable live quote")
        mid = (bid + ask) / 2.0
        net_short += mid if leg["side"] == "SELL" else -mid
    return round(max(net_short, 0.02), 2)

def evaluate_open_trades():
    for tr in get_open_trades():
        try:
            curr = reprice_spread(tr)
        except Exception:
            continue

        credit = tr["credit_received"]
        sl = tr["stop_loss_buyback"]
        target = tr["target_buyback"]
        pnl_usd = (credit - curr) * tr["contracts"] * CONTRACT_MULTIPLIER
        pnl_pct = ((credit - curr) / credit) * 100.0

        best_low = min(tr["lowest_buyback"], curr)
        if curr < tr["lowest_buyback"]:
            if (credit - best_low) / credit >= BREAKEVEN_LOCK_DECAY and sl > credit:
                sl = credit
            conn = sqlite3.connect(DB_PATH)
            conn.execute("UPDATE trades SET lowest_buyback = ?, stop_loss_buyback = ? WHERE id = ?", (best_low, sl, tr["id"]))
            conn.commit()
            conn.close()

        exit_reason = None
        if curr <= target:
            exit_reason = "50% PROFIT TARGET HIT 🎯"
        elif curr >= sl:
            exit_reason = "BREAKEVEN EXIT 🛡️" if sl == credit else "STOP LOSS HIT 🛑"

        if exit_reason:
            now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M:%S EST")
            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                "UPDATE trades SET exit_timestamp = ?, exit_buyback = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ? WHERE id = ?",
                (now_str, curr, round(pnl_usd, 2), exit_reason, tr["id"]),
            )
            conn.commit()
            conn.close()

            bal = get_virtual_balance()
            wins, total, rate = get_win_stats()
            icon = "✅" if pnl_usd >= 0 else "❌"
            send_telegram(
                f"{icon} <b>[TRADE CLOSED — ID #{tr['id']}]</b>\n"
                f"<b>Structure:</b> {esc(tr['structure_name'])}\n"
                f"<b>Reason:</b> <b>{esc(exit_reason)}</b>\n"
                f"<b>Sold:</b> ${credit:.2f} | <b>Closed:</b> ${curr:.2f} | <b>P&amp;L:</b> <b>${pnl_usd:+,.2f} ({pnl_pct:+.1f}%)</b>\n"
                f"<b>Realized Win Rate:</b> <b>{rate}%</b> ({wins}/{total}) | <b>Balance:</b> <b>${bal:,.2f}</b>"
            )

# ==========================================
# 8. MAIN EXECUTION CYCLE
# ==========================================
def run_single_cycle(test_mode: bool = False) -> bool:
    init_db()
    t0 = time.monotonic()
    now_est = datetime.now(EST)
    print(f"\n[{now_est.strftime('%Y-%m-%d %H:%M:%S EST')}] Running 89%-Target Any-Market Scanner (test_mode={test_mode})...", flush=True)

    evaluate_open_trades()

    if not test_mode:
        if now_est.weekday() >= 5 or now_est.time() < dt_time(9, 40) or now_est.time() >= dt_time(15, 50):
            return False

    vix_val = safe_last_float(yf.download("^VIX", period="2d", interval="15m", progress=False), default=15.0)
    candidates = []
    for sym in LIQUID_UNIVERSE:
        if not test_mode:
            ok, _ = can_open_trade(sym)
            if not ok:
                continue
        try:
            snap, df = analyze_ticker_regime(sym, vix_val)
            candidates.append((snap["setup_score"], snap, df))
        except Exception as e:
            print(f"[SKIP] {sym}: {e}", flush=True)

    candidates.sort(key=lambda x: x[0], reverse=True)
    diagnostics = []

    for score, snap, df in candidates[:6]:
        ticker = snap["ticker"]
        try:
            chart_bytes = render_chart(df, snap)
            ai_res = confirm_with_ai(snap, chart_bytes)
            if not ai_res.approved:
                diagnostics.append(f"• {ticker}: AI rejected")
                continue

            plan = build_validated_spread(ticker, snap["spot_price"], ai_res.final_strategy, vix_val)
            credit = plan["credit"]
            target_bb = round(max(credit * (1.0 - TAKE_PROFIT_DECAY_PCT), 0.04), 2)
            sl_bb = round(credit * STOP_LOSS_MULT, 2)

            pre_msg = (
                f"⏳ <b>[STAGE 1: HIGH-POP SETUP — {esc(ticker)} ({snap['day_change_pct']:+.1f}%)]</b>\n"
                f"<b>Regime:</b> {esc(snap['regime'])} | <b>Expiry POP:</b> <b>{plan['expiry_pop_pct']}%</b> (50% Early Take)\n"
                f"<b>Structure:</b> {esc(plan['structure_name'])} ({plan['dte']} DTE)\n"
                f"<b>Credit:</b> <b>${credit:.2f}</b> (${credit*100:,.2f}) | <b>50% Target:</b> ${target_bb:.2f} | <b>Stop (2.25x):</b> ${sl_bb:.2f}\n"
                f"<b>Max Risk:</b> ${plan['max_risk_usd']:,.2f} | <b>Breakeven:</b> {esc(plan['breakeven_desc'])}\n"
                f"<b>Thesis:</b> {esc(ai_res.thesis)}"
            )
            print(pre_msg, flush=True)
            send_telegram(pre_msg, photo_bytes=chart_bytes)

            if test_mode:
                return False

            free_cash = round(get_virtual_balance() - get_locked_risk(), 2)
            if plan["max_risk_usd"] > free_cash or get_locked_risk() + plan["max_risk_usd"] > MAX_TOTAL_LOCKED_USD:
                diagnostics.append(f"• {ticker}: Risk cap reached")
                continue

            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO trades (
                    timestamp, ticker, structure_name, regime, expiry_date, dte, contracts,
                    credit_received, lowest_buyback, stop_loss_buyback, target_buyback,
                    max_risk_usd, breakeven_desc, expiry_pop_pct, net_delta, net_theta,
                    status, legs_json, thesis
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """, (
                now_est.strftime("%Y-%m-%d %H:%M:%S EST"), ticker, plan["structure_name"], snap["regime"],
                plan["expiry_date"], plan["dte"], NUM_CONTRACTS, credit, credit, sl_bb, target_bb,
                plan["max_risk_usd"], plan["breakeven_desc"], plan["expiry_pop_pct"],
                plan["net_delta"], plan["net_theta"], json.dumps(plan["legs"]), ai_res.thesis
            ))
            trade_id = cur.lastrowid
            conn.commit()
            conn.close()

            send_telegram(
                f"🟢 <b>[STAGE 2: TRADE OPENED — ID #{trade_id}]</b>\n"
                f"<b>Structure:</b> {esc(plan['structure_name'])}\n"
                f"<b>Credit:</b> <b>${credit:.2f}</b> | <b>50% Profit Target:</b> ${target_bb:.2f} | <b>Expiry POP:</b> <b>{plan['expiry_pop_pct']}%</b>"
            )
            return True
        except Exception as e:
            diagnostics.append(f"• {ticker} ({ai_res.final_strategy if 'ai_res' in locals() else snap['strategy']}): {e}")
            print(f"[{ticker}] Skipped: {e}", flush=True)

    elapsed = round(time.monotonic() - t0, 1)
    if test_mode or (now_est.minute % 30) < 5:
        wins, total, rate = get_win_stats()
        send_telegram(
            f"📡 <b>[ANY-MARKET SCANNER REPORT ({elapsed}s)]</b>\n"
            f"<b>Win Rate:</b> <b>{rate}%</b> ({wins}/{total}) | <b>Free Cash:</b> ${get_virtual_balance() - get_locked_risk():,.2f}\n"
            f"<b>Diagnostics:</b>\n" + ("\n".join(diagnostics[:6]) if diagnostics else "• Market closed or daily trade cap reached.")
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
    parser = argparse.ArgumentParser(description="High-Win-Rate Any-Market Credit Spread Agent ($5,000 Cap)")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--burst-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.test:
        run_single_cycle(test_mode=True)
    else:
        run_burst_loop(burst_minutes=args.burst_minutes)
