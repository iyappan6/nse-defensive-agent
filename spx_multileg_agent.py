import argparse
import base64
import html
import json
import math
import os
import sqlite3
import urllib.parse
import xml.etree.ElementTree as ET_XML
from dataclasses import dataclass
from datetime import datetime, time, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import mplfinance as mpf
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION & CAPITAL PROTECTION LIMITS
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "spx_trades.db")
CHART_PATH = os.path.join(BASE_DIR, "spx_chart.png")
ET = ZoneInfo("America/New_York")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

STARTING_CAPITAL_USD = 50000.0
MAX_RISK_PER_TRADE_USD = 2000.0     # Hard cap per multi-leg setup
MAX_RISK_PCT_EQUITY = 0.04          # Never risk > 4% of equity per trade
DAILY_LOSS_LIMIT_USD = 2500.0       # Daily circuit breaker
MAX_CONSECUTIVE_LOSSES = 2          # Session cooldown trigger
MIN_CONFIDENCE_SCORE = 75           # Minimum blended AI + technical confidence

FEE_PER_LEG_ROUNDTRIP = 1.45        # Cboe + broker round-trip fee per leg

ENTRY_START = time(9, 45)
ENTRY_CUTOFF = time(14, 15)
FORCE_EXIT_TIME = time(15, 35)      # Hard gamma protection cutoff

PROFIT_TARGET_PCT = 0.50            # Full target at 50% max credit
LOCK_TIER1_TRIGGER = 0.25           # At +25% profit -> move stop to break-even
LOCK_TIER2_TRIGGER = 0.40           # At +40% profit -> lock +25% minimum profit floor
STOP_LOSS_MULTIPLIER = 1.75         # Initial stop-loss at 1.75x credit debit

CRISIS_KEYWORDS = {
    "war": 30,
    "missile": 30,
    "airstrike": 30,
    "invasion": 35,
    "nuclear": 40,
    "strait of hormuz": 35,
    "oil embargo": 30,
    "sanctions": 18,
    "escalation": 20,
    "retaliation": 22,
    "emergency fed": 35,
    "rate hike": 20,
    "tariff": 18,
    "circuit breaker": 40,
}


@dataclass
class NewsShockState:
    shock_score: int
    regime: str
    top_headline: str
    headlines_list: list[str]
    oil_change_pct: float
    gold_change_pct: float
    vix_change_pct: float


@dataclass
class AIConfidenceResult:
    ai_confidence: int
    verdict: str                    # APPROVE, REDUCE_SIZE, REJECT
    rationale: str
    used_ai: bool


@dataclass
class MultiLegSignal:
    strategy: str
    is_debit: bool
    pattern: str
    tech_confidence: int
    ai_confidence: int
    final_confidence: int
    ai_verdict: str
    ai_rationale: str
    spot_price: float
    vix: float
    short_put: float | None
    long_put: float | None
    short_call: float | None
    long_call: float | None
    wing_width: int
    contracts: int
    entry_price: float
    max_risk_usd: float
    news_headline: str


# ==========================================
# NEWS & GEOPOLITICAL SHOCK ENGINE (FREE RSS)
# ==========================================
def evaluate_news_and_macro_shock(oil_chg: float, gold_chg: float, vix: float, vix_chg: float) -> NewsShockState:
    query = urllib.parse.quote("stock market war OR airstrike OR sanctions OR oil shock OR Federal Reserve")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

    headline_score = 0
    top_headline = "No acute geopolitical crisis headlines"
    recent_headlines: list[str] = []
    now_utc = datetime.now(timezone.utc)

    try:
        resp = requests.get(rss_url, timeout=10)
        resp.raise_for_status()
        root = ET_XML.fromstring(resp.content)
        for item in root.findall(".//item")[:15]:
            title_el = item.find("title")
            pub_el = item.find("pubDate")
            if title_el is None or not title_el.text:
                continue
            title = title_el.text.strip()
            age_hours = 2.0
            if pub_el is not None and pub_el.text:
                try:
                    pub_dt = parsedate_to_datetime(pub_el.text)
                    age_hours = max(0.0, (now_utc - pub_dt).total_seconds() / 3600.0)
                except Exception:
                    pass

            if age_hours > 4.5:
                continue

            recent_headlines.append(title[:120])
            lower_title = title.lower()
            matched_pts = sum(pts for kw, pts in CRISIS_KEYWORDS.items() if kw in lower_title)
            if matched_pts > headline_score:
                headline_score = matched_pts
                top_headline = title[:120]
    except Exception as exc:
        print(f"[WARN] RSS news fetch failed ({exc}); relying on cross-asset shock sensors.")

    cross_asset_pts = 0
    if abs(oil_chg) >= 2.5:
        cross_asset_pts += 25
    elif abs(oil_chg) >= 1.5:
        cross_asset_pts += 12

    if gold_chg >= 1.5:
        cross_asset_pts += 15

    if vix >= 28.0 or vix_chg >= 15.0:
        cross_asset_pts += 35
    elif vix >= 22.0 or vix_chg >= 8.0:
        cross_asset_pts += 18

    total_shock = min(100, headline_score + cross_asset_pts)

    if total_shock >= 75 or vix >= 29.0:
        regime = "EXTREME_CRISIS"
    elif total_shock >= 45:
        regime = "GEOPOLITICAL_TREND"
    elif total_shock >= 25 or vix >= 20.0:
        regime = "ELEVATED_MACRO"
    else:
        regime = "CALM"

    return NewsShockState(
        shock_score=total_shock,
        regime=regime,
        top_headline=top_headline,
        headlines_list=recent_headlines[:5],
        oil_change_pct=round(oil_chg, 2),
        gold_change_pct=round(gold_chg, 2),
        vix_change_pct=round(vix_chg, 2),
    )


# ==========================================
# GEMINI AI MULTIMODAL CONFIDENCE EVALUATOR
# ==========================================
def evaluate_ai_confidence(
    strategy: str,
    pattern: str,
    tech_conf: int,
    spot: float,
    vix: float,
    rsi: float,
    ema20: float,
    sp: float | None,
    lp: float | None,
    sc: float | None,
    lc: float | None,
    shock: NewsShockState,
    chart_path: str | None,
) -> AIConfidenceResult:
    """
    Calls Gemini REST API with 5-minute chart image + macro/news state to score setup quality.
    Falls back cleanly to technical confidence if GEMINI_API_KEY is missing or API fails.
    """
    if not GEMINI_API_KEY:
        return AIConfidenceResult(
            ai_confidence=tech_conf,
            verdict="APPROVE",
            rationale="Technical & macro regime score (GEMINI_API_KEY not set).",
            used_ai=False,
        )

    headlines_block = "\n".join(f"- {h}" for h in shock.headlines_list) or "- No major crisis headlines"
    prompt = (
        "You are an institutional 0-DTE SPX options risk manager. Evaluate this candidate multi-leg trade setup "
        "using the attached 5-minute SPX candlestick chart (with EMA-20 and option strike lines) and live market context.\n\n"
        f"Proposed Strategy: {strategy} | Detected Pattern: {pattern} (Tech Score: {tech_conf}/100)\n"
        f"SPX Spot: {spot:.2f} | EMA-20: {ema20:.2f} | RSI-14: {rsi:.1f} | VIX: {vix:.2f} ({shock.vix_change_pct:+.1f}%)\n"
        f"Strikes -> Put: {lp}/{sp} | Call: {sc}/{lc}\n"
        f"Macro Regime: {shock.regime} (Shock {shock.shock_score}/100) | Oil: {shock.oil_change_pct:+.1f}% | Gold: {shock.gold_change_pct:+.1f}%\n"
        f"Recent Headlines:\n{headlines_block}\n\n"
        "Score confidence 0-100 that the short strikes (or debit direction) will remain safe through 15:35 ET. "
        "Set verdict to REJECT if price action is breaking through a proposed short strike or macro news creates extreme tail risk, "
        "REDUCE_SIZE if valid but moderately extended, or APPROVE if well-aligned."
    )

    parts: list[dict] = [{"text": prompt}]
    if chart_path and os.path.exists(chart_path):
        try:
            with open(chart_path, "rb") as f:
                b64_img = base64.b64encode(f.read()).decode("utf-8")
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64_img}})
        except Exception as exc:
            print(f"[WARN] Could not attach chart to Gemini request: {exc}")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.15,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "ai_confidence": {"type": "INTEGER"},
                    "verdict": {"type": "STRING", "enum": ["APPROVE", "REDUCE_SIZE", "REJECT"]},
                    "rationale": {"type": "STRING"},
                },
                "required": ["ai_confidence", "verdict", "rationale"],
            },
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        ai_conf = max(0, min(100, int(parsed["ai_confidence"])))
        verdict = str(parsed["verdict"]).upper()
        rationale = str(parsed["rationale"]).strip()[:220]
        return AIConfidenceResult(ai_confidence=ai_conf, verdict=verdict, rationale=rationale, used_ai=True)
    except Exception as exc:
        print(f"[WARN] Gemini AI confidence call failed ({exc}); using technical score fallback.")
        return AIConfidenceResult(
            ai_confidence=tech_conf,
            verdict="APPROVE",
            rationale="Fallback to technical score (AI endpoint unavailable).",
            used_ai=False,
        )


# ==========================================
# TELEGRAM NOTIFICATIONS & CHART RENDERING
# ==========================================
def send_telegram_message(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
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
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(photo_path, "rb") as img_file:
            resp = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                files={"photo": img_file},
                timeout=20,
            )
            resp.raise_for_status()
    except Exception as exc:
        print(f"[WARN] Telegram sendPhoto failed ({exc}); falling back to text.")
        send_telegram_message(caption)


def generate_spx_strike_chart(
    df: pd.DataFrame,
    title: str,
    spot_entry: float | None = None,
    short_put: float | None = None,
    long_put: float | None = None,
    short_call: float | None = None,
    long_call: float | None = None,
) -> str | None:
    try:
        plot_df = df.tail(60).copy()
        if plot_df.empty or len(plot_df) < 5:
            return None

        if not isinstance(plot_df.index, pd.DatetimeIndex):
            plot_df.index = pd.to_datetime(plot_df.index)
        if plot_df.index.tz is not None:
            plot_df.index = plot_df.index.tz_convert(ET).tz_localize(None)

        ema20 = plot_df["Close"].ewm(span=20, adjust=False).mean()
        addplots = [mpf.make_addplot(ema20, color="#1f77b4", width=1.2)]

        hlines_vals, hlines_colors, hlines_styles = [], [], []
        strike_specs = [
            (long_put, "#2ca02c", "--"),
            (short_put, "#98df8a", "-."),
            (short_call, "#ff9896", "-."),
            (long_call, "#d62728", "--"),
            (spot_entry, "#ffbf00", ":"),
        ]
        for level, color, style in strike_specs:
            if level is not None and not math.isnan(level):
                hlines_vals.append(float(level))
                hlines_colors.append(color)
                hlines_styles.append(style)

        hlines_arg = (
            dict(hlines=hlines_vals, colors=hlines_colors, linestyle=hlines_styles, linewidths=1.1, alpha=0.85)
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
            ylabel="SPX Index",
            figsize=(10, 5.5),
            savefig=dict(fname=CHART_PATH, dpi=150, bbox_inches="tight"),
        )
        return CHART_PATH
    except Exception as exc:
        print(f"[WARN] Chart generation failed: {exc}")
        return None


# ==========================================
# DATABASE INITIALIZATION & AUTO-MIGRATION
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS spx_multileg_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            exit_time TEXT,
            strategy TEXT NOT NULL,
            is_debit INTEGER DEFAULT 0,
            pattern TEXT NOT NULL,
            confidence INTEGER NOT NULL,
            ai_confidence INTEGER,
            ai_rationale TEXT,
            spot_entry REAL NOT NULL,
            spot_exit REAL,
            short_put REAL,
            long_put REAL,
            short_call REAL,
            long_call REAL,
            contracts INTEGER NOT NULL,
            entry_credit REAL NOT NULL,
            exit_debit REAL,
            locked_stop_debit REAL,
            peak_profit_pct REAL DEFAULT 0.0,
            fees_usd REAL DEFAULT 0.0,
            max_risk_usd REAL NOT NULL,
            pnl_usd REAL DEFAULT 0.0,
            status TEXT NOT NULL,
            exit_reason TEXT,
            news_context TEXT
        )
    """)
    cur.execute("PRAGMA table_info(spx_multileg_trades)")
    existing_cols = {row[1] for row in cur.fetchall()}
    migrations = {
        "is_debit": "ALTER TABLE spx_multileg_trades ADD COLUMN is_debit INTEGER DEFAULT 0",
        "ai_confidence": "ALTER TABLE spx_multileg_trades ADD COLUMN ai_confidence INTEGER",
        "ai_rationale": "ALTER TABLE spx_multileg_trades ADD COLUMN ai_rationale TEXT",
        "locked_stop_debit": "ALTER TABLE spx_multileg_trades ADD COLUMN locked_stop_debit REAL",
        "peak_profit_pct": "ALTER TABLE spx_multileg_trades ADD COLUMN peak_profit_pct REAL DEFAULT 0.0",
        "fees_usd": "ALTER TABLE spx_multileg_trades ADD COLUMN fees_usd REAL DEFAULT 0.0",
        "news_context": "ALTER TABLE spx_multileg_trades ADD COLUMN news_context TEXT",
    }
    for col, ddl in migrations.items():
        if col not in existing_cols:
            cur.execute(ddl)
    conn.commit()
    conn.close()


def get_account_state(today_str: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM spx_multileg_trades WHERE status = 'CLOSED'")
    total_realized_pnl = float(cur.fetchone()["total"])

    cur.execute(
        "SELECT COALESCE(SUM(pnl_usd), 0.0) AS daily FROM spx_multileg_trades WHERE trade_date = ? AND status = 'CLOSED'",
        (today_str,),
    )
    daily_pnl = float(cur.fetchone()["daily"])

    cur.execute(
        "SELECT pnl_usd FROM spx_multileg_trades WHERE trade_date = ? AND status = 'CLOSED' ORDER BY id DESC LIMIT ?",
        (today_str, MAX_CONSECUTIVE_LOSSES),
    )
    recent = [row["pnl_usd"] for row in cur.fetchall()]
    consec_losses = sum(1 for p in recent if p < 0)

    cur.execute("SELECT * FROM spx_multileg_trades WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
    open_trade = cur.fetchone()
    conn.close()

    return {
        "equity": STARTING_CAPITAL_USD + total_realized_pnl,
        "daily_pnl": daily_pnl,
        "consec_losses": consec_losses,
        "open_trade": dict(open_trade) if open_trade else None,
    }


# ==========================================
# BLACK-SCHOLES OPTION PRICING & SKEW
# ==========================================
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_option_price(spot: float, strike: float, t_years: float, iv: float, opt_type: str, r: float = 0.042) -> float:
    if t_years <= 1e-6:
        return max(0.0, spot - strike) if opt_type == "C" else max(0.0, strike - spot)
    sigma = max(iv, 0.08)
    if opt_type == "P" and strike < spot:
        sigma *= 1.14
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * math.sqrt(t_years))
    d2 = d1 - sigma * math.sqrt(t_years)
    if opt_type == "C":
        price = spot * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2)
    else:
        price = strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
    return round(max(0.05, price), 2)


def get_remaining_t_years(now_et: datetime) -> float:
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    mins_left = max(1.0, (market_close - now_et).total_seconds() / 60.0)
    return mins_left / (252.0 * 390.0)


def price_multileg_spread(
    spot: float,
    t_years: float,
    iv: float,
    sp: float | None,
    lp: float | None,
    sc: float | None,
    lc: float | None,
    is_debit: bool = False,
) -> float:
    net_value = 0.0
    if sp is not None and lp is not None:
        short_p = bs_option_price(spot, sp, t_years, iv, "P")
        long_p = bs_option_price(spot, lp, t_years, iv, "P")
        net_value += (long_p - short_p) if is_debit else (short_p - long_p)
    if sc is not None and lc is not None:
        short_c = bs_option_price(spot, sc, t_years, iv, "C")
        long_c = bs_option_price(spot, lc, t_years, iv, "C")
        net_value += (long_c - short_c) if is_debit else (short_c - long_c)
    return round(max(0.05, net_value), 2)


def calc_roundtrip_fees(sp: float | None, sc: float | None, contracts: int) -> float:
    active_legs = (2 if sp is not None else 0) + (2 if sc is not None else 0)
    return round(active_legs * FEE_PER_LEG_ROUNDTRIP * contracts, 2)


# ==========================================
# MARKET & SAFE-HAVEN DATA FETCHER
# ==========================================
def fetch_market_snapshot() -> tuple[pd.DataFrame, float, float, float, float]:
    spx_df = yf.download("^GSPC", period="2d", interval="5m", progress=False)
    vix_df = yf.download("^VIX", period="2d", interval="1d", progress=False)
    oil_df = yf.download("CL=F", period="2d", interval="1d", progress=False)
    gold_df = yf.download("GC=F", period="2d", interval="1d", progress=False)

    for df in (spx_df, vix_df, oil_df, gold_df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    def _pct_change(df: pd.DataFrame, default_val: float) -> tuple[float, float]:
        if df.empty:
            return default_val, 0.0
        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2]) if len(df) >= 2 else last
        chg = ((last - prev) / prev * 100.0) if prev > 0 else 0.0
        return last, chg

    vix_val, vix_chg = _pct_change(vix_df, 16.5)
    _, oil_chg = _pct_change(oil_df, 0.0)
    _, gold_chg = _pct_change(gold_df, 0.0)

    return spx_df, vix_val, vix_chg, oil_chg, gold_chg


# ==========================================
# CHART PATTERN + NEWS + AI REGIME ENGINE
# ==========================================
def detect_chart_pattern_and_regime(
    df: pd.DataFrame, vix: float, shock: NewsShockState
) -> tuple[str, bool, str, int, float, float]:
    close = df["Close"]
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    spot = float(close.iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
    rs = gain / loss if loss > 0 else 100.0
    rsi = float(100.0 - (100.0 / (1.0 + rs)))

    if shock.regime == "EXTREME_CRISIS":
        return "NO_TRADE", False, f"CRISIS_LOCK ({shock.regime})", 0, rsi, ema20

    recent = df.tail(18)
    first_half = recent.iloc[:9]
    second_half = recent.iloc[9:]

    h1, h2 = float(first_half["High"].max()), float(second_half["High"].max())
    l1, l2 = float(first_half["Low"].min()), float(second_half["Low"].min())
    compression_ratio = max(1.0, h2 - l2) / max(1.0, h1 - l1)

    if shock.regime == "GEOPOLITICAL_TREND":
        if spot < ema20 and rsi <= 46.0:
            return "BEAR_PUT_DEBIT", True, "GEO_SHOCK_BREAKDOWN", 84, rsi, ema20
        if spot > ema20 and rsi >= 56.0:
            return "BULL_CALL_DEBIT", True, "GEO_RELIEF_RALLY", 80, rsi, ema20
        return "NO_TRADE", False, "GEO_CHOP_WAIT", 60, rsi, ema20

    if h2 < h1 and l2 > l1 and compression_ratio < 0.72 and vix < 18.0 and shock.regime == "CALM":
        return "IRON_FLY", False, "SYMMETRICAL_TRIANGLE", 84, rsi, ema20

    if l2 > l1 and spot > ema20 and rsi >= 56.0:
        return "BULL_PUT_SPREAD", False, "ASCENDING_BREAKOUT", (82 if spot > h1 else 76), rsi, ema20

    if h2 < h1 and spot < ema20 and rsi <= 44.0:
        return "BEAR_CALL_SPREAD", False, "DESCENDING_BREAKDOWN", (82 if spot < l1 else 76), rsi, ema20

    if 42.0 <= rsi <= 58.0 and abs(spot - ema20) / spot < 0.0025:
        return "IRON_CONDOR", False, "RANGE_NEUTRAL", 80, rsi, ema20

    return "NO_TRADE", False, "CHOPPY_UNCONFIRMED", 55, rsi, ema20


def round_to_5(price: float) -> float:
    return round(price / 5.0) * 5.0


def build_multileg_signal(
    df: pd.DataFrame, vix: float, shock: NewsShockState, equity: float, now_et: datetime
) -> MultiLegSignal | None:
    strategy, is_debit, pattern, tech_conf, rsi, ema20 = detect_chart_pattern_and_regime(df, vix, shock)
    if strategy == "NO_TRADE" or tech_conf < 70:
        print(f"[SKIP] Regime={shock.regime} | Pattern={pattern} | TechConf={tech_conf}")
        return None

    spot = float(df["Close"].iloc[-1])
    iv = vix / 100.0
    t_years = get_remaining_t_years(now_et)
    expected_move = spot * iv * math.sqrt(t_years)
    atm = round_to_5(spot)

    sp = lp = sc = lc = None
    wing_width = 5

    if strategy == "IRON_FLY":
        wing_width = 10
        sp = sc = atm
        lp, lc = atm - wing_width, atm + wing_width
    elif strategy == "IRON_CONDOR":
        wing_width = 5
        vol_mult = 1.35 if shock.regime == "ELEVATED_MACRO" else 1.15
        offset = max(15.0, round_to_5(expected_move * vol_mult))
        sp, lp = atm - offset, atm - offset - wing_width
        sc, lc = atm + offset, atm + offset + wing_width
    elif strategy == "BULL_PUT_SPREAD":
        wing_width = 5
        offset = max(10.0, round_to_5(expected_move * 0.90))
        sp, lp = atm - offset, atm - offset - wing_width
    elif strategy == "BEAR_CALL_SPREAD":
        wing_width = 5
        offset = max(10.0, round_to_5(expected_move * 0.90))
        sc, lc = atm + offset, atm + offset + wing_width
    elif strategy == "BEAR_PUT_DEBIT":
        wing_width = 5
        lp, sp = atm, atm - wing_width
    elif strategy == "BULL_CALL_DEBIT":
        wing_width = 5
        lc, sc = atm, atm + wing_width

    entry_price = price_multileg_spread(spot, t_years, iv, sp, lp, sc, lc, is_debit=is_debit)
    if not is_debit and entry_price < 0.85:
        print(f"[SKIP] Insufficient credit (${entry_price:.2f}) for risk/reward hurdle.")
        return None
    if is_debit and entry_price > 2.60:
        print(f"[SKIP] Debit spread too expensive (${entry_price:.2f}) relative to 5-pt width.")
        return None

    # Generate candidate chart for Gemini Vision confidence scoring
    candidate_chart = generate_spx_strike_chart(
        df,
        title=f"Candidate {strategy} ({pattern}) | Spot {spot:.2f}",
        spot_entry=spot,
        short_put=sp,
        long_put=lp,
        short_call=sc,
        long_call=lc,
    )
    ai_res = evaluate_ai_confidence(
        strategy=strategy,
        pattern=pattern,
        tech_conf=tech_conf,
        spot=spot,
        vix=vix,
        rsi=rsi,
        ema20=ema20,
        sp=sp,
        lp=lp,
        sc=sc,
        lc=lc,
        shock=shock,
        chart_path=candidate_chart,
    )

    final_conf = int(round(0.45 * tech_conf + 0.55 * ai_res.ai_confidence)) if ai_res.used_ai else tech_conf
    print(
        f"[AI GATE] Strategy={strategy} | Tech={tech_conf}% | AI={ai_res.ai_confidence}% "
        f"| Final={final_conf}% | Verdict={ai_res.verdict} | Note={ai_res.rationale}"
    )

    if ai_res.verdict == "REJECT" or final_conf < MIN_CONFIDENCE_SCORE:
        print(f"[AI BLOCK] Trade rejected (FinalConf={final_conf}%, Verdict={ai_res.verdict}).")
        return None

    max_risk_per_contract = (entry_price * 100.0) if is_debit else max(100.0, (wing_width - entry_price) * 100.0)
    regime_scale = 0.50 if shock.regime in ("ELEVATED_MACRO", "GEOPOLITICAL_TREND") else 1.0
    ai_scale = 0.65 if ai_res.verdict == "REDUCE_SIZE" else 1.0

    allowed_risk_budget = min(MAX_RISK_PER_TRADE_USD, equity * MAX_RISK_PCT_EQUITY) * regime_scale * ai_scale
    contracts = int(allowed_risk_budget // max_risk_per_contract)

    if contracts < 1:
        print("[BLOCK] Risk budget too small for 1 contract after AI & regime scaling.")
        return None

    return MultiLegSignal(
        strategy=strategy,
        is_debit=is_debit,
        pattern=pattern,
        tech_confidence=tech_conf,
        ai_confidence=ai_res.ai_confidence,
        final_confidence=final_conf,
        ai_verdict=ai_res.verdict,
        ai_rationale=ai_res.rationale,
        spot_price=round(spot, 2),
        vix=round(vix, 2),
        short_put=sp,
        long_put=lp,
        short_call=sc,
        long_call=lc,
        wing_width=wing_width,
        contracts=contracts,
        entry_price=entry_price,
        max_risk_usd=round(contracts * max_risk_per_contract, 2),
        news_headline=shock.top_headline,
    )


# ==========================================
# 3-TIER WIN-LOCK, NEWS-EMERGENCY & LEG-OUT MANAGER
# ==========================================
def manage_open_trade(trade: dict, df: pd.DataFrame, spot: float, vix: float, shock: NewsShockState, now_et: datetime):
    trade_id = trade["id"]
    strategy = trade["strategy"]
    is_debit = bool(trade.get("is_debit", 0))
    spot_entry = trade["spot_entry"]
    sp, lp = trade["short_put"], trade["long_put"]
    sc, lc = trade["short_call"], trade["long_call"]
    contracts = trade["contracts"]
    entry_price = trade["entry_credit"]
    peak_profit_pct = float(trade["peak_profit_pct"] or 0.0)

    iv = vix / 100.0
    t_years = get_remaining_t_years(now_et)
    current_val = price_multileg_spread(spot, t_years, iv, sp, lp, sc, lc, is_debit=is_debit)

    if is_debit:
        profit_pct = max(0.0, (current_val - entry_price) / entry_price)
        locked_stop = trade["locked_stop_debit"] or round(entry_price * 0.55, 2)
    else:
        profit_pct = max(0.0, (entry_price - current_val) / entry_price)
        locked_stop = trade["locked_stop_debit"] or round(entry_price * STOP_LOSS_MULTIPLIER, 2)

    peak_profit_pct = max(peak_profit_pct, profit_pct)

    lock_tier_label = "INITIAL_STOP"
    if is_debit:
        if peak_profit_pct >= 0.45:
            locked_stop = max(locked_stop, round(entry_price * 1.25, 2))
            lock_tier_label = "WIN_LOCK_TIER2 (+25% FLOOR)"
        elif peak_profit_pct >= 0.25:
            locked_stop = max(locked_stop, round(entry_price * 1.04, 2))
            lock_tier_label = "WIN_LOCK_TIER1 (BREAK-EVEN)"
    else:
        if peak_profit_pct >= LOCK_TIER2_TRIGGER:
            locked_stop = min(locked_stop, round(entry_price * (1.0 - LOCK_TIER1_TRIGGER), 2))
            lock_tier_label = "WIN_LOCK_TIER2 (+25% FLOOR)"
        elif peak_profit_pct >= LOCK_TIER1_TRIGGER:
            locked_stop = min(locked_stop, round(entry_price * 0.96, 2))
            lock_tier_label = "WIN_LOCK_TIER1 (BREAK-EVEN)"

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "UPDATE spx_multileg_trades SET locked_stop_debit = ?, peak_profit_pct = ? WHERE id = ?",
        (locked_stop, round(peak_profit_pct, 4), trade_id),
    )
    conn.commit()

    if not is_debit and sp is not None and sc is not None and peak_profit_pct < LOCK_TIER1_TRIGGER:
        put_debit = price_multileg_spread(spot, t_years, iv, sp, lp, None, None, is_debit=False)
        call_debit = price_multileg_spread(spot, t_years, iv, None, None, sc, lc, is_debit=False)
        side_sl = round(entry_price * STOP_LOSS_MULTIPLIER, 2)

        if put_debit >= side_sl and call_debit < put_debit * 0.45:
            adj_credit = round(max(0.10, entry_price - put_debit), 2)
            cur.execute("""
                UPDATE spx_multileg_trades
                SET strategy = 'BEAR_CALL_SALVAGE', short_put = NULL, long_put = NULL,
                    entry_credit = ?, locked_stop_debit = ?
                WHERE id = ?
            """, (adj_credit, round(adj_credit * 1.50, 2), trade_id))
            conn.commit()
            conn.close()
            send_telegram_message(
                f"<b>SPX Leg-Out Salvage (#{trade_id})</b>\nClosed Put side @ <b>${put_debit:.2f}</b>. Holding Call spread <code>{sc}/{lc}</code>."
            )
            return

        if call_debit >= side_sl and put_debit < call_debit * 0.45:
            adj_credit = round(max(0.10, entry_price - call_debit), 2)
            cur.execute("""
                UPDATE spx_multileg_trades
                SET strategy = 'BULL_PUT_SALVAGE', short_call = NULL, long_call = NULL,
                    entry_credit = ?, locked_stop_debit = ?
                WHERE id = ?
            """, (adj_credit, round(adj_credit * 1.50, 2), trade_id))
            conn.commit()
            conn.close()
            send_telegram_message(
                f"<b>SPX Leg-Out Salvage (#{trade_id})</b>\nClosed Call side @ <b>${call_debit:.2f}</b>. Holding Put spread <code>{lp}/{sp}</code>."
            )
            return

    exit_reason = None
    if not is_debit and shock.regime == "EXTREME_CRISIS":
        exit_reason = "BREAKING_CRISIS_EMERGENCY_EXIT"
    elif is_debit:
        if current_val >= round(entry_price * 1.65, 2):
            exit_reason = "DEBIT_TARGET_65PCT"
        elif current_val <= locked_stop:
            exit_reason = f"TRIGGERED_{lock_tier_label.split()[0]}"
    else:
        if current_val <= round(entry_price * (1.0 - PROFIT_TARGET_PCT), 2):
            exit_reason = "TAKE_PROFIT_50PCT"
        elif current_val >= locked_stop:
            exit_reason = f"TRIGGERED_{lock_tier_label.split()[0]}"

    if exit_reason is None and now_et.time() >= FORCE_EXIT_TIME:
        exit_reason = "GAMMA_TIME_CUTOFF_1535"

    if exit_reason:
        fees_usd = calc_roundtrip_fees(sp, sc, contracts)
        raw_diff = (current_val - entry_price) if is_debit else (entry_price - current_val)
        net_pnl_usd = round(raw_diff * 100.0 * contracts - fees_usd, 2)

        cur.execute("""
            UPDATE spx_multileg_trades
            SET exit_time = ?, spot_exit = ?, exit_debit = ?, fees_usd = ?, pnl_usd = ?, status = 'CLOSED', exit_reason = ?
            WHERE id = ?
        """, (now_et.strftime("%H:%M:%S"), round(spot, 2), current_val, fees_usd, net_pnl_usd, exit_reason, trade_id))
        conn.commit()
        conn.close()

        print(f"[CLOSED #{trade_id}] {strategy} | Reason={exit_reason} | NetPnL=${net_pnl_usd:+.2f}")

        chart_file = generate_spx_strike_chart(
            df,
            title=f"SPX Exit #{trade_id} ({strategy}) - {exit_reason} @ {now_et.strftime('%H:%M ET')}",
            spot_entry=spot_entry,
            short_put=sp,
            long_put=lp,
            short_call=sc,
            long_call=lc,
        )
        caption = (
            f"<b>SPX Multi-Leg Closed (#{trade_id})</b>\n"
            f"Strategy: <code>{html.escape(strategy)}</code> | Reason: <code>{html.escape(exit_reason)}</code>\n"
            f"Spot: <b>{spot_entry:.2f}</b> -> <b>{spot:.2f}</b> | Val: <b>${entry_price:.2f}</b> -> <b>${current_val:.2f}</b>\n"
            f"Net P&amp;L (after ${fees_usd:.2f} fees): <b>${net_pnl_usd:+.2f}</b>"
        )
        if chart_file:
            send_telegram_photo(chart_file, caption)
        else:
            send_telegram_message(caption)
    else:
        conn.close()
        fees_est = calc_roundtrip_fees(sp, sc, contracts)
        raw_diff = (current_val - entry_price) if is_debit else (entry_price - current_val)
        unrealized = round(raw_diff * 100.0 * contracts - fees_est, 2)
        print(
            f"[HOLD #{trade_id}] {strategy} | Spot={spot:.2f} | Val=${current_val:.2f} | "
            f"Lock={lock_tier_label} (@ ${locked_stop:.2f}) | NetUnrealized=${unrealized:+.2f}"
        )


def run_agent(test_mode: bool = False):
    init_db()
    now_et = datetime.now(ET)
    today_str = now_et.strftime("%Y-%m-%d")

    spx_df, vix, vix_chg, oil_chg, gold_chg = fetch_market_snapshot()
    if spx_df.empty:
        print("[ERROR] Failed to fetch SPX market data.")
        return

    spot = float(spx_df["Close"].iloc[-1])
    shock = evaluate_news_and_macro_shock(oil_chg, gold_chg, vix, vix_chg)

    if test_mode:
        chart_file = generate_spx_strike_chart(
            spx_df,
            title=f"SPX AI & Win-Lock Test | {shock.regime} | Spot {spot:.2f}",
            spot_entry=spot,
            short_put=round_to_5(spot - 20),
            long_put=round_to_5(spot - 25),
            short_call=round_to_5(spot + 20),
            long_call=round_to_5(spot + 25),
        )
        ema20 = float(spx_df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ai_res = evaluate_ai_confidence(
            strategy="IRON_CONDOR",
            pattern="RANGE_NEUTRAL",
            tech_conf=80,
            spot=spot,
            vix=vix,
            rsi=50.0,
            ema20=ema20,
            sp=round_to_5(spot - 20),
            lp=round_to_5(spot - 25),
            sc=round_to_5(spot + 20),
            lc=round_to_5(spot + 25),
            shock=shock,
            chart_path=chart_file,
        )
        final_conf = int(round(0.45 * 80 + 0.55 * ai_res.ai_confidence)) if ai_res.used_ai else 80
        msg = (
            f"<b>SPX Multi-Leg AI &amp; Win-Lock Dry-Run</b>\n"
            f"Regime: <code>{html.escape(shock.regime)}</code> | Spot: <b>{spot:.2f}</b> | VIX: <b>{vix:.2f}</b>\n"
            f"Confidence: <b>{final_conf}%</b> (Tech 80% / AI {ai_res.ai_confidence}% - <code>{ai_res.verdict}</code>)\n"
            f"AI Note: <i>{html.escape(ai_res.rationale)}</i>"
        )
        if chart_file:
            send_telegram_photo(chart_file, msg)
        else:
            send_telegram_message(msg)
        return

    if now_et.weekday() >= 5:
        print("[IDLE] Weekend — SPX cash session closed.")
        return

    state = get_account_state(today_str)

    if state["open_trade"] is not None:
        manage_open_trade(state["open_trade"], spx_df, spot, vix, shock, now_et)
        return

    if not (ENTRY_START <= now_et.time() <= ENTRY_CUTOFF):
        print(f"[IDLE] Outside entry window ({now_et.strftime('%H:%M')} ET).")
        return

    if state["daily_pnl"] <= -DAILY_LOSS_LIMIT_USD:
        print(f"[CIRCUIT BREAKER] Daily loss limit hit (${state['daily_pnl']:.2f}). Trading halted.")
        return

    if state["consec_losses"] >= MAX_CONSECUTIVE_LOSSES:
        print(f"[COOLDOWN] {state['consec_losses']} consecutive losses today. Halting new entries.")
        return

    signal = build_multileg_signal(spx_df, vix, shock, state["equity"], now_et)
    if signal is None:
        return

    initial_stop = round(signal.entry_price * (0.55 if signal.is_debit else STOP_LOSS_MULTIPLIER), 2)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO spx_multileg_trades (
            trade_date, entry_time, strategy, is_debit, pattern, confidence,
            ai_confidence, ai_rationale, spot_entry, short_put, long_put, short_call, long_call,
            contracts, entry_credit, locked_stop_debit, max_risk_usd, status, news_context
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
    """, (
        today_str, now_et.strftime("%H:%M:%S"), signal.strategy, int(signal.is_debit),
        signal.pattern, signal.final_confidence, signal.ai_confidence, signal.ai_rationale,
        signal.spot_price, signal.short_put, signal.long_put, signal.short_call, signal.long_call,
        signal.contracts, signal.entry_price, initial_stop, signal.max_risk_usd, signal.news_headline
    ))
    trade_id = cur.lastrowid
    conn.commit()
    conn.close()

    price_label = "Debit Paid" if signal.is_debit else "Credit Collected"
    chart_file = generate_spx_strike_chart(
        spx_df,
        title=f"SPX Entry #{trade_id} ({signal.strategy}) | Conf {signal.final_confidence}% (AI {signal.ai_confidence}%)",
        spot_entry=signal.spot_price,
        short_put=signal.short_put,
        long_put=signal.long_put,
        short_call=signal.short_call,
        long_call=signal.long_call,
    )
    caption = (
        f"<b>SPX Multi-Leg Opened (#{trade_id})</b>\n"
        f"Strategy: <code>{html.escape(signal.strategy)}</code> | Pattern: <code>{html.escape(signal.pattern)}</code>\n"
        f"Confidence: <b>{signal.final_confidence}%</b> (Tech {signal.tech_confidence}% / AI {signal.ai_confidence}% - <code>{signal.ai_verdict}</code>)\n"
        f"Spot: <b>{signal.spot_price:.2f}</b> | VIX: <b>{signal.vix:.2f}</b> | Regime: <code>{html.escape(shock.regime)}</code>\n"
        f"Puts: <code>{signal.long_put}/{signal.short_put}</code> | Calls: <code>{signal.short_call}/{signal.long_call}</code>\n"
        f"Qty: <b>{signal.contracts}</b> | {price_label}: <b>${signal.entry_price:.2f}</b> | Max Risk: <b>${signal.max_risk_usd:.2f}</b>\n"
        f"AI Note: <i>{html.escape(signal.ai_rationale)}</i>"
    )
    if chart_file:
        send_telegram_photo(chart_file, caption)
    else:
        send_telegram_message(caption)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPX 0-DTE AI-Scored Multi-Leg Paper Agent")
    parser.add_argument("--test", action="store_true", help="Run dry-run AI confidence, chart, and Telegram test")
    args = parser.parse_args()
    run_agent(test_mode=args.test)
