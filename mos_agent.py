import os
import html
import json
import math
import time
import argparse
import urllib.parse
from pathlib import Path
from datetime import datetime, timezone, timedelta
import requests
import feedparser
import yfinance as yf

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

MAX_PORTFOLIO_STOCKS = 10
MAX_NEW_BUYS_PER_CYCLE = 3
DAILY_TRANCHE_SHARES = "4–5 shares/day"

# Sector-specific valuation profiles so Banks are judged on P/B + ROE,
# IT on P/E + FCF, Pharma on P/E + OCF, Auto on Cyclical P/E + OPM, etc.
SECTOR_VALUATION_PROFILES = {
    "BANK_NBFC": {
        "label": "Private Banking / NBFC",
        "primary_metric": "P/B + ROE",
        "sector_benchmark": "2.2x P/B | 18.1x P/E",
        "fair_pe_cap": 18.0,
        "ai_guidance": (
            "Evaluate primarily on Price-to-Book (P/B), ROE (>=14%), Net NPA (<0.8%), NIM stability, and CASA deposit growth. "
            "Do NOT penalize banks for high Debt-to-Equity."
        ),
    },
    "IT": {
        "label": "IT & Digital Services",
        "primary_metric": "P/E + FCF Yield",
        "sector_benchmark": "19.5x P/E",
        "fair_pe_cap": 22.0,
        "ai_guidance": (
            "Evaluate on P/E (16x–22x consider zone), ROCE (>25%), Free Cash Flow conversion, deal TCV pipeline, and dividend/buyback payout. "
            "Do NOT rely on P/B for asset-light IT."
        ),
    },
    "PHARMA": {
        "label": "Pharma & Healthcare",
        "primary_metric": "P/E + OCF Margin",
        "sector_benchmark": "40.3x P/E",
        "fair_pe_cap": 28.0,
        "ai_guidance": (
            "Evaluate on P/E relative to specialty/chronic growth (22x–28x consider zone), Operating Cash Flow, R&D efficiency, and regulatory quality."
        ),
    },
    "AUTO": {
        "label": "Auto & EV Mobility",
        "primary_metric": "Cyclical P/E + OPM",
        "sector_benchmark": "29.5x P/E",
        "fair_pe_cap": 23.0,
        "ai_guidance": (
            "Evaluate on cyclical P/E (18x–23x consider zone), Operating Profit Margin, EV/export volume mix, and balance-sheet strength."
        ),
    },
    "CONSUMER": {
        "label": "Consumer & Retail",
        "primary_metric": "P/E + ROCE",
        "sector_benchmark": "32x–58x P/E",
        "fair_pe_cap": 34.0,
        "ai_guidance": (
            "Evaluate on brand moat, ROCE (>20%), volume/same-store growth, and P/E discount vs historical range (28x–34x consider zone)."
        ),
    },
    "INDUSTRIAL_INFRA": {
        "label": "Industrials, Ports & Capital Goods",
        "primary_metric": "P/E + D/E + OCF",
        "sector_benchmark": "30x–49x P/E",
        "fair_pe_cap": 25.0,
        "ai_guidance": (
            "Evaluate on Order Book visibility, Operating Cash Flow, Debt-to-Equity (<=1.0x), and P/E (20x–25x consider zone)."
        ),
    },
    "INVIT": {
        "label": "Infrastructure Investment Trust (InvIT)",
        "primary_metric": "P/B + Cash Yield",
        "sector_benchmark": "1.15x P/B | 9%+ Yield",
        "fair_pe_cap": 15.0,
        "ai_guidance": (
            "Evaluate on Distribution Yield (>=9%), P/B (<=1.15x), credit rating, and long-term contracted cash flows."
        ),
    },
}

BEARISH_KEYWORDS = {
    "fraud": 4, "sebi": 3, "probe": 3, "raid": 4, "default": 4,
    "downgrade": 2, "lawsuit": 2, "penalty": 2, "resigns": 2,
    "slump": 2, "loss": 2, "plunge": 2, "warning": 2, "cuts": 2,
    "sell": 2, "short-buildup": 2, "weakness": 2, "fall": 1, "dip": 1
}

BULLISH_KEYWORDS = {
    "buyback": 3, "upgrade": 3, "all-time high": 3, "record high": 3,
    "surge": 2, "rally": 2, "jumps": 2, "profit": 2, "order win": 3,
    "dividend": 2, "bonus": 3, "inflows": 2, "buy": 2, "bullish": 2,
    "expansion": 2, "approval": 2, "rises": 1, "gains": 1
}

CORP_ACTION_KEYWORDS = (
    "bonus issue", "bonus share", "stock split", "buyback",
    "sub-division", "interim dividend", "special dividend"
)

WORKING_CAPITAL_HEAVY_KEYWORDS = ("auto", "vehicle", "jewelry", "jewellery", "luxury")

PSU_BLOCKLIST_TICKERS = {
    "SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "MAHABANK", "IOB", "UCOBANK",
    "NTPC", "POWERGRID", "ONGC", "COALINDIA", "IOC", "BPCL", "HPCL", "GAIL", "BEL", "HAL",
    "BHEL", "SAIL", "NMDC", "NALCO", "IRFC", "RVNL", "IRCTC", "RAILTEL", "MAZDOCK", "COCHINSHIP",
    "GRSE", "BDL", "HUDCO", "PFC", "RECLTD", "NHPC", "SJVN", "NLCINDIA", "NBCC", "CONCOR", "MTNL", "BSNL"
}

PSU_KEYWORDS = (
    " psu ", " state bank", " sbi ", " irfc", " nhpc", " ntpc", " power grid",
    " bharat electronics", " bel ", " hal ", " coal india", " ongc", " iocl",
    " bpcl", " hpcl", " sail", " nmdc", " railtel", " rvnl", " mazdock", " cochin shipyard"
)


# ==========================================
# 1. FOOLPROOF NUMERIC & SIGNAL HELPERS
# ==========================================
def is_valid_num(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def to_positive_float(val) -> float | None:
    if not is_valid_num(val):
        return None
    f = float(val)
    return f if f > 0 else None


def normalize_band(low_val: float, high_val: float, floor_val: float = 0.01) -> tuple[float, float]:
    lo = max(float(low_val), floor_val)
    hi = max(float(high_val), lo)
    return round(lo, 2), round(hi, 2)


def normalize_action(raw_action: str) -> str:
    """Enforces strictly one of three clear decisions: BUY, HOLD, or NOT NOW."""
    txt = str(raw_action or "").upper().strip()
    if "BUY" in txt and "NOT" not in txt and "AVOID" not in txt:
        return "BUY"
    if "HOLD" in txt or "ACCUMULATE" in txt or "STAGGERED" in txt:
        return "HOLD"
    return "NOT NOW"


def classify_sector_profile(ticker: str, sector: str, industry: str) -> tuple[str, dict]:
    t_up = ticker.upper()
    blob = f"{sector} {industry}".lower()
    if "INVIT" in t_up:
        key = "INVIT"
    elif any(k in blob for k in ("bank", "financial", "credit", "insurance", "capital markets")):
        key = "BANK_NBFC"
    elif any(k in blob for k in ("software", "information technology", "it services", "technology")):
        key = "IT"
    elif any(k in blob for k in ("drug", "pharma", "healthcare", "hospital", "biotech", "medical")):
        key = "PHARMA"
    elif any(k in blob for k in ("auto", "vehicle", "motorcycle", "tire", "tyre")):
        key = "AUTO"
    elif any(k in blob for k in ("consumer", "food", "beverage", "retail", "jewelry", "jewellery", "apparel", "household")):
        key = "CONSUMER"
    else:
        key = "INDUSTRIAL_INFRA"
    return key, SECTOR_VALUATION_PROFILES[key]


def compute_dual_buy_triggers(
    curr: float,
    anchor_rate: float,
    low_52w: float | None = None,
    high_52w: float | None = None,
    is_commodity_or_fx: bool = False,
) -> tuple[float, float]:
    """
    Returns (daily_buy_price, bulk_buy_price) with strict ordering:
    0 < bulk_buy_price < daily_buy_price.
    """
    base_daily = max(0.01, min(curr * 0.99 if curr > 0 else anchor_rate, anchor_rate))
    if low_52w is not None and is_valid_num(low_52w) and float(low_52w) > 0:
        low_f = float(low_52w)
        if is_commodity_or_fx:
            raw_bulk = min(base_daily * 0.94, max(low_f * 1.01, base_daily * 0.92))
        else:
            raw_bulk = min(base_daily * 0.86, max(low_f * 0.98, base_daily * 0.84))
    else:
        raw_bulk = base_daily * (0.93 if is_commodity_or_fx else 0.85)

    daily_px = round(max(base_daily, 0.01), 2)
    bulk_px = round(max(min(raw_bulk, daily_px * 0.98), 0.01), 2)
    if high_52w is not None and is_valid_num(high_52w) and float(high_52w) > 0:
        daily_px = round(min(daily_px, float(high_52w) * 0.98), 2)
        bulk_px = round(min(bulk_px, daily_px * 0.98), 2)
    return daily_px, bulk_px


def call_gemini_json(prompt: str, temperature: float = 0.15) -> dict | list | None:
    if not GEMINI_API_KEY:
        return None
    for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": temperature,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=18,
            )
            resp.raise_for_status()
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(raw_text)
        except Exception as e:
            print(f"[Gemini {model_name}] fallback: {e}")
    return None


# ==========================================
# 2. WATCHLIST MANAGEMENT (watchlist.txt)
# ==========================================
def get_watchlist_path(filename: str = "watchlist.txt") -> Path:
    return Path(__file__).resolve().parent / filename


def load_watchlist(filename: str = "watchlist.txt") -> list[str]:
    watchlist_path = get_watchlist_path(filename)
    if not watchlist_path.exists():
        raise FileNotFoundError(f"Required watchlist file '{filename}' not found at {watchlist_path}.")

    tickers = []
    seen = set()
    with watchlist_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip().upper()
            if not line:
                continue
            if "." not in line:
                line = f"{line}.NS"
            if line not in seen:
                seen.add(line)
                tickers.append(line)

    if not tickers:
        raise ValueError(f"'{filename}' is empty or contains no valid tickers.")
    return tickers


def add_to_watchlist(symbol: str, filename: str = "watchlist.txt") -> None:
    watchlist_path = get_watchlist_path(filename)
    clean_sym = symbol.replace(".NS", "").strip().upper()
    existing_text = watchlist_path.read_text(encoding="utf-8") if watchlist_path.exists() else ""
    prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    with watchlist_path.open("a", encoding="utf-8") as f:
        f.write(f"{prefix}{clean_sym}\n")


def remove_from_watchlist(symbol: str, filename: str = "watchlist.txt") -> None:
    watchlist_path = get_watchlist_path(filename)
    if not watchlist_path.exists():
        return
    target = symbol.replace(".NS", "").strip().upper()
    new_lines = []
    with watchlist_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            code_part = raw_line.split("#", 1)[0].strip().upper().replace(".NS", "")
            if code_part == target:
                continue
            new_lines.append(raw_line.rstrip("\n"))
    watchlist_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


# ==========================================
# 3. MACRO, GOLD, SILVER & USD ENGINE
# ==========================================
def compute_rsi(closes, period: int = 14) -> float | None:
    if closes is None:
        return None
    clean_closes = closes.dropna()
    if len(clean_closes) < period + 1:
        return None
    delta = clean_closes.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    last_gain = float(gain.iloc[-1])
    last_loss = float(loss.iloc[-1])
    if not (math.isfinite(last_gain) and math.isfinite(last_loss)):
        return None
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    rsi_val = 100 - (100 / (1 + rs))
    return round(rsi_val, 1) if math.isfinite(rsi_val) else None


def evaluate_macro_decision(
    curr: float, sma20: float, sma50: float, low_52w: float, high_52w: float, rsi: float | None
) -> dict:
    support_anchor = max(low_52w * 1.02, sma20 * 0.97)
    raw_consider = min(curr, support_anchor)
    if rsi is not None and rsi <= 35:
        raw_consider = min(curr, max(low_52w * 1.03, curr * 0.99))

    consider_rate = round(max(raw_consider, 0.01), 2)
    low_bound, high_bound = normalize_band(
        min(low_52w, consider_rate * 0.97),
        max(consider_rate, low_52w * 1.02),
        floor_val=0.01,
    )
    resistance_rate = round(max(sma50, high_52w * 0.98, curr * 1.03), 2)
    daily_buy_px, bulk_buy_px = compute_dual_buy_triggers(
        curr=curr,
        anchor_rate=consider_rate,
        low_52w=low_52w,
        high_52w=high_52w,
        is_commodity_or_fx=True,
    )
    gap_pct = ((curr - daily_buy_px) / daily_buy_px) * 100.0 if daily_buy_px > 0 else 0.0

    if rsi is not None and rsi >= 70:
        action = "NOT NOW"
        confidence = min(90, int(72 + (rsi - 70)))
        reason = f"Overbought (RSI {rsi}); wait for pullback to Daily Accumulate ({daily_buy_px})."
    elif curr <= bulk_buy_px:
        action = "BUY"
        confidence = min(95, 85)
        reason = f"At/below Bulk-Buy Deep Value ({bulk_buy_px}); deploy larger tranche."
    elif curr <= daily_buy_px or (rsi is not None and rsi <= 38):
        action = "BUY"
        confidence = min(90, max(76, int(78 + max(0.0, -gap_pct) * 2.0)))
        reason = f"In Daily Accumulate zone ({daily_buy_px}); buy small tranches, save bulk for {bulk_buy_px}."
    elif gap_pct <= 6.0 and curr >= sma50 * 0.97:
        action = "HOLD"
        confidence = max(60, min(74, int(74 - gap_pct * 2)))
        reason = f"Hold existing; small daily buy at {daily_buy_px}, bulk buy below {bulk_buy_px}."
    else:
        action = "NOT NOW"
        confidence = min(85, max(55, int(60 + min(gap_pct, 20))))
        reason = f"Above Daily Accumulate ({daily_buy_px}); wait for dip toward {bulk_buy_px}."

    return {
        "consider_rate": consider_rate,
        "daily_buy_price": daily_buy_px,
        "bulk_buy_price": bulk_buy_px,
        "consider_low": low_bound,
        "consider_high": high_bound,
        "resistance_rate": resistance_rate,
        "action": action,
        "confidence": confidence,
        "reason": reason,
        "is_buy": action == "BUY",
    }


def get_macro_snapshot(
    ticker: str,
    label: str,
    prefix: str = "₹",
    inr_conv_multiplier: float | None = None,
    inr_unit: str = "",
) -> tuple[str, bool]:
    safe_label = html.escape(label)
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if hist is None or hist.empty or "Close" not in hist:
            return f"• <b>{safe_label}:</b> Data unavailable", False

        closes = hist["Close"].dropna()
        if len(closes) < 50:
            return f"• <b>{safe_label}:</b> Insufficient clean history", False

        curr = to_positive_float(closes.iloc[-1])
        prev = to_positive_float(closes.iloc[-2])
        if curr is None or prev is None:
            return f"• <b>{safe_label}:</b> Invalid price data", False

        chg_pct = ((curr - prev) / prev) * 100
        sma20 = float(closes.tail(20).mean())
        sma50 = float(closes.tail(50).mean())
        low_52w = float(closes.min())
        high_52w = float(closes.max())
        rsi = compute_rsi(closes)

        dec = evaluate_macro_decision(curr, sma20, sma50, low_52w, high_52w, rsi)
        icon = "🟢" if dec["action"] == "BUY" else ("🟡" if dec["action"] == "HOLD" else "🔴")

        inr_eq_str = ""
        if inr_conv_multiplier is not None and is_valid_num(inr_conv_multiplier) and float(inr_conv_multiplier) > 0:
            mult = float(inr_conv_multiplier)
            inr_curr = curr * mult
            inr_daily = dec["daily_buy_price"] * mult
            inr_bulk = dec["bulk_buy_price"] * mult
            inr_eq_str = (
                f" (~₹{inr_curr:,.0f}{html.escape(inr_unit)} | "
                f"Daily: ~₹{inr_daily:,.0f}{html.escape(inr_unit)} | "
                f"Bulk: ~₹{inr_bulk:,.0f}{html.escape(inr_unit)})"
            )

        rsi_str = f" | RSI: {rsi}" if rsi is not None else ""
        text = (
            f"{icon} <b>{safe_label}:</b> {prefix}{curr:,.2f}{inr_eq_str} ({chg_pct:+.2f}%){rsi_str}\n"
            f"   Decision: <b>{dec['action']}</b> | Confidence: <b>{dec['confidence']}%</b>\n"
            f"   Daily Accumulate ({DAILY_TRANCHE_SHARES}): <b>{prefix}{dec['daily_buy_price']:,.2f}</b> | "
            f"Bulk-Buy Deep Value: <b>{prefix}{dec['bulk_buy_price']:,.2f}</b>\n"
            f"   <i>{html.escape(dec['reason'])}</i>"
        )
        return text, dec["is_buy"]
    except Exception as e:
        return f"• <b>{safe_label}:</b> Error ({html.escape(str(e))})", False


def build_macro_report() -> tuple[list[str], list[str]]:
    usd_inr_rate = 92.50
    try:
        fx_hist = yf.Ticker("INR=X").history(period="5d")
        if fx_hist is not None and not fx_hist.empty and "Close" in fx_hist:
            fx_closes = fx_hist["Close"].dropna()
            if not fx_closes.empty:
                val = to_positive_float(fx_closes.iloc[-1])
                if val is not None:
                    usd_inr_rate = val
    except Exception:
        pass

    gold_10g_mult = (usd_inr_rate / 31.1035) * 10.0
    silver_1kg_mult = (usd_inr_rate / 31.1035) * 1000.0

    macro_specs = [
        ("INR=X", "USD / INR Rate", "USD/INR", "₹", None, ""),
        ("GC=F", "Gold Futures (COMEX)", "Gold", "$", gold_10g_mult, "/10g"),
        ("SI=F", "Silver Futures (COMEX)", "Silver", "$", silver_1kg_mult, "/kg"),
        ("GOLDBEES.NS", "Gold BeES ETF", "Gold BeES", "₹", None, ""),
        ("SILVERBEES.NS", "Silver BeES ETF", "Silver BeES", "₹", None, ""),
    ]
    macro_blocks = ["<b>1️⃣ 🌐 GOLD, SILVER &amp; USD DECISIONS (BUY / HOLD / NOT NOW)</b>"]
    macro_buy_triggers = []

    for ticker, label, short_name, prefix, conv_mult, unit in macro_specs:
        block_text, is_buy = get_macro_snapshot(
            ticker, label, prefix=prefix, inr_conv_multiplier=conv_mult, inr_unit=unit
        )
        macro_blocks.append(block_text)
        if is_buy:
            macro_buy_triggers.append(short_name)

    return macro_blocks, macro_buy_triggers


# ==========================================
# 4. NEWS SENTIMENT & CORPORATE ACTIONS
# ==========================================
def fetch_rss_entries(company_name: str, ticker: str) -> list:
    clean_ticker = ticker.replace(".NS", "")
    query = urllib.parse.quote(f"{company_name or clean_ticker} share news NSE")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(rss_url)
        return feed.entries[:5]
    except Exception:
        return []


def analyze_news_impact(entries: list) -> tuple[str, list[str]]:
    if not entries:
        return "⚪ NO RECENT NEWS", []

    bull_score = 0
    bear_score = 0
    formatted_news = []

    for entry in entries[:3]:
        raw_title = entry.get("title", "")
        title = raw_title.rsplit(" - ", 1)[0].strip()
        lower_title = title.lower()

        b_hits = sum(BULLISH_KEYWORDS[kw] for kw in BULLISH_KEYWORDS if kw in lower_title)
        s_hits = sum(BEARISH_KEYWORDS[kw] for kw in BEARISH_KEYWORDS if kw in lower_title)

        bull_score += b_hits
        bear_score += s_hits

        tag = "📈" if b_hits > s_hits else ("📉" if s_hits > b_hits else "•")
        formatted_news.append(f"{tag} {title}")

    net = bull_score - bear_score
    if bear_score >= 4 and bull_score >= 3:
        impact = "⚡ MIXED / VOLATILE"
    elif net >= 3:
        impact = "📈 BULLISH IMPACT"
    elif net <= -3:
        impact = "📉 BEARISH IMPACT"
    elif bear_score >= 2:
        impact = "⚠️ CAUTIOUS / SLIGHT BEARISH"
    elif bull_score >= 1:
        impact = "✅ POSITIVE / SUPPORTIVE"
    else:
        impact = "⚖️ NEUTRAL"

    return impact, formatted_news


def get_corporate_actions(stock: yf.Ticker, info: dict, rss_entries: list) -> list[str]:
    actions = []
    now = datetime.now(timezone.utc)
    today_utc = now.date()

    ex_div_ts = info.get("exDividendDate")
    div_amount = to_positive_float(info.get("dividendRate") or info.get("lastDividendValue"))
    if ex_div_ts and is_valid_num(ex_div_ts):
        try:
            ex_date = datetime.fromtimestamp(float(ex_div_ts), tz=timezone.utc)
            days_diff = (ex_date.date() - today_utc).days
            if 0 <= days_diff <= 45:
                timing = "TODAY" if days_diff == 0 else f"in {days_diff}d"
                amt_str = f" (₹{round(div_amount, 2)}/sh)" if div_amount else ""
                actions.append(f"💰 Ex-Dividend: {ex_date.strftime('%d %b %Y')} [{timing}]{amt_str}")
        except Exception:
            pass

    try:
        splits = stock.splits
        if splits is not None and not splits.empty:
            cutoff = now - timedelta(days=14)
            fresh_splits = splits[splits.index >= cutoff]
            for dt, ratio in fresh_splits.items():
                ratio_val = to_positive_float(ratio)
                if not ratio_val:
                    continue
                ratio_label = f"{int(ratio_val)}:1" if ratio_val.is_integer() else f"{ratio_val:.2f}x"
                split_days = (dt.date() - today_utc).days
                timing_tag = "TODAY" if split_days == 0 else (f"in {split_days}d" if split_days > 0 else f"{abs(split_days)}d ago")
                actions.append(f"🎁 Split/Bonus Factor: {ratio_label} on {dt.strftime('%d %b %Y')} [{timing_tag}]")
    except Exception:
        pass

    for entry in rss_entries[:5]:
        title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
        if any(kw in title.lower() for kw in CORP_ACTION_KEYWORDS):
            actions.append(f"📢 Corp Action: {title}")
            break

    return actions


# ==========================================
# 5. SECTOR-AWARE EQUITY VALUATION & DUAL TRIGGERS
# ==========================================
def compute_sector_aware_metrics(
    price: float,
    sec_key: str,
    sec_profile: dict,
    eps: float | None,
    bvps: float,
    pb_ratio: float,
    pe_val: float | None,
    roe_pct: float | None,
    de_clean: float | None,
    current_ratio: float | None,
    div_yield: float,
    industry_blob: str,
    rsi: float | None,
    sma200: float | None,
    low_52w: float | None,
    high_52w: float | None,
) -> dict:
    fail_reasons = []
    fair_pe_cap = float(sec_profile["fair_pe_cap"])

    if sec_key == "INVIT":
        if roe_pct is not None and roe_pct >= 14.0:
            pb_mult = 1.35
        elif roe_pct is not None and roe_pct >= 10.0:
            pb_mult = 1.20
        else:
            pb_mult = 1.05
        ceiling = pb_mult * bvps
        basis = f"{pb_mult}x BVPS (InvIT)"
        req_mos = 15.0
        if div_yield < 7.5:
            fail_reasons.append(f"Yield {div_yield:.1f}% < 7.5%")

    elif sec_key == "BANK_NBFC":
        # Banks & NBFCs are evaluated primarily on ROE-scaled P/B and asset quality
        if roe_pct is not None and roe_pct >= 16.5:
            pb_mult = 2.30
        elif roe_pct is not None and roe_pct >= 14.5:
            pb_mult = 1.90
        elif roe_pct is not None and roe_pct >= 12.5:
            pb_mult = 1.45
        else:
            pb_mult = 1.10

        ceiling = pb_mult * bvps
        basis = f"{pb_mult}x BVPS (Bank/NBFC)"
        req_mos = 15.0

        if roe_pct is None or roe_pct < 12.5:
            fail_reasons.append(f"ROE {roe_pct:.1f}% < 12.5%" if roe_pct is not None else "No ROE")
        if pe_val is not None and pe_val > 26.0:
            fail_reasons.append(f"P/E {pe_val}x > 26x")

    elif sec_key == "IT":
        # IT services: asset-light FCF & ROCE compounders valued on P/E (16x–22x)
        has_pos_eps = eps is not None and eps > 0
        if not has_pos_eps:
            ceiling = 1.2 * bvps
            basis = "1.2x BVPS (Neg EPS)"
            req_mos = 25.0
            fail_reasons.append("Negative TTM EPS")
        else:
            target_pe = min(fair_pe_cap, max(16.0, (roe_pct or 20.0) * 0.72))
            ceiling = target_pe * eps
            basis = f"{round(target_pe, 1)}x EPS (IT)"
            req_mos = 15.0
            if pe_val is not None and pe_val > 28.0:
                fail_reasons.append(f"P/E {pe_val}x > 28x")
            if roe_pct is not None and roe_pct < 18.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 18%")

    else:
        # PHARMA, AUTO, CONSUMER, INDUSTRIAL_INFRA
        max_de = 1.5 if any(k in industry_blob for k in WORKING_CAPITAL_HEAVY_KEYWORDS) else 1.0
        has_pos_eps = eps is not None and eps > 0

        if not has_pos_eps:
            ceiling = 0.90 * bvps
            basis = "0.90x BVPS (Neg EPS)"
            req_mos = 25.0
            fail_reasons.append("Negative TTM EPS")
        else:
            gn_arg = 22.5 * eps * bvps
            graham_val = math.sqrt(gn_arg) if gn_arg > 0 else (1.5 * bvps)
            sector_pe_val = fair_pe_cap * eps * 0.85
            if sec_key in ("PHARMA", "CONSUMER"):
                ceiling = (0.45 * graham_val) + (0.55 * sector_pe_val)
                basis = f"Blended {int(fair_pe_cap)}x P/E & Graham"
                req_mos = 18.0
                max_pe_gate = fair_pe_cap + 14.0
            else:
                ceiling = (0.55 * graham_val) + (0.45 * sector_pe_val)
                basis = f"Blended {int(fair_pe_cap)}x P/E & Graham"
                req_mos = 20.0
                max_pe_gate = fair_pe_cap + 10.0

            if pe_val is None or pe_val > max_pe_gate:
                fail_reasons.append(f"P/E {pe_val}x > {int(max_pe_gate)}x" if pe_val is not None else "No P/E")
            if roe_pct is None or roe_pct < 12.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 12%" if roe_pct is not None else "No ROE")

        if de_clean is not None and de_clean > max_de:
            fail_reasons.append(f"D/E {de_clean:.2f} > {max_de}")
        if current_ratio is not None and current_ratio < 1.25:
            fail_reasons.append(f"CR {current_ratio:.2f} < 1.25")

    defensive_pass = len(fail_reasons) == 0
    fund_consider = max(0.01, ceiling * max(0.05, 1.0 - (req_mos / 100.0)))

    tech_anchors = []
    if sma200 is not None and sma200 > 0:
        tech_anchors.append(sma200 * 0.97)
    if low_52w is not None and high_52w is not None and high_52w > low_52w:
        tech_anchors.append(low_52w + 0.25 * (high_52w - low_52w))

    if tech_anchors:
        raw_consider = (0.65 * fund_consider) + (0.35 * (sum(tech_anchors) / len(tech_anchors)))
    else:
        raw_consider = fund_consider

    if high_52w is not None and high_52w > 0:
        raw_consider = min(raw_consider, high_52w * 0.94)

    exact_consider = round(max(raw_consider, 0.01), 2)
    daily_buy_px, bulk_buy_px = compute_dual_buy_triggers(
        curr=price,
        anchor_rate=exact_consider,
        low_52w=low_52w,
        high_52w=high_52w,
        is_commodity_or_fx=False,
    )
    low_bound, high_bound = normalize_band(bulk_buy_px, daily_buy_px, floor_val=0.01)
    effective_ceiling = round(max(ceiling, daily_buy_px * 1.15), 2)
    mos_pct = round((1.0 - (price / effective_ceiling)) * 100.0, 1) if effective_ceiling > 0 else 0.0
    gap_pct = ((price - daily_buy_px) / daily_buy_px) * 100.0 if daily_buy_px > 0 else 0.0

    if rsi is not None and rsi >= 72:
        action = "NOT NOW"
        confidence = min(90, int(74 + (rsi - 72)))
    elif price <= bulk_buy_px and defensive_pass:
        action = "BUY"
        confidence = 87
    elif price <= daily_buy_px and defensive_pass:
        action = "BUY"
        discount_pts = max(0.0, -gap_pct) * 1.5
        roe_pts = max(0.0, (roe_pct or 14.0) - 12.0) * 0.6
        confidence = min(92, max(76, int(76 + discount_pts + roe_pts)))
    elif gap_pct <= 12.0 and defensive_pass:
        action = "HOLD"
        confidence = max(58, min(74, int(74 - gap_pct)))
    else:
        action = "NOT NOW"
        confidence = min(88, max(52, int(55 + min(max(gap_pct, 0.0), 30.0))))

    badge = "🛡️ QUALITY PASS" if defensive_pass else f"⚠️ WATCH ({', '.join(fail_reasons)})"

    return {
        "basis": basis,
        "ceiling": effective_ceiling,
        "consider_rate": exact_consider,
        "daily_buy_price": daily_buy_px,
        "bulk_buy_price": bulk_buy_px,
        "consider_low": low_bound,
        "consider_high": high_bound,
        "gap_pct": round(gap_pct, 1),
        "mos": mos_pct,
        "req_mos": req_mos,
        "action": action,
        "confidence": confidence,
        "defensive_pass": defensive_pass,
        "defensive_badge": badge,
    }


def analyze_stock(ticker: str) -> dict | None:
    clean_code = ticker.replace(".NS", "").strip().upper()
    if clean_code in PSU_BLOCKLIST_TICKERS:
        return None

    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}

        price = to_positive_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        bvps = to_positive_float(info.get("bookValue"))
        eps_raw = info.get("trailingEps")
        roe_raw = info.get("returnOnEquity")
        de_raw = info.get("debtToEquity")
        cr_raw = info.get("currentRatio")
        ocf_raw = info.get("operatingCashflow")
        fcf_raw = info.get("freeCashflow")
        rev_growth_raw = info.get("revenueGrowth")
        sector = info.get("sector") or ""
        industry = info.get("industry") or ""
        name = info.get("shortName") or ticker
        div_yield_raw = info.get("dividendYield")

        if price is None or bvps is None:
            return None

        div_yield = (float(div_yield_raw) * 100.0) if (is_valid_num(div_yield_raw) and float(div_yield_raw) >= 0) else 0.0
        eps = float(eps_raw) if is_valid_num(eps_raw) else None
        roe_pct = (float(roe_raw) * 100.0) if is_valid_num(roe_raw) else None
        de_clean = (float(de_raw) / 100.0) if (is_valid_num(de_raw) and float(de_raw) >= 0) else None
        current_ratio = float(cr_raw) if (is_valid_num(cr_raw) and float(cr_raw) >= 0) else None
        ocf_cr = round(float(ocf_raw) / 1e7, 1) if is_valid_num(ocf_raw) else None
        fcf_cr = round(float(fcf_raw) / 1e7, 1) if is_valid_num(fcf_raw) else None
        rev_growth_pct = round(float(rev_growth_raw) * 100.0, 1) if is_valid_num(rev_growth_raw) else None
        pb_ratio = round(price / bvps, 2)

        sec_key, sec_profile = classify_sector_profile(ticker, sector, industry)
        is_financial = sec_key in ("BANK_NBFC", "INVIT")

        raw_pe = info.get("trailingPE")
        if is_valid_num(raw_pe) and float(raw_pe) > 0:
            pe_val = round(float(raw_pe), 1)
        elif eps is not None and eps > 0:
            pe_val = round(price / eps, 1)
        else:
            pe_val = None

        rsi = None
        sma200 = None
        low_52w = None
        high_52w = None
        tech_signal = "⚪ N/A"
        try:
            hist = stock.history(period="1y")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    low_52w = round(float(closes.min()), 2)
                    high_52w = round(float(closes.max()), 2)
                    rsi = compute_rsi(closes, period=14)
                    if len(closes) >= 200:
                        sma200_val = to_positive_float(closes.tail(200).mean())
                        if sma200_val is not None:
                            sma200 = round(sma200_val, 2)

                above_200 = sma200 is not None and price >= sma200
                if rsi is not None and rsi <= 35:
                    tech_signal = "🟢 OVERSOLD ENTRY"
                elif rsi is not None and rsi >= 70:
                    tech_signal = "⚠️ OVERBOUGHT"
                elif sma200 is not None and price < sma200 and (rsi is None or rsi <= 48):
                    tech_signal = "🎯 BELOW 200-DMA PULLBACK"
                elif above_200 and rsi is not None and rsi <= 52:
                    tech_signal = "📈 UPTREND PULLBACK"
                elif above_200:
                    tech_signal = "✅ ABOVE 200-DMA"
                elif sma200 is not None:
                    tech_signal = "📉 BELOW 200-DMA"
        except Exception:
            pass

        sector_eval = compute_sector_aware_metrics(
            price=price,
            sec_key=sec_key,
            sec_profile=sec_profile,
            eps=eps,
            bvps=bvps,
            pb_ratio=pb_ratio,
            pe_val=pe_val,
            roe_pct=roe_pct,
            de_clean=de_clean,
            current_ratio=current_ratio,
            div_yield=div_yield,
            industry_blob=f"{sector} {industry}".lower(),
            rsi=rsi,
            sma200=sma200,
            low_52w=low_52w,
            high_52w=high_52w,
        )

        rss_entries = fetch_rss_entries(name, ticker)
        news_impact, news_headlines = analyze_news_impact(rss_entries)
        corp_actions = get_corporate_actions(stock, info, rss_entries)

        return {
            "ticker": clean_code,
            "name": name,
            "sector": sector,
            "sec_key": sec_key,
            "sector_label": sec_profile["label"],
            "primary_metric": sec_profile["primary_metric"],
            "sector_benchmark": sec_profile["sector_benchmark"],
            "ai_sector_guidance": sec_profile["ai_guidance"],
            "is_financial": is_financial,
            "price": round(price, 2),
            "ceiling": sector_eval["ceiling"],
            "consider_rate": sector_eval["consider_rate"],
            "daily_buy_price": sector_eval["daily_buy_price"],
            "bulk_buy_price": sector_eval["bulk_buy_price"],
            "consider_low": sector_eval["consider_low"],
            "consider_high": sector_eval["consider_high"],
            "gap_pct": sector_eval["gap_pct"],
            "action": sector_eval["action"],
            "confidence": sector_eval["confidence"],
            "mos": sector_eval["mos"],
            "req_mos": sector_eval["req_mos"],
            "pe": pe_val if pe_val is not None else "N/A",
            "roe": round(roe_pct, 1) if roe_pct is not None else "N/A",
            "pb": pb_ratio,
            "de": round(de_clean, 2) if (de_clean is not None and not is_financial) else "N/A",
            "div_yield": round(div_yield, 2),
            "ocf_cr": ocf_cr if ocf_cr is not None else "N/A",
            "fcf_cr": fcf_cr if fcf_cr is not None else "N/A",
            "rev_growth_pct": rev_growth_pct if rev_growth_pct is not None else "N/A",
            "low_52w": low_52w if low_52w is not None else "N/A",
            "high_52w": high_52w if high_52w is not None else "N/A",
            "basis": sector_eval["basis"],
            "defensive_pass": sector_eval["defensive_pass"],
            "defensive_badge": sector_eval["defensive_badge"],
            "rsi": rsi if rsi is not None else "N/A",
            "sma200": f"₹{sma200}" if sma200 is not None else "N/A",
            "tech_signal": tech_signal,
            "news_impact": news_impact,
            "headlines": news_headlines,
            "corp_actions": corp_actions,
        }
    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        return None


def format_stock_block(item: dict) -> str:
    icon = "🟢" if item["action"] == "BUY" else ("🟡" if item["action"] == "HOLD" else "🔴")
    metric_str = f"P/B: {item['pb']}x" if item["is_financial"] else f"D/E: {item['de']}"
    pe_str = f"{item['pe']}x" if item["pe"] != "N/A" else "N/A"
    roe_str = f"{item['roe']}%" if item["roe"] != "N/A" else "N/A"

    safe_ticker = html.escape(str(item["ticker"]))
    safe_sec = html.escape(str(item["sector_label"]))
    safe_defensive = html.escape(str(item["defensive_badge"]))
    safe_tech = html.escape(str(item["tech_signal"]))

    block = [
        f"{icon} <b>{safe_ticker}</b> [{safe_sec}] — Decision: <b>{item['action']}</b> | Confidence: <b>{item['confidence']}%</b>",
        f"   CMP: <b>₹{item['price']}</b> | Daily ({DAILY_TRANCHE_SHARES}): <b>₹{item['daily_buy_price']:.2f}</b> | Bulk-Buy: <b>₹{item['bulk_buy_price']:.2f}</b>",
        f"   Quality: <b>{safe_defensive}</b> | ROE: {roe_str} | P/E: <b>{pe_str}</b> | {metric_str} | Div: {item['div_yield']}%",
        f"   Tech: <b>{safe_tech}</b> (RSI: {item['rsi']} | 200-DMA: {item['sma200']})",
    ]
    for action in item["corp_actions"]:
        block.append(f"   <b>{html.escape(action)}</b>")
    for h in item["headlines"][:2]:
        block.append(f"   <i>{html.escape(h)}</i>")

    return "\n".join(block) + "\n"


# ==========================================
# 6. AI SECTOR-AWARE DISCOVERY & ADVISOR
# ==========================================
def fetch_live_nse_market_headlines() -> list[str]:
    feeds = [
        "https://news.google.com/rss/search?q=" + urllib.parse.quote("NSE stocks in news today brokerage buy India") + "&hl=en-IN&gl=IN&ceid=IN:en",
        "https://news.google.com/rss/search?q=" + urllib.parse.quote("undervalued high ROE low PE stocks NSE India") + "&hl=en-IN&gl=IN&ceid=IN:en",
    ]
    headlines = []
    seen = set()
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            for entry in getattr(feed, "entries", [])[:15]:
                title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
                lower_t = f" {title.lower()} "
                if any(psu_kw in lower_t for psu_kw in PSU_KEYWORDS):
                    continue
                if title and title not in seen:
                    seen.add(title)
                    headlines.append(title)
        except Exception as e:
            print(f"RSS feed error: {e}")
    return headlines[:25]


def discover_trending_private_stocks_with_ai(watchlist: list[str], max_picks: int = 6) -> list[dict]:
    existing_codes = {w.replace(".NS", "").upper() for w in watchlist}
    headlines = fetch_live_nse_market_headlines()

    fallback_candidates = [
        {"ticker": "INFY", "why_consider": "High ROCE, ~4% dividend yield, and strong enterprise AI/cloud FCF valued on P/E."},
        {"ticker": "KARURVYSYA", "why_consider": "Strong ROE and low Net NPA evaluated on P/B and book-value compounding."},
        {"ticker": "MUTHOOTFIN", "why_consider": "Gold-loan leader at low P/E backed by appreciating gold collateral."},
        {"ticker": "ICICIBANK", "why_consider": "Premier private bank evaluated on ROE-scaled P/B and low credit cost."},
        {"ticker": "BAJAJ-AUTO", "why_consider": "Debt-free cash generator evaluated on cyclical P/E, OPM, and EV/export mix."},
        {"ticker": "SUNPHARMA", "why_consider": "Specialty pharma cash moat evaluated on P/E and operating cash flow."},
    ]

    if not GEMINI_API_KEY:
        return [c for c in fallback_candidates if c["ticker"] not in existing_codes][:max_picks]

    prompt = f"""
You are a senior Indian equity research analyst specializing in private-sector NSE stocks (STRICTLY NO PSU / government-owned companies).
Inspect the live Indian market headlines below and pick {max_picks} high-conviction **private-sector NSE stock symbols** (exact NSE ticker without .NS) across diverse sectors (Banks, IT, Pharma, Auto, Consumer) that are trending or near pullback value.
Exclude all PSU stocks and exclude these already-watched tickers: {sorted(existing_codes)}.

Live Headlines:
{json.dumps(headlines, indent=2)}

Return ONLY a JSON array of objects with keys: "ticker" and "why_consider".
"""
    parsed = call_gemini_json(prompt, temperature=0.2)
    picks = []
    seen = set(existing_codes) | PSU_BLOCKLIST_TICKERS

    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("ticker", "")).replace(".NS", "").strip().upper()
            if not sym or sym in seen or not sym.replace("-", "").isalnum():
                continue
            seen.add(sym)
            picks.append({
                "ticker": sym,
                "why_consider": str(item.get("why_consider", "Strong private-sector fundamentals & cash flow.")).strip(),
            })
            if len(picks) >= max_picks:
                break

    for fb in fallback_candidates:
        if len(picks) >= max_picks:
            break
        if fb["ticker"] not in seen:
            seen.add(fb["ticker"])
            picks.append(fb)

    return picks


def ai_deep_analyze_stock(metrics: dict, catalyst_note: str) -> dict:
    fallback = {
        "consider_rate": metrics["consider_rate"],
        "daily_buy_price": metrics["daily_buy_price"],
        "bulk_buy_price": metrics["bulk_buy_price"],
        "action": metrics["action"],
        "confidence": metrics["confidence"],
        "why_consider": catalyst_note,
        "cash_flow_lever": f"OCF ₹{metrics['ocf_cr']} Cr | FCF ₹{metrics['fcf_cr']} Cr; focus on sector margin & cash conversion.",
        "ceo_view": "Proven private-sector execution; monitor quarterly ROE & capital allocation.",
    }

    if not GEMINI_API_KEY:
        return fallback

    prompt = f"""
You are a sector-specialized Indian equity analyst evaluating a private-sector NSE stock for **long-term wealth creation**.
Sector: {metrics['sector_label']} | Primary Metric: {metrics['primary_metric']} | Sector Benchmark: {metrics['sector_benchmark']}
Sector Valuation Rule: {metrics['ai_sector_guidance']}

Do NOT blindly defend an expensive stock, and do NOT judge a Bank by IT P/E or IT by Book Value.
Return:
1) "consider_rate": Realistic INR consider rate suited to {metrics['sector_label']} ({metrics['primary_metric']}), bounded below 52W High.
2) "action": STRICTLY one of three exact words: "BUY", "HOLD", or "NOT NOW".
3) "confidence": Integer 0 to 100.
4) "why_consider": 1–2 crisp sentences on why this stock fits its sector and creates long-term wealth.
5) "cash_flow_lever": 1 sentence on cash flow (OCF/FCF) and how the business can improve cash generation/margins.
6) "ceo_view": 1 sentence on CEO / promoter leadership strength.

Stock Metrics:
{json.dumps(metrics, indent=2)}
Catalyst Context: {catalyst_note}

Return ONLY valid JSON with keys: "consider_rate", "action", "confidence", "why_consider", "cash_flow_lever", "ceo_view".
"""
    parsed = call_gemini_json(prompt, temperature=0.15)
    if isinstance(parsed, dict):
        ai_rate = to_positive_float(parsed.get("consider_rate"))
        if ai_rate:
            low_cap = (metrics["low_52w"] * 0.90) if is_valid_num(metrics["low_52w"]) else (ai_rate * 0.8)
            high_cap = (metrics["high_52w"] * 0.96) if is_valid_num(metrics["high_52w"]) else metrics["ceiling"]
            safe_rate = round(min(max(ai_rate, low_cap), max(high_cap, low_cap)), 2)
        else:
            safe_rate = metrics["consider_rate"]

        daily_px, bulk_px = compute_dual_buy_triggers(
            curr=metrics["price"],
            anchor_rate=safe_rate,
            low_52w=metrics.get("low_52w"),
            high_52w=metrics.get("high_52w"),
            is_commodity_or_fx=False,
        )

        norm_act = normalize_action(parsed.get("action") or metrics["action"])
        if metrics["price"] > daily_px * 1.12 and norm_act == "BUY":
            norm_act = "NOT NOW"

        raw_conf = parsed.get("confidence")
        conf_val = int(float(raw_conf)) if is_valid_num(raw_conf) else metrics["confidence"]
        conf_val = max(40, min(96, conf_val))

        return {
            "consider_rate": safe_rate,
            "daily_buy_price": daily_px,
            "bulk_buy_price": bulk_px,
            "action": norm_act,
            "confidence": conf_val,
            "why_consider": str(parsed.get("why_consider") or fallback["why_consider"]).strip(),
            "cash_flow_lever": str(parsed.get("cash_flow_lever") or fallback["cash_flow_lever"]).strip(),
            "ceo_view": str(parsed.get("ceo_view") or fallback["ceo_view"]).strip(),
        }

    return fallback


def build_ai_stock_advisor_section(watchlist: list[str]) -> tuple[list[str], list[dict]]:
    candidates = discover_trending_private_stocks_with_ai(watchlist, max_picks=6)
    lines = ["<b>🤖 AI SECTOR-AWARE STOCK DECISIONS (BUY / HOLD / NOT NOW)</b>"]
    buy_now_picks = []
    evaluated = 0

    for cand in candidates:
        sym = f"{cand['ticker']}.NS"
        metrics = analyze_stock(sym)
        if not metrics:
            continue

        ai = ai_deep_analyze_stock(metrics, cand["why_consider"])
        evaluated += 1
        daily_px = ai["daily_buy_price"]
        bulk_px = ai["bulk_buy_price"]
        gap_pct = round(((metrics["price"] - daily_px) / daily_px) * 100.0, 1) if daily_px > 0 else 0.0
        icon = "🟢" if ai["action"] == "BUY" else ("🟡" if ai["action"] == "HOLD" else "🔴")
        sec_metric_val = f"P/B: {metrics['pb']}x" if metrics["is_financial"] else f"P/E: {metrics['pe']}x"

        if ai["action"] == "BUY":
            buy_now_picks.append({
                "ticker": metrics["ticker"],
                "price": metrics["price"],
                "daily_buy_price": daily_px,
                "bulk_buy_price": bulk_px,
                "confidence": ai["confidence"],
            })

        lines.append(
            f"{icon} <b>{html.escape(metrics['ticker'])}</b> [{html.escape(metrics['sector_label'])}] — "
            f"Decision: <b>{ai['action']}</b> | Confidence: <b>{ai['confidence']}%</b>\n"
            f"   CMP: <b>₹{metrics['price']:.2f}</b> | Daily ({DAILY_TRANCHE_SHARES}): <b>₹{daily_px:.2f}</b> | "
            f"Bulk-Buy: <b>₹{bulk_px:.2f}</b> ({gap_pct:+.1f}%) | {sec_metric_val} | ROE: {metrics['roe']}%\n"
            f"   <i>Why Consider: {html.escape(ai['why_consider'])}</i>\n"
            f"   <i>Cash Flow &amp; Ops: {html.escape(ai['cash_flow_lever'])}</i>\n"
            f"   <i>CEO / Leadership: {html.escape(ai['ceo_view'])}</i>"
        )
        time.sleep(0.35)

    if evaluated == 0:
        lines.append("<i>Unable to fetch live candidates in this cycle.</i>")

    return lines, buy_now_picks


# ==========================================
# 7. TELEGRAM DELIVERY & COMMAND HANDLER
# ==========================================
def send_telegram_message(text: str, dry_run: bool = False) -> None:
    if dry_run or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    chunks = []
    current_chunk = ""

    for block in text.split("\n\n"):
        if len(current_chunk) + len(block) + 2 > 4000:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = block + "\n\n"
        else:
            current_chunk += block + "\n\n"
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    for idx, chunk in enumerate(chunks):
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk[:4090],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        response = requests.post(url, json=payload, timeout=15)
        if not response.ok:
            print(f"Telegram API Error ({response.status_code}): {response.text}")
        response.raise_for_status()
        if idx < len(chunks) - 1:
            time.sleep(0.5)


def process_telegram_commands() -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    force_scan = False
    try:
        resp = requests.get(url, params={"timeout": 5}, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("ok"):
            return False

        updates = payload.get("result", [])
        if not updates:
            return False

        highest_update_id = updates[-1]["update_id"]
        watchlist = load_watchlist()

        for upd in updates:
            msg = upd.get("message") or {}
            chat_id = str(msg.get("chat", {}).get("id", ""))
            text = (msg.get("text") or "").strip()

            if chat_id != str(TELEGRAM_CHAT_ID) or not text.startswith("/"):
                continue

            parts = text.split()
            cmd = parts[0].split("@")[0].lower()
            arg = parts[1].upper().replace(".NS", "") if len(parts) > 1 else ""

            if cmd == "/check" and arg:
                send_telegram_message(f"🔍 Running sector-aware analysis on <b>{html.escape(arg)}</b>...")
                result = analyze_stock(f"{arg}.NS")
                if result:
                    ai = ai_deep_analyze_stock(result, f"Manual /check valuation & wealth inquiry for {arg}")
                    card = (
                        format_stock_block(result)
                        + f"   🤖 <b>AI Decision: {ai['action']} ({ai['confidence']}% Conf) | Daily: ₹{ai['daily_buy_price']:.2f} | Bulk: ₹{ai['bulk_buy_price']:.2f}</b>\n"
                        + f"   💡 <b>Why Consider:</b> {html.escape(ai['why_consider'])}\n"
                        + f"   💧 <b>Cash Flow:</b> {html.escape(ai['cash_flow_lever'])}\n"
                        + f"   👔 <b>CEO/Mgmt:</b> {html.escape(ai['ceo_view'])}"
                    )
                    send_telegram_message(card)
                else:
                    send_telegram_message(f"⚠️ Could not retrieve valid fundamentals for <b>{html.escape(arg)}</b> (or PSU excluded).")

            elif cmd == "/macro":
                macro_blocks, _ = build_macro_report()
                send_telegram_message("\n".join(macro_blocks))

            elif cmd == "/aitrend":
                send_telegram_message("🤖 Scanning private NSE sectors & computing BUY / HOLD / NOT NOW decisions...")
                trend_lines, _ = build_ai_stock_advisor_section(watchlist)
                send_telegram_message("\n".join(trend_lines))

            elif cmd == "/list":
                symbols = [t.replace(".NS", "") for t in watchlist]
                send_telegram_message(f"📋 <b>Active Watchlist ({len(symbols)}/{MAX_PORTFOLIO_STOCKS} target cap):</b>\n<code>{', '.join(symbols)}</code>")

            elif cmd == "/add" and arg:
                ns_symbol = f"{arg}.NS"
                if ns_symbol in watchlist:
                    send_telegram_message(f"ℹ️ <b>{html.escape(arg)}</b> is already in <code>watchlist.txt</code>.")
                else:
                    test_data = analyze_stock(ns_symbol)
                    if not test_data:
                        send_telegram_message(f"❌ Invalid or PSU-excluded NSE ticker: <b>{html.escape(arg)}</b>")
                    else:
                        add_to_watchlist(arg)
                        watchlist.append(ns_symbol)
                        send_telegram_message(
                            f"✅ Added <b>{html.escape(arg)}</b> to <code>watchlist.txt</code>.\n\n"
                            + format_stock_block(test_data)
                        )

            elif cmd == "/remove" and arg:
                ns_symbol = f"{arg}.NS"
                if ns_symbol not in watchlist:
                    send_telegram_message(f"ℹ️ <b>{html.escape(arg)}</b> was not found in <code>watchlist.txt</code>.")
                elif len(watchlist) <= 1:
                    send_telegram_message("⚠️ Cannot remove the last remaining ticker from <code>watchlist.txt</code>.")
                else:
                    remove_from_watchlist(arg)
                    watchlist = [t for t in watchlist if t != ns_symbol]
                    send_telegram_message(f"🗑️ Removed <b>{html.escape(arg)}</b> from <code>watchlist.txt</code>.")

            elif cmd == "/scan":
                force_scan = True
                send_telegram_message("🚀 Running full Watchlist + Sector-Aware AI scan now...")

            elif cmd in ("/start", "/help"):
                help_text = (
                    "<b>🤖 NSE Sector-Aware Wealth Advisor Commands</b>\n"
                    "• <code>/check SYMBOL</code> — Sector metric, Daily/Bulk triggers, Cash Flow &amp; CEO view\n"
                    "• <code>/aitrend</code> — Discover private NSE stocks with BUY/HOLD/NOT NOW decisions\n"
                    "• <code>/macro</code> — Live Gold, Silver &amp; USD/INR BUY/HOLD/NOT NOW signals\n"
                    "• <code>/scan</code> — Run full Watchlist + AI Advisor scan immediately\n"
                    "• <code>/list</code> — View all symbols in watchlist.txt\n"
                    "• <code>/add SYMBOL</code> — Add NSE ticker to watchlist\n"
                    "• <code>/remove SYMBOL</code> — Remove NSE ticker from watchlist"
                )
                send_telegram_message(help_text)

        requests.get(url, params={"offset": highest_update_id + 1}, timeout=10)
    except Exception as e:
        print(f"Telegram command polling error: {e}")

    return force_scan


# ==========================================
# 8. MAIN ENTRY POINT
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="NSE Sector-Aware Defensive & AI Stock Advisor Agent")
    parser.add_argument("--commands-only", action="store_true", help="Only poll and reply to Telegram commands")
    parser.add_argument("--dry-run", action="store_true", help="Print output locally without sending Telegram messages")
    args = parser.parse_args()

    force_scan = False if args.dry_run else process_telegram_commands()
    if args.commands_only:
        return

    watchlist = load_watchlist()
    results = []
    for ticker in watchlist:
        data = analyze_stock(ticker)
        if data:
            results.append(data)
        time.sleep(0.3)

    macro_blocks, macro_buy_triggers = build_macro_report()
    ai_advisor_lines, ai_buy_picks = build_ai_stock_advisor_section(watchlist)

    watchlist_buys = [r for r in results if r["action"] == "BUY"]
    watchlist_holds = [r for r in results if r["action"] == "HOLD"]
    corp_action_stocks = [r for r in results if r["corp_actions"]]

    combined_buys = []
    seen_buy_tickers = set()
    for r in sorted(watchlist_buys, key=lambda x: x["confidence"], reverse=True):
        if r["ticker"] not in seen_buy_tickers:
            seen_buy_tickers.add(r["ticker"])
            combined_buys.append((r["ticker"], r["price"], r["daily_buy_price"], r["bulk_buy_price"], r["confidence"], "Watchlist"))
    for p in sorted(ai_buy_picks, key=lambda x: x["confidence"], reverse=True):
        if p["ticker"] not in seen_buy_tickers:
            seen_buy_tickers.add(p["ticker"])
            combined_buys.append((p["ticker"], p["price"], p["daily_buy_price"], p["bulk_buy_price"], p["confidence"], "AI Discovery"))

    top_buys_today = combined_buys[:MAX_NEW_BUYS_PER_CYCLE]

    if not watchlist_buys and not corp_action_stocks and not macro_buy_triggers and not ai_buy_picks and not force_scan and not args.dry_run:
        print(
            f"No BUY signals or Corporate Actions found ({len(results)}/{len(watchlist)} scanned). "
            "Suppressing Telegram alert."
        )
        return

    allocation_lines = [
        "📌 <b>PORTFOLIO SIZING &amp; BUY CAPACITY ADVICE</b>",
        f"• <b>Target Core Portfolio Size:</b> {MAX_PORTFOLIO_STOCKS} private-sector stocks max (8%–10% per stock; keep 20%–25% in Cash/Gold BeES).",
        f"• <b>Actionable BUY Count Right Now:</b> <b>{len(combined_buys)} stock(s) in BUY zone</b> (Recommended to deploy in top <b>{len(top_buys_today)}</b> below):",
    ]
    if top_buys_today:
        for sym, cmp_px, daily_px, bulk_px, conf, src in top_buys_today:
            allocation_lines.append(
                f"  🟢 <b>{html.escape(sym)}</b> ({src}) — <b>BUY</b> | Confidence: <b>{conf}%</b> | "
                f"CMP: ₹{cmp_px:.2f} (Daily: ₹{daily_px:.2f} | Bulk: ₹{bulk_px:.2f})"
            )
    else:
        allocation_lines.append("  🔴 <b>0 Stocks in BUY zone right now</b> — Hold cash/Gold BeES and wait for pullbacks.")

    actionable_watchlist = [
        r for r in results if r["action"] in ("BUY", "HOLD") or r["corp_actions"]
    ]
    actionable_watchlist.sort(key=lambda x: (x["action"] == "BUY", x["confidence"]), reverse=True)

    msg1_lines = [
        "<b>🛡️ NSE Sector-Aware Wealth &amp; Macro Report — Part 1/2</b>",
        f"🔔 <b>Summary:</b> {len(watchlist_buys)} Watchlist BUY | {len(watchlist_holds)} HOLD | "
        f"{len(ai_buy_picks)} AI BUY | Macro BUY: {', '.join(macro_buy_triggers) if macro_buy_triggers else 'None'}\n",
        "\n".join(allocation_lines) + "\n",
        "\n".join(macro_blocks) + "\n",
        "<b>2️⃣ 📋 WATCHLIST DECISIONS (BUY / HOLD / NOT NOW)</b>\n",
    ]

    if actionable_watchlist:
        for item in actionable_watchlist:
            msg1_lines.append(format_stock_block(item))
    else:
        msg1_lines.append("<i>All watchlist stocks are currently marked NOT NOW (above Daily Accumulate price).</i>\n")

    send_telegram_message("\n".join(msg1_lines), dry_run=args.dry_run)

    time.sleep(0.5)
    msg2_lines = [
        "<b>🤖 AI Sector-Aware Stock Decisions &amp; Wealth Analysis — Part 2/2</b>\n",
        "\n".join(ai_advisor_lines),
    ]
    send_telegram_message("\n".join(msg2_lines), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
