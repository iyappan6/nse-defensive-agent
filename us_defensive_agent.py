import os
import html
import json
import math
import time
import argparse
import urllib.parse
from pathlib import Path
from datetime import datetime, timezone
import requests
import feedparser
import yfinance as yf

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

DAILY_TRANCHE_LABEL = "2–3 shares/day"
NEAR_52W_LOW_PCT = 3.0  # Highlights US stocks within +3.0% of their 52-week low
EARNINGS_BLACKOUT_DAYS = 14

US_SECTOR_PROFILES = {
    "SEMIS_AI": {
        "label": "Semiconductors & AI Hardware",
        "primary_metric": "P/E + FCF Margin + Rev Growth",
        "sector_benchmark": "26x–35x P/E",
        "fair_pe_cap": 30.0,
        "ai_guidance": (
            "Evaluate on Forward/Trailing P/E relative to AI data-center revenue growth, gross margin durability, "
            "and Free Cash Flow generation. Ignore P/B."
        ),
    },
    "TECH_SOFTWARE": {
        "label": "Enterprise Software & Hardware",
        "primary_metric": "P/E + FCF Yield",
        "sector_benchmark": "20x–28x P/E",
        "fair_pe_cap": 25.0,
        "ai_guidance": (
            "Evaluate on P/E, Free Cash Flow conversion, enterprise backlog/ARR growth, and share buyback/dividend discipline."
        ),
    },
    "FINANCIALS": {
        "label": "US Banks & Financials",
        "primary_metric": "P/B + ROE + Div Yield",
        "sector_benchmark": "1.6x–2.2x P/B | 14x P/E",
        "fair_pe_cap": 15.0,
        "ai_guidance": (
            "Evaluate on Price-to-Book (P/B), ROE (>=13%), net interest income resilience, and dividend safety. "
            "Do NOT penalize banks for Debt-to-Equity."
        ),
    },
    "HEALTHCARE": {
        "label": "US Healthcare & Biotech",
        "primary_metric": "P/E + OCF + Pipeline",
        "sector_benchmark": "20x–26x P/E",
        "fair_pe_cap": 24.0,
        "ai_guidance": (
            "Evaluate on P/E, Operating Cash Flow, patent/pipeline durability, and dividend growth consistency."
        ),
    },
    "CONSUMER_DEFENSIVE": {
        "label": "US Consumer & Staples",
        "primary_metric": "P/E + ROIC + Div Safety",
        "sector_benchmark": "22x–28x P/E",
        "fair_pe_cap": 25.0,
        "ai_guidance": (
            "Evaluate on pricing power, ROIC (>18%), Free Cash Flow payout ratio (<70%), and P/E discount vs 5-year range."
        ),
    },
    "INDUSTRIALS_ENERGY": {
        "label": "US Industrials, Energy & Infrastructure",
        "primary_metric": "P/E + D/E + FCF",
        "sector_benchmark": "16x–23x P/E",
        "fair_pe_cap": 21.0,
        "ai_guidance": (
            "Evaluate on Free Cash Flow yield, Debt-to-Equity (<=1.2x), backlog/capex discipline, and cyclical P/E."
        ),
    },
    "ETF": {
        "label": "US Dividend / Index ETF",
        "primary_metric": "Yield + 200-DMA + Expense Ratio",
        "sector_benchmark": "S&P 500 / Dividend Yield",
        "fair_pe_cap": 22.0,
        "ai_guidance": (
            "Evaluate on 30-day SEC/trailing dividend yield, distance from 200-DMA, and 52-week range positioning."
        ),
    },
}

BEARISH_KEYWORDS = {
    "fraud": 4, "sec probe": 4, "subpoena": 3, "antitrust": 2, "downgrade": 2,
    "lawsuit": 2, "guidance cut": 3, "misses": 2, "slump": 2, "plunge": 2,
    "layoffs": 1, "tariff": 2, "export ban": 3, "recall": 2, "weakness": 2
}

BULLISH_KEYWORDS = {
    "buyback": 3, "upgrade": 3, "beats": 2, "raises guidance": 3, "record revenue": 3,
    "dividend hike": 3, "ai demand": 2, "contract win": 3, "surge": 2, "rally": 2,
    "free cash flow": 2, "approval": 2, "expansion": 2
}


# ==========================================
# 1. NUMERIC, HTML & DUAL-TRIGGER HELPERS
# ==========================================
def escape_html(text) -> str:
    return html.escape(str(text), quote=False)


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


def normalize_action(raw_action: str) -> str:
    txt = str(raw_action or "").upper().strip()
    if "BUY" in txt and "NOT" not in txt and "AVOID" not in txt:
        return "BUY"
    if "HOLD" in txt or "ACCUMULATE" in txt or "STAGGERED" in txt:
        return "HOLD"
    return "NOT NOW"


def classify_us_sector(ticker: str, sector: str, industry: str, quote_type: str = "") -> tuple[str, dict]:
    t_up = ticker.upper()
    blob = f"{sector} {industry}".lower()
    if quote_type.upper() == "ETF" or t_up in {"SPY", "QQQ", "SCHD", "VIG", "VOO", "VTI", "SGOV", "XLV", "XLE"}:
        key = "ETF"
    elif any(k in blob for k in ("semiconductor", "chip", "hardware")) or t_up in {"AMD", "NVDA", "AVGO", "QCOM", "INTC", "MU", "MRVL"}:
        key = "SEMIS_AI"
    elif any(k in blob for k in ("software", "information technology", "cloud", "computer", "internet")) or t_up in {"DELL", "MSFT", "GOOGL", "AAPL", "ORCL", "CRM"}:
        key = "TECH_SOFTWARE"
    elif any(k in blob for k in ("bank", "financial", "insurance", "capital markets", "credit")):
        key = "FINANCIALS"
    elif any(k in blob for k in ("health", "pharma", "biotech", "medical")):
        key = "HEALTHCARE"
    elif any(k in blob for k in ("consumer", "retail", "beverage", "food", "household", "apparel")):
        key = "CONSUMER_DEFENSIVE"
    else:
        key = "INDUSTRIALS_ENERGY"
    return key, US_SECTOR_PROFILES[key]


def compute_dual_buy_triggers(
    curr: float,
    anchor_rate: float,
    low_52w: float | None = None,
    high_52w: float | None = None,
    is_macro_etf: bool = False,
) -> tuple[float, float]:
    """
    Returns (daily_buy_price, bulk_buy_price) with strict ordering:
    0 < bulk_buy_price < daily_buy_price.
    """
    base_daily = max(0.01, min(curr * 0.99 if curr > 0 else anchor_rate, anchor_rate))
    if low_52w is not None and is_valid_num(low_52w) and float(low_52w) > 0:
        low_f = float(low_52w)
        if is_macro_etf:
            raw_bulk = min(base_daily * 0.94, max(low_f * 1.01, base_daily * 0.92))
        else:
            raw_bulk = min(base_daily * 0.86, max(low_f * 0.98, base_daily * 0.84))
    else:
        raw_bulk = base_daily * (0.93 if is_macro_etf else 0.85)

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
# 2. US WATCHLIST MANAGEMENT (us_watchlist.txt)
# ==========================================
def get_watchlist_path(filename: str = "us_watchlist.txt") -> Path:
    return Path(__file__).resolve().parent / filename


def load_watchlist(filename: str = "us_watchlist.txt") -> list[str]:
    path = get_watchlist_path(filename)
    if not path.exists():
        # Bootstrap sensible default US watchlist if missing
        path.write_text("AMD\nDELL\nMSFT\nGOOGL\nJPM\nSCHD\n", encoding="utf-8")

    tickers = []
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip().upper()
            if not line:
                continue
            if line not in seen:
                seen.add(line)
                tickers.append(line)
    return tickers


def add_to_watchlist(symbol: str, filename: str = "us_watchlist.txt") -> None:
    path = get_watchlist_path(filename)
    clean_sym = symbol.strip().upper()
    existing_text = path.read_text(encoding="utf-8") if path.exists() else ""
    prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{prefix}{clean_sym}\n")


def remove_from_watchlist(symbol: str, filename: str = "us_watchlist.txt") -> None:
    path = get_watchlist_path(filename)
    if not path.exists():
        return
    target = symbol.strip().upper()
    new_lines = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            code_part = raw_line.split("#", 1)[0].strip().upper()
            if code_part == target:
                continue
            new_lines.append(raw_line.rstrip("\n"))
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


# ==========================================
# 3. US MACRO REGIME (^GSPC, ^VIX, ^TNX, QQQ, SCHD)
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


def build_us_macro_report() -> tuple[list[str], float, list[str]]:
    """
    Evaluates S&P 500 (^GSPC), VIX (^VIX), 10Y Treasury Yield (^TNX), and core ETFs (SPY, QQQ, SCHD)
    with BUY / HOLD / NOT NOW decisions, Confidence %, and Daily vs. Bulk triggers.
    Returns (formatted_lines, mos_buffer_addon, macro_buy_triggers).
    """
    lines = ["<b>1️⃣ 🇺🇸 US MACRO REGIME &amp; CORE ETF DECISIONS (BUY / HOLD / NOT NOW)</b>"]
    mos_addon = 0.0
    buy_triggers = []

    try:
        vix_hist = yf.Ticker("^VIX").history(period="1mo")["Close"].dropna()
        tnx_hist = yf.Ticker("^TNX").history(period="1mo")["Close"].dropna()
        vix_val = round(float(vix_hist.iloc[-1]), 2) if not vix_hist.empty else 18.0
        tnx_val = round(float(tnx_hist.iloc[-1]), 2) if not tnx_hist.empty else 4.5

        if vix_val >= 25.0:
            mos_addon += 5.0
            vol_note = "⚠️ Elevated Fear (VIX >= 25 — extra +5% MoS buffer)"
        elif vix_val >= 20.0:
            mos_addon += 2.5
            vol_note = "⚡ Moderate Volatility (VIX 20–25 — +2.5% MoS buffer)"
        else:
            vol_note = "✅ Calm Volatility Regime"

        rate_note = "⚠️ High Yield Pressure (>= 4.8%)" if tnx_val >= 4.8 else "✅ Balanced Yield Backdrop"
        lines.append(
            f"• <b>VIX Fear Gauge:</b> {vix_val} ({escape_html(vol_note)})\n"
            f"• <b>10Y Treasury Yield:</b> {tnx_val}% ({escape_html(rate_note)})"
        )
    except Exception as e:
        lines.append(f"• <b>Macro Volatility/Rates:</b> Unavailable ({escape_html(str(e))})")

    etf_specs = [
        ("SPY", "S&P 500 ETF (SPY)"),
        ("QQQ", "Nasdaq-100 ETF (QQQ)"),
        ("SCHD", "US Dividend Equity ETF (SCHD)"),
    ]
    for sym, label in etf_specs:
        try:
            hist = yf.Ticker(sym).history(period="1y")
            closes = hist["Close"].dropna()
            if len(closes) < 50:
                continue
            curr = float(closes.iloc[-1])
            prev = float(closes.iloc[-2])
            chg_pct = ((curr - prev) / prev) * 100.0
            sma20 = float(closes.tail(20).mean())
            sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else float(closes.mean())
            low_52w = float(closes.min())
            high_52w = float(closes.max())
            rsi = compute_rsi(closes)

            anchor = min(curr, max(low_52w * 1.02, sma20 * 0.97, sma200 * 0.98))
            daily_px, bulk_px = compute_dual_buy_triggers(curr, anchor, low_52w, high_52w, is_macro_etf=True)
            gap_pct = ((curr - daily_px) / daily_px) * 100.0

            if rsi is not None and rsi >= 70:
                action, conf = "NOT NOW", 80
            elif curr <= bulk_px:
                action, conf = "BUY", 86
            elif curr <= daily_px or (rsi is not None and rsi <= 38):
                action, conf = "BUY", 80
            elif gap_pct <= 6.0:
                action, conf = "HOLD", 68
            else:
                action, conf = "NOT NOW", 72

            if action == "BUY":
                buy_triggers.append(sym)

            icon = "🟢" if action == "BUY" else ("🟡" if action == "HOLD" else "🔴")
            lines.append(
                f"{icon} <b>{escape_html(label)}:</b> ${curr:,.2f} ({chg_pct:+.2f}%) | RSI: {rsi}\n"
                f"   Decision: <b>{action}</b> | Confidence: <b>{conf}%</b> | "
                f"Daily ({DAILY_TRANCHE_LABEL}): <b>${daily_px:,.2f}</b> | Bulk-Buy: <b>${bulk_px:,.2f}</b> (52W Low: ${low_52w:,.2f})"
            )
        except Exception as e:
            lines.append(f"• <b>{escape_html(label)}:</b> Error ({escape_html(str(e))})")

    return lines, mos_addon, buy_triggers


# ==========================================
# 4. NEWS SENTIMENT & EARNINGS BLACKOUT CHECK
# ==========================================
def fetch_us_rss_entries(company_name: str, ticker: str) -> list:
    query = urllib.parse.quote(f"{company_name or ticker} {ticker} stock news")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    try:
        feed = feedparser.parse(rss_url)
        return feed.entries[:5]
    except Exception:
        return []


def analyze_news_impact(entries: list) -> tuple[str, list[str]]:
    if not entries:
        return "⚪ NO RECENT NEWS", []

    bull_score, bear_score = 0, 0
    headlines = []
    for entry in entries[:3]:
        title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
        lower_t = title.lower()
        b = sum(BULLISH_KEYWORDS[k] for k in BULLISH_KEYWORDS if k in lower_t)
        s = sum(BEARISH_KEYWORDS[k] for k in BEARISH_KEYWORDS if k in lower_t)
        bull_score += b
        bear_score += s
        tag = "📈" if b > s else ("📉" if s > b else "•")
        headlines.append(f"{tag} {title}")

    net = bull_score - bear_score
    if net >= 3:
        impact = "📈 BULLISH IMPACT"
    elif net <= -3:
        impact = "📉 BEARISH IMPACT"
    elif bear_score >= 2:
        impact = "⚠️ CAUTIOUS"
    elif bull_score >= 1:
        impact = "✅ POSITIVE"
    else:
        impact = "⚖️ NEUTRAL"
    return impact, headlines


def check_earnings_blackout(stock: yf.Ticker) -> str | None:
    try:
        cal = stock.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if dates:
                next_dt = dates[0]
                if hasattr(next_dt, "date"):
                    next_dt = next_dt.date()
                days_away = (next_dt - datetime.now(timezone.utc).date()).days
                if 0 <= days_away <= EARNINGS_BLACKOUT_DAYS:
                    return f"⚠️ Earnings in {days_away}d ({next_dt}) — Avoid bulk entry pre-earnings"
    except Exception:
        pass
    return None


# ==========================================
# 5. US SECTOR-AWARE EQUITY VALUATION & 52W LOW DETECTOR
# ==========================================
def analyze_us_stock(ticker: str, mos_addon: float = 0.0) -> dict | None:
    clean_sym = ticker.strip().upper()
    try:
        stock = yf.Ticker(clean_sym)
        info = stock.info or {}

        price = to_positive_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("navPrice"))
        if price is None:
            return None

        bvps = to_positive_float(info.get("bookValue"))
        eps_raw = info.get("trailingEps")
        fwd_eps_raw = info.get("forwardEps")
        roe_raw = info.get("returnOnEquity")
        de_raw = info.get("debtToEquity")
        ocf_raw = info.get("operatingCashflow")
        fcf_raw = info.get("freeCashflow")
        rev_growth_raw = info.get("revenueGrowth")
        sector = info.get("sector") or ""
        industry = info.get("industry") or ""
        quote_type = info.get("quoteType") or ""
        name = info.get("shortName") or clean_sym
        div_yield_raw = info.get("dividendYield")

        div_yield = (float(div_yield_raw) * 100.0) if (is_valid_num(div_yield_raw) and float(div_yield_raw) >= 0) else 0.0
        eps = float(eps_raw) if is_valid_num(eps_raw) else None
        fwd_eps = float(fwd_eps_raw) if is_valid_num(fwd_eps_raw) else None
        roe_pct = (float(roe_raw) * 100.0) if is_valid_num(roe_raw) else None
        de_clean = (float(de_raw) / 100.0) if (is_valid_num(de_raw) and float(de_raw) >= 0) else None
        ocf_m = round(float(ocf_raw) / 1e6, 1) if is_valid_num(ocf_raw) else None
        fcf_m = round(float(fcf_raw) / 1e6, 1) if is_valid_num(fcf_raw) else None
        rev_growth_pct = round(float(rev_growth_raw) * 100.0, 1) if is_valid_num(rev_growth_raw) else None
        pb_ratio = round(price / bvps, 2) if bvps else None

        sec_key, sec_profile = classify_us_sector(clean_sym, sector, industry, quote_type)
        is_financial = sec_key == "FINANCIALS"
        is_etf = sec_key == "ETF"

        raw_pe = info.get("trailingPE")
        if is_valid_num(raw_pe) and float(raw_pe) > 0:
            pe_val = round(float(raw_pe), 1)
        elif eps is not None and eps > 0:
            pe_val = round(price / eps, 1)
        else:
            pe_val = None

        fwd_pe_raw = info.get("forwardPE")
        fwd_pe = round(float(fwd_pe_raw), 1) if (is_valid_num(fwd_pe_raw) and float(fwd_pe_raw) > 0) else None

        rsi, sma200, low_52w, high_52w = None, None, None, None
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

        fail_reasons = []
        fair_pe_cap = float(sec_profile["fair_pe_cap"])

        if is_etf:
            ceiling = (sma200 * 1.05) if sma200 else (price * 1.02)
            req_mos = 8.0 + mos_addon
        elif is_financial:
            pb_mult = 2.1 if (roe_pct and roe_pct >= 15.0) else (1.7 if (roe_pct and roe_pct >= 13.0) else 1.25)
            ceiling = (pb_mult * bvps) if bvps else (price * 0.95)
            req_mos = 15.0 + mos_addon
            if roe_pct is None or roe_pct < 12.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 12%" if roe_pct is not None else "No ROE")
        elif sec_key in ("SEMIS_AI", "TECH_SOFTWARE"):
            basis_eps = fwd_eps if (fwd_eps and fwd_eps > 0) else eps
            if basis_eps and basis_eps > 0:
                ceiling = fair_pe_cap * basis_eps
            else:
                ceiling = (sma200 * 0.95) if sma200 else (price * 0.85)
                fail_reasons.append("Negative EPS")
            req_mos = 15.0 + mos_addon
            active_pe = fwd_pe or pe_val
            if active_pe is not None and active_pe > (fair_pe_cap + 12.0):
                fail_reasons.append(f"P/E {active_pe}x > {int(fair_pe_cap + 12)}x")
            if roe_pct is not None and roe_pct < 14.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 14%")
        else:
            basis_eps = fwd_eps if (fwd_eps and fwd_eps > 0) else eps
            if basis_eps and basis_eps > 0 and bvps:
                graham_val = math.sqrt(22.5 * basis_eps * bvps)
                sector_val = fair_pe_cap * basis_eps * 0.85
                ceiling = (0.45 * graham_val) + (0.55 * sector_val)
            elif basis_eps and basis_eps > 0:
                ceiling = fair_pe_cap * basis_eps * 0.85
            else:
                ceiling = (0.9 * bvps) if bvps else (price * 0.80)
                fail_reasons.append("Negative EPS")
            req_mos = 18.0 + mos_addon
            if de_clean is not None and de_clean > 1.35:
                fail_reasons.append(f"D/E {de_clean:.2f} > 1.35")
            if roe_pct is not None and roe_pct < 12.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 12%")

        defensive_pass = len(fail_reasons) == 0
        fund_consider = max(0.01, ceiling * max(0.05, 1.0 - (req_mos / 100.0)))

        tech_anchors = []
        if sma200 is not None and sma200 > 0:
            tech_anchors.append(sma200 * 0.97)
        if low_52w is not None and high_52w is not None and high_52w > low_52w:
            tech_anchors.append(low_52w + 0.25 * (high_52w - low_52w))

        raw_consider = ((0.65 * fund_consider) + (0.35 * (sum(tech_anchors) / len(tech_anchors)))) if tech_anchors else fund_consider
        if high_52w is not None and high_52w > 0:
            raw_consider = min(raw_consider, high_52w * 0.94)

        exact_consider = round(max(raw_consider, 0.01), 2)
        daily_buy_px, bulk_buy_px = compute_dual_buy_triggers(
            curr=price,
            anchor_rate=exact_consider,
            low_52w=low_52w,
            high_52w=high_52w,
            is_macro_etf=is_etf,
        )
        gap_pct = round(((price - daily_buy_px) / daily_buy_px) * 100.0, 1) if daily_buy_px > 0 else 0.0

        pct_above_52w_low = None
        is_near_52w_low = False
        if low_52w is not None and low_52w > 0:
            pct_above_52w_low = round(((price - low_52w) / low_52w) * 100.0, 2)
            is_near_52w_low = pct_above_52w_low <= NEAR_52W_LOW_PCT

        earnings_warn = check_earnings_blackout(stock)

        if rsi is not None and rsi >= 72:
            action = "NOT NOW"
            confidence = min(90, int(74 + (rsi - 72)))
        elif (price <= bulk_buy_px or is_near_52w_low) and defensive_pass:
            action = "BUY"
            confidence = 89 if is_near_52w_low else 87
        elif price <= daily_buy_px and defensive_pass:
            action = "BUY"
            discount_pts = max(0.0, -gap_pct) * 1.5
            roe_pts = max(0.0, (roe_pct or 15.0) - 12.0) * 0.5
            confidence = min(92, max(76, int(76 + discount_pts + roe_pts)))
        elif gap_pct <= 12.0 and defensive_pass:
            action = "HOLD"
            confidence = max(58, min(74, int(74 - gap_pct)))
        else:
            action = "NOT NOW"
            confidence = min(88, max(52, int(55 + min(max(gap_pct, 0.0), 30.0))))

        badge = "🛡️ QUALITY PASS" if defensive_pass else f"⚠️ WATCH ({', '.join(fail_reasons)})"
        rss_entries = fetch_us_rss_entries(name, clean_sym)
        news_impact, news_headlines = analyze_news_impact(rss_entries)

        return {
            "ticker": clean_sym,
            "name": name,
            "sec_key": sec_key,
            "sector_label": sec_profile["label"],
            "primary_metric": sec_profile["primary_metric"],
            "sector_benchmark": sec_profile["sector_benchmark"],
            "ai_sector_guidance": sec_profile["ai_guidance"],
            "is_financial": is_financial,
            "is_etf": is_etf,
            "price": round(price, 2),
            "ceiling": round(max(ceiling, daily_buy_px * 1.15), 2),
            "consider_rate": exact_consider,
            "daily_buy_price": daily_buy_px,
            "bulk_buy_price": bulk_buy_px,
            "gap_pct": gap_pct,
            "pct_above_52w_low": pct_above_52w_low,
            "is_near_52w_low": is_near_52w_low,
            "action": action,
            "confidence": confidence,
            "pe": pe_val if pe_val is not None else "N/A",
            "fwd_pe": fwd_pe if fwd_pe is not None else "N/A",
            "roe": round(roe_pct, 1) if roe_pct is not None else "N/A",
            "pb": pb_ratio if pb_ratio is not None else "N/A",
            "de": round(de_clean, 2) if (de_clean is not None and not is_financial) else "N/A",
            "div_yield": round(div_yield, 2),
            "ocf_m": ocf_m if ocf_m is not None else "N/A",
            "fcf_m": fcf_m if fcf_m is not None else "N/A",
            "rev_growth_pct": rev_growth_pct if rev_growth_pct is not None else "N/A",
            "low_52w": low_52w if low_52w is not None else "N/A",
            "high_52w": high_52w if high_52w is not None else "N/A",
            "defensive_pass": defensive_pass,
            "defensive_badge": badge,
            "rsi": rsi if rsi is not None else "N/A",
            "sma200": f"${sma200}" if sma200 is not None else "N/A",
            "tech_signal": tech_signal,
            "earnings_warn": earnings_warn,
            "news_impact": news_impact,
            "headlines": news_headlines,
        }
    except Exception as e:
        print(f"Error analyzing US ticker {ticker}: {e}")
        return None


def format_us_stock_block(item: dict) -> str:
    icon = "🟢" if item["action"] == "BUY" else ("🟡" if item["action"] == "HOLD" else "🔴")
    metric_str = f"P/B: {item['pb']}x" if item["is_financial"] else f"D/E: {item['de']}"
    pe_str = f"{item['fwd_pe']}x Fwd" if item["fwd_pe"] != "N/A" else (f"{item['pe']}x" if item["pe"] != "N/A" else "N/A")
    roe_str = f"{item['roe']}%" if item["roe"] != "N/A" else "N/A"
    low_52w_str = f"${item['low_52w']}" if item["low_52w"] != "N/A" else "N/A"
    high_52w_str = f"${item['high_52w']}" if item["high_52w"] != "N/A" else "N/A"

    low_alert_badge = ""
    if item["pct_above_52w_low"] is not None:
        if item["is_near_52w_low"]:
            low_alert_badge = f" 🚨 <b>AT/NEAR 52W LOW (+{item['pct_above_52w_low']:.1f}%)</b>"
        else:
            low_alert_badge = f" (+{item['pct_above_52w_low']:.1f}% above 52W Low)"

    block = [
        f"{icon} <b>{escape_html(item['ticker'])}</b> [{escape_html(item['sector_label'])}] — Decision: <b>{item['action']}</b> | Confidence: <b>{item['confidence']}%</b>{low_alert_badge}",
        f"   CMP: <b>${item['price']}</b> | 52W Low: <b>{low_52w_str}</b> (High: {high_52w_str})",
        f"   Daily ({DAILY_TRANCHE_LABEL}): <b>${item['daily_buy_price']:.2f}</b> | Bulk-Buy: <b>${item['bulk_buy_price']:.2f}</b>",
        f"   Quality: <b>{escape_html(item['defensive_badge'])}</b> | ROE: {roe_str} | P/E: <b>{pe_str}</b> | {metric_str} | Div: {item['div_yield']}%",
        f"   Tech: <b>{escape_html(item['tech_signal'])}</b> (RSI: {item['rsi']} | 200-DMA: {item['sma200']})",
    ]
    if item["earnings_warn"]:
        block.append(f"   <b>{escape_html(item['earnings_warn'])}</b>")
    for h in item["headlines"][:2]:
        block.append(f"   <i>{escape_html(h)}</i>")

    return "\n".join(block) + "\n"


# ==========================================
# 6. US 52-WEEK LOW QUALITY & GROWTH SCANNER + AI ADVISOR
# ==========================================
def fetch_us_52w_low_headlines() -> list[str]:
    feeds = [
        "https://news.google.com/rss/search?q=" + urllib.parse.quote("US stocks hitting 52 week low strong fundamentals") + "&hl=en-US&gl=US&ceid=US:en",
        "https://news.google.com/rss/search?q=" + urllib.parse.quote("undervalued high free cash flow stocks near 52 week low") + "&hl=en-US&gl=US&ceid=US:en",
    ]
    headlines, seen = [], set()
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            for entry in getattr(feed, "entries", [])[:15]:
                title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
                if title and title not in seen:
                    seen.add(title)
                    headlines.append(title)
        except Exception as e:
            print(f"US 52W low RSS error: {e}")
    return headlines[:25]


def discover_us_52w_low_growth_stocks(watchlist: list[str], max_picks: int = 8) -> list[dict]:
    existing = {w.upper() for w in watchlist}
    headlines = fetch_us_52w_low_headlines()

    fallback_candidates = [
        {"ticker": "NVDA", "why_consider": "Dominant AI data-center GPU/networking platform testing key support levels with strong FCF margins."},
        {"ticker": "AVGO", "why_consider": "Custom AI ASIC and VMware infrastructure software compounder with elite Free Cash Flow."},
        {"ticker": "CRM", "why_consider": "Enterprise CRM & Agentforce cloud platform trading near value multiples with expanding operating margins."},
        {"ticker": "MRVL", "why_consider": "Custom AI silicon and electro-optics data-center leader near pullback support."},
        {"ticker": "UNH", "why_consider": "Scale healthcare compounder with strong operating cash flow and dividend growth near 52W support."},
        {"ticker": "TXN", "why_consider": "Analog semiconductor cash machine with 300mm wafer cost advantage and multi-decade dividend growth."},
        {"ticker": "ACN", "why_consider": "Debt-free enterprise AI consulting leader with high ROIC and consistent cash returns."},
        {"ticker": "PEP", "why_consider": "Global consumer staples Dividend King near 52W support with defensive cash flows."},
    ]

    if not GEMINI_API_KEY:
        return [c for c in fallback_candidates if c["ticker"] not in existing][:max_picks]

    prompt = f"""
You are a senior US equity analyst hunting for **fundamentally strong, high-potential US stocks trading at or near their 52-week low** (or deep pullback support).
Inspect the live US market headlines below and return {max_picks} exact US stock tickers (NYSE/NASDAQ) that have:
1) Strong fundamentals (ROE >= 13%, positive Free Cash Flow, manageable debt)
2) Real multi-year growth potential (not failing value traps)
3) Trading at or near their 52-week low.

Exclude these watchlist symbols: {sorted(existing)}.

Headlines:
{json.dumps(headlines, indent=2)}

Return ONLY a JSON array of objects with keys: "ticker" and "why_consider".
"""
    parsed = call_gemini_json(prompt, temperature=0.2)
    picks, seen = [], set(existing)

    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("ticker", "")).strip().upper()
            if not sym or sym in seen or not sym.replace("-", "").isalnum():
                continue
            seen.add(sym)
            picks.append({
                "ticker": sym,
                "why_consider": str(item.get("why_consider", "Fundamentally strong US growth compounder near 52W low.")).strip(),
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


def ai_deep_analyze_us_stock(metrics: dict, catalyst_note: str) -> dict:
    fallback = {
        "consider_rate": metrics["consider_rate"],
        "daily_buy_price": metrics["daily_buy_price"],
        "bulk_buy_price": metrics["bulk_buy_price"],
        "action": metrics["action"],
        "confidence": metrics["confidence"],
        "why_consider": catalyst_note,
        "cash_flow_lever": f"OCF ${metrics['ocf_m']}M | FCF ${metrics['fcf_m']}M; focus on margin expansion & FCF conversion.",
        "ceo_view": "Proven US leadership execution; monitor quarterly ROE & capital allocation.",
    }

    if not GEMINI_API_KEY:
        return fallback

    prompt = f"""
You are a sector-specialized US equity analyst evaluating a US stock for **long-term wealth creation**.
Sector: {metrics['sector_label']} | Primary Metric: {metrics['primary_metric']} | Sector Benchmark: {metrics['sector_benchmark']}
Sector Valuation Rule: {metrics['ai_sector_guidance']}

Evaluate objectively—do NOT defend overvalued multiples. Return:
1) "consider_rate": Realistic USD consider rate suited to {metrics['sector_label']} ({metrics['primary_metric']}), bounded below 52W High.
2) "action": STRICTLY one of three exact words: "BUY", "HOLD", or "NOT NOW".
3) "confidence": Integer 0 to 100.
4) "why_consider": 1–2 crisp sentences on why this stock has strong growth potential and why its 52-week low / pullback offers value.
5) "cash_flow_lever": 1 sentence on cash flow (OCF/FCF) and margin/growth drivers.
6) "ceo_view": 1 sentence on CEO / executive leadership strength and capital allocation.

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
            is_macro_etf=metrics.get("is_etf", False),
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


def build_us_52w_low_growth_section(watchlist: list[str], mos_addon: float = 0.0) -> tuple[list[str], list[dict]]:
    candidates = discover_us_52w_low_growth_stocks(watchlist, max_picks=8)
    lines = ["<b>🚨 US 52-WEEK LOW QUALITY &amp; GROWTH HIGHLIGHTS</b>"]
    highlighted_picks = []

    for cand in candidates:
        metrics = analyze_us_stock(cand["ticker"], mos_addon=mos_addon)
        if not metrics or not metrics["defensive_pass"]:
            continue
        if not (metrics["is_near_52w_low"] or metrics["action"] == "BUY"):
            continue

        ai = ai_deep_analyze_us_stock(metrics, cand["why_consider"])
        daily_px = ai["daily_buy_price"]
        bulk_px = ai["bulk_buy_price"]
        low_52w_str = f"${metrics['low_52w']}" if metrics["low_52w"] != "N/A" else "N/A"
        dist_52w = (
            f"+{metrics['pct_above_52w_low']:.1f}% from 52W Low"
            if metrics["pct_above_52w_low"] is not None else ""
        )
        sec_metric_val = f"P/B: {metrics['pb']}x" if metrics["is_financial"] else f"P/E: {metrics['pe']}x"

        highlighted_picks.append({
            "ticker": metrics["ticker"],
            "price": metrics["price"],
            "low_52w": metrics["low_52w"],
            "daily_buy_price": daily_px,
            "bulk_buy_price": bulk_px,
            "confidence": ai["confidence"],
        })

        lines.append(
            f"🚨🟢 <b>{escape_html(metrics['ticker'])}</b> [{escape_html(metrics['sector_label'])}] — "
            f"Decision: <b>{ai['action']}</b> | Confidence: <b>{ai['confidence']}%</b>\n"
            f"   CMP: <b>${metrics['price']:.2f}</b> | 52W Low: <b>{low_52w_str}</b> ({dist_52w})\n"
            f"   Daily ({DAILY_TRANCHE_LABEL}): <b>${daily_px:.2f}</b> | Bulk-Buy: <b>${bulk_px:.2f}</b> | "
            f"{sec_metric_val} | ROE: {metrics['roe']}%\n"
            f"   <i>Growth &amp; Value Thesis: {escape_html(ai['why_consider'])}</i>\n"
            f"   <i>Cash Flow &amp; Ops: {escape_html(ai['cash_flow_lever'])}</i>\n"
            f"   <i>CEO / Leadership: {escape_html(ai['ceo_view'])}</i>"
        )
        time.sleep(0.35)

    if not highlighted_picks:
        lines.append("<i>No new non-watchlist US growth stocks are currently hitting their 52-week low with full quality pass.</i>")

    return lines, highlighted_picks


# ==========================================
# 7. TELEGRAM DELIVERY & COMMAND HANDLER
# ==========================================
def send_telegram_message(text: str, dry_run: bool = False) -> None:
    if dry_run or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    chunks, current_chunk = [], ""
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
            arg = parts[1].upper() if len(parts) > 1 else ""

            if cmd == "/uscheck" and arg:
                send_telegram_message(f"🔍 Running US sector-aware & 52W low check on <b>{escape_html(arg)}</b>...")
                result = analyze_us_stock(arg)
                if result:
                    ai = ai_deep_analyze_us_stock(result, f"Manual /uscheck inquiry for {arg}")
                    card = (
                        format_us_stock_block(result)
                        + f"   🤖 <b>AI Decision: {ai['action']} ({ai['confidence']}% Conf) | Daily: ${ai['daily_buy_price']:.2f} | Bulk: ${ai['bulk_buy_price']:.2f}</b>\n"
                        + f"   💡 <b>Growth &amp; Value Thesis:</b> {escape_html(ai['why_consider'])}\n"
                        + f"   💧 <b>Cash Flow:</b> {escape_html(ai['cash_flow_lever'])}\n"
                        + f"   👔 <b>CEO/Mgmt:</b> {escape_html(ai['ceo_view'])}"
                    )
                    send_telegram_message(card)
                else:
                    send_telegram_message(f"⚠️ Could not retrieve valid fundamentals for <b>{escape_html(arg)}</b>.")

            elif cmd == "/us52wlow":
                send_telegram_message("🚨 Scanning US quality & growth stocks at 52-week lows...")
                low_lines, _ = build_us_52w_low_growth_section(watchlist)
                send_telegram_message("\n".join(low_lines))

            elif cmd == "/usmacro":
                macro_blocks, _, _ = build_us_macro_report()
                send_telegram_message("\n".join(macro_blocks))

            elif cmd == "/uslist":
                send_telegram_message(f"📋 <b>Active US Watchlist ({len(watchlist)}):</b>\n<code>{', '.join(watchlist)}</code>")

            elif cmd == "/usadd" and arg:
                if arg in watchlist:
                    send_telegram_message(f"ℹ️ <b>{escape_html(arg)}</b> is already in <code>us_watchlist.txt</code>.")
                else:
                    test_data = analyze_us_stock(arg)
                    if not test_data:
                        send_telegram_message(f"❌ Invalid US ticker: <b>{escape_html(arg)}</b>")
                    else:
                        add_to_watchlist(arg)
                        watchlist.append(arg)
                        send_telegram_message(
                            f"✅ Added <b>{escape_html(arg)}</b> to <code>us_watchlist.txt</code>.\n\n"
                            + format_us_stock_block(test_data)
                        )

            elif cmd == "/usremove" and arg:
                if arg not in watchlist:
                    send_telegram_message(f"ℹ️ <b>{escape_html(arg)}</b> was not found in <code>us_watchlist.txt</code>.")
                elif len(watchlist) <= 1:
                    send_telegram_message("⚠️ Cannot remove the last remaining ticker from <code>us_watchlist.txt</code>.")
                else:
                    remove_from_watchlist(arg)
                    watchlist = [t for t in watchlist if t != arg]
                    send_telegram_message(f"🗑️ Removed <b>{escape_html(arg)}</b> from <code>us_watchlist.txt</code>.")

            elif cmd == "/usscan":
                force_scan = True
                send_telegram_message("🚀 Running full US Watchlist + 52W Low Growth scan now...")

        requests.get(url, params={"offset": highest_update_id + 1}, timeout=10)
    except Exception as e:
        print(f"US Telegram command polling error: {e}")

    return force_scan


# ==========================================
# 8. MAIN ENTRY POINT
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="US 52W-Low & Sector Wealth Decision Agent")
    parser.add_argument("--commands-only", action="store_true", help="Only poll and reply to Telegram commands")
    parser.add_argument("--dry-run", action="store_true", help="Print output locally without sending Telegram messages")
    args = parser.parse_args()

    force_scan = False if args.dry_run else process_telegram_commands()
    if args.commands_only:
        return

    watchlist = load_watchlist()
    macro_blocks, mos_addon, macro_buy_triggers = build_us_macro_report()

    results = []
    for ticker in watchlist:
        data = analyze_us_stock(ticker, mos_addon=mos_addon)
        if data:
            results.append(data)
        time.sleep(0.3)

    low_52w_lines, growth_52w_picks = build_us_52w_low_growth_section(watchlist, mos_addon=mos_addon)

    watchlist_52w_lows = [r for r in results if r["is_near_52w_low"]]
    watchlist_buys = [r for r in results if r["action"] == "BUY"]
    watchlist_holds = [r for r in results if r["action"] == "HOLD"]

    if (
        not watchlist_52w_lows
        and not watchlist_buys
        and not macro_buy_triggers
        and not growth_52w_picks
        and not force_scan
        and not args.dry_run
    ):
        print(
            f"No US Watchlist 52W Lows, BUY signals, or 52W-Low Growth picks found "
            f"({len(results)}/{len(watchlist)} scanned). Suppressing Telegram alert."
        )
        return

    actionable_watchlist = [
        r for r in results
        if r["is_near_52w_low"] or r["action"] in ("BUY", "HOLD") or r["earnings_warn"]
    ]
    actionable_watchlist.sort(
        key=lambda x: (x["is_near_52w_low"], x["action"] == "BUY", x["confidence"]),
        reverse=True,
    )

    msg1_lines = [
        "<b>🇺🇸 US 52W-Low &amp; Sector Wealth Decision Report — Part 1/2</b>",
        f"🔔 <b>Summary:</b> {len(watchlist_52w_lows)} Watchlist 52W-Low (🚨) | {len(watchlist_buys)} BUY | "
        f"{len(watchlist_holds)} HOLD | {len(growth_52w_picks)} New 52W-Low Growth | "
        f"Macro ETF BUY: {', '.join(macro_buy_triggers) if macro_buy_triggers else 'None'}\n",
        "\n".join(macro_blocks) + "\n",
        "<b>2️⃣ 📋 US WATCHLIST DECISIONS &amp; 52-WEEK LOW ALERTS</b>\n",
    ]

    if actionable_watchlist:
        for item in actionable_watchlist:
            msg1_lines.append(format_us_stock_block(item))
    else:
        msg1_lines.append("<i>No US watchlist stocks are currently near their 52-week low or in BUY/HOLD zones.</i>\n")

    send_telegram_message("\n".join(msg1_lines), dry_run=args.dry_run)

    time.sleep(0.5)
    msg2_lines = [
        "<b>🚨 US Quality &amp; Growth Stocks at 52-Week Low — Part 2/2</b>\n",
        "\n".join(low_52w_lines),
    ]
    send_telegram_message("\n".join(msg2_lines), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
