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

# Explicit exclusions so PSU/government-owned stocks are never evaluated or recommended
PSU_KEYWORDS = (
    " psu ", " state bank", " sbi ", " irfc", " nhpc", " ntpc", " power grid",
    " bharat electronics", " bel ", " hal ", " coal india", " ongc", " iocl",
    " bpcl", " hpcl", " sail", " nmdc", " railtel", " rvnl", " mazdock", " cochin shipyard"
)


# ==========================================
# 1. FOOLPROOF NUMERIC & BAND HELPERS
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
    """Guarantees low <= high and both are finite positive numbers."""
    lo = max(float(low_val), floor_val)
    hi = max(float(high_val), lo)
    return round(lo, 2), round(hi, 2)


# ==========================================
# 2. WATCHLIST MANAGEMENT (watchlist.txt)
# ==========================================
def get_watchlist_path(filename: str = "watchlist.txt") -> Path:
    return Path(__file__).resolve().parent / filename


def load_watchlist(filename: str = "watchlist.txt") -> list[str]:
    """Reads NSE tickers exclusively from watchlist.txt, ignoring blank lines and # comments."""
    watchlist_path = get_watchlist_path(filename)
    if not watchlist_path.exists():
        raise FileNotFoundError(
            f"Required watchlist file '{filename}' not found at {watchlist_path}."
        )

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
        raise ValueError(
            f"'{filename}' is empty or contains no valid tickers. Add at least one symbol."
        )

    return tickers


def add_to_watchlist(symbol: str, filename: str = "watchlist.txt") -> None:
    """Appends a clean NSE ticker to watchlist.txt while preserving existing section comments."""
    watchlist_path = get_watchlist_path(filename)
    clean_sym = symbol.replace(".NS", "").strip().upper()
    existing_text = watchlist_path.read_text(encoding="utf-8") if watchlist_path.exists() else ""
    prefix = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    with watchlist_path.open("a", encoding="utf-8") as f:
        f.write(f"{prefix}{clean_sym}\n")


def remove_from_watchlist(symbol: str, filename: str = "watchlist.txt") -> None:
    """Removes a ticker from watchlist.txt while preserving comments and formatting."""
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
# 3. TECHNICAL & MACRO CONSIDER RATE ENGINE
# ==========================================
def compute_rsi(closes, period: int = 14) -> float | None:
    """Computes 14-day Relative Strength Index from NaN-cleaned closing prices."""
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


def compute_macro_consider_levels(
    curr: float, sma20: float, sma50: float, low_52w: float, high_52w: float, rsi: float | None
) -> dict:
    """
    Computes reconciled macro/commodity consider levels:
    - 'consider_rate': anchored to 20-DMA pullback or 52W support floor, never above spot unless oversold.
    - 'consider_low' / 'consider_high': guaranteed ordered range (low <= high).
    - 'resistance_rate': upper resistance reference.
    """
    support_anchor = max(low_52w * 1.01, sma20 * 0.97)
    raw_consider = min(curr, support_anchor)
    if rsi is not None and rsi <= 32:
        raw_consider = min(curr, max(low_52w * 1.02, curr * 0.99))

    consider_rate = round(max(raw_consider, 0.01), 2)
    low_bound, high_bound = normalize_band(
        min(low_52w, consider_rate * 0.97),
        max(consider_rate, low_52w * 1.01),
        floor_val=0.01,
    )
    resistance_rate = round(max(sma50, high_52w * 0.98, curr * 1.03), 2)

    in_consider_rate = (
        curr <= high_bound
        or (rsi is not None and rsi <= 35)
    )

    return {
        "consider_rate": consider_rate,
        "consider_low": low_bound,
        "consider_high": high_bound,
        "resistance_rate": resistance_rate,
        "in_consider_rate": in_consider_rate,
    }


def get_macro_snapshot(
    ticker: str,
    label: str,
    prefix: str = "₹",
    inr_conv_multiplier: float | None = None,
    inr_unit: str = "",
) -> tuple[str, bool]:
    """Fetches NaN-cleaned price, 20/50-DMA trend, RSI, exact consider rate, and INR futures equivalent."""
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

        levels = compute_macro_consider_levels(curr, sma20, sma50, low_52w, high_52w, rsi)
        in_consider_rate = levels["in_consider_rate"]

        if in_consider_rate:
            outlook = "🟢 ATTRACTIVE RATE (At/Below Consider Rate)"
        elif curr > sma20 > sma50 and (rsi is None or rsi < 70):
            outlook = "📈 LIKELY INCREASE (Uptrend above 20/50-DMA)"
        elif curr < sma20 < sma50:
            outlook = "📉 LIKELY DECREASE (Downtrend below 20/50-DMA)"
        elif rsi is not None and rsi >= 70:
            outlook = "⚠️ OVERBOUGHT (Wait for pullback)"
        else:
            outlook = "⚖️ SIDEWAYS / CONSOLIDATING"

        inr_eq_str = ""
        if inr_conv_multiplier is not None and is_valid_num(inr_conv_multiplier) and float(inr_conv_multiplier) > 0:
            mult = float(inr_conv_multiplier)
            inr_curr = curr * mult
            inr_cons = levels["consider_rate"] * mult
            inr_eq_str = f" (~₹{inr_curr:,.0f}{html.escape(inr_unit)} | Cons: ~₹{inr_cons:,.0f}{html.escape(inr_unit)})"

        rsi_str = f" | RSI: {rsi}" if rsi is not None else ""
        text = (
            f"• <b>{safe_label}:</b> {prefix}{curr:,.2f}{inr_eq_str} ({chg_pct:+.2f}%){rsi_str}\n"
            f"  <i>Outlook: {html.escape(outlook)}</i>\n"
            f"  <i>Exact Consider Rate: <b>{prefix}{levels['consider_rate']:,.2f}</b> "
            f"(Band: {prefix}{levels['consider_low']:,.2f} – {prefix}{levels['consider_high']:,.2f} | "
            f"52W Low: {prefix}{low_52w:,.2f} | Res: {prefix}{levels['resistance_rate']:,.2f})</i>"
        )
        return text, in_consider_rate
    except Exception as e:
        return f"• <b>{safe_label}:</b> Error ({html.escape(str(e))})", False


def build_macro_report() -> tuple[list[str], list[str]]:
    """Builds the Macro, COMEX Futures, and BeES ETF pulse block."""
    usd_inr_rate = 84.40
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
        ("GC=F", "Gold Futures (COMEX)", "Gold Futures", "$", gold_10g_mult, "/10g"),
        ("SI=F", "Silver Futures (COMEX)", "Silver Futures", "$", silver_1kg_mult, "/kg"),
        ("GOLDBEES.NS", "Gold BeES ETF", "Gold BeES", "₹", None, ""),
        ("SILVERBEES.NS", "Silver BeES ETF", "Silver BeES", "₹", None, ""),
    ]
    macro_blocks = ["<b>1️⃣ 🌐 MACRO, FUTURES &amp; COMMODITIES (Trend &amp; RSI)</b>"]
    macro_triggers = []

    for ticker, label, short_name, prefix, conv_mult, unit in macro_specs:
        block_text, is_triggered = get_macro_snapshot(
            ticker,
            label,
            prefix=prefix,
            inr_conv_multiplier=conv_mult,
            inr_unit=unit,
        )
        macro_blocks.append(block_text)
        if is_triggered:
            macro_triggers.append(short_name)

    return macro_blocks, macro_triggers


# ==========================================
# 4. NEWS SENTIMENT & CORPORATE ACTIONS
# ==========================================
def fetch_rss_entries(company_name: str, ticker: str) -> list:
    """Fetches recent Google News RSS entries for the NSE company."""
    clean_ticker = ticker.replace(".NS", "")
    query = urllib.parse.quote(f"{company_name or clean_ticker} share news NSE")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(rss_url)
        return feed.entries[:5]
    except Exception:
        return []


def analyze_news_impact(entries: list) -> tuple[str, list[str]]:
    """Classifies overall news impact (BULLISH/BEARISH/MIXED/NEUTRAL) and formats top headlines."""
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

        if b_hits > s_hits:
            tag = "📈"
        elif s_hits > b_hits:
            tag = "📉"
        else:
            tag = "•"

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
    """Detects upcoming/today dividend ex-dates (days_diff >= 0) and fresh split/bonus events."""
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
                timing_tag = (
                    "TODAY" if split_days == 0
                    else (f"in {split_days}d" if split_days > 0 else f"{abs(split_days)}d ago")
                )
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
# 5. EQUITY DEFENSIVE VALUATION & CONSIDER RATE
# ==========================================
def compute_equity_consider_levels(price: float, ceiling: float, req_mos: float) -> dict:
    """
    Computes exact, reconciled Consider Rate and band from valuation ceiling and required MoS:
    - exact_consider_rate = ceiling * (1 - req_mos / 100)
    - consider_low = ceiling * (1 - (req_mos + 5) / 100)
    - consider_high = exact_consider_rate
    """
    high_mult = max(0.05, 1.0 - (req_mos / 100.0))
    low_mult = max(0.03, 1.0 - ((req_mos + 5.0) / 100.0))
    exact_consider = round(ceiling * high_mult, 2)
    low_bound, high_bound = normalize_band(ceiling * low_mult, exact_consider, floor_val=0.01)
    mos_pct = round((1.0 - (price / ceiling)) * 100.0, 1) if ceiling > 0 else 0.0
    return {
        "exact_consider_rate": exact_consider,
        "consider_low": low_bound,
        "consider_high": high_bound,
        "mos_pct": mos_pct,
    }


def analyze_stock(ticker: str) -> dict | None:
    """Evaluates NSE assets using ROE-scaled bank ceilings, 19x EPS, Graham Number, and 0.85x BVPS fallback."""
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

        is_invit = "INVIT" in ticker.upper()
        is_bank = (not is_invit) and ("Financial" in sector or "Bank" in industry)
        is_financial = is_invit or is_bank

        raw_pe = info.get("trailingPE")
        if is_valid_num(raw_pe) and float(raw_pe) > 0:
            pe_val = round(float(raw_pe), 1)
        elif eps is not None and eps > 0:
            pe_val = round(price / eps, 1)
        else:
            pe_val = None

        fail_reasons = []
        if is_invit:
            ceiling = 1.4 * bvps
            valuation_basis = "1.4x BVPS (InvIT)"
            req_mos = 15.0
            if div_yield < 8.0:
                fail_reasons.append(f"Yield {div_yield:.1f}% < 8%")
            if roe_pct is not None and roe_pct < 8.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 8%")
        elif is_bank:
            if roe_pct is not None and roe_pct >= 16.0:
                pb_mult = 2.2
            elif roe_pct is not None and roe_pct >= 14.0:
                pb_mult = 1.8
            elif roe_pct is not None and roe_pct >= 12.0:
                pb_mult = 1.35
            else:
                pb_mult = 1.0

            ceiling = pb_mult * bvps
            valuation_basis = f"{pb_mult}x BVPS (Bank)"
            req_mos = 15.0

            if roe_pct is None or roe_pct < 13.0:
                fail_reasons.append(f"ROE {roe_pct:.1f}% < 13%" if roe_pct is not None else "No ROE")
            if div_yield <= 0:
                fail_reasons.append("No Dividend")
        else:
            ind_lower = f"{sector} {industry}".lower()
            max_de = 1.5 if any(k in ind_lower for k in WORKING_CAPITAL_HEAVY_KEYWORDS) else 1.0
            has_positive_eps = eps is not None and eps > 0

            if not has_positive_eps:
                ceiling = 0.85 * bvps
                valuation_basis = "0.85x BVPS (Neg EPS Fallback)"
                req_mos = 25.0
                fail_reasons.append("Negative TTM EPS")
            else:
                is_asset_light = (
                    roe_pct is not None
                    and roe_pct >= 25.0
                    and de_clean is not None
                    and de_clean <= 0.20
                )
                if is_asset_light:
                    ceiling = 19.0 * eps
                    valuation_basis = "19x EPS (Asset-Light)"
                    req_mos = 15.0
                    max_pe = 20.0
                else:
                    gn_arg = 22.5 * eps * bvps
                    ceiling = math.sqrt(gn_arg) if gn_arg > 0 else (0.85 * bvps)
                    valuation_basis = "Graham Number" if gn_arg > 0 else "0.85x BVPS Fallback"
                    req_mos = 25.0
                    max_pe = 15.0

                if pe_val is None or pe_val > max_pe:
                    fail_reasons.append(f"P/E {pe_val}x > {int(max_pe)}" if pe_val is not None else "No P/E")
                if roe_pct is None or roe_pct < 12.0:
                    fail_reasons.append(f"ROE {roe_pct:.1f}% < 12%" if roe_pct is not None else "No ROE")

            if de_clean is not None and de_clean > max_de:
                fail_reasons.append(f"D/E {de_clean:.2f} > {max_de}")
            if current_ratio is not None and current_ratio < 1.5:
                fail_reasons.append(f"CR {current_ratio:.2f} < 1.5")
            if div_yield <= 0:
                fail_reasons.append("No Dividend")

        ceiling_clean = round(max(float(ceiling), 0.01), 2)
        levels = compute_equity_consider_levels(price, ceiling_clean, req_mos)
        mos_pct = levels["mos_pct"]
        defensive_pass = len(fail_reasons) == 0
        defensive_badge = "🛡️ DEFENSIVE PASS" if defensive_pass else f"⚠️ FAIL ({', '.join(fail_reasons)})"

        rsi = None
        sma200 = None
        tech_signal = "⚪ N/A"
        try:
            hist = stock.history(period="1y")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    rsi = compute_rsi(closes, period=14)
                    if len(closes) >= 200:
                        sma200_val = to_positive_float(closes.tail(200).mean())
                        if sma200_val is not None:
                            sma200 = round(sma200_val, 2)

                above_200 = sma200 is not None and price >= sma200
                if rsi is not None and rsi <= 35:
                    tech_signal = "🟢 OVERSOLD ENTRY"
                elif rsi is not None and rsi >= 70:
                    tech_signal = "⚠️ OVERBOUGHT (WAIT)"
                elif above_200 and rsi is not None and rsi <= 50:
                    tech_signal = "📈 UPTREND PULLBACK"
                elif above_200:
                    tech_signal = "✅ ABOVE 200-DMA"
                elif sma200 is not None:
                    tech_signal = "📉 BELOW 200-DMA"
        except Exception:
            pass

        rss_entries = fetch_rss_entries(name, ticker)
        news_impact, news_headlines = analyze_news_impact(rss_entries)
        corp_actions = get_corporate_actions(stock, info, rss_entries)

        return {
            "ticker": ticker.replace(".NS", ""),
            "name": name,
            "sector": sector,
            "industry": industry,
            "is_financial": is_financial,
            "price": round(price, 2),
            "ceiling": ceiling_clean,
            "consider_rate": levels["exact_consider_rate"],
            "consider_low": levels["consider_low"],
            "consider_high": levels["consider_high"],
            "mos": mos_pct,
            "req_mos": req_mos,
            "pe": pe_val if pe_val is not None else "N/A",
            "roe": round(roe_pct, 1) if roe_pct is not None else "N/A",
            "pb": pb_ratio,
            "de": round(de_clean, 2) if (de_clean is not None and not is_financial) else "N/A",
            "div_yield": round(div_yield, 2),
            "ocf_cr": ocf_cr if ocf_cr is not None else "N/A",
            "fcf_cr": fcf_cr if fcf_cr is not None else "N/A",
            "rev_growth_pct": rev_growth_pct if rev_growth_pct is not None else "N/A",
            "basis": valuation_basis,
            "defensive_pass": defensive_pass,
            "defensive_badge": defensive_badge,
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
    """Formats a single Defensive Investor equity card with reconciled Consider Rate and HTML escaping."""
    req_mos = item["req_mos"]
    consider_rate = item["consider_rate"]
    consider_low = item["consider_low"]
    consider_high = item["consider_high"]
    is_buy = (item["mos"] >= req_mos and item["defensive_pass"])
    status_icon = "🟢" if is_buy else "🟡" if item["mos"] > 0 else "🔴"
    metric_str = f"P/B: {item['pb']}x" if item["is_financial"] else f"D/E: {item['de']}"

    if item["price"] <= consider_high and item["defensive_pass"]:
        zone_badge = f"🎯 AT/BELOW CONSIDER RATE (&gt;={int(req_mos)}% MoS)"
    elif item["price"] <= consider_high:
        zone_badge = "⚠️ AT/BELOW CONSIDER RATE (FAILS QUALITY)"
    elif item["price"] <= item["ceiling"]:
        gap_pct = round(((item["price"] - consider_rate) / consider_rate) * 100.0, 1) if consider_rate > 0 else 0.0
        zone_badge = f"🟡 BELOW CEILING (+{gap_pct:.1f}% above Consider Rate)"
    else:
        zone_badge = "⏳ ABOVE VALUATION CEILING"

    pe_str = f"{item['pe']}x" if item["pe"] != "N/A" else "N/A"
    roe_str = f"{item['roe']}%" if item["roe"] != "N/A" else "N/A"

    safe_ticker = html.escape(str(item["ticker"]))
    safe_basis = html.escape(str(item["basis"]))
    safe_defensive = html.escape(str(item["defensive_badge"]))
    safe_tech = html.escape(str(item["tech_signal"]))
    safe_impact = html.escape(str(item["news_impact"]))

    block = [
        f"{status_icon} <b>{safe_ticker}</b> — CMP: ₹{item['price']} | <b>Consider Rate: ₹{consider_rate:.2f}</b> (Ceiling: ₹{item['ceiling']} | {safe_basis})",
        f"   Defensive Check: <b>{safe_defensive}</b>",
        f"   Consider Range ({int(req_mos)}–{int(req_mos + 5)}% MoS): <b>₹{consider_low:.2f} – ₹{consider_high:.2f}</b> [{zone_badge}]",
        f"   MoS: <b>{item['mos']}%</b> | P/E: <b>{pe_str}</b> | ROE: {roe_str} | {metric_str} | Div: {item['div_yield']}%",
        f"   Tech: <b>{safe_tech}</b> (RSI: {item['rsi']} | 200-DMA: {item['sma200']})",
        f"   News Impact: <b>{safe_impact}</b>",
    ]
    for action in item["corp_actions"]:
        block.append(f"   <b>{html.escape(action)}</b>")
    for h in item["headlines"]:
        block.append(f"   <i>{html.escape(h)}</i>")

    return "\n".join(block) + "\n"


# ==========================================
# 6. DYNAMIC TRENDING PRIVATE NSE + AI ANALYST
# ==========================================
def fetch_dynamic_trending_nse_tickers(max_candidates: int = 5) -> list[tuple[str, str]]:
    """
    Discovers fresh trending NSE private-sector stock mentions every run via Google News RSS.
    Excludes PSU stocks and returns (nse_ticker, headline_context) tuples.
    """
    query = urllib.parse.quote("NSE stocks trending OR top gainers OR brokerage buy India")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"

    known_private_map = {
        "ICICI BANK": "ICICIBANK.NS",
        "ICICIBANK": "ICICIBANK.NS",
        "EICHER MOTORS": "EICHERMOT.NS",
        "EICHER": "EICHERMOT.NS",
        "BSE": "BSE.NS",
        "SUN PHARMA": "SUNPHARMA.NS",
        "APOLLO HOSPITALS": "APOLLOHOSP.NS",
        "ADANI PORTS": "ADANIPORTS.NS",
        "TATA MOTORS": "TMPV.NS",
        "KOTAK MAHINDRA": "KOTAKBANK.NS",
        "KOTAK BANK": "KOTAKBANK.NS",
        "AXIS BANK": "AXISBANK.NS",
        "DR REDDY": "DRREDDY.NS",
        "TVS MOTOR": "TVSMOTOR.NS",
        "CHOLAMANDALAM": "CHOLAFIN.NS",
        "ASIAN PAINTS": "ASIANPAINT.NS",
        "LARSEN": "LT.NS",
        "L&T": "LT.NS",
        "HCL TECH": "HCLTECH.NS",
        "INFOSYS": "INFY.NS",
        "TCS": "TCS.NS",
        "KALYAN JEWELLERS": "KALYANKJIL.NS",
        "TITAN": "TITAN.NS",
        "MAX HEALTHCARE": "MAXHEALTH.NS",
        "INTERGLOBE": "INDIGO.NS",
        "INDIGO": "INDIGO.NS",
    }

    found = []
    seen_tickers = set()

    try:
        feed = feedparser.parse(rss_url)
        for entry in getattr(feed, "entries", [])[:20]:
            title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
            lower_t = f" {title.lower()} "
            if any(psu_kw in lower_t for psu_kw in PSU_KEYWORDS):
                continue

            for key_phrase, ns_sym in known_private_map.items():
                if key_phrase.lower() in lower_t and ns_sym not in seen_tickers:
                    seen_tickers.add(ns_sym)
                    found.append((ns_sym, title))
                    break

            if len(found) >= max_candidates:
                break
    except Exception as e:
        print(f"Dynamic trending RSS fetch error: {e}")

    defaults = [
        ("ICICIBANK.NS", "Private banking core compounder"),
        ("EICHERMOT.NS", "High-ROCE 2W/EV cash generator"),
        ("SUNPHARMA.NS", "Specialty pharma cash moat"),
        ("TVSMOTOR.NS", "2W/EV volume & margin momentum"),
        ("CHOLAFIN.NS", "Retail/vehicle credit growth"),
    ]
    for sym, note in defaults:
        if len(found) >= max_candidates:
            break
        if sym not in seen_tickers:
            seen_tickers.add(sym)
            found.append((sym, note))

    return found


def ai_evaluate_trending_stock(metrics: dict, headline_context: str) -> dict:
    """
    Uses Gemini AI (gemini-2.5-flash) to objectively evaluate fundamentals, growth, cash flow
    improvement levers, CEO/leadership strength, Consider Rate, and Buy/Wait/Avoid verdict—
    without defending expensive valuations.
    """
    fallback = {
        "consider_rate": metrics["consider_rate"],
        "verdict": (
            "STRONG BUY" if (metrics["mos"] >= metrics["req_mos"] and metrics["defensive_pass"])
            else ("ACCUMULATE ON DIPS" if metrics["defensive_pass"] else "WAIT FOR PULLBACK")
        ),
        "cash_flow_lever": (
            f"OCF ₹{metrics['ocf_cr']} Cr | FCF ₹{metrics['fcf_cr']} Cr; focus on working-capital discipline & margin expansion."
        ),
        "ceo_view": "Verify promoter/CEO capital allocation track record & ROE consistency before sizing up.",
        "summary": (
            f"CMP ₹{metrics['price']} vs Consider Rate ₹{metrics['consider_rate']} "
            f"(ROE {metrics['roe']}%, P/E {metrics['pe']}x, {metrics['defensive_badge']})."
        ),
    }

    if not GEMINI_API_KEY:
        return fallback

    prompt = f"""
You are an objective, disciplined Indian equity research analyst covering private-sector NSE stocks only.
Do NOT defend an overvalued stock just because it is trending. Evaluate strictly on:
1) Fundamentals & Growth (ROE, P/E, debt, revenue/earnings trajectory)
2) Cash flow & how the business can improve cash generation/margins
3) CEO / leadership strength & capital-allocation credibility
4) Exact Consider Rate (INR) where long-term wealth accumulation makes sense without overpaying (must be <= valuation ceiling)
5) Clear verdict: STRONG BUY, ACCUMULATE ON DIPS, WAIT FOR CORRECTION, or AVOID

Stock Metrics:
{json.dumps(metrics, indent=2)}
Trending News Context: {headline_context}

Return ONLY valid JSON with keys:
"consider_rate" (number), "verdict" (string), "cash_flow_lever" (string), "ceo_view" (string), "summary" (string).
"""
    for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.15,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=15,
            )
            resp.raise_for_status()
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            ai_rate = to_positive_float(parsed.get("consider_rate"))
            # Clamp AI consider rate so it never exceeds the fundamental valuation ceiling
            safe_rate = round(min(ai_rate, metrics["ceiling"]), 2) if ai_rate else metrics["consider_rate"]
            return {
                "consider_rate": safe_rate,
                "verdict": str(parsed.get("verdict") or fallback["verdict"]).strip(),
                "cash_flow_lever": str(parsed.get("cash_flow_lever") or fallback["cash_flow_lever"]).strip(),
                "ceo_view": str(parsed.get("ceo_view") or fallback["ceo_view"]).strip(),
                "summary": str(parsed.get("summary") or fallback["summary"]).strip(),
            }
        except Exception as e:
            print(f"AI trending evaluation ({model_name}) fallback for {metrics['ticker']}: {e}")

    return fallback


def build_ai_trending_report(watchlist: list[str]) -> tuple[list[str], list[dict]]:
    """
    Fetches newly trending NSE private stocks every run and produces AI fundamental + cash-flow
    + CEO + Consider Rate analysis. Also returns any trending stock at/below its Consider Rate.
    """
    seen = set(watchlist)
    candidates = fetch_dynamic_trending_nse_tickers(max_candidates=5)
    lines = ["<b>🤖 AI DYNAMIC TRENDING PRIVATE NSE ANALYSIS (No Valuation Defense)</b>"]
    triggered_trending = []
    added = 0

    for sym, news_ctx in candidates:
        if sym in seen:
            continue
        metrics = analyze_stock(sym)
        if not metrics:
            continue
        ai = ai_evaluate_trending_stock(metrics, news_ctx)
        added += 1
        if metrics["price"] <= ai["consider_rate"] and metrics["defensive_pass"]:
            triggered_trending.append(metrics)

        lines.append(
            f"• <b>{html.escape(metrics['ticker'])}</b> — CMP: ₹{metrics['price']:.2f} | "
            f"<b>AI Consider Rate: ₹{ai['consider_rate']:.2f}</b> (Def. Consider: ₹{metrics['consider_rate']:.2f}) | "
            f"<b>{html.escape(ai['verdict'])}</b>\n"
            f"  <i>Fund./Growth: {html.escape(ai['summary'])}</i>\n"
            f"  <i>Cash Flow &amp; Ops: {html.escape(ai['cash_flow_lever'])}</i>\n"
            f"  <i>CEO / Leadership: {html.escape(ai['ceo_view'])}</i>"
        )
        time.sleep(0.35)

    if added == 0:
        lines.append("<i>All discovered trending private tickers are already in watchlist.txt.</i>")
    return lines, triggered_trending


# ==========================================
# 7. TELEGRAM DELIVERY & COMMAND HANDLER
# ==========================================
def send_telegram_message(text: str, dry_run: bool = False) -> None:
    """Sends formatted alert message to Telegram, splitting safely under the 4096-char limit."""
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
    """Polls unread Telegram commands from your authorized chat_id. Returns True if /scan was requested."""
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
                send_telegram_message(f"🔍 Checking <b>{html.escape(arg)}</b>...")
                result = analyze_stock(f"{arg}.NS")
                if result:
                    ai = ai_evaluate_trending_stock(result, f"Manual /check for {arg}")
                    card = (
                        format_stock_block(result)
                        + f"   🤖 <b>AI View ({html.escape(ai['verdict'])} | AI Consider: ₹{ai['consider_rate']:.2f}):</b> {html.escape(ai['summary'])}\n"
                        + f"   💧 <b>Cash Flow:</b> {html.escape(ai['cash_flow_lever'])}\n"
                        + f"   👔 <b>CEO/Mgmt:</b> {html.escape(ai['ceo_view'])}"
                    )
                    send_telegram_message(card)
                else:
                    send_telegram_message(
                        f"⚠️ Could not retrieve valid fundamentals for <b>{html.escape(arg)}</b>."
                    )

            elif cmd == "/macro":
                macro_blocks, _ = build_macro_report()
                send_telegram_message("\n".join(macro_blocks))

            elif cmd == "/aitrend":
                send_telegram_message("🤖 Scanning fresh trending private NSE stocks with AI...")
                trend_lines, _ = build_ai_trending_report(watchlist)
                send_telegram_message("\n".join(trend_lines))

            elif cmd == "/list":
                symbols = [t.replace(".NS", "") for t in watchlist]
                send_telegram_message(
                    f"📋 <b>Active Watchlist ({len(symbols)}):</b>\n<code>{', '.join(symbols)}</code>"
                )

            elif cmd == "/add" and arg:
                ns_symbol = f"{arg}.NS"
                if ns_symbol in watchlist:
                    send_telegram_message(
                        f"ℹ️ <b>{html.escape(arg)}</b> is already in <code>watchlist.txt</code>."
                    )
                else:
                    test_data = analyze_stock(ns_symbol)
                    if not test_data:
                        send_telegram_message(
                            f"❌ Invalid or unsupported NSE ticker: <b>{html.escape(arg)}</b>"
                        )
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
                    send_telegram_message(
                        f"ℹ️ <b>{html.escape(arg)}</b> was not found in <code>watchlist.txt</code>."
                    )
                elif len(watchlist) <= 1:
                    send_telegram_message(
                        "⚠️ Cannot remove the last remaining ticker from <code>watchlist.txt</code>."
                    )
                else:
                    remove_from_watchlist(arg)
                    watchlist = [t for t in watchlist if t != ns_symbol]
                    send_telegram_message(
                        f"🗑️ Removed <b>{html.escape(arg)}</b> from <code>watchlist.txt</code>."
                    )

            elif cmd == "/scan":
                force_scan = True
                send_telegram_message("🚀 Running full Defensive + AI Trending scan now...")

            elif cmd in ("/start", "/help"):
                help_text = (
                    "<b>🤖 NSE Defensive &amp; AI Analyst Bot Commands</b>\n"
                    "• <code>/check SYMBOL</code> — Valuation, Consider Rate, Cash Flow &amp; CEO view\n"
                    "• <code>/aitrend</code> — Discover &amp; AI-analyze fresh trending private NSE stocks\n"
                    "• <code>/macro</code> — Live USD/INR, Gold/Silver Futures &amp; BeES\n"
                    "• <code>/scan</code> — Run full watchlist + AI trending scan immediately\n"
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
    parser = argparse.ArgumentParser(description="NSE Defensive & AI Trending Stock Analyst")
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

    macro_blocks, macro_triggers = build_macro_report()
    ai_trending_lines, trending_buy_triggers = build_ai_trending_report(watchlist)

    green_stocks = [r for r in results if r["mos"] >= r["req_mos"] and r["defensive_pass"]]
    corp_action_stocks = [r for r in results if r["corp_actions"]]
    actionable_stocks = [
        r for r in results
        if (r["mos"] >= r["req_mos"] and r["defensive_pass"]) or r["corp_actions"]
    ]

    if not actionable_stocks and not macro_triggers and not trending_buy_triggers and not force_scan and not args.dry_run:
        print(
            f"No Buy-Zone stocks, Corporate Actions, Macro triggers, or AI Trending triggers found "
            f"({len(results)}/{len(watchlist)} scanned). Suppressing Telegram alert."
        )
        return

    def sort_key(item: dict):
        is_buy = (item["mos"] >= item["req_mos"] and item["defensive_pass"])
        return (is_buy, item["mos"])

    actionable_financials = sorted(
        [r for r in actionable_stocks if r["is_financial"]],
        key=sort_key,
        reverse=True,
    )
    actionable_non_financials = sorted(
        [r for r in actionable_stocks if not r["is_financial"]],
        key=sort_key,
        reverse=True,
    )
    total_parts = 2

    macro_badge = f" | Macro Zone: {html.escape(', '.join(macro_triggers))}" if macro_triggers else ""
    trend_badge = f" | AI Trend Buy: {len(trending_buy_triggers)}" if trending_buy_triggers else ""
    trigger_summary = (
        f"🔔 <b>Triggers:</b> {len(green_stocks)} Buy-Zone (🟢) | "
        f"{len(corp_action_stocks)} Corp Action(s){macro_badge}{trend_badge} "
        f"(Scanned: {len(results)}/{len(watchlist)})"
    )

    msg1_lines = [
        f"<b>🛡️ NSE Defensive &amp; AI Trending Alert — Part 1/{total_parts}</b>",
        trigger_summary + "\n",
        "\n".join(macro_blocks) + "\n",
    ]

    if actionable_financials:
        msg1_lines.append(f"<b>2️⃣ 🏦 ACTIONABLE BANKS, NBFCs &amp; INVITs ({len(actionable_financials)})</b>\n")
        for item in actionable_financials:
            msg1_lines.append(format_stock_block(item))

    if actionable_non_financials:
        msg1_lines.append(f"<b>3️⃣ 🏭 ACTIONABLE NON-FINANCIAL STOCKS ({len(actionable_non_financials)})</b>\n")
        for item in actionable_non_financials:
            msg1_lines.append(format_stock_block(item))

    if not actionable_stocks:
        msg1_lines.append("<i>No watchlist stocks are currently in their Buy-Zone or announcing corporate actions.</i>\n")

    send_telegram_message("\n".join(msg1_lines), dry_run=args.dry_run)

    # Part 2: Dynamic AI Trending Private NSE Stocks (Fundamentals, Cash Flow, CEO, Consider Rate & Verdict)
    time.sleep(0.5)
    msg2_lines = [
        f"<b>🛡️ NSE Defensive &amp; AI Trending Alert — Part 2/{total_parts}</b>\n",
        "\n".join(ai_trending_lines),
    ]
    send_telegram_message("\n".join(msg2_lines), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
