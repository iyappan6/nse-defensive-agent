import argparse
import csv
import datetime as dt
import html
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# Official FOMC 2026-2027 schedule + key U.S. macro releases
UPCOMING_MACRO_EVENTS: List[Tuple[str, str]] = [
    ("2026-12-04", "US Nonfarm Payrolls (NFP)"),
    ("2026-12-09", "FOMC Rate Decision & Dot Plot"),
    ("2026-12-23", "US PCE Inflation & GDP"),
    ("2027-01-27", "FOMC Rate Decision"),
    ("2027-03-17", "FOMC Rate Decision"),
    ("2027-04-28", "FOMC Rate Decision"),
    ("2027-06-09", "FOMC Rate Decision"),
    ("2027-07-28", "FOMC Rate Decision"),
    ("2027-09-15", "FOMC Rate Decision"),
    ("2027-10-27", "FOMC Strategy Meeting (No Rate Vote)"),
    ("2027-11-17", "FOMC Rate Decision"),
]

MACRO_ALIASES: Dict[str, str] = {
    "GOLD": "GC=F",
    "GC=F": "GC=F",
    "SILVER": "SI=F",
    "SI=F": "SI=F",
    "USDINR": "USDINR=X",
    "USD/INR": "USDINR=X",
    "USDINR=X": "USDINR=X",
    "DXY": "DX-Y.NYB",
    "DX-Y.NYB": "DX-Y.NYB",
    "GOLDBEES": "GOLDBEES.NS",
    "SILVERBEES": "SILVERBEES.NS",
    "TATSTEEL": "TATASTEEL.NS",
    "ZYDUSLIFGE": "ZYDUSLIFE.NS",
}

KNOWN_US_TICKERS = {
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "NVDA", "TSLA",
    "BRK-B", "JPM", "V", "MA", "JNJ", "UNH", "PG", "KO", "PEP", "WMT", "COST",
}

NEGATIVE_NEWS_PATTERNS = [
    (r"\b(fraud|scam|embezzle|money laundering|indict|sanction)\b", 35),
    (r"\b(auditor resign|resigned as auditor|cfo resign|ceo resign)\b", 25),
    (r"\b(pledge|pledged shares|default|insolvency|bankruptcy|downgrade)\b", 25),
    (r"\b(guidance cut|lowered guidance|profit warning|sec probe|rbi penalty|fine)\b", 15),
    (r"\b(recall|lawsuit|antitrust|strike|plant shutdown)\b", 12),
]

POSITIVE_NEWS_PATTERNS = [
    (r"\b(raised guidance|beat estimates|record profit|buyback|dividend hike)\b", 12),
    (r"\b(order win|contract win|new patent|approval)\b", 8),
]


@dataclass
class AssetScoreResult:
    input_name: str
    ticker: str
    asset_type: str          # BANK, NON_BANK, MACRO, INVALID
    sector_label: str
    fx_profile: str
    currency: str            # INR, USD, etc.
    price: float
    business_core_score: float
    growth_score: float
    sector_score: float
    fx_score: float
    fundamental_score: float
    rate_score: float
    technical_score: float
    overall_score: float
    ceiling_or_target: Optional[float]
    mos_or_edge_pct: Optional[float]
    starter_rate: Optional[float]
    bulk_rate: Optional[float]
    buy_tier: str
    max_stock_alloc_pct: float
    initial_tranche_pct: float
    decision: str
    holding_action: Optional[str]
    holding_pnl_pct: Optional[float]
    why_up: str
    why_down: str
    notes: List[str]


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, val)), 1)


def yf_call_with_retry(fn: Callable[[], Any], retries: int = 3, base_delay: float = 1.0) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(base_delay * (2 ** attempt))
    if last_exc:
        raise last_exc
    return None


def _ticker_has_price(candidate: str) -> bool:
    try:
        hist = yf_call_with_retry(
            lambda: yf.Ticker(candidate).history(period="5d", interval="1d"),
            retries=2,
            base_delay=0.5,
        )
        return (
            hist is not None
            and not hist.empty
            and "Close" in hist
            and not hist["Close"].dropna().empty
        )
    except Exception:
        return False


def _search_yahoo_symbol(query: str) -> Optional[str]:
    """Searches Yahoo Finance autocomplete API when input is a company name."""
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(query)}&quotesCount=5&newsCount=0"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        quotes = data.get("quotes") or []
        for q in quotes:
            sym = (q.get("symbol") or "").upper()
            if sym.endswith(".NS"):
                return sym
        for q in quotes:
            sym = (q.get("symbol") or "").upper()
            if sym and q.get("quoteType") in ("EQUITY", "ETF", "FUTURE", "CURRENCY"):
                return sym
    except Exception:
        pass
    return None


def resolve_ticker_symbol(raw_name: str, default_market: str = "NS") -> str:
    """Resolves bare stock names or aliases into valid yfinance symbols."""
    cleaned = raw_name.strip().upper()
    if cleaned in MACRO_ALIASES:
        return MACRO_ALIASES[cleaned]

    if any(cleaned.endswith(sfx) for sfx in (".NS", ".BO", "=F", "=X")) or cleaned.startswith("^"):
        return cleaned

    if cleaned in KNOWN_US_TICKERS:
        return cleaned

    if " " not in cleaned:
        if default_market.upper() == "NS":
            ns_candidate = f"{cleaned}.NS"
            if _ticker_has_price(ns_candidate):
                return ns_candidate
            if _ticker_has_price(cleaned):
                return cleaned
        else:
            if _ticker_has_price(cleaned):
                return cleaned
            ns_candidate = f"{cleaned}.NS"
            if _ticker_has_price(ns_candidate):
                return ns_candidate

    searched = _search_yahoo_symbol(raw_name.strip())
    if searched:
        return searched

    return f"{cleaned}.NS" if default_market.upper() == "NS" else cleaned


def load_overrides_json(path: str = "bank_metrics.json") -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    normalized: Dict[str, dict] = {}
    for k, v in data.items():
        key = k.strip().upper()
        normalized[key] = v
        if key.endswith(".NS"):
            normalized[key[:-3]] = v
        else:
            normalized[f"{key}.NS"] = v
    return normalized


def load_watchlist(path: str = "watchlist.txt") -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Watchlist not found: {path}")
    items: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            token = line.split(",")[0].strip()
            if token:
                items.append(token)
    return items


def load_holdings(path: str = "holdings.txt", default_market: str = "NS") -> Dict[str, dict]:
    holdings: Dict[str, dict] = {}
    if not os.path.exists(path):
        return holdings
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                resolved = resolve_ticker_symbol(parts[0], default_market=default_market)
                avg_price = _safe_float(parts[1])
                shares = _safe_float(parts[2], 0.0) if len(parts) > 2 else 0.0
                if avg_price and avg_price > 0:
                    holdings[resolved] = {"avg_price": avg_price, "shares": shares or 0.0}
    return holdings


def detect_currency(ticker: str, info: dict) -> str:
    cur = (info.get("currency") or "").upper().strip()
    if cur:
        return cur
    if ticker.endswith(".NS") or ticker.endswith(".BO") or ticker == "USDINR=X":
        return "INR"
    return "USD"


def currency_symbol(code: str) -> str:
    return {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(code.upper(), f"{code} ")


def _lookup_statement_row(df: Optional[pd.DataFrame], candidate_names: List[str]) -> Optional[float]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    index_map = {str(idx).strip().lower(): idx for idx in df.index}
    for name in candidate_names:
        key = name.strip().lower()
        if key in index_map:
            series = df.loc[index_map[key]].dropna()
            if not series.empty:
                val = _safe_float(series.iloc[0])
                if val is not None:
                    return val
    return None


def extract_statement_fallbacks(tk: yf.Ticker, info: dict) -> dict:
    ocf = _safe_float(info.get("operatingCashflow"))
    fcf = _safe_float(info.get("freeCashflow"))
    net_inc = _safe_float(info.get("netIncomeToCommon"))
    debt_to_eq = _safe_float(info.get("debtToEquity"))
    if debt_to_eq is not None and debt_to_eq > 10:
        debt_to_eq /= 100.0

    if ocf is None or fcf is None:
        for getter in (lambda: tk.cashflow, lambda: tk.quarterly_cashflow):
            try:
                cf_df = yf_call_with_retry(getter, retries=2, base_delay=0.6)
                if ocf is None:
                    ocf = _lookup_statement_row(
                        cf_df,
                        [
                            "Operating Cash Flow",
                            "Total Cash From Operating Activities",
                            "Cash Flow From Continuing Operating Activities",
                        ],
                    )
                if fcf is None:
                    fcf = _lookup_statement_row(cf_df, ["Free Cash Flow"])
                    if fcf is None and ocf is not None:
                        capex = _lookup_statement_row(cf_df, ["Capital Expenditure", "Capital Expenditures"])
                        if capex is not None:
                            fcf = ocf - abs(capex)
                if ocf is not None and fcf is not None:
                    break
            except Exception:
                pass

    if net_inc is None:
        for getter in (lambda: tk.income_stmt, lambda: tk.quarterly_income_stmt):
            try:
                inc_df = yf_call_with_retry(getter, retries=2, base_delay=0.6)
                net_inc = _lookup_statement_row(
                    inc_df,
                    [
                        "Net Income",
                        "Net Income Common Stockholders",
                        "Net Income From Continuing Operation Net Minority Interest",
                    ],
                )
                if net_inc is not None:
                    break
            except Exception:
                pass

    if debt_to_eq is None:
        for getter in (lambda: tk.balance_sheet, lambda: tk.quarterly_balance_sheet):
            try:
                bs_df = yf_call_with_retry(getter, retries=2, base_delay=0.6)
                total_debt = _lookup_statement_row(bs_df, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
                equity = _lookup_statement_row(
                    bs_df,
                    ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"],
                )
                if total_debt is not None and equity is not None and equity > 0:
                    debt_to_eq = total_debt / equity
                    break
            except Exception:
                pass

    return {"ocf": ocf, "fcf": fcf, "net_inc": net_inc, "debt_to_eq": debt_to_eq}


def get_upcoming_macro_alerts(window_days: int = 10) -> List[str]:
    today = dt.date.today()
    alerts: List[str] = []
    for date_str, label in UPCOMING_MACRO_EVENTS:
        ev_date = dt.date.fromisoformat(date_str)
        delta = (ev_date - today).days
        if 0 <= delta <= window_days:
            when = "TODAY" if delta == 0 else f"in {delta}d"
            alerts.append(f"Event {when}: {label} ({date_str})")
    return alerts


def get_macro_regime_context() -> dict:
    ctx = {
        "tnx": None,
        "tnx_rising": False,
        "dxy": None,
        "dxy_rising": False,
        "usdinr": None,
        "usdinr_sma20": None,
        "usdinr_rising": False,
    }
    try:
        tnx_df = yf_call_with_retry(lambda: yf.Ticker("^TNX").history(period="3mo", interval="1d"), retries=2)
        if tnx_df is not None and not tnx_df.empty and "Close" in tnx_df:
            tnx_hist = tnx_df["Close"].dropna()
            if len(tnx_hist) >= 20:
                last_tnx = _safe_float(tnx_hist.iloc[-1])
                sma_tnx = _safe_float(tnx_hist.rolling(20).mean().iloc[-1])
                if last_tnx is not None and sma_tnx is not None:
                    ctx["tnx"] = round(last_tnx, 2)
                    ctx["tnx_rising"] = last_tnx > sma_tnx

        dxy_df = yf_call_with_retry(lambda: yf.Ticker("DX-Y.NYB").history(period="3mo", interval="1d"), retries=2)
        if dxy_df is not None and not dxy_df.empty and "Close" in dxy_df:
            dxy_hist = dxy_df["Close"].dropna()
            if len(dxy_hist) >= 20:
                last_dxy = _safe_float(dxy_hist.iloc[-1])
                sma_dxy = _safe_float(dxy_hist.rolling(20).mean().iloc[-1])
                if last_dxy is not None and sma_dxy is not None:
                    ctx["dxy"] = round(last_dxy, 2)
                    ctx["dxy_rising"] = last_dxy > sma_dxy

        fx_df = yf_call_with_retry(lambda: yf.Ticker("USDINR=X").history(period="3mo", interval="1d"), retries=2)
        if fx_df is not None and not fx_df.empty and "Close" in fx_df:
            fx_hist = fx_df["Close"].dropna()
            if len(fx_hist) >= 20:
                last_fx = _safe_float(fx_hist.iloc[-1])
                sma_fx = _safe_float(fx_hist.rolling(20).mean().iloc[-1])
                if last_fx is not None and sma_fx is not None:
                    ctx["usdinr"] = round(last_fx, 2)
                    ctx["usdinr_sma20"] = round(sma_fx, 2)
                    ctx["usdinr_rising"] = last_fx > sma_fx
    except Exception:
        pass
    return ctx


def detect_asset_type(ticker: str, info: dict, meta: dict) -> str:
    explicit = (meta.get("type") or "").upper()
    if explicit in ("BANK", "NON_BANK", "MACRO"):
        return explicit
    macro_prefixes = ("GC=F", "SI=F", "USDINR", "DX-Y", "GOLDBEES", "SILVERBEES")
    if ticker.endswith("=F") or ticker.endswith("=X") or ticker.startswith(macro_prefixes):
        return "MACRO"
    sector = (info.get("sector") or "").lower()
    industry = (info.get("industry") or "").lower()
    if any(k in sector or k in industry for k in ("bank", "financial", "insurance", "credit", "nbfc")):
        return "BANK"
    return "NON_BANK"


def detect_fx_profile(ticker: str, currency: str, info: dict, meta: dict) -> str:
    explicit = (meta.get("fx_profile") or "").upper()
    valid = {"IT_EXPORTER", "PHARMA_EXPORTER", "IMPORTER", "DOMESTIC", "USD_NATIVE"}
    if explicit in valid:
        return explicit

    if currency == "USD" and not ticker.endswith(".NS") and not ticker.endswith(".BO"):
        return "USD_NATIVE"

    sector = (info.get("sector") or "").lower()
    industry = (info.get("industry") or "").lower()
    summary = (info.get("longBusinessSummary") or "").lower()

    if "technology" in sector or "software" in industry or "it services" in industry:
        return "IT_EXPORTER"
    if "drug" in industry or "pharma" in industry or "biotech" in industry or "healthcare" in sector:
        return "PHARMA_EXPORTER"
    if any(
        k in industry or k in summary
        for k in ("airline", "aviation", "refining", "oil & gas", "electronics", "specialty chemicals", "import")
    ):
        return "IMPORTER"
    if "export" in summary and ("auto" in industry or "industrial" in sector):
        return "PHARMA_EXPORTER"
    return "DOMESTIC"


def score_fx_sensitivity(fx_profile: str, meta: dict, macro_ctx: dict) -> Tuple[float, List[str]]:
    usdinr = macro_ctx.get("usdinr")
    usdinr_rising = macro_ctx.get("usdinr_rising", False)

    export_pct = _safe_float(meta.get("export_pct"))
    import_pct = _safe_float(meta.get("import_pct"))
    usd_debt_pct = _safe_float(meta.get("usd_debt_pct"))

    score = 60.0
    notes: List[str] = []

    if fx_profile == "USD_NATIVE":
        score = 68.0 if usdinr_rising else 58.0
        notes.append(f"FX[USD_NATIVE]: {'INR translation tailwind' if usdinr_rising else 'Neutral USD base'}")
        return _clamp(score), notes

    if usdinr is None:
        return 60.0, [f"FX[{fx_profile}]: USD/INR data unavailable"]

    net_fx_exposure = (
        (export_pct or 0.0) - (import_pct or 0.0)
        if (export_pct is not None or import_pct is not None)
        else None
    )

    if fx_profile == "IT_EXPORTER":
        if usdinr_rising:
            score += 16.0
            notes.append(f"FX[IT_EXPORTER]: Rising USD/INR ({usdinr}) boosts INR revenue & margins")
        else:
            score -= 10.0
            notes.append(f"FX[IT_EXPORTER]: Falling USD/INR ({usdinr}) headwind on INR conversion")
    elif fx_profile == "PHARMA_EXPORTER":
        if usdinr_rising:
            adj = 11.0 if (import_pct is None or import_pct < 35) else 6.0
            score += adj
            notes.append(f"FX[PHARMA_EXPORTER]: Rising USD/INR ({usdinr}) lifts export realization")
        else:
            score -= 6.0
            notes.append(f"FX[PHARMA_EXPORTER]: Stronger INR ({usdinr}) trims export realization")
    elif fx_profile == "IMPORTER":
        if usdinr_rising:
            score -= 16.0
            notes.append(f"FX[IMPORTER]: Rising USD/INR ({usdinr}) inflates USD input costs & squeezes margins")
        else:
            score += 14.0
            notes.append(f"FX[IMPORTER]: Falling USD/INR ({usdinr}) lowers landed import costs")
    else:
        score += 4.0
        notes.append(f"FX[DOMESTIC]: Insulated from direct USD/INR ({usdinr}) swings")

    if usd_debt_pct is not None and usd_debt_pct > 25.0 and usdinr_rising:
        score -= 10.0
        notes.append(f"High USD debt ({usd_debt_pct:.0f}%) amplifies FX risk")
    elif net_fx_exposure is not None:
        if net_fx_exposure > 30 and usdinr_rising:
            score += 5.0
        elif net_fx_exposure < -20 and usdinr_rising:
            score -= 6.0

    return _clamp(score), notes


def build_asset_drivers(ticker: str, asset_type: str, fx_profile: str, sector_label: str) -> Tuple[str, str]:
    if asset_type == "MACRO":
        if "GC=F" in ticker or "GOLD" in ticker:
            return (
                "Falling US real yields, Fed rate-cut pivot, weaker DXY, central bank buying, geopolitical stress, or rising USD/INR (for INR ETFs)",
                "Hawkish Fed rate hikes, rising 10Y Treasury yields, surging DXY, or cooling inflation",
            )
        if "SI=F" in ticker or "SILVER" in ticker:
            return (
                "Falling US real yields, weaker USD, industrial/solar demand surge, and gold breakout momentum",
                "Rising US bond yields, strong DXY, or global manufacturing slowdown",
            )
        if "USD" in ticker or "DX-Y" in ticker:
            return (
                "Hawkish US Fed / higher US 10Y yields, FII outflows from India, higher crude oil prices, or global risk-off",
                "Fed rate cuts / falling US yields, strong FII inflows into India, RBI dollar selling, or lower crude oil",
            )

    if asset_type == "BANK":
        return (
            "Strong credit growth, stable/expanding NIM, rising low-cost CASA deposits, low GNPA/NNPA, and falling credit costs",
            "Deposit competition squeezing NIM, rising unsecured/microfinance loan slippages, or RBI liquidity tightening",
        )

    if fx_profile == "IT_EXPORTER":
        return (
            "Rising USD/INR exchange rate, US enterprise tech spending recovery, large deal TCV wins, and high utilization",
            "Falling USD/INR (rupee appreciation), US client budget cuts/recession, wage inflation, or onshore cost spikes",
        )
    if fx_profile == "PHARMA_EXPORTER":
        return (
            "Rising USD/INR boosting export realizations, specialty/complex generic approvals, and clean USFDA inspections",
            "Falling USD/INR, US generic price erosion, USFDA import alerts, or rising imported API intermediate costs",
        )
    if fx_profile == "IMPORTER":
        return (
            "Falling USD/INR lowering dollar import bills, softer crude/commodity input prices, and strong retail pricing power",
            "Rising USD/INR inflating landed raw-material costs, crude oil spikes, and inability to pass costs to buyers",
        )
    if fx_profile == "USD_NATIVE":
        return (
            "AI/cloud revenue compounding, expanding operating margins, strong FCF buybacks, and lower US Treasury yields",
            "Antitrust/regulatory fines, heavy AI capex outpacing near-term monetization, or P/E multiple compression",
        )

    return (
        f"Domestic {sector_label} demand growth, order-book execution, operating margin expansion, and strong cash conversion",
        "Domestic slowdown, raw-material inflation, working capital stretch, or valuation multiple contraction",
    )


def fetch_news_risk(query_term: str) -> Tuple[int, List[str]]:
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query_term)}&hl=en-US&gl=US&ceid=US:en"
    penalty = 0
    bonus = 0
    notes: List[str] = []

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        headlines = [(item.findtext("title") or "").lower() for item in root.findall(".//item")[:12]]
        blob = " | ".join(headlines)

        for pattern, pts in NEGATIVE_NEWS_PATTERNS:
            if re.search(pattern, blob):
                penalty += pts
                notes.append(f"News risk (+{pts}): {pattern}")
        for pattern, pts in POSITIVE_NEWS_PATTERNS:
            if re.search(pattern, blob):
                bonus += pts
    except Exception:
        pass

    return max(0, min(60, penalty - bonus)), notes


def compute_rsi_14(closes: pd.Series) -> Optional[float]:
    if closes is None or len(closes) < 16:
        return None
    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return _safe_float(rsi.iloc[-1])


def score_technical(hist: Optional[pd.DataFrame], price: float) -> Tuple[float, dict, List[str]]:
    metrics = {"sma200": None, "ema50": None, "rsi14": None, "high_52w": None, "low_52w": None}
    if hist is None or not isinstance(hist, pd.DataFrame) or hist.empty or "Close" not in hist:
        return 50.0, metrics, ["Empty price history"]

    closes = hist["Close"].dropna()
    if len(closes) < 20 or price <= 0:
        return 50.0, metrics, ["Insufficient historical bars"]

    volumes = hist["Volume"].dropna() if "Volume" in hist else pd.Series(dtype=float)

    sma200 = _safe_float(closes.rolling(200).mean().iloc[-1]) if len(closes) >= 200 else None
    ema50 = _safe_float(closes.ewm(span=50, adjust=False).mean().iloc[-1]) if len(closes) >= 50 else None
    rsi14 = compute_rsi_14(closes)
    high_52w = _safe_float(closes.max())
    low_52w = _safe_float(closes.min())

    metrics.update({"sma200": sma200, "ema50": ema50, "rsi14": rsi14, "high_52w": high_52w, "low_52w": low_52w})

    score = 40.0
    notes: List[str] = []

    if sma200 is not None:
        if price >= sma200:
            score += 20
            notes.append(f"Above 200DMA ({sma200:.2f})")
        else:
            score -= 15
            notes.append(f"Below 200DMA ({sma200:.2f})")

    if ema50 is not None:
        score += 12 if price >= ema50 else -8

    if rsi14 is not None:
        if 35 <= rsi14 <= 60:
            score += 15
            notes.append(f"RSI {rsi14:.1f}")
        elif rsi14 > 75:
            score -= 12
            notes.append(f"Overbought RSI {rsi14:.1f}")
        elif rsi14 < 30:
            score += 5
            notes.append(f"Oversold RSI {rsi14:.1f}")

    if len(volumes) >= 20 and volumes.sum() > 0:
        avg_vol = _safe_float(volumes.iloc[-21:-1].mean())
        last_vol = _safe_float(volumes.iloc[-1])
        last_ret = _safe_float(closes.pct_change().iloc[-1], 0.0)
        if avg_vol and last_vol and avg_vol > 0:
            if last_ret > 0 and last_vol > 1.2 * avg_vol:
                score += 13
            elif last_ret < 0 and last_vol > 1.5 * avg_vol:
                score -= 12

    return _clamp(score), metrics, notes


def score_bank_sector(meta: dict, roe: Optional[float], roa: Optional[float]) -> Tuple[float, List[str]]:
    pts = 50.0
    notes: List[str] = []

    gnpa = _safe_float(meta.get("gnpa"))
    nnpa = _safe_float(meta.get("nnpa"))
    pcr = _safe_float(meta.get("pcr"))
    car = _safe_float(meta.get("car"))
    casa = _safe_float(meta.get("casa"))

    if gnpa is not None:
        if gnpa <= 2.0:
            pts += 12
        elif gnpa > 4.0:
            pts -= 18
            notes.append(f"High GNPA {gnpa:.1f}%")
    if nnpa is not None:
        if nnpa <= 0.6:
            pts += 14
        elif nnpa > 1.5:
            pts -= 18
            notes.append(f"High NNPA {nnpa:.2f}%")
    if pcr is not None:
        if pcr >= 70.0:
            pts += 10
        elif pcr < 60.0:
            pts -= 12
            notes.append(f"Low PCR {pcr:.1f}%")
    if car is not None:
        if car >= 15.0:
            pts += 10
        elif car < 12.0:
            pts -= 14
            notes.append(f"Low CAR {car:.1f}%")
    if casa is not None:
        if casa >= 40.0:
            pts += 10
        elif casa < 25.0:
            pts -= 8
            notes.append(f"Low CASA {casa:.1f}%")

    if roa is not None and roa >= 1.2:
        pts += 6
    if roe is not None and roe >= 14.0:
        pts += 6

    return _clamp(pts), notes


def compute_buy_tiers_and_sizing(
    price: float,
    ceiling: Optional[float],
    fundamental_score: float,
    technical_score: float,
    overall_score: float,
    news_penalty: int,
    decision: str,
    is_mid_or_small_cap: bool = False,
) -> dict:
    if ceiling is None or ceiling <= 0 or price <= 0:
        return {
            "starter_rate": None,
            "bulk_rate": None,
            "buy_tier": "NO_TARGET",
            "max_stock_alloc_pct": 0.0,
            "initial_tranche_pct": 0.0,
        }

    starter_rate = round(ceiling * 0.90, 2)
    bulk_rate = round(ceiling * (0.65 if is_mid_or_small_cap else 0.75), 2)

    if overall_score >= 80:
        max_alloc = 8.0
    elif overall_score >= 70:
        max_alloc = 6.5
    elif overall_score >= 60:
        max_alloc = 5.0
    else:
        max_alloc = 0.0

    if news_penalty >= 30 or fundamental_score < 55:
        buy_tier = "AVOID (0 Shares)"
        tranche_pct = 0.0
    elif price <= bulk_rate and fundamental_score >= 65 and technical_score >= 50:
        buy_tier = f"BULK BUY (<= {bulk_rate:.2f})"
        tranche_pct = round(max_alloc * 0.50, 2) if decision == "TIME TO BUY" else round(max_alloc * 0.35, 2)
    elif price <= starter_rate and fundamental_score >= 60:
        buy_tier = f"1-2 SHARES STARTER (<= {starter_rate:.2f})"
        tranche_pct = 1.0
    else:
        buy_tier = f"WAIT (1-2sh <= {starter_rate:.2f} | Bulk <= {bulk_rate:.2f})"
        tranche_pct = 0.0

    return {
        "starter_rate": starter_rate,
        "bulk_rate": bulk_rate,
        "buy_tier": buy_tier,
        "max_stock_alloc_pct": max_alloc,
        "initial_tranche_pct": tranche_pct,
    }


def evaluate_holding_action(
    holding: Optional[dict],
    price: float,
    fundamental_score: float,
    sector_score: float,
    news_penalty: int,
    mos_pct: Optional[float],
    rsi14: Optional[float],
    sma200: Optional[float],
) -> Tuple[Optional[str], Optional[float], List[str]]:
    if not holding or price <= 0:
        return None, None, []

    avg_price = holding["avg_price"]
    pnl_pct = round(((price - avg_price) / avg_price) * 100.0, 1)
    notes: List[str] = []

    if fundamental_score < 45 or sector_score < 35 or news_penalty >= 30:
        notes.append(f"HOLDING SELL TRIGGER: Thesis/governance break (PnL {pnl_pct:+.1f}%)")
        return "SELL", pnl_pct, notes

    overvalued_30 = mos_pct is not None and mos_pct <= -30.0
    overbought_or_breakdown = (rsi14 is not None and rsi14 > 72.0) or (sma200 is not None and price < sma200)
    if overvalued_30 and overbought_or_breakdown:
        notes.append(f"HOLDING TRIM TRIGGER: >30% above ceiling & RSI/200DMA warning (PnL {pnl_pct:+.1f}%)")
        return "TRIM", pnl_pct, notes

    notes.append(f"Holding PnL: {pnl_pct:+.1f}% (Avg {avg_price:.2f})")
    return "HOLD", pnl_pct, notes


def evaluate_macro_asset(
    input_name: str,
    ticker: str,
    currency: str,
    hist: Optional[pd.DataFrame],
    price: float,
    macro_ctx: dict,
    calendar_alerts: List[str],
    holding: Optional[dict],
) -> AssetScoreResult:
    tech_score, t_metrics, notes = score_technical(hist, price)
    news_penalty, news_notes = fetch_news_risk(f"{ticker} gold silver dollar fed interest rate")
    notes.extend(news_notes)

    sma200 = t_metrics["sma200"]
    high_52w = t_metrics["high_52w"]
    low_52w = t_metrics["low_52w"]

    rate_pts = 50.0
    edge_pct: Optional[float] = None
    target_val: Optional[float] = sma200

    if high_52w and low_52w and high_52w > low_52w and price > 0:
        range_pos = (price - low_52w) / (high_52w - low_52w)
        rate_pts = 85.0 - (range_pos * 55.0)
        if sma200 and sma200 > 0:
            edge_pct = round(((sma200 - price) / sma200) * 100.0, 1)

    is_usd_asset = any(k in ticker for k in ("USD", "DX-Y"))
    is_bullion = any(k in ticker for k in ("GC=F", "SI=F", "GOLD", "SILVER"))

    tnx_rising = macro_ctx.get("tnx_rising", False)
    dxy_rising = macro_ctx.get("dxy_rising", False)
    usdinr_rising = macro_ctx.get("usdinr_rising", False)
    tnx_val = macro_ctx.get("tnx")
    dxy_val = macro_ctx.get("dxy")
    usdinr_val = macro_ctx.get("usdinr")

    regime_adj = 0.0
    fx_pts = 60.0
    if is_bullion:
        if tnx_rising and dxy_rising:
            regime_adj = -14.0
            notes.append(f"Macro headwind: 10Y({tnx_val}%) & DXY({dxy_val}) rising")
        elif not tnx_rising and not dxy_rising and tnx_val is not None and dxy_val is not None:
            regime_adj = 12.0
            notes.append(f"Macro tailwind: 10Y({tnx_val}%) & DXY({dxy_val}) easing")
        elif tnx_rising or dxy_rising:
            regime_adj = -6.0
            notes.append("Mixed yield/DXY pressure on bullion")

        if currency == "INR":
            fx_pts = 72.0 if usdinr_rising else 54.0
            notes.append(
                f"INR bullion unit: {'USD/INR rising cushions local rate' if usdinr_rising else 'Stronger INR caps local upside'}"
            )
        else:
            fx_pts = 52.0 if dxy_rising else 70.0
            notes.append("USD COMEX unit (do not compare directly to INR ETFs)")
    elif is_usd_asset:
        if tnx_rising:
            regime_adj = 12.0
            fx_pts = 76.0
            notes.append(f"Rate differential boost: 10Y yield rising ({tnx_val}%), USD/INR={usdinr_val}")
        elif tnx_val is not None:
            regime_adj = -6.0
            fx_pts = 50.0
            notes.append(f"Yields softening ({tnx_val}%), USD momentum capped")

    if calendar_alerts:
        notes.append(calendar_alerts[0])

    rate_score = _clamp(rate_pts + regime_adj)
    fx_score = _clamp(fx_pts)
    sector_score = _clamp(0.55 * tech_score + 0.45 * rate_score - news_penalty * 0.5)
    business_core_score = sector_score
    growth_score = _clamp(50.0 + (15.0 if (sma200 and price >= sma200) else -10.0) + (regime_adj * 0.5))
    fundamental_score = _clamp(0.45 * sector_score + 0.30 * rate_score + 0.25 * fx_score)
    overall_score = _clamp(
        0.25 * fundamental_score
        + 0.25 * technical_score
        + 0.20 * sector_score
        + 0.15 * rate_score
        + 0.15 * fx_score
    )

    if news_penalty >= 30:
        decision = "AVOID"
    elif tech_score >= 60 and rate_score >= 55:
        decision = "TIME TO BUY"
    else:
        decision = "WAIT AND SEE"

    starter_rate = round(sma200 * 0.99, 2) if sma200 else None
    bulk_rate = round(sma200 * 0.95, 2) if sma200 else None
    buy_tier = (
        f"BULK ACCUMULATE (<= {bulk_rate:.2f})"
        if (bulk_rate and price <= bulk_rate and decision == "TIME TO BUY")
        else (f"1-2 UNITS STARTER (<= {starter_rate:.2f})" if starter_rate else "MACRO_TRACK")
    )

    hold_act, hold_pnl, hold_notes = evaluate_holding_action(
        holding, price, fundamental_score, sector_score, news_penalty, edge_pct, t_metrics["rsi14"], sma200
    )
    notes.extend(hold_notes)
    why_up, why_down = build_asset_drivers(ticker, "MACRO", "MACRO_FX", "Macro")

    return AssetScoreResult(
        input_name=input_name.upper(),
        ticker=ticker,
        asset_type="MACRO",
        sector_label="Macro / Commodity / FX",
        fx_profile="MACRO_FX",
        currency=currency,
        price=round(price, 2),
        business_core_score=business_core_score,
        growth_score=growth_score,
        sector_score=sector_score,
        fx_score=fx_score,
        fundamental_score=fundamental_score,
        rate_score=rate_score,
        technical_score=technical_score,
        overall_score=overall_score,
        ceiling_or_target=round(target_val, 2) if target_val else None,
        mos_or_edge_pct=edge_pct,
        starter_rate=starter_rate,
        bulk_rate=bulk_rate,
        buy_tier=buy_tier,
        max_stock_alloc_pct=10.0 if decision == "TIME TO BUY" else 0.0,
        initial_tranche_pct=3.0 if decision == "TIME TO BUY" else 0.0,
        decision=decision,
        holding_action=hold_act,
        holding_pnl_pct=hold_pnl,
        why_up=why_up,
        why_down=why_down,
        notes=notes,
    )


def evaluate_entry(
    raw_name: str,
    overrides: Dict[str, dict],
    macro_ctx: dict,
    calendar_alerts: List[str],
    holdings: Dict[str, dict],
    default_market: str = "NS",
) -> AssetScoreResult:
    ticker = resolve_ticker_symbol(raw_name, default_market=default_market)
    meta = dict(overrides.get(ticker, overrides.get(raw_name.strip().upper(), {})))
    holding = holdings.get(ticker)

    tk = yf.Ticker(ticker)
    info = yf_call_with_retry(lambda: tk.info or {}, retries=3, base_delay=0.8)
    hist = yf_call_with_retry(lambda: tk.history(period="1y", interval="1d"), retries=3, base_delay=0.8)

    currency = detect_currency(ticker, info)
    price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and hist is not None and not hist.empty and "Close" in hist:
        closes = hist["Close"].dropna()
        if not closes.empty:
            price = _safe_float(closes.iloc[-1])
    price = price or 0.0

    # Invalid / delisted / typo symbol guard
    if price <= 0:
        why_up, why_down = build_asset_drivers(ticker, "NON_BANK", "DOMESTIC", "Unknown")
        return AssetScoreResult(
            input_name=raw_name.strip().upper(),
            ticker=ticker,
            asset_type="INVALID",
            sector_label="Unresolved / Delisted",
            fx_profile="N/A",
            currency=currency,
            price=0.0,
            business_core_score=0.0,
            growth_score=0.0,
            sector_score=0.0,
            fx_score=0.0,
            fundamental_score=0.0,
            rate_score=0.0,
            technical_score=0.0,
            overall_score=0.0,
            ceiling_or_target=None,
            mos_or_edge_pct=None,
            starter_rate=None,
            bulk_rate=None,
            buy_tier="INVALID_TICKER",
            max_stock_alloc_pct=0.0,
            initial_tranche_pct=0.0,
            decision="INVALID",
            holding_action=None,
            holding_pnl_pct=None,
            why_up=why_up,
            why_down=why_down,
            notes=[f"Symbol not found or delisted: {ticker}"],
        )

    asset_type = detect_asset_type(ticker, info, meta)
    if asset_type == "MACRO":
        return evaluate_macro_asset(raw_name, ticker, currency, hist, price, macro_ctx, calendar_alerts, holding)

    sector_label = info.get("sector") or ("Banking & Financials" if asset_type == "BANK" else "General Equity")
    fx_profile = detect_fx_profile(ticker, currency, info, meta)
    company_name = info.get("shortName") or info.get("longName") or ticker
    news_penalty, notes = fetch_news_risk(f"{company_name} stock")

    stmt_data = extract_statement_fallbacks(tk, info)
    ocf = stmt_data["ocf"]
    fcf = stmt_data["fcf"]
    net_inc = stmt_data["net_inc"]
    debt_to_eq = stmt_data["debt_to_eq"]

    roe = _safe_float(info.get("returnOnEquity"))
    if roe is not None and abs(roe) <= 1.5:
        roe *= 100.0
    roa = _safe_float(info.get("returnOnAssets"))
    if roa is not None and abs(roa) <= 1.5:
        roa *= 100.0
    op_margin = _safe_float(info.get("operatingMargins"))
    if op_margin is not None and abs(op_margin) <= 1.5:
        op_margin *= 100.0

    fx_score, fx_notes = score_fx_sensitivity(fx_profile, meta, macro_ctx)
    notes.extend(fx_notes)

    core_pts = 50.0
    if asset_type == "NON_BANK":
        if roe is not None:
            core_pts += 15 if roe >= 15 else (-15 if roe < 8 else 0)
        if op_margin is not None:
            core_pts += 12 if op_margin >= 15 else (-10 if op_margin < 5 else 0)
        if ocf is not None and net_inc is not None and net_inc > 0:
            ratio = ocf / net_inc
            core_pts += 15 if ratio >= 0.85 else (-15 if ratio < 0.5 else 0)
        if fcf is not None:
            core_pts += 8 if fcf > 0 else -8
    else:
        if roa is not None:
            core_pts += 18 if roa >= 1.2 else (-15 if roa < 0.6 else 0)
        if roe is not None:
            core_pts += 17 if roe >= 14 else (-12 if roe < 9 else 0)

    business_core_score = _clamp(core_pts - news_penalty)

    rev_g = _safe_float(info.get("revenueGrowth"))
    if rev_g is not None and abs(rev_g) <= 2.0:
        rev_g *= 100.0
    earn_g = _safe_float(info.get("earningsGrowth"))
    if earn_g is not None and abs(earn_g) <= 2.0:
        earn_g *= 100.0

    growth_pts = 50.0
    if rev_g is not None:
        growth_pts += 22 if rev_g >= 15 else (12 if rev_g >= 8 else (-18 if rev_g < 0 else 0))
    if earn_g is not None:
        growth_pts += 23 if earn_g >= 15 else (12 if earn_g >= 8 else (-20 if earn_g < 0 else 0))
    growth_score = _clamp(growth_pts)

    if asset_type == "BANK":
        sector_score, sec_notes = score_bank_sector(meta, roe, roa)
        notes.extend(sec_notes)
    else:
        sec_pts = 50.0
        if debt_to_eq is not None:
            sec_pts += 22 if debt_to_eq <= 0.5 else (5 if debt_to_eq <= 1.0 else -20)
        curr_ratio = _safe_float(info.get("currentRatio"))
        if curr_ratio is not None:
            sec_pts += 12 if 1.2 <= curr_ratio <= 3.0 else (-12 if curr_ratio < 1.0 else 0)
        if op_margin is not None and op_margin >= 15:
            sec_pts += 10
        sector_score = _clamp(sec_pts - news_penalty * 0.5)

    fundamental_score = _clamp(
        0.35 * business_core_score
        + 0.25 * growth_score
        + 0.25 * sector_score
        + 0.15 * fx_score
    )

    eps = _safe_float(info.get("trailingEps"))
    bvps = _safe_float(info.get("bookValue"))
    pe = _safe_float(info.get("trailingPE") or info.get("forwardPE"))
    pb = _safe_float(info.get("priceToBook"))

    ceiling: Optional[float] = None
    if asset_type == "NON_BANK" and eps and eps > 0:
        fair_pe = 18.0 if fundamental_score >= 70 else 13.0
        ceiling = eps * fair_pe
    elif asset_type == "BANK" and bvps and bvps > 0:
        nnpa = _safe_float(meta.get("nnpa"), 0.5)
        adj_bvps = bvps * max(0.75, 1.0 - max(0.0, (nnpa - 1.0) * 0.08))
        roe_val = roe or 12.0
        fair_pb = 2.2 if roe_val >= 16 else (1.5 if roe_val >= 12 else 1.0)
        ceiling = adj_bvps * fair_pb

    mos_pct: Optional[float] = None
    rate_pts = 50.0
    if ceiling and ceiling > 0 and price > 0:
        mos_pct = round((1.0 - (price / ceiling)) * 100.0, 1)
        if mos_pct >= 25:
            rate_pts = 92.0
        elif mos_pct >= 15:
            rate_pts = 78.0
        elif mos_pct >= 0:
            rate_pts = 60.0
        elif mos_pct >= -20:
            rate_pts = 40.0
        else:
            rate_pts = 20.0
    else:
        if pe and pe > 0:
            rate_pts += 15 if pe <= 18 else (-15 if pe > 35 else 0)
        if pb and pb > 0:
            rate_pts += 10 if pb <= 2.5 else (-10 if pb > 6 else 0)

    rate_score = _clamp(rate_pts)

    technical_score, t_metrics, tech_notes = score_technical(hist, price)
    notes.extend(tech_notes)

    overall_score = _clamp(
        0.25 * fundamental_score
        + 0.20 * business_core_score
        + 0.15 * sector_score
        + 0.15 * growth_score
        + 0.10 * fx_score
        + 0.08 * rate_score
        + 0.07 * technical_score
    )

    if news_penalty >= 30 or fundamental_score < 45 or sector_score < 35:
        decision = "AVOID"
    elif (mos_pct is not None and mos_pct >= 20) and fundamental_score >= 60 and technical_score >= 55:
        decision = "TIME TO BUY"
    elif fundamental_score >= 55 and (mos_pct is None or mos_pct < 20 or technical_score < 55):
        decision = "WAIT AND SEE"
    else:
        decision = "AVOID"

    mkt_cap = _safe_float(info.get("marketCap"), 0.0) or 0.0
    cap_threshold = 400_000_000_000 if currency == "INR" else 5_000_000_000
    is_mid_small = 0 < mkt_cap < cap_threshold

    tiers = compute_buy_tiers_and_sizing(
        price=price,
        ceiling=ceiling,
        fundamental_score=fundamental_score,
        technical_score=technical_score,
        overall_score=overall_score,
        news_penalty=news_penalty,
        decision=decision,
        is_mid_or_small_cap=is_mid_small,
    )

    hold_act, hold_pnl, hold_notes = evaluate_holding_action(
        holding=holding,
        price=price,
        fundamental_score=fundamental_score,
        sector_score=sector_score,
        news_penalty=news_penalty,
        mos_pct=mos_pct,
        rsi14=t_metrics["rsi14"],
        sma200=t_metrics["sma200"],
    )
    notes.extend(hold_notes)
    why_up, why_down = build_asset_drivers(ticker, asset_type, fx_profile, sector_label)

    return AssetScoreResult(
        input_name=raw_name.strip().upper(),
        ticker=ticker,
        asset_type=asset_type,
        sector_label=sector_label,
        fx_profile=fx_profile,
        currency=currency,
        price=round(price, 2),
        business_core_score=business_core_score,
        growth_score=growth_score,
        sector_score=sector_score,
        fx_score=fx_score,
        fundamental_score=fundamental_score,
        rate_score=rate_score,
        technical_score=technical_score,
        overall_score=overall_score,
        ceiling_or_target=round(ceiling, 2) if ceiling else None,
        mos_or_edge_pct=mos_pct,
        starter_rate=tiers["starter_rate"],
        bulk_rate=tiers["bulk_rate"],
        buy_tier=tiers["buy_tier"],
        max_stock_alloc_pct=tiers["max_stock_alloc_pct"],
        initial_tranche_pct=tiers["initial_tranche_pct"],
        decision=decision,
        holding_action=hold_act,
        holding_pnl_pct=hold_pnl,
        why_up=why_up,
        why_down=why_down,
        notes=notes,
    )


def check_portfolio_fx_diversification(results: List[AssetScoreResult]) -> str:
    equities = [r for r in results if r.asset_type in ("BANK", "NON_BANK")]
    if not equities:
        return "No equity tickers to evaluate FX diversification."
    total = len(equities)
    exporters = sum(1 for r in equities if r.fx_profile in ("IT_EXPORTER", "PHARMA_EXPORTER"))
    domestic_or_imp = sum(1 for r in equities if r.fx_profile in ("DOMESTIC", "IMPORTER"))
    usd_native = sum(1 for r in equities if r.fx_profile == "USD_NATIVE")

    exp_pct = round((exporters / total) * 100)
    dom_pct = round((domestic_or_imp / total) * 100)
    usd_pct = round((usd_native / total) * 100)

    if exp_pct > 65:
        return f"FX Warning: {exp_pct}% Exporters (over-exposed if INR appreciates)"
    if dom_pct > 75:
        return f"FX Warning: {dom_pct}% Domestic/Importers (add IT/Pharma exporters for USD hedge)"
    return f"Natural FX Balance: {exp_pct}% Exporters | {dom_pct}% Domestic/Importers | {usd_pct}% US Native"


def load_last_logged_scores(csv_path: str = "score_history.csv") -> Dict[str, dict]:
    latest: Dict[str, dict] = {}
    if not os.path.exists(csv_path):
        return latest
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tk = (row.get("ticker") or "").upper()
                if tk:
                    latest[tk] = {
                        "decision": row.get("decision", ""),
                        "overall_score": _safe_float(row.get("overall_score"), 0.0),
                        "holding_action": row.get("holding_action", ""),
                    }
    except Exception:
        pass
    return latest


def append_score_history(results: List[AssetScoreResult], csv_path: str = "score_history.csv") -> None:
    valid_results = [r for r in results if r.decision != "INVALID"]
    if not valid_results:
        return
    file_exists = os.path.exists(csv_path)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    fieldnames = [
        "timestamp", "input_name", "ticker", "asset_type", "fx_profile", "currency",
        "price", "overall_score", "fundamental_score", "business_core_score",
        "growth_score", "sector_score", "fx_score", "rate_score", "technical_score",
        "ceiling_or_target", "mos_or_edge_pct", "starter_rate", "bulk_rate",
        "decision", "holding_action",
    ]
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for r in valid_results:
            writer.writerow(
                {
                    "timestamp": ts,
                    "input_name": r.input_name,
                    "ticker": r.ticker,
                    "asset_type": r.asset_type,
                    "fx_profile": r.fx_profile,
                    "currency": r.currency,
                    "price": r.price,
                    "overall_score": r.overall_score,
                    "fundamental_score": r.fundamental_score,
                    "business_core_score": r.business_core_score,
                    "growth_score": r.growth_score,
                    "sector_score": r.sector_score,
                    "fx_score": r.fx_score,
                    "rate_score": r.rate_score,
                    "technical_score": r.technical_score,
                    "ceiling_or_target": r.ceiling_or_target,
                    "mos_or_edge_pct": r.mos_or_edge_pct,
                    "starter_rate": r.starter_rate,
                    "bulk_rate": r.bulk_rate,
                    "decision": r.decision,
                    "holding_action": r.holding_action or "",
                }
            )


def has_meaningful_change(results: List[AssetScoreResult], prev_scores: Dict[str, dict]) -> bool:
    if any(r.decision == "INVALID" for r in results):
        return True
    if not prev_scores:
        return True
    for r in results:
        if r.decision == "INVALID":
            continue
        prev = prev_scores.get(r.ticker)
        if not prev:
            return True
        if r.decision != prev.get("decision"):
            return True
        if (r.holding_action or "") != (prev.get("holding_action") or ""):
            return True
        if abs(r.overall_score - (prev.get("overall_score") or 0.0)) >= 2.0:
            return True
    return False


def format_telegram_message(
    results: List[AssetScoreResult],
    macro_ctx: dict,
    calendar_alerts: List[str],
    fx_div_summary: str,
) -> str:
    esc = html.escape
    lines = ["<b>Workflow, FX &amp; Macro Briefing</b>", ""]

    tnx_str = f"{macro_ctx['tnx']}% ({'↑' if macro_ctx['tnx_rising'] else '↓'})" if macro_ctx.get("tnx") else "N/A"
    dxy_str = f"{macro_ctx['dxy']} ({'↑' if macro_ctx['dxy_rising'] else '↓'})" if macro_ctx.get("dxy") else "N/A"
    fx_str = f"₹{macro_ctx['usdinr']} ({'↑' if macro_ctx['usdinr_rising'] else '↓'})" if macro_ctx.get("usdinr") else "N/A"
    lines.append(
        f"<b>Macro &amp; FX:</b> US 10Y: <code>{esc(tnx_str)}</code> | "
        f"DXY: <code>{esc(dxy_str)}</code> | USD/INR: <code>{esc(fx_str)}</code>"
    )
    lines.append(f"<b>Portfolio FX:</b> {esc(fx_div_summary)}")

    if calendar_alerts:
        lines.append("<b>Upcoming Catalysts (Next 10d):</b>")
        for alert in calendar_alerts:
            lines.append(f"• {esc(alert)}")
    lines.append("")

    for r in results:
        if r.decision == "INVALID":
            lines.append(
                f"<b>{esc(r.input_name)}</b> (<code>{esc(r.ticker)}</code>) | "
                f"<b>INVALID SYMBOL</b> — check spelling in watchlist.txt"
            )
            lines.append("")
            continue

        sym = currency_symbol(r.currency)
        mos_str = f"{r.mos_or_edge_pct:+.1f}%" if r.mos_or_edge_pct is not None else "N/A"
        tgt_str = f"{sym}{r.ceiling_or_target:.2f}" if r.ceiling_or_target is not None else "N/A"
        st_str = f"{sym}{r.starter_rate:.2f}" if r.starter_rate is not None else "N/A"
        bk_str = f"{sym}{r.bulk_rate:.2f}" if r.bulk_rate is not None else "N/A"
        hold_badge = f" | Holding: <b>{esc(r.holding_action)}</b>" if r.holding_action else ""

        lines.append(
            f"<b>{esc(r.input_name)}</b> (<code>{esc(r.ticker)}</code> | <code>{esc(r.asset_type)}</code> | <code>{esc(r.fx_profile)}</code>) | <b>{esc(r.decision)}</b>{hold_badge}\n"
            f"Px: <code>{esc(sym)}{r.price:.2f}</code> | Ceil: <code>{esc(tgt_str)}</code> (<code>{esc(mos_str)}</code>) | 1-2sh: <code>{esc(st_str)}</code> | Bulk: <code>{esc(bk_str)}</code>\n"
            f"All: <code>{r.overall_score}</code> | Fund: <code>{r.fundamental_score}</code> | Core: <code>{r.business_core_score}</code> | "
            f"Grw: <code>{r.growth_score}</code> | Sec: <code>{r.sector_score}</code> | FX: <code>{r.fx_score}</code> | Rate: <code>{r.rate_score}</code> | Tech: <code>{r.technical_score}</code>"
        )
        if r.max_stock_alloc_pct > 0:
            lines.append(f"  <i>Sizing: Max {r.max_stock_alloc_pct}% cap | Initial tranche: {r.initial_tranche_pct}%</i>")
        lines.append(f"  <b>Why Up:</b> {esc(r.why_up)}")
        lines.append(f"  <b>Why Down:</b> {esc(r.why_down)}")
        if r.notes:
            lines.append(f"  <i>{esc('; '.join(r.notes[:3]))}</i>")
        lines.append("")

    return "\n".join(lines).strip()


def send_telegram_message(text: str, bot_token: Optional[str] = None, chat_id: Optional[str] = None) -> bool:
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    cid = chat_id or os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not cid:
        print("Telegram skipped: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks: List[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > 3800 and current:
            chunks.append(current.strip())
            current = ""
        current += line
    if current.strip():
        chunks.append(current.strip())

    for chunk in chunks:
        payload = urllib.parse.urlencode(
            {"chat_id": cid, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": "true"}
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    return False
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"Telegram HTTP {e.code} error: {err_body}")
            raise
    return True


def run_all(
    watchlist_path: str = "watchlist.txt",
    holdings_path: str = "holdings.txt",
    history_csv: str = "score_history.csv",
    default_market: str = "NS",
    send_tg: bool = True,
    force_tg: bool = False,
) -> pd.DataFrame:
    raw_names = load_watchlist(watchlist_path)
    overrides = load_overrides_json()
    holdings = load_holdings(holdings_path, default_market=default_market)
    prev_scores = load_last_logged_scores(history_csv)

    macro_ctx = get_macro_regime_context()
    calendar_alerts = get_upcoming_macro_alerts(window_days=10)

    results = [
        evaluate_entry(name, overrides, macro_ctx, calendar_alerts, holdings, default_market=default_market)
        for name in raw_names
    ]
    fx_div_summary = check_portfolio_fx_diversification(results)

    df = pd.DataFrame(
        [
            {
                "Input": r.input_name,
                "Ticker": r.ticker,
                "Type": r.asset_type,
                "FX_Profile": r.fx_profile,
                "Ccy": r.currency,
                "Price": r.price,
                "Core": r.business_core_score,
                "Growth": r.growth_score,
                "Sector": r.sector_score,
                "FX": r.fx_score,
                "Fund": r.fundamental_score,
                "Rate": r.rate_score,
                "Tech": r.technical_score,
                "Overall": r.overall_score,
                "Ceiling": r.ceiling_or_target,
                "MoS%": r.mos_or_edge_pct,
                "1-2ShRate": r.starter_rate,
                "BulkRate": r.bulk_rate,
                "Decision": r.decision,
                "Holding": r.holding_action or "-",
            }
            for r in results
        ]
    )

    if calendar_alerts:
        print("=== UPCOMING MACRO CATALYSTS ===")
        for a in calendar_alerts:
            print(" -", a)
    print(
        f"Macro & FX Regime -> 10Y Yield: {macro_ctx.get('tnx')} | DXY: {macro_ctx.get('dxy')} | "
        f"USD/INR: {macro_ctx.get('usdinr')} ({'Rising' if macro_ctx.get('usdinr_rising') else 'Falling'})"
    )
    print(f"Portfolio FX Check -> {fx_div_summary}\n")

    if results:
        should_send = force_tg or has_meaningful_change(results, prev_scores)
        append_score_history(results, history_csv)

        if send_tg and should_send:
            msg = format_telegram_message(results, macro_ctx, calendar_alerts, fx_div_summary)
            send_telegram_message(msg)
        elif send_tg and not should_send:
            print("Telegram alert suppressed (no decision or >=2pt score change since last run).")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock, Bank, FX & Macro Workflow Scorer")
    parser.add_argument("--watchlist", default="watchlist.txt", help="Path to watchlist.txt")
    parser.add_argument("--holdings", default="holdings.txt", help="Path to holdings.txt")
    parser.add_argument("--history", default="score_history.csv", help="Path to score_history.csv")
    parser.add_argument("--default-market", default="NS", choices=["NS", "US"], help="Default market for bare tickers")
    parser.add_argument("--no-tg", action="store_true", help="Disable Telegram notification")
    parser.add_argument("--force-tg", action="store_true", help="Send Telegram even if scores are unchanged")
    args = parser.parse_args()

    out_df = run_all(
        watchlist_path=args.watchlist,
        holdings_path=args.holdings,
        history_csv=args.history,
        default_market=args.default_market,
        send_tg=not args.no_tg,
        force_tg=args.force_tg,
    )
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)
    print(out_df.to_string(index=False))
