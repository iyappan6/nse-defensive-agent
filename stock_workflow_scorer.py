import argparse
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

# Screener universe restricted strictly to GOLD, EXPORT (IT/Pharma), and OIL themes
NSE_GOLD_EXPORT_OIL_UNIVERSE: List[str] = [
    # Gold (Loan NBFCs & Jewellery)
    "MUTHOOTFIN", "MANAPPURAM", "TITAN", "KALYANKJIL",
    # Exporters (IT & Pharma)
    "TCS", "INFY", "HCLTECH", "WIPRO", "PERSISTENT",
    "SUNPHARMA", "DIVISLAB", "ZYDUSLIFE", "DRREDDY", "CIPLA",
    # Oil & Crude-Linked
    "GESHIP", "RELIANCE", "ONGC", "OIL", "HINDPETRO",
]

MACRO_TICKERS: List[str] = ["GOLD", "GOLDBEES", "SILVER", "SILVERBEES", "CRUDE", "USDINR", "DXY"]

GOLD_PORTAL_URLS: List[Tuple[str, str]] = [
    ("GoodReturns Chennai", "https://www.goodreturns.in/gold-rates/chennai.html"),
    ("Groww Tamil Nadu", "https://groww.in/gold-rates/gold-rate-today-in-tamil-nadu"),
]

SILVER_PORTAL_URLS: List[Tuple[str, str]] = [
    ("GoodReturns Chennai", "https://www.goodreturns.in/silver-rates/chennai.html"),
    ("Groww India", "https://groww.in/silver-rates"),
]

TRUST_TICKERS = {
    "PGINVIT.NS",
    "INDIGRID.NS",
    "BIRET.NS",
    "EMBASSY.NS",
    "MINDSPACE.NS",
    "NXST.NS",
}

TRUST_SEARCH_NAMES: Dict[str, str] = {
    "PGINVIT.NS": "Powergrid Infrastructure Investment Trust PGINVIT",
    "BIRET.NS": "Brookfield India Real Estate Trust BIRET",
    "INDIGRID.NS": "IndiGrid Infrastructure Trust INDIGRID",
    "EMBASSY.NS": "Embassy Office Parks REIT EMBASSY",
    "MINDSPACE.NS": "Mindspace Business Parks REIT MINDSPACE",
    "NXST.NS": "Nexus Select Trust NXST",
}

# Quarterly distribution cadence (Feb, May, Aug, Nov) for key InvITs & REITs
TRUST_QUARTERLY_CYCLES: Dict[str, dict] = {
    "PGINVIT.NS": {
        "months": (2, 5, 8, 11),
        "est_payout_inr": 3.00,
        "windows": [
            ("Q3 Distribution", 1, 24, 2, 12, "early-to-mid Feb"),
            ("Q4 Distribution", 5, 8, 5, 22, "mid-to-late May"),
            ("Q1 Distribution", 7, 22, 8, 8, "late Jul / early Aug"),
            ("Q2 Distribution", 11, 1, 11, 18, "mid-Nov"),
        ],
    },
    "BIRET.NS": {
        "months": (2, 5, 8, 11),
        "est_payout_inr": 5.70,
        "windows": [
            ("Q3 Distribution", 1, 28, 2, 18, "early-to-mid Feb"),
            ("Q4 Distribution", 5, 4, 5, 22, "mid-May"),
            ("Q1 Distribution", 8, 3, 8, 20, "mid-Aug"),
            ("Q2 Distribution", 11, 1, 11, 14, "early-to-mid Nov"),
        ],
    },
}

# Target yield thresholds: (starter_target_yield_pct, bulk_target_yield_pct)
YIELD_TARGETS: Dict[str, Tuple[float, float]] = {
    "INVIT": (11.5, 13.0),
    "REIT": (7.25, 8.25),
    "EQUITY": (3.5, 4.5),
}

MACRO_ALIASES: Dict[str, str] = {
    "GOLD": "GC=F",
    "GC=F": "GC=F",
    "SILVER": "SI=F",
    "SI=F": "SI=F",
    "CRUDE": "BZ=F",
    "BRENT": "BZ=F",
    "BZ=F": "BZ=F",
    "WTI": "CL=F",
    "CL=F": "CL=F",
    "USDINR": "USDINR=X",
    "USD/INR": "USDINR=X",
    "USDINR=X": "USDINR=X",
    "DXY": "DX-Y.NYB",
    "DX-Y.NYB": "DX-Y.NYB",
    "GOLDBEES": "GOLDBEES.NS",
    "SILVERBEES": "SILVERBEES.NS",
    "TATSTEEL": "TATASTEEL.NS",
    "ZYDUSLIFGE": "ZYDUSLIFE.NS",
    "MANAPURAM": "MANAPPURAM.NS",
}

KNOWN_US_TICKERS = {
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "NVDA", "TSLA",
    "BRK-B", "JPM", "V", "MA", "JNJ", "UNH", "PG", "KO", "PEP", "WMT", "COST",
}

GOLD_LINKED_TICKERS = {
    "MANAPPURAM.NS": "GOLD_LOAN_NBFC",
    "MUTHOOTFIN.NS": "GOLD_LOAN_NBFC",
    "IIFL.NS": "GOLD_LOAN_NBFC",
    "TITAN.NS": "JEWELLERY",
    "KALYANKJIL.NS": "JEWELLERY",
    "SENCO.NS": "JEWELLERY",
}

CRUDE_LINKED_TICKERS = {
    "ONGC.NS": "CRUDE_PRODUCER",
    "OIL.NS": "CRUDE_PRODUCER",
    "GESHIP.NS": "CRUDE_PRODUCER",
    "RELIANCE.NS": "CRUDE_PRODUCER",
    "INDIGO.NS": "CRUDE_CONSUMER",
    "ASIANPAINT.NS": "CRUDE_CONSUMER",
    "BERGEPAINT.NS": "CRUDE_CONSUMER",
    "PIDILITIND.NS": "CRUDE_CONSUMER",
    "MRF.NS": "CRUDE_CONSUMER",
    "CEATLTD.NS": "CRUDE_CONSUMER",
    "IOC.NS": "OMC_DOWNSTREAM",
    "BPCL.NS": "OMC_DOWNSTREAM",
    "HPCL.NS": "OMC_DOWNSTREAM",
    "HINDPETRO.NS": "OMC_DOWNSTREAM",
}

NEGATIVE_NEWS_PATTERNS = [
    (r"\b(fraud|scam|embezzle|money laundering|indict|sanction)\b", 35, "fraud/regulatory investigation"),
    (r"\b(auditor resign|resigned as auditor|cfo resign|ceo resign)\b", 25, "leadership/auditor exit"),
    (r"\b(pledge|pledged shares|default|insolvency|bankruptcy|downgrade)\b", 25, "credit/pledge stress"),
    (r"\b(guidance cut|lowered guidance|profit warning|sec probe|rbi penalty|rbi scrutiny|fine|curb)\b", 15, "regulatory/guidance pressure"),
    (r"\b(recall|lawsuit|antitrust|strike|plant shutdown|slump|crash|delinquenc)\b", 12, "operational/asset pressure"),
]

POSITIVE_NEWS_PATTERNS = [
    (r"\b(raised guidance|beat estimates|record profit|strong q[1-4]|surge|rally)\b", 12, "earnings/guidance beat"),
    (r"\b(buyback|dividend|bonus issue|stock split)\b", 10, "payout/corporate action"),
    (r"\b(order win|contract win|new patent|usfda approval|rbi nod)\b", 8, "order/regulatory win"),
]

DISTRIBUTION_PATTERN = re.compile(
    r"\b(dividend|ex-dividend|record date|distribution|unitholder|repayment of capital|bonus share|bonus issue|stock split|ndcf)\b",
    re.IGNORECASE,
)

ALERT_STATE_FILE = "consider_alert_state.json"


@dataclass
class AssetScoreResult:
    input_name: str
    ticker: str
    asset_type: str          # BANK, NON_BANK, MACRO, TRUST, INVALID
    theme_bucket: str        # GOLD, EXPORT, OIL, OTHER
    fx_profile: str
    gold_business: str
    crude_exposure: str
    currency: str
    price: float
    day_change_pct: float
    fundamental_score: float
    fx_score: Optional[float]
    gold_score: Optional[float]
    crude_score: Optional[float]
    rate_score: float
    technical_score: float
    overall_score: float
    ceiling_or_target: Optional[float]
    mos_or_edge_pct: Optional[float]
    starter_rate: Optional[float]
    bulk_rate: Optional[float]
    rate_status: str
    yield_summary: str
    decision: str
    holding_action: Optional[str]
    holding_pnl_pct: Optional[float]
    move_reason: str
    upcoming_events: List[str]
    news_headlines: List[str]


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _fmt_price(val: Optional[float], sym: str = "₹") -> str:
    return f"{sym}{val:.2f}" if val is not None else "N/A"


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.2f}%" if val is not None else "N/A"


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
    url = f"https://query2.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(query)}&quotesCount=5&newsCount=0"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            quotes = json.loads(resp.read().decode("utf-8")).get("quotes") or []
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
    cleaned = raw_name.strip().upper()
    if cleaned in MACRO_ALIASES:
        return MACRO_ALIASES[cleaned]
    if any(cleaned.endswith(sfx) for sfx in (".NS", ".BO", "=F", "=X")) or cleaned.startswith("^"):
        return cleaned
    if cleaned in KNOWN_US_TICKERS:
        return cleaned
    if " " not in cleaned:
        first, second = (
            (f"{cleaned}.NS", cleaned)
            if default_market.upper() == "NS"
            else (cleaned, f"{cleaned}.NS")
        )
        if _ticker_has_price(first):
            return first
        if _ticker_has_price(second):
            return second
    searched = _search_yahoo_symbol(raw_name.strip())
    return searched or (f"{cleaned}.NS" if default_market.upper() == "NS" else cleaned)


def load_overrides_json(path: str = "bank_metrics.json") -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: Dict[str, dict] = {}
    for k, v in data.items():
        key = k.strip().upper()
        out[key] = v
        out[key[:-3] if key.endswith(".NS") else f"{key}.NS"] = v
    return out


def load_watchlist(path: str = "watchlist.txt") -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Watchlist not found: {path}")
    items: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip().split(",")[0].strip()
            if line:
                items.append(line)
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


def load_alert_state(path: str = ALERT_STATE_FILE) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_alert_state(state: Dict[str, dict], path: str = ALERT_STATE_FILE) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def detect_currency(ticker: str, info: dict) -> str:
    cur = (info.get("currency") or "").upper().strip()
    if cur:
        return cur
    return "INR" if (ticker.endswith(".NS") or ticker.endswith(".BO") or ticker == "USDINR=X") else "USD"


def currency_symbol(code: str) -> str:
    return {"INR": "₹", "USD": "$"}.get(code.upper(), f"{code} ")


def _lookup_statement_row(df: Optional[pd.DataFrame], names: List[str]) -> Optional[float]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    idx_map = {str(i).strip().lower(): i for i in df.index}
    for n in names:
        k = n.strip().lower()
        if k in idx_map:
            s = df.loc[idx_map[k]].dropna()
            if not s.empty:
                v = _safe_float(s.iloc[0])
                if v is not None:
                    return v
    return None


def extract_statement_fallbacks(tk: yf.Ticker, info: dict) -> dict:
    ocf = _safe_float(info.get("operatingCashflow"))
    fcf = _safe_float(info.get("freeCashflow"))
    net_inc = _safe_float(info.get("netIncomeToCommon"))
    de = _safe_float(info.get("debtToEquity"))
    if de is not None and de > 10:
        de /= 100.0

    if ocf is None or fcf is None:
        for getter in (lambda: tk.cashflow, lambda: tk.quarterly_cashflow):
            try:
                cf = yf_call_with_retry(getter, retries=2, base_delay=0.5)
                if ocf is None:
                    ocf = _lookup_statement_row(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"])
                if fcf is None:
                    fcf = _lookup_statement_row(cf, ["Free Cash Flow"])
                    if fcf is None and ocf is not None:
                        capex = _lookup_statement_row(cf, ["Capital Expenditure", "Capital Expenditures"])
                        if capex is not None:
                            fcf = ocf - abs(capex)
                if ocf is not None and fcf is not None:
                    break
            except Exception:
                pass

    if net_inc is None:
        for getter in (lambda: tk.income_stmt, lambda: tk.quarterly_income_stmt):
            try:
                inc = yf_call_with_retry(getter, retries=2, base_delay=0.5)
                net_inc = _lookup_statement_row(inc, ["Net Income", "Net Income Common Stockholders"])
                if net_inc is not None:
                    break
            except Exception:
                pass

    if de is None:
        for getter in (lambda: tk.balance_sheet, lambda: tk.quarterly_balance_sheet):
            try:
                bs = yf_call_with_retry(getter, retries=2, base_delay=0.5)
                debt = _lookup_statement_row(bs, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
                eq = _lookup_statement_row(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
                if debt is not None and eq is not None and eq > 0:
                    de = debt / eq
                    break
            except Exception:
                pass

    return {"ocf": ocf, "fcf": fcf, "net_inc": net_inc, "debt_to_eq": de}


def get_upcoming_macro_alerts(window_days: int = 10) -> List[str]:
    today = dt.date.today()
    out: List[str] = []
    for d_str, label in UPCOMING_MACRO_EVENTS:
        delta = (dt.date.fromisoformat(d_str) - today).days
        if 0 <= delta <= window_days:
            out.append(f"{'TODAY' if delta == 0 else f'in {delta}d'}: {label} ({d_str})")
    return out


def _series_trend(sym: str, period: str = "3mo") -> Tuple[Optional[float], bool, float]:
    try:
        df = yf_call_with_retry(lambda: yf.Ticker(sym).history(period=period, interval="1d"), retries=2, base_delay=0.5)
        if df is None or df.empty or "Close" not in df:
            return None, False, 0.0
        s = df["Close"].dropna()
        if len(s) < 20:
            return None, False, 0.0
        last_v = _safe_float(s.iloc[-1])
        sma20 = _safe_float(s.rolling(20).mean().iloc[-1])
        chg = 0.0
        if len(s) >= 2:
            prev_v = _safe_float(s.iloc[-2], last_v)
            if last_v and prev_v and prev_v > 0:
                chg = round(((last_v - prev_v) / prev_v) * 100.0, 2)
        rising = bool(last_v is not None and sma20 is not None and last_v > sma20)
        return (round(last_v, 2) if last_v is not None else None), rising, chg
    except Exception:
        return None, False, 0.0


def get_macro_regime_context() -> dict:
    tnx, tnx_up, _ = _series_trend("^TNX")
    dxy, dxy_up, _ = _series_trend("DX-Y.NYB")
    fx, fx_up, fx_chg = _series_trend("USDINR=X")
    gold, gold_up, gold_chg = _series_trend("GOLDBEES.NS")
    brent, brent_up, brent_chg = _series_trend("BZ=F")
    return {
        "tnx": tnx,
        "tnx_rising": tnx_up,
        "dxy": dxy,
        "dxy_rising": dxy_up,
        "usdinr": fx,
        "usdinr_rising": fx_up,
        "usdinr_chg_pct": fx_chg,
        "gold_inr": gold,
        "gold_rising": gold_up,
        "gold_chg_pct": gold_chg,
        "brent": brent,
        "brent_rising": brent_up,
        "brent_chg_pct": brent_chg,
    }


def _extract_24k_22k_from_html(page_html: str) -> Optional[Tuple[float, float]]:
    """Extracts 1-gram 24K and 22K INR prices from GoodReturns / Groww HTML tables."""
    clean = re.sub(r"<[^>]+>", " ", page_html)
    clean = re.sub(r"\s+", " ", clean)

    m = re.search(
        r"\b1(?:\s*Gram)?\s*₹\s*([0-9]{1,2},[0-9]{3}(?:\.[0-9]+)?)\s*(?:\([^)]*\))?\s*₹\s*([0-9]{1,2},[0-9]{3}(?:\.[0-9]+)?)",
        clean,
        re.IGNORECASE,
    )
    if m:
        r24 = _safe_float(m.group(1).replace(",", ""))
        r22 = _safe_float(m.group(2).replace(",", ""))
        if r24 and r22 and 5000 <= r24 <= 50000 and 4500 <= r22 <= r24:
            return r24, r22

    m2 = re.search(
        r"24\s*K[^₹]{0,60}₹\s*([0-9]{1,2},[0-9]{3}(?:\.[0-9]+)?)[^₹]{0,80}22\s*K[^₹]{0,60}₹\s*([0-9]{1,2},[0-9]{3}(?:\.[0-9]+)?)",
        clean,
        re.IGNORECASE,
    )
    if m2:
        r24 = _safe_float(m2.group(1).replace(",", ""))
        r22 = _safe_float(m2.group(2).replace(",", ""))
        if r24 and r22 and 5000 <= r24 <= 50000 and 4500 <= r22 <= r24:
            return r24, r22

    return None


def _extract_silver_1g_1kg_from_html(page_html: str) -> Optional[Tuple[float, float]]:
    """Extracts 1-gram and 1-kilogram INR silver prices from GoodReturns / Groww HTML tables."""
    clean = re.sub(r"<[^>]+>", " ", page_html)
    clean = re.sub(r"\s+", " ", clean)

    r1g: Optional[float] = None
    r1kg: Optional[float] = None

    m_1g = re.search(
        r"(?:\b1\s*(?:Gram|gm)?\s*₹\s*([0-9]{2,4}(?:\.[0-9]+)?)|₹\s*([0-9]{2,4}(?:\.[0-9]+)?)\s*(?:/\s*1\s*gram|per\s*gram))",
        clean,
        re.IGNORECASE,
    )
    if m_1g:
        val = _safe_float((m_1g.group(1) or m_1g.group(2) or "").replace(",", ""))
        if val and 40.0 <= val <= 1000.0:
            r1g = val

    m_1kg = re.search(
        r"(?:\b(?:1000|1\s*kg|1\s*kilogram)\s*₹\s*([0-9]{1,2},[0-9]{2},[0-9]{3}(?:\.[0-9]+)?)|₹\s*([0-9]{1,2},[0-9]{2},[0-9]{3}(?:\.[0-9]+)?)\s*(?:/\s*kg|per\s*kilogram))",
        clean,
        re.IGNORECASE,
    )
    if m_1kg:
        val_kg = _safe_float((m_1kg.group(1) or m_1kg.group(2) or "").replace(",", ""))
        if val_kg and 40000.0 <= val_kg <= 1000000.0:
            r1kg = val_kg

    if r1g is not None and r1kg is None:
        r1kg = round(r1g * 1000.0, 0)
    elif r1kg is not None and r1g is None:
        r1g = round(r1kg / 1000.0, 2)

    if r1g is not None and r1kg is not None:
        return r1g, r1kg
    return None


def fetch_portal_bullion_rates() -> dict:
    """
    Scrapes live 1g 24K/22K Gold and 1g/1kg Silver prices directly from
    GoodReturns Chennai (with Groww fallback) and computes 3% GST-inclusive prices.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en;q=0.9",
    }

    gold_data: Optional[dict] = None
    for source_name, url in GOLD_PORTAL_URLS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as resp:
                html_text = resp.read().decode("utf-8", errors="ignore")
            parsed = _extract_24k_22k_from_html(html_text)
            if parsed:
                r24, r22 = parsed
                r24_gst = round(r24 * 1.03, 0)
                r22_gst = round(r22 * 1.03, 0)
                gold_data = {
                    "source": source_name,
                    "rate_24k_1g": round(r24, 0),
                    "rate_24k_1g_gst": r24_gst,
                    "rate_22k_1g": round(r22, 0),
                    "rate_22k_1g_gst": r22_gst,
                    "summary": (
                        f"24K: ₹{r24:,.0f}/g (₹{r24_gst:,.0f} w/3% GST) | "
                        f"22K: ₹{r22:,.0f}/g (₹{r22_gst:,.0f} w/3% GST) [{source_name}]"
                    ),
                }
                break
        except Exception as exc:
            print(f"Portal gold fetch skipped ({source_name}): {exc}")

    silver_data: Optional[dict] = None
    for source_name, url in SILVER_PORTAL_URLS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=8) as resp:
                html_text = resp.read().decode("utf-8", errors="ignore")
            parsed_s = _extract_silver_1g_1kg_from_html(html_text)
            if parsed_s:
                s1g, s1kg = parsed_s
                s1g_gst = round(s1g * 1.03, 2)
                s1kg_gst = round(s1kg * 1.03, 0)
                silver_data = {
                    "source": source_name,
                    "rate_1g": round(s1g, 2),
                    "rate_1g_gst": s1g_gst,
                    "rate_1kg": round(s1kg, 0),
                    "rate_1kg_gst": s1kg_gst,
                    "summary": (
                        f"1g: ₹{s1g:,.2f} (₹{s1g_gst:,.2f} w/3% GST) | "
                        f"1kg: ₹{s1kg:,.0f} (₹{s1kg_gst:,.0f} w/3% GST) [{source_name}]"
                    ),
                }
                break
        except Exception as exc:
            print(f"Portal silver fetch skipped ({source_name}): {exc}")

    return {"gold": gold_data, "silver": silver_data}


def detect_asset_type(ticker: str, info: dict, meta: dict) -> str:
    explicit = (meta.get("type") or "").upper()
    if explicit in ("BANK", "NON_BANK", "MACRO", "TRUST"):
        return explicit
    if ticker in TRUST_TICKERS or "invit" in ticker.lower() or "reit" in ticker.lower():
        return "TRUST"
    if ticker.endswith(("=F", "=X")) or ticker.startswith(
        ("GC=F", "SI=F", "BZ=F", "CL=F", "USDINR", "DX-Y", "GOLDBEES", "SILVERBEES")
    ):
        return "MACRO"
    sec = (info.get("sector") or "").lower()
    ind = (info.get("industry") or "").lower()
    if "reit" in ind or "invit" in ind or "real estate investment trust" in ind:
        return "TRUST"
    return (
        "BANK"
        if any(k in sec or k in ind for k in ("bank", "financial", "insurance", "credit", "nbfc"))
        else "NON_BANK"
    )


def detect_relevance(ticker: str, currency: str, info: dict, meta: dict) -> Tuple[bool, str, str, str, str]:
    sec = (info.get("sector") or "").lower()
    ind = (info.get("industry") or "").lower()
    summary = (info.get("longBusinessSummary") or "").lower()

    gold_biz = (meta.get("gold_business") or "").upper()
    if gold_biz not in ("GOLD_LOAN_NBFC", "JEWELLERY", "BULLION"):
        gold_biz = GOLD_LINKED_TICKERS.get(ticker, "NO")
        if gold_biz == "NO":
            if "gold loan" in summary or "gold loans" in summary:
                gold_biz = "GOLD_LOAN_NBFC"
            elif "jewellery" in summary or "jewelry" in summary:
                gold_biz = "JEWELLERY"

    crude_exp = (meta.get("crude_exposure") or "").upper()
    if crude_exp not in ("CRUDE_PRODUCER", "CRUDE_CONSUMER", "OMC_DOWNSTREAM"):
        crude_exp = CRUDE_LINKED_TICKERS.get(ticker, "NO")

    fx_app = False
    fx_prof = "NO"
    explicit_fx = (meta.get("fx_profile") or "").upper()
    if explicit_fx in ("IT_EXPORTER", "PHARMA_EXPORTER", "IMPORTER", "USD_NATIVE"):
        fx_app, fx_prof = True, explicit_fx
    elif explicit_fx not in ("NO", "DOMESTIC"):
        if currency == "USD" and not ticker.endswith((".NS", ".BO")):
            fx_app, fx_prof = True, "USD_NATIVE"
        elif "technology" in sec or "software" in ind or "it services" in ind:
            fx_app, fx_prof = True, "IT_EXPORTER"
        elif "drug" in ind or "pharma" in ind or "biotech" in ind or "healthcare" in sec:
            fx_app, fx_prof = True, "PHARMA_EXPORTER"
        elif any(k in ind or k in summary for k in ("airline", "aviation", "refining", "electronics", "import")):
            fx_app, fx_prof = True, "IMPORTER"

    if gold_biz != "NO":
        theme = "GOLD"
    elif fx_prof in ("IT_EXPORTER", "PHARMA_EXPORTER"):
        theme = "EXPORT"
    elif crude_exp != "NO":
        theme = "OIL"
    else:
        theme = "OTHER"

    return fx_app, fx_prof, gold_biz, crude_exp, theme


def score_fx(fx_app: bool, fx_prof: str, macro_ctx: dict) -> Optional[float]:
    if not fx_app or fx_prof == "NO":
        return None
    fx_up = macro_ctx.get("usdinr_rising", False)
    if fx_prof == "USD_NATIVE":
        return _clamp(68.0 if fx_up else 58.0)
    if macro_ctx.get("usdinr") is None:
        return 60.0
    if fx_prof == "IT_EXPORTER":
        return _clamp(76.0 if fx_up else 50.0)
    if fx_prof == "PHARMA_EXPORTER":
        return _clamp(71.0 if fx_up else 54.0)
    if fx_prof == "IMPORTER":
        return _clamp(44.0 if fx_up else 74.0)
    return 60.0


def score_gold(gold_biz: str, macro_ctx: dict) -> Optional[float]:
    if gold_biz == "NO":
        return None
    g_up = macro_ctx.get("gold_rising", False)
    g_chg = macro_ctx.get("gold_chg_pct", 0.0)
    if gold_biz == "GOLD_LOAN_NBFC":
        return _clamp(76.0 if g_up else 45.0)
    if gold_biz == "JEWELLERY":
        return _clamp(55.0 if (g_up and g_chg > 1.5) else 68.0)
    return 60.0


def score_crude(crude_exp: str, macro_ctx: dict) -> Optional[float]:
    if crude_exp == "NO":
        return None
    brent = macro_ctx.get("brent")
    b_up = macro_ctx.get("brent_rising", False)
    if brent is None:
        return 60.0
    high_oil = brent >= 90.0
    if crude_exp == "CRUDE_PRODUCER":
        return _clamp(75.0 if (b_up or high_oil) else 50.0)
    if crude_exp == "CRUDE_CONSUMER":
        return _clamp(44.0 if (b_up and high_oil) else (74.0 if not high_oil else 54.0))
    if crude_exp == "OMC_DOWNSTREAM":
        return _clamp(46.0 if (b_up or high_oil) else 75.0)
    return 60.0


def get_active_trust_board_window(
    ticker: str, today: Optional[dt.date] = None
) -> Optional[dict]:
    """Returns active board window metadata if today is inside a Feb/May/Aug/Nov board window."""
    cfg = TRUST_QUARTERLY_CYCLES.get(ticker)
    if not cfg:
        return None

    ref = today or dt.date.today()
    est_amt = _safe_float(cfg.get("est_payout_inr"), 0.0) or 0.0

    for year in (ref.year - 1, ref.year, ref.year + 1):
        for q_label, sm, sd, em, ed, rec_hint in cfg["windows"]:
            start_dt = dt.date(year, sm, sd)
            end_dt = dt.date(year, em, ed)
            if start_dt <= ref <= end_dt:
                days_into_window = (ref - start_dt).days + 1
                return {
                    "window_key": f"{ticker}:{year}:{q_label}",
                    "q_label": q_label,
                    "start_dt": start_dt.isoformat(),
                    "end_dt": end_dt.isoformat(),
                    "day_num": days_into_window,
                    "est_payout_inr": est_amt,
                    "rec_hint": rec_hint,
                    "summary": (
                        f"Day {days_into_window} of Board Window ({q_label}: {start_dt:%b %d}–{end_dt:%b %d}, "
                        f"Est. ~₹{est_amt:.2f}/unit, Record: {rec_hint})"
                    ),
                }
    return None


def predict_trust_payout_window(
    ticker: str, today: Optional[dt.date] = None, lookahead_days: int = 45
) -> Optional[str]:
    """Predicts upcoming quarterly board meeting & distribution windows (Feb, May, Aug, Nov) for InvITs/REITs."""
    cfg = TRUST_QUARTERLY_CYCLES.get(ticker)
    if not cfg:
        return None

    ref = today or dt.date.today()
    est_amt = _safe_float(cfg.get("est_payout_inr"), 0.0) or 0.0
    candidates: List[Tuple[int, str]] = []

    for year in (ref.year, ref.year + 1):
        for q_label, sm, sd, em, ed, rec_hint in cfg["windows"]:
            start_dt = dt.date(year, sm, sd)
            end_dt = dt.date(year, em, ed)
            if start_dt <= ref <= end_dt:
                return (
                    f"BOARD WINDOW ACTIVE ({q_label}): Expected {start_dt:%b %d}–{end_dt:%b %d} "
                    f"(Est. ~₹{est_amt:.2f}/unit, Record: {rec_hint})"
                )
            if start_dt > ref:
                days_away = (start_dt - ref).days
                if days_away <= lookahead_days:
                    candidates.append(
                        (
                            days_away,
                            f"Next Board Window in {days_away}d ({q_label}): {start_dt:%b %d}–{end_dt:%b %d} "
                            f"(Est. ~₹{est_amt:.2f}/unit, Record: {rec_hint})",
                        )
                    )

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    next_months = [m for m in cfg["months"] if m >= ref.month]
    nxt_m = next_months[0] if next_months else cfg["months"][0]
    nxt_y = ref.year if next_months else ref.year + 1
    nxt_name = dt.date(nxt_y, nxt_m, 1).strftime("%b %Y")
    return f"Quarterly Cycle (Feb/May/Aug/Nov) — Next payout window: {nxt_name} (Est. ~₹{est_amt:.2f}/unit)"


def fetch_news_and_events(
    ticker: str,
    company_name: str,
    tk: yf.Ticker,
    is_trust: bool = False,
) -> Tuple[int, List[str], List[str], List[str]]:
    clean_sym = ticker.replace(".NS", "").replace(".BO", "")
    if is_trust or ticker in TRUST_SEARCH_NAMES:
        trust_label = TRUST_SEARCH_NAMES.get(ticker, f"{company_name} {clean_sym}")
        query = f"{trust_label} distribution OR record date OR unitholder"
    else:
        query = f"{company_name} OR {clean_sym} stock share"

    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-IN&gl=IN&ceid=IN:en"

    penalty = bonus = 0
    headlines: List[str] = []
    tags: List[str] = []
    events: List[str] = []

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall(".//item")[:10]:
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            if not title:
                continue
            short = title.rsplit(" - ", 1)[0].strip()
            headlines.append(short)
            low = short.lower()
            for pat, pts, lbl in NEGATIVE_NEWS_PATTERNS:
                if re.search(pat, low) and lbl not in tags:
                    penalty += pts
                    tags.append(lbl)
            for pat, pts, lbl in POSITIVE_NEWS_PATTERNS:
                if re.search(pat, low) and lbl not in tags:
                    bonus += pts
                    tags.append(lbl)
            if DISTRIBUTION_PATTERN.search(low):
                date_tag = f" [{pub_date[:16]}]" if pub_date else ""
                prefix = "Quarterly Distribution / Record Date" if is_trust else "Corporate Event"
                events.append(f"{prefix}: {short[:95]}{date_tag}")
    except Exception:
        pass

    today = dt.date.today()
    try:
        cal = yf_call_with_retry(lambda: tk.calendar, retries=2, base_delay=0.5)
        if isinstance(cal, dict):
            for key, prefix in [("Ex-Dividend Date", "Ex-Date / Record"), ("Dividend Date", "Payout Date")]:
                val = cal.get(key)
                if isinstance(val, (dt.date, dt.datetime)):
                    d = val.date() if isinstance(val, dt.datetime) else val
                    if d >= today:
                        events.append(f"{prefix}: {d.isoformat()}")
            earn = cal.get("Earnings Date")
            if isinstance(earn, list) and earn and isinstance(earn[0], (dt.date, dt.datetime)):
                ed = earn[0].date() if isinstance(earn[0], dt.datetime) else earn[0]
                if ed >= today:
                    events.append(f"Earnings / Board Meet: {ed.isoformat()}")
    except Exception:
        pass

    if is_trust:
        try:
            divs = yf_call_with_retry(lambda: tk.dividends, retries=2, base_delay=0.5)
            if divs is not None and not divs.empty:
                last_dt = divs.index[-1].date()
                last_amt = _safe_float(divs.iloc[-1])
                if last_amt is not None and (today - last_dt).days <= 60:
                    events.append(f"Latest Declared Distribution: ₹{last_amt:.2f}/unit (Ex/Record: {last_dt.isoformat()})")
        except Exception:
            pass

        pred = predict_trust_payout_window(ticker, today=today, lookahead_days=45)
        if pred:
            events.append(pred)

    unique_events = list(dict.fromkeys(events))[:4]
    return max(0, min(60, penalty - bonus)), headlines[:3], tags, unique_events


def compute_dividend_consider_rates(
    ticker: str,
    asset_type: str,
    price: float,
    tk: yf.Ticker,
    meta: dict,
    base_starter: Optional[float],
    base_bulk: Optional[float],
    sym: str = "₹",
) -> dict:
    """Computes TTM dividend/distribution yield % and yield-based 1-2sh starter & bulk consider rates."""
    if price is None or price <= 0:
        return {
            "starter_rate": base_starter,
            "bulk_rate": base_bulk,
            "yield_summary": "Price unavailable",
        }

    annual_div = _safe_float(meta.get("annual_div_inr"), 0.0) or 0.0
    if annual_div <= 0:
        try:
            divs = yf_call_with_retry(lambda: tk.dividends, retries=2, base_delay=0.5)
            if divs is not None and not divs.empty:
                tz = getattr(divs.index, "tz", None)
                cutoff = pd.Timestamp.now(tz=tz) - pd.Timedelta(days=370)
                recent = divs[divs.index >= cutoff]
                if not recent.empty:
                    total_div = _safe_float(recent.sum(), 0.0) or 0.0
                    if total_div > 0:
                        annual_div = round(total_div, 2)
        except Exception:
            pass

    if annual_div <= 0 and ticker in TRUST_QUARTERLY_CYCLES:
        est_qtr = _safe_float(TRUST_QUARTERLY_CYCLES[ticker].get("est_payout_inr"), 0.0) or 0.0
        annual_div = round(est_qtr * 4.0, 2)

    if annual_div <= 0:
        return {
            "starter_rate": base_starter,
            "bulk_rate": base_bulk,
            "yield_summary": f"No dividend yield anchor | 1-2sh {_fmt_price(base_starter, sym)} | Bulk {_fmt_price(base_bulk, sym)}",
        }

    curr_yld: Optional[float] = round((annual_div / price) * 100.0, 2)

    if asset_type == "TRUST":
        sub = "REIT" if any(k in ticker for k in ("BIRET", "EMBASSY", "MINDSPACE", "NXST")) else "INVIT"
        st_yld, bk_yld = YIELD_TARGETS[sub]
    else:
        st_yld, bk_yld = YIELD_TARGETS["EQUITY"]

    div_starter = round(annual_div / (st_yld / 100.0), 2)
    div_bulk = round(annual_div / (bk_yld / 100.0), 2)

    if asset_type == "TRUST":
        starter_rate: Optional[float] = div_starter
        bulk_rate: Optional[float] = div_bulk
    elif curr_yld is not None and curr_yld >= 2.5:
        starter_rate = max(base_starter, div_starter) if base_starter is not None else div_starter
        bulk_rate = max(base_bulk, div_bulk) if base_bulk is not None else div_bulk
    else:
        starter_rate = base_starter
        bulk_rate = base_bulk

    st_real_yld: Optional[float] = (
        round((annual_div / starter_rate) * 100.0, 2) if (starter_rate is not None and starter_rate > 0) else None
    )
    bk_real_yld: Optional[float] = (
        round((annual_div / bulk_rate) * 100.0, 2) if (bulk_rate is not None and bulk_rate > 0) else None
    )

    summary = (
        f"Div/Dist {sym}{annual_div:.2f}/yr ({_fmt_pct(curr_yld)} now) | "
        f"1-2sh <= {_fmt_price(starter_rate, sym)} ({_fmt_pct(st_real_yld)} yld) | "
        f"Bulk <= {_fmt_price(bulk_rate, sym)} ({_fmt_pct(bk_real_yld)} yld)"
    )
    return {
        "starter_rate": starter_rate,
        "bulk_rate": bulk_rate,
        "yield_summary": summary,
    }


def compute_rsi_14(closes: pd.Series) -> Optional[float]:
    if closes is None or len(closes) < 16:
        return None
    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    return _safe_float(rsi.iloc[-1])


def score_technical(hist: Optional[pd.DataFrame], price: float) -> Tuple[float, dict]:
    m = {"sma200": None, "rsi14": None, "vol_ratio": None, "day_chg_pct": 0.0}
    if hist is None or not isinstance(hist, pd.DataFrame) or hist.empty or "Close" not in hist:
        return 50.0, m
    closes = hist["Close"].dropna()
    if len(closes) < 20 or price <= 0:
        return 50.0, m

    prev_c = _safe_float(closes.iloc[-2], price)
    day_chg = round(((price - prev_c) / prev_c) * 100.0, 2) if prev_c and prev_c > 0 else 0.0
    sma200 = _safe_float(closes.rolling(200).mean().iloc[-1]) if len(closes) >= 200 else None
    rsi14 = compute_rsi_14(closes)

    vol_ratio = None
    if "Volume" in hist:
        vols = hist["Volume"].dropna()
        if len(vols) >= 20 and vols.sum() > 0:
            avg_v = _safe_float(vols.iloc[-21:-1].mean())
            last_v = _safe_float(vols.iloc[-1])
            if avg_v and last_v and avg_v > 0:
                vol_ratio = round(last_v / avg_v, 2)

    m.update({"sma200": sma200, "rsi14": rsi14, "vol_ratio": vol_ratio, "day_chg_pct": day_chg})

    pts = 40.0
    if sma200 is not None:
        pts += 20 if price >= sma200 else -15
    if rsi14 is not None:
        if 35 <= rsi14 <= 60:
            pts += 15
        elif rsi14 > 75:
            pts -= 12
    if vol_ratio is not None:
        if day_chg > 0 and vol_ratio > 1.2:
            pts += 13
        elif day_chg < 0 and vol_ratio > 1.5:
            pts -= 12
    return _clamp(pts), m


def build_move_reason(
    ticker: str,
    asset_type: str,
    day_chg: float,
    vol_ratio: Optional[float],
    fx_app: bool,
    fx_prof: str,
    gold_biz: str,
    crude_exp: str,
    macro_ctx: dict,
    tags: List[str],
    headlines: List[str],
    t_metrics: dict,
    price: float,
) -> str:
    label = (
        f"UP {day_chg:+.2f}%"
        if day_chg > 0.25
        else (f"DOWN {day_chg:+.2f}%" if day_chg < -0.25 else f"FLAT ({day_chg:+.2f}%)")
    )
    reasons: List[str] = []
    if tags:
        reasons.append(f"News: {', '.join(tags[:2])}")
    elif headlines:
        reasons.append(f"\"{headlines[0][:70]}\"")

    if gold_biz == "GOLD_LOAN_NBFC":
        reasons.append(
            f"Gold ({macro_ctx.get('gold_chg_pct', 0.0):+.2f}%) "
            f"{'supports LTV cushion' if day_chg >= 0 else 'pressures LTV buffer'}"
        )
    if crude_exp != "NO":
        reasons.append(f"Brent ${macro_ctx.get('brent')} ({macro_ctx.get('brent_chg_pct', 0.0):+.2f}%)")
    if fx_app and fx_prof in ("IT_EXPORTER", "PHARMA_EXPORTER", "IMPORTER"):
        reasons.append(f"USD/INR {macro_ctx.get('usdinr')} ({macro_ctx.get('usdinr_chg_pct', 0.0):+.2f}%)")
    if asset_type == "MACRO":
        if "BZ=F" in ticker:
            reasons.append("Crude supply/demand & geopolitical flows")
        elif "GC=F" in ticker or "GOLD" in ticker or "SI=F" in ticker or "SILVER" in ticker:
            reasons.append(f"10Y {macro_ctx.get('tnx')}% & DXY {macro_ctx.get('dxy')}")
        elif "USD" in ticker:
            reasons.append(f"10Y {macro_ctx.get('tnx')}% & FX flows")
    if vol_ratio and vol_ratio >= 1.3:
        reasons.append(f"{vol_ratio:.1f}x avg volume")
    if not reasons:
        sma200 = t_metrics.get("sma200")
        reasons.append(f"{'Above' if (sma200 and price >= sma200) else 'Below'} 200-DMA")
    return f"{label} — {'; '.join(reasons[:3])}"


def compute_exact_shares(
    price: float,
    currency: str,
    overall_score: float,
    rate_status: str,
    inr_capital: float,
    usd_capital: float,
) -> dict:
    capital = inr_capital if currency == "INR" else usd_capital
    if capital is None or capital <= 0 or price is None or price <= 0:
        return {"starter_shares": 0, "bulk_shares": 0, "order_summary": "Set capital"}

    if overall_score >= 80:
        max_cap_pct = 8.0
    elif overall_score >= 70:
        max_cap_pct = 6.5
    elif overall_score >= 60:
        max_cap_pct = 5.0
    else:
        return {"starter_shares": 0, "bulk_shares": 0, "order_summary": "0 sh (Score < 60)"}

    pilot_budget = capital * 0.01
    raw_starter = int(pilot_budget // price)
    starter_shares = max(1, min(2, raw_starter)) if (price <= capital * (max_cap_pct / 100.0)) else 0

    bulk_tranche_budget = capital * ((max_cap_pct * 0.50) / 100.0)
    bulk_shares = int(bulk_tranche_budget // price)

    sym = currency_symbol(currency)
    if rate_status.startswith("UNDER BULK"):
        active_sh = max(starter_shares, bulk_shares)
        order_summary = f"BUY {active_sh} sh (~{sym}{active_sh * price:,.0f}) [Initial Bulk | Cap {max_cap_pct}%]"
    elif rate_status.startswith("UNDER 1-2SH"):
        order_summary = f"BUY {starter_shares} sh (~{sym}{starter_shares * price:,.0f}) [Starter | Bulk ready: {bulk_shares} sh]"
    else:
        order_summary = f"0 sh (Wait) [Planned: {starter_shares} starter / {bulk_shares} bulk]"

    return {
        "starter_shares": starter_shares,
        "bulk_shares": bulk_shares,
        "order_summary": order_summary,
    }


def evaluate_item(
    raw_name: str,
    overrides: Dict[str, dict],
    macro_ctx: dict,
    holdings: Dict[str, dict],
    default_market: str = "NS",
) -> AssetScoreResult:
    ticker = resolve_ticker_symbol(raw_name, default_market=default_market)
    meta = dict(overrides.get(ticker, overrides.get(raw_name.strip().upper(), {})))
    holding = holdings.get(ticker)

    tk = yf.Ticker(ticker)
    try:
        info = yf_call_with_retry(lambda: tk.info or {}, retries=2, base_delay=0.5)
    except Exception:
        info = {}

    hist = yf_call_with_retry(lambda: tk.history(period="1y", interval="1d"), retries=3, base_delay=0.7)

    currency = detect_currency(ticker, info)
    sym = currency_symbol(currency)
    price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and hist is not None and not hist.empty and "Close" in hist:
        s = hist["Close"].dropna()
        if not s.empty:
            price = _safe_float(s.iloc[-1])
    price = price or 0.0

    if price <= 0:
        return AssetScoreResult(
            input_name=raw_name.strip().upper(),
            ticker=ticker,
            asset_type="INVALID",
            theme_bucket="OTHER",
            fx_profile="NO",
            gold_business="NO",
            crude_exposure="NO",
            currency=currency,
            price=0.0,
            day_change_pct=0.0,
            fundamental_score=0.0,
            fx_score=None,
            gold_score=None,
            crude_score=None,
            rate_score=50.0,
            technical_score=50.0,
            overall_score=0.0,
            ceiling_or_target=None,
            mos_or_edge_pct=None,
            starter_rate=None,
            bulk_rate=None,
            rate_status="INVALID",
            yield_summary="N/A",
            decision="INVALID",
            holding_action=None,
            holding_pnl_pct=None,
            move_reason="Symbol not found or delisted",
            upcoming_events=[],
            news_headlines=[],
        )

    asset_type = detect_asset_type(ticker, info, meta)
    fx_app, fx_prof, gold_biz, crude_exp, theme = detect_relevance(ticker, currency, info, meta)
    company_name = info.get("shortName") or info.get("longName") or raw_name
    is_trust = asset_type == "TRUST"

    news_pen, headlines, tags, corp_events = fetch_news_and_events(
        ticker, company_name, tk, is_trust=is_trust
    )
    tech_score, t_metrics = score_technical(hist, price)

    if asset_type == "MACRO":
        is_usd = any(k in ticker for k in ("USD", "DX-Y"))
        is_gold = any(k in ticker for k in ("GC=F", "SI=F", "GOLD", "SILVER"))
        is_crude = any(k in ticker for k in ("BZ=F", "CL=F"))
        sma200 = t_metrics["sma200"]
        edge = round(((sma200 - price) / sma200) * 100.0, 1) if (sma200 and sma200 > 0) else None
        rate_s = _clamp(
            65.0 + (-12.0 if (is_gold and macro_ctx.get("tnx_rising") and macro_ctx.get("dxy_rising")) else 0.0)
        )
        fund_s = _clamp(0.55 * tech_score + 0.45 * rate_s - news_pen * 0.4)
        ov_s = _clamp(0.45 * fund_s + 0.35 * tech_score + 0.20 * rate_s)
        st_r = round(sma200 * 0.99, 2) if sma200 else None
        bk_r = round(sma200 * 0.95, 2) if sma200 else None
        reason = build_move_reason(
            ticker, "MACRO", t_metrics["day_chg_pct"], t_metrics["vol_ratio"],
            is_usd, "MACRO_FX" if is_usd else "NO", "BULLION" if is_gold else "NO",
            "COMMODITY" if is_crude else "NO", macro_ctx, tags, headlines, t_metrics, price,
        )
        return AssetScoreResult(
            input_name=raw_name.strip().upper(),
            ticker=ticker,
            asset_type="MACRO",
            theme_bucket="GOLD" if is_gold else ("OIL" if is_crude else "EXPORT"),
            fx_profile="MACRO_FX" if is_usd else "NO",
            gold_business="BULLION" if is_gold else "NO",
            crude_exposure="COMMODITY" if is_crude else "NO",
            currency=currency,
            price=round(price, 2),
            day_change_pct=t_metrics["day_chg_pct"],
            fundamental_score=fund_s,
            fx_score=_clamp(72.0 if macro_ctx.get("tnx_rising") else 52.0) if is_usd else None,
            gold_score=_clamp(68.0 if (currency == "INR" and macro_ctx.get("usdinr_rising")) else 50.0)
            if is_gold
            else None,
            crude_score=62.0 if is_crude else None,
            rate_score=rate_s,
            technical_score=tech_score,
            overall_score=ov_s,
            ceiling_or_target=round(sma200, 2) if sma200 else None,
            mos_or_edge_pct=edge,
            starter_rate=st_r,
            bulk_rate=bk_r,
            rate_status="MACRO_TRACK",
            yield_summary="Macro instrument",
            decision="TIME TO BUY" if (tech_score >= 60 and rate_s >= 55) else "WAIT AND SEE",
            holding_action=None,
            holding_pnl_pct=None,
            move_reason=reason,
            upcoming_events=corp_events,
            news_headlines=headlines,
        )

    if is_trust:
        sma200 = t_metrics["sma200"]
        nav_book = _safe_float(meta.get("nav_or_book")) or _safe_float(info.get("bookValue"))
        dist_yld = _safe_float(meta.get("dist_yield_pct"), 7.0) or 7.0
        base_ceil = (
            round(nav_book * 1.25, 2)
            if (nav_book and nav_book > 0)
            else (round(sma200 * 1.04, 2) if sma200 else None)
        )
        base_st = round(base_ceil * 0.90, 2) if base_ceil is not None else None
        base_bk = round(base_ceil * 0.75, 2) if base_ceil is not None else None

        yld_info = compute_dividend_consider_rates(
            ticker, "TRUST", price, tk, meta, base_st, base_bk, sym=sym
        )
        st_r = yld_info["starter_rate"]
        bk_r = yld_info["bulk_rate"]
        ceiling = round(st_r / 0.90, 2) if (st_r is not None and st_r > 0) else base_ceil
        mos = (
            round((1.0 - (price / ceiling)) * 100.0, 1)
            if (ceiling is not None and ceiling > 0 and price > 0)
            else None
        )

        fund_s = _clamp(62.0 + min(18.0, dist_yld * 1.3) - news_pen)
        rate_s = _clamp(
            82.0 if (mos is not None and mos >= 10) else (66.0 if (mos is not None and mos >= 0) else 45.0)
        )
        ov_s = _clamp(0.35 * fund_s + 0.35 * tech_score + 0.30 * rate_s)

        if bk_r is not None and price <= bk_r:
            rate_status = f"UNDER BULK (<= {bk_r:.2f})"
        elif st_r is not None and price <= st_r:
            rate_status = f"UNDER 1-2SH (<= {st_r:.2f})"
        else:
            rate_status = f"ABOVE RATE (<= {st_r:.2f})" if st_r is not None else "TRUST_TRACK"

        hold_act = hold_pnl = None
        if holding and price > 0:
            avg_p = holding["avg_price"]
            hold_pnl = round(((price - avg_p) / avg_p) * 100.0, 1)
            hold_act = "SELL" if (fund_s < 45 or news_pen >= 30) else "HOLD"

        reason = build_move_reason(
            ticker, "TRUST", t_metrics["day_chg_pct"], t_metrics["vol_ratio"],
            False, "NO", "NO", "NO", macro_ctx, tags, headlines, t_metrics, price,
        )
        return AssetScoreResult(
            input_name=raw_name.strip().upper(),
            ticker=ticker,
            asset_type="TRUST",
            theme_bucket="OTHER",
            fx_profile="NO",
            gold_business="NO",
            crude_exposure="NO",
            currency=currency,
            price=round(price, 2),
            day_change_pct=t_metrics["day_chg_pct"],
            fundamental_score=fund_s,
            fx_score=None,
            gold_score=None,
            crude_score=None,
            rate_score=rate_s,
            technical_score=tech_score,
            overall_score=ov_s,
            ceiling_or_target=ceiling,
            mos_or_edge_pct=mos,
            starter_rate=st_r,
            bulk_rate=bk_r,
            rate_status=rate_status,
            yield_summary=yld_info["yield_summary"],
            decision="TIME TO BUY" if (mos is not None and mos >= 10 and tech_score >= 55) else "WAIT AND SEE",
            holding_action=hold_act,
            holding_pnl_pct=hold_pnl,
            move_reason=reason,
            upcoming_events=corp_events,
            news_headlines=headlines,
        )

    stmt = extract_statement_fallbacks(tk, info)
    roe = _safe_float(info.get("returnOnEquity"))
    if roe is not None and abs(roe) <= 1.5:
        roe *= 100.0
    roa = _safe_float(info.get("returnOnAssets"))
    if roa is not None and abs(roa) <= 1.5:
        roa *= 100.0
    op_m = _safe_float(info.get("operatingMargins"))
    if op_m is not None and abs(op_m) <= 1.5:
        op_m *= 100.0

    fx_s = score_fx(fx_app, fx_prof, macro_ctx)
    gold_s = score_gold(gold_biz, macro_ctx)
    crude_s = score_crude(crude_exp, macro_ctx)

    core = 50.0
    if asset_type == "NON_BANK":
        if roe is not None:
            core += 15 if roe >= 15 else (-15 if roe < 8 else 0)
        if op_m is not None:
            core += 12 if op_m >= 15 else (-10 if op_m < 5 else 0)
        if stmt["ocf"] is not None and stmt["net_inc"] is not None and stmt["net_inc"] > 0:
            core += 15 if (stmt["ocf"] / stmt["net_inc"]) >= 0.85 else -12
    else:
        if roa is not None:
            core += 18 if roa >= 1.2 else -12
        if roe is not None:
            core += 17 if roe >= 14 else -10
    core_s = _clamp(core - news_pen)

    sec = 50.0
    if asset_type == "BANK":
        for k, good, bad, d_good, d_bad in [
            ("gnpa", 2.0, 4.0, 12, -18),
            ("nnpa", 0.6, 1.5, 14, -18),
            ("pcr", 70.0, 60.0, 10, -12),
            ("car", 15.0, 12.0, 10, -14),
            ("casa", 40.0, 25.0, 10, -8),
        ]:
            v = _safe_float(meta.get(k))
            if v is not None:
                if k in ("pcr", "car", "casa"):
                    sec += d_good if v >= good else (d_bad if v < bad else 0)
                else:
                    sec += d_good if v <= good else (d_bad if v > bad else 0)
    elif stmt["debt_to_eq"] is not None:
        sec += 22 if stmt["debt_to_eq"] <= 0.5 else (5 if stmt["debt_to_eq"] <= 1.0 else -20)
    sec_s = _clamp(sec - news_pen * 0.5)
    for extra in (gold_s, crude_s):
        if extra is not None:
            sec_s = _clamp(0.75 * sec_s + 0.25 * extra)

    fund_s = _clamp(
        (0.35 * core_s + 0.45 * sec_s + 0.20 * fx_s)
        if fx_s is not None
        else (0.45 * core_s + 0.55 * sec_s)
    )

    eps = _safe_float(info.get("trailingEps"))
    bvps = _safe_float(info.get("bookValue"))
    ceiling: Optional[float] = None
    if asset_type == "NON_BANK" and eps and eps > 0:
        ceiling = eps * (18.0 if fund_s >= 70 else 13.0)
    elif asset_type == "BANK" and bvps and bvps > 0:
        nnpa = _safe_float(meta.get("nnpa"), 0.5) or 0.5
        adj_bv = bvps * max(0.75, 1.0 - max(0.0, (nnpa - 1.0) * 0.08))
        fair_pb = 2.2 if (roe or 12.0) >= 16 else (1.5 if (roe or 12.0) >= 12 else 1.0)
        ceiling = adj_bv * fair_pb

    mkt_cap = _safe_float(info.get("marketCap"), 0.0) or 0.0
    is_mid_small = 0 < mkt_cap < (400_000_000_000 if currency == "INR" else 5_000_000_000)
    base_st = round(ceiling * 0.90, 2) if ceiling is not None else None
    base_bk = round(ceiling * (0.65 if is_mid_small else 0.75), 2) if ceiling is not None else None

    yld_info = compute_dividend_consider_rates(
        ticker, asset_type, price, tk, meta, base_st, base_bk, sym=sym
    )
    st_r = yld_info["starter_rate"]
    bk_r = yld_info["bulk_rate"]

    mos: Optional[float] = None
    rate_s = 50.0
    if ceiling is not None and ceiling > 0 and price > 0:
        mos = round((1.0 - (price / ceiling)) * 100.0, 1)
        rate_s = (
            92.0
            if mos >= 25
            else (78.0 if mos >= 15 else (60.0 if mos >= 0 else (40.0 if mos >= -20 else 20.0)))
        )
    rate_s = _clamp(rate_s)

    ov_s = _clamp(0.40 * fund_s + 0.25 * sec_s + 0.20 * rate_s + 0.15 * tech_score)

    if bk_r is not None and price <= bk_r:
        rate_status = f"UNDER BULK (<= {bk_r:.2f})"
    elif st_r is not None and price <= st_r:
        rate_status = f"UNDER 1-2SH (<= {st_r:.2f})"
    else:
        rate_status = f"ABOVE RATE (<= {st_r:.2f})" if st_r is not None else "NO_TARGET"

    if news_pen >= 30 or fund_s < 45 or sec_s < 35:
        decision = "AVOID"
    elif (mos is not None and mos >= 20) and fund_s >= 60 and tech_score >= 55:
        decision = "TIME TO BUY"
    elif fund_s >= 55:
        decision = "WAIT AND SEE"
    else:
        decision = "AVOID"

    hold_act = hold_pnl = None
    if holding and price > 0:
        avg_p = holding["avg_price"]
        hold_pnl = round(((price - avg_p) / avg_p) * 100.0, 1)
        if fund_s < 45 or sec_s < 35 or news_pen >= 30:
            hold_act = "SELL"
        elif (mos is not None and mos <= -30.0) and (
            (t_metrics["rsi14"] and t_metrics["rsi14"] > 72.0)
            or (t_metrics["sma200"] and price < t_metrics["sma200"])
        ):
            hold_act = "TRIM"
        else:
            hold_act = "HOLD"

    reason = build_move_reason(
        ticker, asset_type, t_metrics["day_chg_pct"], t_metrics["vol_ratio"],
        fx_app, fx_prof, gold_biz, crude_exp, macro_ctx, tags, headlines, t_metrics, price,
    )

    return AssetScoreResult(
        input_name=raw_name.strip().upper(),
        ticker=ticker,
        asset_type=asset_type,
        theme_bucket=theme,
        fx_profile=fx_prof if fx_app else "NO",
        gold_business=gold_biz,
        crude_exposure=crude_exp,
        currency=currency,
        price=round(price, 2),
        day_change_pct=t_metrics["day_chg_pct"],
        fundamental_score=fund_s,
        fx_score=fx_s,
        gold_score=gold_s,
        crude_score=crude_s,
        rate_score=rate_s,
        technical_score=tech_score,
        overall_score=ov_s,
        ceiling_or_target=round(ceiling, 2) if ceiling is not None else None,
        mos_or_edge_pct=mos,
        starter_rate=st_r,
        bulk_rate=bk_r,
        rate_status=rate_status,
        yield_summary=yld_info["yield_summary"],
        decision=decision,
        holding_action=hold_act,
        holding_pnl_pct=hold_pnl,
        move_reason=reason,
        upcoming_events=corp_events,
        news_headlines=headlines,
    )


def _should_include_in_telegram(mode: str, r: AssetScoreResult) -> bool:
    if r.decision == "INVALID":
        return False
    if mode in ("macro", "screen80"):
        return True
    if r.upcoming_events:
        return True
    if r.holding_action in ("SELL", "TRIM"):
        return True
    if r.decision in ("TIME TO BUY", "WAIT AND SEE"):
        return True
    return False


def format_mode_telegram(
    mode: str,
    results: List[AssetScoreResult],
    macro_ctx: dict,
    alerts: List[str],
    inr_capital: float = 500000.0,
    usd_capital: float = 10000.0,
    bullion: Optional[dict] = None,
) -> str:
    esc = html.escape
    filtered = [r for r in results if _should_include_in_telegram(mode, r)]
    if not filtered:
        return ""

    lines: List[str] = []

    if mode == "macro":
        b_rates = bullion if bullion is not None else fetch_portal_bullion_rates()
        portal_gold = b_rates.get("gold")
        portal_silver = b_rates.get("silver")

        lines.append("<b>Gold, Silver, USD/INR &amp; Crude Oil Briefing</b>")
        lines.append(
            f"10Y: <code>{macro_ctx.get('tnx')}%</code> | DXY: <code>{macro_ctx.get('dxy')}</code> | "
            f"USD/INR: <code>₹{macro_ctx.get('usdinr')}</code> | GoldBees: <code>₹{macro_ctx.get('gold_inr')}</code> | "
            f"Brent: <code>${macro_ctx.get('brent')}</code>"
        )
        if portal_gold:
            lines.append(f"<b>Portal Gold (1g):</b> <code>{esc(portal_gold['summary'])}</code>")
        if portal_silver:
            lines.append(f"<b>Portal Silver (1g / 1kg):</b> <code>{esc(portal_silver['summary'])}</code>")
        if alerts:
            lines.append("<b>Upcoming Macro Dates:</b> " + " | ".join(esc(a) for a in alerts))
        lines.append("")
        for r in filtered:
            sym = currency_symbol(r.currency)
            extra_eq = ""
            if r.ticker in ("GC=F", "GOLDBEES.NS") and portal_gold:
                extra_eq = (
                    f" (<code>24K ₹{portal_gold['rate_24k_1g']:,.0f}/g</code> | "
                    f"<code>22K ₹{portal_gold['rate_22k_1g']:,.0f}/g</code>)"
                )
            elif r.ticker in ("SI=F", "SILVERBEES.NS") and portal_silver:
                extra_eq = (
                    f" (<code>₹{portal_silver['rate_1g']:,.2f}/g</code> | "
                    f"<code>₹{portal_silver['rate_1kg']:,.0f}/kg</code>)"
                )
            lines.append(
                f"<b>{esc(r.input_name)}</b> (<code>{esc(r.ticker)}</code>) | Px: <code>{_fmt_price(r.price, sym)}</code>{extra_eq} "
                f"(<code>{r.day_change_pct:+.2f}%</code>) | <b>{esc(r.decision)}</b>\n"
                f"  <i>{esc(r.move_reason)}</i>"
            )

    elif mode == "news":
        lines.append("<b>Buy / Wait Stocks, InvIT/REIT Distributions &amp; Event Alerts</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            trust_badge = " | <code>InvIT/REIT</code>" if r.asset_type == "TRUST" else ""
            lines.append(
                f"<b>{esc(r.input_name)}</b> (<code>{_fmt_price(r.price, sym)}</code> | <b>{esc(r.decision)}</b>{trust_badge}) — {esc(r.move_reason)}"
            )
            if r.upcoming_events:
                label = "Distribution / Record / Window" if r.asset_type == "TRUST" else "Dividend / Bonus / Event"
                for ev in r.upcoming_events:
                    lines.append(f"  <b>{label}:</b> {esc(ev)}")
            if r.news_headlines:
                lines.append(f"  <b>Latest News:</b> {esc(r.news_headlines[0])}")
            lines.append("")

    elif mode == "screen80":
        lines.append("<b>NSE Gold / Export / Oil Picks (Score &gt;= 80)</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            sizing = compute_exact_shares(r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital)
            lines.append(
                f"<b>{esc(r.input_name)}</b> [<code>{esc(r.theme_bucket)}</code>] | Score: <code>{r.overall_score}</code> | <b>{esc(r.decision)}</b>\n"
                f"Px: <code>{_fmt_price(r.price, sym)}</code> | 1-2sh: <code>{_fmt_price(r.starter_rate, sym)}</code> | "
                f"Bulk: <code>{_fmt_price(r.bulk_rate, sym)}</code> | <b>{esc(r.rate_status)}</b>\n"
                f"  <b>Yield Math:</b> <code>{esc(r.yield_summary)}</code>\n"
                f"  <b>Sizing:</b> <code>{esc(sizing['order_summary'])}</code>"
            )

    else:  # watchlist
        lines.append("<b>Watchlist (TIME TO BUY &amp; WAIT AND SEE)</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            sizing = compute_exact_shares(r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital)
            hold_str = (
                f" | Hold: <b>{esc(r.holding_action)}</b> ({r.holding_pnl_pct:+.1f}%)"
                if (r.holding_action and r.holding_pnl_pct is not None)
                else (f" | Hold: <b>{esc(r.holding_action)}</b>" if r.holding_action else "")
            )
            lines.append(
                f"<b>{esc(r.input_name)}</b> [<code>{esc(r.asset_type)}</code>] | <b>{esc(r.decision)}</b>{hold_str} | Score: <code>{r.overall_score}</code>\n"
                f"Px: <code>{_fmt_price(r.price, sym)}</code> | 1-2sh: <code>{_fmt_price(r.starter_rate, sym)}</code> | "
                f"Bulk: <code>{_fmt_price(r.bulk_rate, sym)}</code> | {esc(r.rate_status)}\n"
                f"  <b>Yield Math:</b> <code>{esc(r.yield_summary)}</code>\n"
                f"  <b>Sizing:</b> <code>{esc(sizing['order_summary'])}</code>"
            )
            if r.upcoming_events:
                lines.append(f"  <b>Events:</b> {esc(' | '.join(r.upcoming_events))}")

    return "\n".join(lines).strip()


def send_telegram(text: str) -> None:
    if not text:
        print("Telegram skipped: no qualifying buy, wait-and-see, or event alerts to send.")
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not cid:
        print("Telegram skipped: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks: List[str] = []
    cur = ""
    for line in text.splitlines(keepends=True):
        if len(cur) + len(line) > 3800 and cur:
            chunks.append(cur.strip())
            cur = ""
        cur += line
    if cur.strip():
        chunks.append(cur.strip())
    for ch in chunks:
        payload = urllib.parse.urlencode(
            {"chat_id": cid, "text": ch, "parse_mode": "HTML", "disable_web_page_preview": "true"}
        ).encode("utf-8")
        with urllib.request.urlopen(urllib.request.Request(url, data=payload, method="POST"), timeout=10) as resp:
            if resp.status != 200:
                raise urllib.error.HTTPError(url, resp.status, "Telegram failed", resp.headers, None)


def run_consider_mode(
    watchlist_path: str = "watchlist.txt",
    holdings_path: str = "holdings.txt",
    default_market: str = "NS",
    inr_capital: float = 500000.0,
    usd_capital: float = 10000.0,
    send_tg: bool = True,
) -> pd.DataFrame:
    macro_ctx = get_macro_regime_context()
    overrides = load_overrides_json()
    holdings = load_holdings(holdings_path, default_market=default_market)

    targets = list(dict.fromkeys(load_watchlist(watchlist_path) + NSE_GOLD_EXPORT_OIL_UNIVERSE))
    results = [evaluate_item(t, overrides, macro_ctx, holdings, default_market=default_market) for t in targets]
    results = [r for r in results if r.decision != "INVALID"]

    today_date = dt.date.today()
    today_str = today_date.isoformat()
    state = load_alert_state()
    new_triggers: List[AssetScoreResult] = []
    board_window_alerts: Dict[str, str] = {}

    for r in results:
        if r.asset_type == "MACRO" or r.decision == "AVOID":
            continue

        bw = get_active_trust_board_window(r.ticker, today=today_date)
        prev = state.get(r.ticker, {})

        is_day_one_board_window = False
        if bw is not None and prev.get("last_board_window") != bw["window_key"]:
            is_day_one_board_window = True
            board_window_alerts[r.ticker] = bw["summary"]

        in_consider_zone = r.rate_status.startswith("UNDER BULK") or r.rate_status.startswith("UNDER 1-2SH")
        urgent_holding = r.holding_action in ("SELL", "TRIM")
        has_corp_event = len(r.upcoming_events) > 0

        if not (in_consider_zone or urgent_holding or has_corp_event or is_day_one_board_window):
            continue

        tier_rank = (
            2
            if r.rate_status.startswith("UNDER BULK")
            else (1 if r.rate_status.startswith("UNDER 1-2SH") else 0)
        )
        already_sent_today = (
            prev.get("date") == today_str
            and prev.get("tier_rank", 0) >= tier_rank
            and not urgent_holding
            and not is_day_one_board_window
        )

        if not already_sent_today:
            new_triggers.append(r)
            updated_entry = {
                "date": today_str,
                "tier_rank": tier_rank,
                "rate_status": r.rate_status,
                "price": r.price,
            }
            if bw is not None:
                updated_entry["last_board_window"] = bw["window_key"]
            elif "last_board_window" in prev:
                updated_entry["last_board_window"] = prev["last_board_window"]
            state[r.ticker] = updated_entry

    save_alert_state(state)

    if send_tg and new_triggers:
        esc = html.escape
        lines = [
            f"<b>Hourly Consider-Rate Alert ({today_str})</b>",
            f"Capital Base: <code>₹{inr_capital:,.0f}</code> | <code>${usd_capital:,.0f}</code>",
            f"USD/INR: <code>₹{macro_ctx.get('usdinr')}</code> | GoldBees: <code>₹{macro_ctx.get('gold_inr')}</code> | Brent: <code>${macro_ctx.get('brent')}</code>",
            "",
        ]
        for r in new_triggers:
            sym = currency_symbol(r.currency)
            sizing = compute_exact_shares(
                r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital
            )
            hold_txt = f" | Hold: <b>{esc(r.holding_action)}</b>" if r.holding_action in ("SELL", "TRIM") else ""

            lines.append(
                f"<b>{esc(r.input_name)}</b> [<code>{esc(r.asset_type)}</code>] | <b>{esc(r.decision)}</b>{hold_txt} | Score: <code>{r.overall_score}</code>\n"
                f"Current: <code>{_fmt_price(r.price, sym)}</code> (<code>{r.day_change_pct:+.2f}%</code>) | <b>{esc(r.rate_status)}</b>\n"
                f"1-2sh Rate: <code>{_fmt_price(r.starter_rate, sym)}</code> | Bulk Rate: <code>{_fmt_price(r.bulk_rate, sym)}</code>\n"
                f"<b>Yield Math:</b> <code>{esc(r.yield_summary)}</code>\n"
                f"<b>Order Sizing:</b> <code>{esc(sizing['order_summary'])}</code>\n"
                f"  <i>{esc(r.move_reason)}</i>"
            )
            if r.ticker in board_window_alerts:
                lines.append(f"  <b>Board Window Day 1:</b> {esc(board_window_alerts[r.ticker])}")
            if r.upcoming_events:
                lines.append(f"  <b>Dividend / Event:</b> {esc(' | '.join(r.upcoming_events))}")
            lines.append("")

        send_telegram("\n".join(lines).strip())
    elif send_tg:
        print("Hourly scan complete: no new stocks entered consider rate this hour.")

    rows = []
    for r in new_triggers:
        sizing = compute_exact_shares(
            r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital
        )
        rows.append(
            {
                "Stock": r.input_name,
                "Type": r.asset_type,
                "Price": r.price,
                "1-2Sh": r.starter_rate,
                "Bulk": r.bulk_rate,
                "Status": r.rate_status,
                "Yield_Math": r.yield_summary,
                "Order_Action": sizing["order_summary"],
                "Decision": r.decision,
                "Score": r.overall_score,
            }
        )
    return pd.DataFrame(rows)


def run_mode(
    mode: str,
    watchlist_path: str = "watchlist.txt",
    holdings_path: str = "holdings.txt",
    default_market: str = "NS",
    min_score: float = 80.0,
    inr_capital: float = 500000.0,
    usd_capital: float = 10000.0,
    send_tg: bool = True,
) -> pd.DataFrame:
    macro_ctx = get_macro_regime_context()
    alerts = get_upcoming_macro_alerts(window_days=10)
    overrides = load_overrides_json()
    holdings = load_holdings(holdings_path, default_market=default_market)
    bullion = fetch_portal_bullion_rates() if mode == "macro" else None

    if mode == "macro":
        targets = MACRO_TICKERS + [
            n
            for n in load_watchlist(watchlist_path)
            if resolve_ticker_symbol(n, default_market) in GOLD_LINKED_TICKERS
            or resolve_ticker_symbol(n, default_market) in CRUDE_LINKED_TICKERS
        ]
        targets = list(dict.fromkeys(targets))
    elif mode == "screen80":
        targets = list(NSE_GOLD_EXPORT_OIL_UNIVERSE)
    else:
        targets = load_watchlist(watchlist_path)

    results = [evaluate_item(t, overrides, macro_ctx, holdings, default_market=default_market) for t in targets]
    results = [r for r in results if r.decision != "INVALID"]

    if mode == "screen80":
        results = sorted(
            [r for r in results if r.theme_bucket in ("GOLD", "EXPORT", "OIL") and r.overall_score >= min_score],
            key=lambda x: x.overall_score,
            reverse=True,
        )

    if mode == "macro":
        portal_gold = (bullion or {}).get("gold")
        portal_silver = (bullion or {}).get("silver")
        rows = []
        for r in results:
            portal_col = "-"
            if portal_gold and r.ticker in ("GC=F", "GOLDBEES.NS"):
                portal_col = portal_gold["summary"]
            elif portal_silver and r.ticker in ("SI=F", "SILVERBEES.NS"):
                portal_col = portal_silver["summary"]
            rows.append(
                {
                    "Asset": r.input_name,
                    "Ticker": r.ticker,
                    "Price": r.price,
                    "Chg%": f"{r.day_change_pct:+.2f}%",
                    "Portal_Rate": portal_col,
                    "Decision": r.decision,
                    "Reason": r.move_reason,
                }
            )
    elif mode == "news":
        rows = [
            {
                "Stock": r.input_name,
                "Type": r.asset_type,
                "Price": r.price,
                "Chg%": f"{r.day_change_pct:+.2f}%",
                "Decision": r.decision,
                "Why_Moved": r.move_reason,
                "Events": "; ".join(r.upcoming_events) or "-",
            }
            for r in results
        ]
    elif mode == "screen80":
        rows = []
        for r in results:
            sz = compute_exact_shares(r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital)
            rows.append(
                {
                    "Stock": r.input_name,
                    "Category": r.theme_bucket,
                    "Score": r.overall_score,
                    "Price": r.price,
                    "1-2Sh": r.starter_rate,
                    "Bulk": r.bulk_rate,
                    "Rate_Advice": r.rate_status,
                    "Yield_Math": r.yield_summary,
                    "Sizing": sz["order_summary"],
                    "Decision": r.decision,
                }
            )
    else:
        rows = []
        for r in results:
            sz = compute_exact_shares(r.price, r.currency, r.overall_score, r.rate_status, inr_capital, usd_capital)
            rows.append(
                {
                    "Stock": r.input_name,
                    "Type": r.asset_type,
                    "Price": r.price,
                    "Chg%": f"{r.day_change_pct:+.2f}%",
                    "1-2Sh": r.starter_rate,
                    "Bulk": r.bulk_rate,
                    "Rate_Advice": r.rate_status,
                    "Yield_Math": r.yield_summary,
                    "Sizing": sz["order_summary"],
                    "Decision": r.decision,
                    "Hold": r.holding_action or "-",
                    "Overall": r.overall_score,
                }
            )

    if send_tg and results:
        send_telegram(
            format_mode_telegram(mode, results, macro_ctx, alerts, inr_capital, usd_capital, bullion=bullion)
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Mode Stock, InvIT/REIT, Gold, Crude, FX & Consider-Rate Monitor")
    parser.add_argument(
        "--mode",
        choices=["consider", "watchlist", "macro", "news", "screen80"],
        default="consider",
        help="Execution mode (default: consider)",
    )
    parser.add_argument("--watchlist", default="watchlist.txt")
    parser.add_argument("--holdings", default="holdings.txt")
    parser.add_argument("--default-market", choices=["NS", "US"], default="NS")
    parser.add_argument("--min-score", type=float, default=80.0)
    parser.add_argument("--inr-capital", type=float, default=500000.0)
    parser.add_argument("--usd-capital", type=float, default=10000.0)
    parser.add_argument("--no-tg", action="store_true")
    args = parser.parse_args()

    if args.mode == "consider":
        out = run_consider_mode(
            watchlist_path=args.watchlist,
            holdings_path=args.holdings,
            default_market=args.default_market,
            inr_capital=args.inr_capital,
            usd_capital=args.usd_capital,
            send_tg=not args.no_tg,
        )
    else:
        out = run_mode(
            mode=args.mode,
            watchlist_path=args.watchlist,
            holdings_path=args.holdings,
            default_market=args.default_market,
            min_score=args.min_score,
            inr_capital=args.inr_capital,
            usd_capital=args.usd_capital,
            send_tg=not args.no_tg,
        )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    if out.empty:
        print(f"[{args.mode}] No qualifying rows matched the filter criteria.")
    else:
        print(out.to_string(index=False))
