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

MACRO_ALIASES: Dict[str, str] = {
    "GOLD": "GC=F", "GC=F": "GC=F",
    "SILVER": "SI=F", "SI=F": "SI=F",
    "CRUDE": "BZ=F", "BRENT": "BZ=F", "BZ=F": "BZ=F",
    "USDINR": "USDINR=X", "USD/INR": "USDINR=X", "USDINR=X": "USDINR=X",
    "DXY": "DX-Y.NYB", "DX-Y.NYB": "DX-Y.NYB",
    "GOLDBEES": "GOLDBEES.NS", "SILVERBEES": "SILVERBEES.NS",
    "TATSTEEL": "TATASTEEL.NS", "ZYDUSLIFGE": "ZYDUSLIFE.NS", "MANAPURAM": "MANAPPURAM.NS",
}

KNOWN_US_TICKERS = {
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "NVDA", "TSLA",
    "BRK-B", "JPM", "V", "MA", "JNJ", "UNH", "PG", "KO", "PEP", "WMT", "COST",
}

GOLD_LINKED_TICKERS = {
    "MANAPPURAM.NS": "GOLD_LOAN_NBFC", "MUTHOOTFIN.NS": "GOLD_LOAN_NBFC", "IIFL.NS": "GOLD_LOAN_NBFC",
    "TITAN.NS": "JEWELLERY", "KALYANKJIL.NS": "JEWELLERY", "SENCO.NS": "JEWELLERY",
}

CRUDE_LINKED_TICKERS = {
    "ONGC.NS": "CRUDE_PRODUCER", "OIL.NS": "CRUDE_PRODUCER", "GESHIP.NS": "CRUDE_PRODUCER",
    "RELIANCE.NS": "CRUDE_PRODUCER",
    "INDIGO.NS": "CRUDE_CONSUMER", "ASIANPAINT.NS": "CRUDE_CONSUMER", "BERGEPAINT.NS": "CRUDE_CONSUMER",
    "PIDILITIND.NS": "CRUDE_CONSUMER", "MRF.NS": "CRUDE_CONSUMER", "CEATLTD.NS": "CRUDE_CONSUMER",
    "IOC.NS": "OMC_DOWNSTREAM", "BPCL.NS": "OMC_DOWNSTREAM", "HPCL.NS": "OMC_DOWNSTREAM",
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


@dataclass
class AssetScoreResult:
    input_name: str
    ticker: str
    asset_type: str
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
        hist = yf_call_with_retry(lambda: yf.Ticker(candidate).history(period="5d", interval="1d"), retries=2, base_delay=0.5)
        return hist is not None and not hist.empty and "Close" in hist and not hist["Close"].dropna().empty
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
        first, second = (f"{cleaned}.NS", cleaned) if default_market.upper() == "NS" else (cleaned, f"{cleaned}.NS")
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
                if avg_price and avg_price > 0:
                    holdings[resolved] = {"avg_price": avg_price}
    return holdings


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
        "tnx": tnx, "tnx_rising": tnx_up,
        "dxy": dxy, "dxy_rising": dxy_up,
        "usdinr": fx, "usdinr_rising": fx_up, "usdinr_chg_pct": fx_chg,
        "gold_inr": gold, "gold_rising": gold_up, "gold_chg_pct": gold_chg,
        "brent": brent, "brent_rising": brent_up, "brent_chg_pct": brent_chg,
    }


def detect_asset_type(ticker: str, info: dict, meta: dict) -> str:
    explicit = (meta.get("type") or "").upper()
    if explicit in ("BANK", "NON_BANK", "MACRO"):
        return explicit
    if ticker.endswith(("=F", "=X")) or ticker.startswith(("GC=F", "SI=F", "BZ=F", "CL=F", "USDINR", "DX-Y", "GOLDBEES", "SILVERBEES")):
        return "MACRO"
    sec = (info.get("sector") or "").lower()
    ind = (info.get("industry") or "").lower()
    return "BANK" if any(k in sec or k in ind for k in ("bank", "financial", "insurance", "credit", "nbfc")) else "NON_BANK"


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

    # Classify theme bucket strictly into GOLD, EXPORT, OIL, or OTHER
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


def fetch_news_and_events(ticker: str, company_name: str, tk: yf.Ticker) -> Tuple[int, List[str], List[str], List[str]]:
    clean_sym = ticker.replace(".NS", "").replace(".BO", "")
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
        for item in root.findall(".//item")[:8]:
            title = (item.findtext("title") or "").strip()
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
            if re.search(r"\b(dividend|ex-dividend|record date|bonus share|bonus issue|stock split)\b", low):
                events.append(f"News: {short[:90]}")
    except Exception:
        pass

    today = dt.date.today()
    try:
        cal = yf_call_with_retry(lambda: tk.calendar, retries=2, base_delay=0.5)
        if isinstance(cal, dict):
            for key, prefix in [("Ex-Dividend Date", "Ex-Div"), ("Dividend Date", "Div Pay")]:
                val = cal.get(key)
                if isinstance(val, (dt.date, dt.datetime)):
                    d = val.date() if isinstance(val, dt.datetime) else val
                    if d >= today:
                        events.append(f"{prefix}: {d.isoformat()}")
            earn = cal.get("Earnings Date")
            if isinstance(earn, list) and earn and isinstance(earn[0], (dt.date, dt.datetime)):
                ed = earn[0].date() if isinstance(earn[0], dt.datetime) else earn[0]
                if ed >= today:
                    events.append(f"Earnings: {ed.isoformat()}")
    except Exception:
        pass

    unique_events = list(dict.fromkeys(events))[:3]
    return max(0, min(60, penalty - bonus)), headlines[:3], tags, unique_events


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
    ticker: str, asset_type: str, day_chg: float, vol_ratio: Optional[float],
    fx_app: bool, fx_prof: str, gold_biz: str, crude_exp: str,
    macro_ctx: dict, tags: List[str], headlines: List[str], t_metrics: dict, price: float,
) -> str:
    label = f"UP {day_chg:+.2f}%" if day_chg > 0.25 else (f"DOWN {day_chg:+.2f}%" if day_chg < -0.25 else f"FLAT ({day_chg:+.2f}%)")
    reasons: List[str] = []
    if tags:
        reasons.append(f"News: {', '.join(tags[:2])}")
    elif headlines:
        reasons.append(f"\"{headlines[0][:70]}\"")

    if gold_biz == "GOLD_LOAN_NBFC":
        reasons.append(f"Gold ({macro_ctx.get('gold_chg_pct', 0.0):+.2f}%) {'supports LTV cushion' if day_chg >= 0 else 'pressures LTV buffer'}")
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


def evaluate_item(
    raw_name: str, overrides: Dict[str, dict], macro_ctx: dict,
    holdings: Dict[str, dict], default_market: str = "NS",
) -> AssetScoreResult:
    ticker = resolve_ticker_symbol(raw_name, default_market=default_market)
    meta = dict(overrides.get(ticker, overrides.get(raw_name.strip().upper(), {})))
    holding = holdings.get(ticker)

    tk = yf.Ticker(ticker)
    info = yf_call_with_retry(lambda: tk.info or {}, retries=3, base_delay=0.7)
    hist = yf_call_with_retry(lambda: tk.history(period="1y", interval="1d"), retries=3, base_delay=0.7)

    currency = detect_currency(ticker, info)
    price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    if price is None and hist is not None and not hist.empty and "Close" in hist:
        s = hist["Close"].dropna()
        if not s.empty:
            price = _safe_float(s.iloc[-1])
    price = price or 0.0

    if price <= 0:
        return AssetScoreResult(
            input_name=raw_name.strip().upper(), ticker=ticker, asset_type="INVALID",
            theme_bucket="OTHER", fx_profile="NO", gold_business="NO", crude_exposure="NO",
            currency=currency, price=0.0, day_change_pct=0.0, fundamental_score=0.0,
            fx_score=None, gold_score=None, crude_score=None, rate_score=50.0,
            technical_score=50.0, overall_score=0.0, ceiling_or_target=None, mos_or_edge_pct=None,
            starter_rate=None, bulk_rate=None, rate_status="INVALID", decision="INVALID",
            holding_action=None, holding_pnl_pct=None,
            move_reason="Symbol not found or delisted", upcoming_events=[], news_headlines=[],
        )

    asset_type = detect_asset_type(ticker, info, meta)
    fx_app, fx_prof, gold_biz, crude_exp, theme = detect_relevance(ticker, currency, info, meta)
    company_name = info.get("shortName") or info.get("longName") or raw_name
    news_pen, headlines, tags, corp_events = fetch_news_and_events(ticker, company_name, tk)
    tech_score, t_metrics = score_technical(hist, price)

    if asset_type == "MACRO":
        is_usd = any(k in ticker for k in ("USD", "DX-Y"))
        is_gold = any(k in ticker for k in ("GC=F", "SI=F", "GOLD", "SILVER"))
        is_crude = any(k in ticker for k in ("BZ=F", "CL=F"))
        sma200 = t_metrics["sma200"]
        edge = round(((sma200 - price) / sma200) * 100.0, 1) if (sma200 and sma200 > 0) else None
        rate_s = _clamp(65.0 + (-12.0 if (is_gold and macro_ctx.get("tnx_rising") and macro_ctx.get("dxy_rising")) else 0.0))
        fund_s = _clamp(0.55 * tech_score + 0.45 * rate_s - news_pen * 0.4)
        ov_s = _clamp(0.45 * fund_s + 0.35 * tech_score + 0.20 * rate_s)
        st_r = round(sma200 * 0.99, 2) if sma200 else None
        bk_r = round(sma200 * 0.95, 2) if sma200 else None
        reason = build_move_reason(ticker, "MACRO", t_metrics["day_chg_pct"], t_metrics["vol_ratio"], is_usd, "MACRO_FX" if is_usd else "NO", "BULLION" if is_gold else "NO", "COMMODITY" if is_crude else "NO", macro_ctx, tags, headlines, t_metrics, price)
        return AssetScoreResult(
            input_name=raw_name.strip().upper(), ticker=ticker, asset_type="MACRO",
            theme_bucket="GOLD" if is_gold else ("OIL" if is_crude else "EXPORT"),
            fx_profile="MACRO_FX" if is_usd else "NO",
            gold_business="BULLION" if is_gold else "NO",
            crude_exposure="COMMODITY" if is_crude else "NO",
            currency=currency, price=round(price, 2), day_change_pct=t_metrics["day_chg_pct"],
            fundamental_score=fund_s,
            fx_score=_clamp(72.0 if macro_ctx.get("tnx_rising") else 52.0) if is_usd else None,
            gold_score=_clamp(68.0 if (currency == "INR" and macro_ctx.get("usdinr_rising")) else 50.0) if is_gold else None,
            crude_score=62.0 if is_crude else None,
            rate_score=rate_s, technical_score=tech_score, overall_score=ov_s,
            ceiling_or_target=round(sma200, 2) if sma200 else None, mos_or_edge_pct=edge,
            starter_rate=st_r, bulk_rate=bk_r, rate_status="MACRO_TRACK",
            decision="TIME TO BUY" if (tech_score >= 60 and rate_s >= 55) else "WAIT AND SEE",
            holding_action=None, holding_pnl_pct=None, move_reason=reason,
            upcoming_events=corp_events, news_headlines=headlines,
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
            ("gnpa", 2.0, 4.0, 12, -18), ("nnpa", 0.6, 1.5, 14, -18),
            ("pcr", 70.0, 60.0, 10, -12), ("car", 15.0, 12.0, 10, -14), ("casa", 40.0, 25.0, 10, -8),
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

    fund_s = _clamp((0.35 * core_s + 0.45 * sec_s + 0.20 * fx_s) if fx_s is not None else (0.45 * core_s + 0.55 * sec_s))

    eps = _safe_float(info.get("trailingEps"))
    bvps = _safe_float(info.get("bookValue"))
    ceiling: Optional[float] = None
    if asset_type == "NON_BANK" and eps and eps > 0:
        ceiling = eps * (18.0 if fund_s >= 70 else 13.0)
    elif asset_type == "BANK" and bvps and bvps > 0:
        nnpa = _safe_float(meta.get("nnpa"), 0.5)
        adj_bv = bvps * max(0.75, 1.0 - max(0.0, (nnpa - 1.0) * 0.08))
        fair_pb = 2.2 if (roe or 12.0) >= 16 else (1.5 if (roe or 12.0) >= 12 else 1.0)
        ceiling = adj_bv * fair_pb

    mos: Optional[float] = None
    rate_s = 50.0
    if ceiling and ceiling > 0 and price > 0:
        mos = round((1.0 - (price / ceiling)) * 100.0, 1)
        rate_s = 92.0 if mos >= 25 else (78.0 if mos >= 15 else (60.0 if mos >= 0 else (40.0 if mos >= -20 else 20.0)))
    rate_s = _clamp(rate_s)

    ov_s = _clamp(0.40 * fund_s + 0.25 * sec_s + 0.20 * rate_s + 0.15 * tech_score)

    mkt_cap = _safe_float(info.get("marketCap"), 0.0) or 0.0
    is_mid_small = 0 < mkt_cap < (400_000_000_000 if currency == "INR" else 5_000_000_000)
    st_r = round(ceiling * 0.90, 2) if ceiling else None
    bk_r = round(ceiling * (0.65 if is_mid_small else 0.75), 2) if ceiling else None

    if bk_r and price <= bk_r:
        rate_status = f"UNDER BULK (<= {bk_r:.2f})"
    elif st_r and price <= st_r:
        rate_status = f"UNDER 1-2SH (<= {st_r:.2f})"
    else:
        rate_status = f"ABOVE RATE (<= {st_r:.2f})" if st_r else "NO_TARGET"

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
        elif (mos is not None and mos <= -30.0) and ((t_metrics["rsi14"] and t_metrics["rsi14"] > 72.0) or (t_metrics["sma200"] and price < t_metrics["sma200"])):
            hold_act = "TRIM"
        else:
            hold_act = "HOLD"

    reason = build_move_reason(ticker, asset_type, t_metrics["day_chg_pct"], t_metrics["vol_ratio"], fx_app, fx_prof, gold_biz, crude_exp, macro_ctx, tags, headlines, t_metrics, price)

    return AssetScoreResult(
        input_name=raw_name.strip().upper(), ticker=ticker, asset_type=asset_type,
        theme_bucket=theme, fx_profile=fx_prof if fx_app else "NO",
        gold_business=gold_biz, crude_exposure=crude_exp,
        currency=currency, price=round(price, 2), day_change_pct=t_metrics["day_chg_pct"],
        fundamental_score=fund_s, fx_score=fx_s, gold_score=gold_s, crude_score=crude_s,
        rate_score=rate_s, technical_score=tech_score, overall_score=ov_s,
        ceiling_or_target=round(ceiling, 2) if ceiling else None, mos_or_edge_pct=mos,
        starter_rate=st_r, bulk_rate=bk_r, rate_status=rate_status,
        decision=decision, holding_action=hold_act, holding_pnl_pct=hold_pnl,
        move_reason=reason, upcoming_events=corp_events, news_headlines=headlines,
    )


def _should_include_in_telegram(mode: str, r: AssetScoreResult) -> bool:
    """
    Strictly sends ONLY:
      - TIME TO BUY or WAIT AND SEE stocks (suppresses AVOID noise)
      - Held stocks with SELL/TRIM/HOLD updates
      - Any stock with upcoming Dividend / Bonus / Split / Earnings events
      - Gold, USD/INR, or Crude Oil macro updates
    """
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


def format_mode_telegram(mode: str, results: List[AssetScoreResult], macro_ctx: dict, alerts: List[str]) -> str:
    esc = html.escape
    filtered = [r for r in results if _should_include_in_telegram(mode, r)]
    if not filtered:
        return ""

    lines: List[str] = []

    if mode == "macro":
        lines.append("<b>Gold, USD/INR &amp; Crude Oil Briefing</b>")
        lines.append(
            f"10Y: <code>{macro_ctx.get('tnx')}%</code> | DXY: <code>{macro_ctx.get('dxy')}</code> | "
            f"USD/INR: <code>₹{macro_ctx.get('usdinr')}</code> | GoldBees: <code>₹{macro_ctx.get('gold_inr')}</code> | "
            f"Brent: <code>${macro_ctx.get('brent')}</code>"
        )
        if alerts:
            lines.append("<b>Upcoming Macro Dates:</b> " + " | ".join(esc(a) for a in alerts))
        lines.append("")
        for r in filtered:
            sym = currency_symbol(r.currency)
            lines.append(
                f"<b>{esc(r.input_name)}</b> (<code>{esc(r.ticker)}</code>) | Px: <code>{sym}{r.price:.2f}</code> (<code>{r.day_change_pct:+.2f}%</code>) | <b>{esc(r.decision)}</b>\n"
                f"  <i>{esc(r.move_reason)}</i>"
            )

    elif mode == "news":
        lines.append("<b>Buy / Wait Stocks, Dividend &amp; Event Alerts</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            lines.append(f"<b>{esc(r.input_name)}</b> (<code>{sym}{r.price:.2f}</code> | <b>{esc(r.decision)}</b>) — {esc(r.move_reason)}")
            if r.upcoming_events:
                lines.append(f"  <b>Dividend / Bonus / Event:</b> {esc(' | '.join(r.upcoming_events))}")
            if r.news_headlines:
                lines.append(f"  <b>News:</b> {esc(r.news_headlines[0])}")

    elif mode == "screen80":
        lines.append("<b>NSE Gold / Export / Oil Picks (Score &gt;= 80)</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            lines.append(
                f"<b>{esc(r.input_name)}</b> [<code>{esc(r.theme_bucket)}</code>] | Score: <code>{r.overall_score}</code> | <b>{esc(r.decision)}</b>\n"
                f"Px: <code>{sym}{r.price:.2f}</code> | 1-2sh: <code>{sym}{r.starter_rate}</code> | Bulk: <code>{sym}{r.bulk_rate}</code> | <b>{esc(r.rate_status)}</b>"
            )

    else:  # watchlist
        lines.append("<b>Watchlist (TIME TO BUY &amp; WAIT AND SEE)</b>\n")
        for r in filtered:
            sym = currency_symbol(r.currency)
            hold_str = f" | Hold: <b>{esc(r.holding_action)}</b> ({r.holding_pnl_pct:+.1f}%)" if r.holding_action else ""
            fx_str = f"FX:{r.fx_profile}({r.fx_score})" if r.fx_score is not None else "FX:No"
            g_str = f"Gold:{r.gold_business}({r.gold_score})" if r.gold_score is not None else "Gold:No"
            c_str = f"Crude:{r.crude_exposure}({r.crude_score})" if r.crude_score is not None else "Crude:No"
            lines.append(
                f"<b>{esc(r.input_name)}</b> | <b>{esc(r.decision)}</b>{hold_str} | Score: <code>{r.overall_score}</code>\n"
                f"Px: <code>{sym}{r.price:.2f}</code> | 1-2sh: <code>{sym}{r.starter_rate}</code> | Bulk: <code>{sym}{r.bulk_rate}</code> | {esc(r.rate_status)}\n"
                f"<code>{esc(fx_str)} | {esc(g_str)} | {esc(c_str)}</code>"
            )
            if r.upcoming_events:
                lines.append(f"  <b>Events:</b> {esc(' | '.join(r.upcoming_events))}")

    return "\n".join(lines).strip()


def send_telegram(text: str) -> None:
    if not text:
        print("Telegram skipped: no TIME TO BUY, WAIT AND SEE, or event alerts to send.")
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not cid:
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
        payload = urllib.parse.urlencode({"chat_id": cid, "text": ch, "parse_mode": "HTML", "disable_web_page_preview": "true"}).encode("utf-8")
        with urllib.request.urlopen(urllib.request.Request(url, data=payload, method="POST"), timeout=10) as resp:
            if resp.status != 200:
                raise urllib.error.HTTPError(url, resp.status, "Telegram failed", resp.headers, None)


def run_mode(mode: str, watchlist_path: str = "watchlist.txt", holdings_path: str = "holdings.txt", default_market: str = "NS", min_score: float = 80.0, send_tg: bool = True) -> pd.DataFrame:
    macro_ctx = get_macro_regime_context()
    alerts = get_upcoming_macro_alerts(window_days=10)
    overrides = load_overrides_json()
    holdings = load_holdings(holdings_path, default_market=default_market)

    if mode == "macro":
        targets = MACRO_TICKERS + [
            n for n in load_watchlist(watchlist_path)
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
        rows = [{"Asset": r.input_name, "Ticker": r.ticker, "Price": r.price, "Chg%": f"{r.day_change_pct:+.2f}%", "Decision": r.decision, "Reason": r.move_reason} for r in results]
    elif mode == "news":
        rows = [{"Stock": r.input_name, "Price": r.price, "Chg%": f"{r.day_change_pct:+.2f}%", "Decision": r.decision, "Why_Moved": r.move_reason, "Events": "; ".join(r.upcoming_events) or "-"} for r in results]
    elif mode == "screen80":
        rows = [{"Stock": r.input_name, "Category": r.theme_bucket, "Score": r.overall_score, "Price": r.price, "1-2Sh": r.starter_rate, "Bulk": r.bulk_rate, "Rate_Advice": r.rate_status, "Decision": r.decision} for r in results]
    else:
        rows = [
            {
                "Stock": r.input_name, "Category": r.theme_bucket, "Price": r.price, "Chg%": f"{r.day_change_pct:+.2f}%",
                "FX": f"{r.fx_profile}({r.fx_score})" if r.fx_score is not None else "No",
                "Gold": f"{r.gold_business}({r.gold_score})" if r.gold_score is not None else "No",
                "Crude": f"{r.crude_exposure}({r.crude_score})" if r.crude_score is not None else "No",
                "1-2Sh": r.starter_rate, "Bulk": r.bulk_rate, "Rate_Advice": r.rate_status,
                "Decision": r.decision, "Hold": r.holding_action or "-", "Overall": r.overall_score,
            }
            for r in results
        ]

    if send_tg and results:
        send_telegram(format_mode_telegram(mode, results, macro_ctx, alerts))

    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["watchlist", "macro", "news", "screen80"], default="watchlist")
    parser.add_argument("--watchlist", default="watchlist.txt")
    parser.add_argument("--holdings", default="holdings.txt")
    parser.add_argument("--default-market", choices=["NS", "US"], default="NS")
    parser.add_argument("--min-score", type=float, default=80.0)
    parser.add_argument("--no-tg", action="store_true")
    args = parser.parse_args()

    out = run_mode(args.mode, args.watchlist, args.holdings, args.default_market, args.min_score, not args.no_tg)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    print(out.to_string(index=False))
