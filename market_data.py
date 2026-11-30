
import logging
import math
import time
from datetime import datetime
from urllib.parse import quote
from xml.etree import ElementTree

import pandas as pd
import requests
import yfinance as yf

from config import (
    HISTORY_PERIOD,
    HISTORY_INTERVAL,
    NEWS_LIMIT,
    REQUEST_TIMEOUT,
)

logger = logging.getLogger(__name__)


def safe_number(value):
    """Return a finite float or None."""
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def fetch_history(symbol):
    """Download daily price history with basic retry handling."""
    for attempt in range(3):
        try:
            history = yf.Ticker(symbol).history(
                period=HISTORY_PERIOD,
                interval=HISTORY_INTERVAL,
                auto_adjust=False,
                actions=True,
            )

            if history is not None and not history.empty:
                history = history.copy()
                history = history[~history.index.duplicated(keep="last")]
                history = history.sort_index()
                return history

        except Exception as exc:
            logger.warning(
                "History attempt %s failed for %s: %s",
                attempt + 1, symbol, exc
            )

        time.sleep(1 + attempt)

    return pd.DataFrame()


def fetch_info(symbol):
    """Fetch Yahoo Finance fundamentals."""
    try:
        return yf.Ticker(symbol).info or {}
    except Exception as exc:
        logger.warning("Info unavailable for %s: %s", symbol, exc)
        return {}


def fetch_news(symbol, company_name):
    """Collect Yahoo headlines and Google News RSS headlines."""
    headlines = []
    seen = set()

    def add_headline(title):
        if not title:
            return

        title = " ".join(str(title).split()).strip()
        key = title.lower()

        if key not in seen:
            seen.add(key)
            headlines.append(title)

    try:
        raw_news = yf.Ticker(symbol).news or []

        for item in raw_news[:NEWS_LIMIT]:
            content = item.get("content") or {}
            title = item.get("title") or content.get("title")
            add_headline(title)

    except Exception as exc:
        logger.warning("Yahoo news unavailable for %s: %s", symbol, exc)

    if len(headlines) < NEWS_LIMIT:
        query = quote(f'"{company_name}" stock India')
        url = (
            "https://news.google.com/rss/search?"
            f"q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        )

        try:
            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            response.raise_for_status()

            root = ElementTree.fromstring(response.content)

            for item in root.findall(".//item")[:NEWS_LIMIT]:
                element = item.find("title")

                if element is not None and element.text:
                    title = element.text.rsplit(" - ", 1)[0]
                    add_headline(title)

                if len(headlines) >= NEWS_LIMIT:
                    break

        except Exception as exc:
            logger.warning("Google RSS unavailable for %s: %s", symbol, exc)

    return headlines[:NEWS_LIMIT]


def fetch_market_data():
    """Fetch market index, currency and gold snapshots."""
    symbols = {
        "^NSEI": "Nifty 50",
        "^NSEBANK": "Bank Nifty",
        "^INDIAVIX": "India VIX",
        "INR=X": "USD/INR",
        "GC=F": "Gold Futures",
    }

    results = {}

    for symbol, name in symbols.items():
        history = fetch_history(symbol)

        if history.empty or len(history) < 2:
            results[name] = {"available": False}
            continue

        close = safe_number(history["Close"].iloc[-1])
        previous = safe_number(history["Close"].iloc[-2])

        if close is None or previous is None or previous == 0:
            results[name] = {"available": False}
            continue

        results[name] = {
            "available": True,
            "price": close,
            "change_pct": (close / previous - 1) * 100,
            "date": str(history.index[-1]),
        }

    return results


def get_company_snapshot(symbol):
    """Collect all data required for one stock."""
    ticker = yf.Ticker(symbol)

    info = fetch_info(symbol)
    history = fetch_history(symbol)

    if history.empty or "Close" not in history:
        return None

    closes = history["Close"].dropna()

    if len(closes) < 2:
        return None

    cmp = safe_number(closes.iloc[-1])

    if cmp is None or cmp <= 0:
        return None

    previous = safe_number(closes.iloc[-2])

    if previous is None or previous <= 0:
        return None

    company_name = (
        info.get("shortName")
        or info.get("longName")
        or symbol.replace(".NS", "")
    )

    return {
        "symbol": symbol,
        "name": company_name,
        "info": info,
        "history": history,
        "cmp": cmp,
        "previous_close": previous,
        "price_change_pct": (cmp / previous - 1) * 100,
        "history_date": str(history.index[-1]),
        "news": fetch_news(symbol, company_name),
        "ticker": ticker,
    }
