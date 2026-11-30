
import logging
import math
import time
from datetime import datetime, timezone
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
    MAX_RETRIES,
    RETRY_DELAY,
    MARKET_SYMBOLS,
    MIN_HISTORY_ROWS,
    NEWS_LANGUAGE,
    NEWS_COUNTRY,
    NEWS_EDITION,
)

logger = logging.getLogger(__name__)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 NSE-Investment-Agent/2.0"
})


# ============================================================
# 1. SAFE NUMBER CONVERSION
# ============================================================

def safe_number(value):
    """Return a finite float or None."""

    try:
        if value is None:
            return None

        result = float(value)

        if math.isfinite(result):
            return result

    except (TypeError, ValueError, OverflowError):
        pass

    return None


# ============================================================
# 2. DATA QUALITY HELPERS
# ============================================================

def assess_data_quality(info, history, news):
    """Assess availability without confusing missing data with zero."""

    info = info or {}

    price_available = (
        history is not None
        and not history.empty
        and "Close" in history.columns
    )

    fundamentals_fields = [
        "returnOnEquity",
        "dividendYield",
        "trailingPE",
        "priceToBook",
    ]

    available_fundamentals = sum(
        safe_number(info.get(field)) is not None
        for field in fundamentals_fields
    )

    fundamental_ratio = (
        available_fundamentals / len(fundamentals_fields)
    )

    technical_available = (
        history is not None
        and len(history) >= MIN_HISTORY_ROWS
    )

    news_available = bool(news)

    return {
        "price_available": price_available,
        "fundamentals_available": available_fundamentals > 0,
        "fundamentals_completeness": round(
            fundamental_ratio * 100, 1
        ),
        "technical_available": technical_available,
        "news_available": news_available,
        "history_rows": (
            len(history) if history is not None else 0
        ),
    }


# ============================================================
# 3. RETRY HELPER
# ============================================================

def retry_request(function, *args, **kwargs):
    """Retry transient data-source errors."""

    for attempt in range(MAX_RETRIES):

        try:
            return function(*args, **kwargs)

        except Exception as exc:

            logger.warning(
                "Attempt %s/%s failed: %s",
                attempt + 1,
                MAX_RETRIES,
                exc,
            )

            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))

    return None


# ============================================================
# 4. HISTORICAL PRICE DATA
# ============================================================

def fetch_history(symbol):
    """Fetch and validate historical OHLCV data."""

    def download():

        return yf.Ticker(symbol).history(
            period=HISTORY_PERIOD,
            interval=HISTORY_INTERVAL,
            auto_adjust=False,
            actions=True,
            raise_errors=True,
        )

    history = retry_request(download)

    if history is None or history.empty:
        logger.warning("No history available for %s", symbol)
        return pd.DataFrame()

    try:

        history = history.copy()

        history = history[
            ~history.index.duplicated(keep="last")
        ]

        history = history.sort_index()

        required_columns = ["Close"]

        for column in required_columns:

            if column not in history.columns:
                logger.warning(
                    "%s missing column %s",
                    symbol,
                    column,
                )
                return pd.DataFrame()

        for column in [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]:

            if column in history.columns:

                history[column] = pd.to_numeric(
                    history[column],
                    errors="coerce",
                )

        history = history.dropna(subset=["Close"])

        history = history[
            history["Close"] > 0
        ]

        if history.empty:
            return pd.DataFrame()

        return history

    except Exception as exc:

        logger.error(
            "History validation failed for %s: %s",
            symbol,
            exc,
        )

        return pd.DataFrame()


# ============================================================
# 5. COMPANY FUNDAMENTALS
# ============================================================

def fetch_info(symbol):
    """Fetch Yahoo Finance company fundamentals."""

    try:

        ticker = yf.Ticker(symbol)

        info = retry_request(
            lambda: ticker.info
        )

        if not isinstance(info, dict):
            return {}

        return info

    except Exception as exc:

        logger.warning(
            "Fundamentals unavailable for %s: %s",
            symbol,
            exc,
        )

        return {}


# ============================================================
# 6. NEWS COLLECTION
# ============================================================

def fetch_news(symbol, company_name):

    headlines = []
    seen = set()

    def add_headline(title):

        if not title:
            return

        title = " ".join(
            str(title).split()
        ).strip()

        if not title:
            return

        key = title.lower()

        if key not in seen:

            seen.add(key)
            headlines.append(title)

    # Yahoo Finance headlines.

    try:

        ticker = yf.Ticker(symbol)

        raw_news = retry_request(
            lambda: ticker.news
        ) or []

        for item in raw_news[:NEWS_LIMIT]:

            content = item.get("content") or {}

            title = (
                item.get("title")
                or content.get("title")
            )

            add_headline(title)

    except Exception as exc:

        logger.warning(
            "Yahoo news unavailable for %s: %s",
            symbol,
            exc,
        )

    # Google News RSS fallback.

    if len(headlines) < NEWS_LIMIT:

        query = quote(
            f'"{company_name}" NSE stock India'
        )

        url = (
            "https://news.google.com/rss/search?"
            f"q={query}"
            f"&hl={NEWS_LANGUAGE}"
            f"&gl={NEWS_COUNTRY}"
            f"&ceid={NEWS_EDITION}"
        )

        try:

            response = SESSION.get(
                url,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            root = ElementTree.fromstring(
                response.content
            )

            for item in root.findall(".//item"):

                element = item.find("title")

                if element is not None and element.text:

                    title = element.text.rsplit(
                        " - ", 1
                    )[0]

                    add_headline(title)

                if len(headlines) >= NEWS_LIMIT:
                    break

        except Exception as exc:

            logger.warning(
                "Google News RSS unavailable for %s: %s",
                symbol,
                exc,
            )

    return headlines[:NEWS_LIMIT]


# ============================================================
# 7. COMPLETE STOCK SNAPSHOT
# ============================================================

def get_company_snapshot(symbol):

    logger.info("Fetching %s", symbol)

    # Historical prices.
    history = fetch_history(symbol)

    if history.empty:
        logger.warning(
            "Skipping %s: price history unavailable",
            symbol,
        )
        return None

    closes = history["Close"].dropna()

    if len(closes) < 2:
        logger.warning(
            "Skipping %s: insufficient closing prices",
            symbol,
        )
        return None

    cmp = safe_number(closes.iloc[-1])

    previous = safe_number(closes.iloc[-2])

    if cmp is None or cmp <= 0:
        return None

    if previous is None or previous <= 0:
        return None

    # Fundamentals.
    info = fetch_info(symbol)

    company_name = (
        info.get("shortName")
        or info.get("longName")
        or symbol.replace(".NS", "")
    )

    # News.
    news = fetch_news(
        symbol,
        company_name,
    )

    # Data quality.
    quality = assess_data_quality(
        info,
        history,
        news,
    )

    # Historical price date.
    history_date = str(
        history.index[-1]
    )

    # Time-aware timestamp.
    fetched_at = datetime.now(
        timezone.utc
    ).isoformat()

    return {
        "symbol": symbol,
        "name": company_name,

        "info": info,
        "history": history,

        "cmp": cmp,
        "previous_close": previous,

        "price_change_pct": (
            cmp / previous - 1
        ) * 100,

        "history_date": history_date,
        "fetched_at": fetched_at,

        "news": news,

        "data_quality": quality,

        # Reusable ticker instance for corporate actions.
        "ticker": yf.Ticker(symbol),
    }


# ============================================================
# 8. MARKET OVERVIEW
# ============================================================

def fetch_market_data():

    results = {}

    for symbol, name in MARKET_SYMBOLS.items():

        logger.info(
            "Fetching market indicator: %s",
            name,
        )

        history = fetch_history(symbol)

        if history.empty or len(history) < 2:

            results[name] = {
                "available": False,
                "price": None,
                "change_pct": None,
            }

            continue

        close = safe_number(
            history["Close"].iloc[-1]
        )

        previous = safe_number(
            history["Close"].iloc[-2]
        )

        if (
            close is None
            or previous is None
            or previous <= 0
        ):

            results[name] = {
                "available": False,
                "price": None,
                "change_pct": None,
            }

            continue

        results[name] = {
            "available": True,
            "price": close,
            "previous_close": previous,
            "change_pct": (
                close / previous - 1
            ) * 100,
            "date": str(history.index[-1]),
        }

    return results


# ============================================================
# 9. CORPORATE ACTION DATA
# ============================================================

def fetch_corporate_actions(snapshot):

    ticker = snapshot.get("ticker")

    info = snapshot.get("info") or {}

    actions = []

    if ticker is None:
        return actions

    try:

        dividends = ticker.dividends

        if dividends is not None and not dividends.empty:

            latest = dividends.iloc[-1]

            actions.append({
                "type": "DIVIDEND",
                "amount": safe_number(latest),
                "date": str(dividends.index[-1].date()),
            })

    except Exception as exc:

        logger.warning(
            "Dividend data unavailable: %s",
            exc,
        )

    try:

        splits = ticker.splits

        if splits is not None and not splits.empty:

            latest_ratio = safe_number(
                splits.iloc[-1]
            )

            actions.append({
                "type": "SPLIT",
                "ratio": latest_ratio,
                "date": str(splits.index[-1].date()),
            })

    except Exception as exc:

        logger.warning(
            "Split data unavailable: %s",
            exc,
        )

    # Ex-dividend date from fundamentals.
    ex_dividend = info.get("exDividendDate")

    if ex_dividend:

        try:

            date = datetime.fromtimestamp(
                ex_dividend,
                tz=timezone.utc,
            ).date()

            actions.append({
                "type": "EX_DIVIDEND",
                "date": str(date),
                "amount": safe_number(
                    info.get("lastDividendValue")
                ),
            })

        except (ValueError, TypeError, OverflowError):
            pass

    return actions


# ============================================================
# 10. MARKET DATA QUALITY SUMMARY
# ============================================================

def market_data_quality(market_data):

    available = sum(
        1
        for item in market_data.values()
        if item.get("available")
    )

    total = len(market_data)

    return {
        "available": available,
        "total": total,
        "percentage": (
            round(available / total * 100, 1)
            if total
            else 0
        ),
    }
