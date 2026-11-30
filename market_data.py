
import logging
import math
import random
import time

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

MAX_RETRIES = 3
RETRY_DELAY = 2
USER_AGENT = "Mozilla/5.0 NSE-Investment-Agent/2.0"

# Reuse HTTP connections for Google News.
HTTP = requests.Session()
HTTP.headers.update({"User-Agent": USER_AGENT})


# --------------------------------------------------
# 1. SAFE NUMBER CONVERSION
# --------------------------------------------------

def safe_number(value):
    """Return a finite float or None."""

    try:
        number = float(value)

        if math.isfinite(number):
            return number

    except (TypeError, ValueError, OverflowError):
        pass

    return None


# --------------------------------------------------
# 2. HISTORY NORMALIZATION
# --------------------------------------------------

def normalize_history(history, symbol):
    """Normalize Yahoo Finance historical data."""

    if history is None or history.empty:
        return pd.DataFrame()

    history = history.copy()

    # Handle occasional MultiIndex columns.
    if isinstance(history.columns, pd.MultiIndex):

        try:
            history.columns = history.columns.get_level_values(0)
        except Exception:
            pass

    history.columns = [
        str(column).strip().title()
        for column in history.columns
    ]

    if "Close" not in history.columns:
        logger.warning(
            "%s: Close column missing. Columns: %s",
            symbol,
            list(history.columns),
        )
        return pd.DataFrame()

    # Remove duplicate dates.
    history = history[
        ~history.index.duplicated(keep="last")
    ]

    history = history.sort_index()

    # Convert price columns to numeric.
    for column in (
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    ):
        if column in history.columns:
            history[column] = pd.to_numeric(
                history[column],
                errors="coerce",
            )

    history = history.dropna(
        subset=["Close"]
    )

    history = history[
        history["Close"] > 0
    ]

    return history


# --------------------------------------------------
# 3. RELIABLE HISTORICAL DATA
# --------------------------------------------------

def fetch_history(symbol, ticker=None):
    """
    Download historical prices with retries.

    Returns a DataFrame.
    Returns an empty DataFrame only when data
    genuinely cannot be retrieved.
    """

    if ticker is None:
        ticker = yf.Ticker(symbol)

    for attempt in range(MAX_RETRIES):

        try:
            logger.info(
                "Downloading history: %s (attempt %d)",
                symbol,
                attempt + 1,
            )

            history = ticker.history(
                period=HISTORY_PERIOD,
                interval=HISTORY_INTERVAL,
                auto_adjust=False,
                actions=True,
                raise_errors=True,
            )

            history = normalize_history(
                history,
                symbol,
            )

            if not history.empty:

                logger.info(
                    "%s: Retrieved %d historical rows.",
                    symbol,
                    len(history),
                )

                return history

            logger.warning(
                "%s: Yahoo returned empty history.",
                symbol,
            )

        except Exception as exc:

            logger.warning(
                "%s: History attempt %d failed: %s",
                symbol,
                attempt + 1,
                exc,
            )

        if attempt < MAX_RETRIES - 1:

            delay = (
                RETRY_DELAY * (2 ** attempt)
                + random.uniform(0, 1)
            )

            time.sleep(delay)

    logger.error(
        "%s: HISTORY UNAVAILABLE after %d attempts.",
        symbol,
        MAX_RETRIES,
    )

    return pd.DataFrame()


# --------------------------------------------------
# 4. FUNDAMENTAL DATA
# --------------------------------------------------

def fetch_info(symbol, ticker=None):
    """
    Fetch company fundamentals.

    Missing fundamentals are allowed.
    They must not invalidate available price history.
    """

    if ticker is None:
        ticker = yf.Ticker(symbol)

    for attempt in range(2):

        try:
            info = ticker.info

            if isinstance(info, dict) and info:

                logger.info(
                    "%s: Fundamental information retrieved.",
                    symbol,
                )

                return info

            logger.warning(
                "%s: Yahoo returned incomplete fundamentals.",
                symbol,
            )

        except Exception as exc:

            logger.warning(
                "%s: Fundamental attempt %d failed: %s",
                symbol,
                attempt + 1,
                exc,
            )

            if attempt == 0:
                time.sleep(2)

    logger.warning(
        "%s: Fundamentals unavailable. "
        "Continuing with price data.",
        symbol,
    )

    return {}


# --------------------------------------------------
# 5. NEWS COLLECTION
# --------------------------------------------------

def fetch_news(symbol, company_name):
    """Fetch Yahoo Finance and Google News headlines."""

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

    # Yahoo Finance news.
    try:

        ticker = yf.Ticker(symbol)

        raw_news = ticker.news or []

        for item in raw_news:

            content = item.get("content") or {}

            title = (
                item.get("title")
                or content.get("title")
            )

            add_headline(title)

            if len(headlines) >= NEWS_LIMIT:
                break

    except Exception as exc:

        logger.warning(
            "%s: Yahoo news unavailable: %s",
            symbol,
            exc,
        )

    # Google News fallback.
    if len(headlines) < NEWS_LIMIT:

        query = (
            f'"{company_name}" NSE stock India'
        )

        try:

            response = HTTP.get(
                "https://news.google.com/rss/search",
                params={
                    "q": query,
                    "hl": "en-IN",
                    "gl": "IN",
                    "ceid": "IN:en",
                },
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
                        " - ",
                        1,
                    )[0]

                    add_headline(title)

                if len(headlines) >= NEWS_LIMIT:
                    break

        except Exception as exc:

            logger.warning(
                "%s: Google News unavailable: %s",
                symbol,
                exc,
            )

    logger.info(
        "%s: Retrieved %d headlines.",
        symbol,
        len(headlines),
    )

    return headlines[:NEWS_LIMIT]


# --------------------------------------------------
# 6. MARKET DATA
# --------------------------------------------------

def fetch_market_data():
    """
    Fetch market indices, currency and gold.

    Each instrument is handled independently.
    One failed instrument cannot stop the others.
    """

    symbols = {
        "^NSEI": "Nifty 50",
        "^NSEBANK": "Bank Nifty",
        "^INDIAVIX": "India VIX",
        "INR=X": "USD/INR",
        "GC=F": "Gold Futures",
    }

    results = {}

    for symbol, name in symbols.items():

        try:

            ticker = yf.Ticker(symbol)

            history = fetch_history(
                symbol,
                ticker,
            )

            if history.empty or len(history) < 2:

                results[name] = {
                    "available": False,
                    "reason": "Insufficient historical data",
                }

                continue

            closes = history["Close"].dropna()

            if len(closes) < 2:

                results[name] = {
                    "available": False,
                    "reason": "Insufficient valid closing prices",
                }

                continue

            current = safe_number(
                closes.iloc[-1]
            )

            previous = safe_number(
                closes.iloc[-2]
            )

            if (
                current is None
                or previous is None
                or previous <= 0
            ):

                results[name] = {
                    "available": False,
                    "reason": "Invalid closing price",
                }

                continue

            change_pct = (
                (current / previous) - 1
            ) * 100

            results[name] = {
                "available": True,
                "price": current,
                "previous_close": previous,
                "change_pct": change_pct,
                "date": str(history.index[-1]),
                "source": "Yahoo Finance",
            }

            logger.info(
                "%s: %.2f (%+.2f%%)",
                name,
                current,
                change_pct,
            )

        except Exception as exc:

            logger.exception(
                "Market data failed for %s",
                name,
            )

            results[name] = {
                "available": False,
                "reason": str(exc)[:150],
            }

    return results


# --------------------------------------------------
# 7. COMPLETE COMPANY SNAPSHOT
# --------------------------------------------------

def get_company_snapshot(symbol):
    """
    Get the complete stock snapshot.

    Critical rule:
    Valid historical prices are sufficient to create
    a snapshot. Missing fundamentals or news do not
    automatically make the stock unavailable.
    """

    logger.info(
        "Starting company snapshot: %s",
        symbol,
    )

    try:

        # Create only one ticker object.
        ticker = yf.Ticker(symbol)

        # Step 1: Historical price data.
        history = fetch_history(
            symbol,
            ticker,
        )

        if history.empty:

            logger.error(
                "%s: No valid historical prices.",
                symbol,
            )

            return None

        closes = history["Close"].dropna()

        if len(closes) < 2:

            logger.error(
                "%s: Insufficient price history.",
                symbol,
            )

            return None

        cmp = safe_number(
            closes.iloc[-1]
        )

        previous = safe_number(
            closes.iloc[-2]
        )

        if (
            cmp is None
            or previous is None
            or cmp <= 0
            or previous <= 0
        ):

            logger.error(
                "%s: Invalid market prices.",
                symbol,
            )

            return None

        # Step 2: Fundamentals.
        # These are optional.
        info = fetch_info(
            symbol,
            ticker,
        )

        # Step 3: Company name.
        company_name = (
            info.get("shortName")
            or info.get("longName")
            or symbol.replace(".NS", "")
        )

        # Step 4: News.
        # News failures must not invalidate stock data.
        news = fetch_news(
            symbol,
            company_name,
        )

        # Step 5: Data quality.
        missing_fields = []

        if not info:
            missing_fields.append(
                "Fundamentals unavailable"
            )

        if not news:
            missing_fields.append(
                "News unavailable"
            )

        if "Volume" not in history.columns:
            missing_fields.append(
                "Volume unavailable"
            )

        result = {
            "symbol": symbol,
            "name": company_name,

            "ticker": ticker,

            "info": info,

            "history": history,

            "cmp": cmp,

            "previous_close": previous,

            "price_change_pct": (
                (cmp / previous) - 1
            ) * 100,

            "history_date": str(
                history.index[-1]
            ),

            "news": news,

            "data_quality": {
                "price_available": True,
                "fundamentals_available": bool(info),
                "news_available": bool(news),
                "missing_fields": missing_fields,
            },
        }

        logger.info(
            "%s: Snapshot successful. "
            "CMP=%.2f | Fundamentals=%s | News=%d",
            symbol,
            cmp,
            bool(info),
            len(news),
        )

        return result

    except Exception as exc:

        logger.exception(
            "%s: Snapshot failed: %s",
            symbol,
            exc,
        )

        return None
