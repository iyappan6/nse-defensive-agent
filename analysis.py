
import math
import re

import numpy as np
import pandas as pd

from config import (
    MIN_MOS,
    IDEAL_MOS,
    MIN_ROE,
    MAX_DEBT_TO_EQUITY,
    MIN_CURRENT_RATIO,
    MAX_GRAHAM_PRODUCT,
    MIN_BANK_ROE,
    MIN_BANK_ROA,
    MAX_BANK_PB,
    DRAWDOWN_WARNING,
)


BEARISH_KEYWORDS = {
    "fraud": -3,
    "scam": -3,
    "default": -3,
    "bankruptcy": -3,
    "rbi restrictions": -3,
    "rbi ban": -3,
    "net loss": -3,
    "downgrade": -2,
    "sell rating": -2,
    "plunge": -2,
    "crash": -2,
    "probe": -2,
    "penalty": -2,
    "fine": -1,
    "npa": -2,
    "bad loan": -2,
    "margin pressure": -2,
    "misses estimates": -2,
    "earnings miss": -2,
    "layoffs": -1,
    "weak guidance": -2,
    "decline": -1,
    "falls": -1,
    "drops": -1,
    "bearish": -2,
}

BULLISH_KEYWORDS = {
    "upgrade": 2,
    "buy rating": 2,
    "surge": 2,
    "rally": 1,
    "profit jump": 2,
    "record profit": 2,
    "order win": 2,
    "wins order": 2,
    "strong growth": 2,
    "earnings beat": 2,
    "beats estimates": 2,
    "usfda approval": 2,
    "dividend": 1,
    "bonus": 2,
    "expansion": 1,
    "bullish": 2,
}

BANK_TICKERS = {
    "FEDERALBNK.NS",
    "KARURVYSYA.NS",
    "CUB.NS",
    "TMB.NS",
    "SOUTHBANK.NS",
    "KTKBANK.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
}

NBFC_TICKERS = {
    "MUTHOOTFIN.NS",
    "MANAPPURAM.NS",
}


def valid_number(value):
    try:
        number = float(value)
        return math.isfinite(number)
    except (TypeError, ValueError):
        return False


def calculate_rsi(close, period=14):
    """Wilder-style RSI."""
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi


def calculate_technical(history):
    """Calculate trend and momentum indicators."""
    if history is None or history.empty:
        return {"available": False}

    close = history["Close"].dropna()

    if len(close) < 30:
        return {"available": False}

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    rsi = calculate_rsi(close)

    returns = close.pct_change().dropna()

    volatility = None
    if len(returns) >= 20:
        volatility = float(returns.tail(60).std() * math.sqrt(252))

    rolling_peak = close.cummax()
    drawdown = close / rolling_peak - 1

    current = float(close.iloc[-1])

    result = {
        "available": True,
        "price": current,
        "sma20": float(sma20.iloc[-1]),
        "sma50": (
            float(sma50.iloc[-1])
            if pd.notna(sma50.iloc[-1]) else None
        ),
        "sma200": (
            float(sma200.iloc[-1])
            if pd.notna(sma200.iloc[-1]) else None
        ),
        "rsi": (
            float(rsi.iloc[-1])
            if pd.notna(rsi.iloc[-1]) else None
        ),
        "macd": float(macd.iloc[-1]),
        "macd_signal": float(signal.iloc[-1]),
        "volatility": volatility,
        "max_drawdown": float(drawdown.min()),
        "below_sma20": current < float(sma20.iloc[-1]),
        "below_sma50": (
            current < float(sma50.iloc[-1])
            if pd.notna(sma50.iloc[-1]) else None
        ),
        "above_sma200": (
            current > float(sma200.iloc[-1])
            if pd.notna(sma200.iloc[-1]) else None
        ),
    }

    # Five completed trading intervals.
    if len(close) >= 6:
        old_price = float(close.iloc[-6])
        result["return_5d"] = (
            (current / old_price - 1) * 100
            if old_price > 0 else None
        )
    else:
        result["return_5d"] = None

    bullish = (
        result["sma50"] is not None
        and result["sma200"] is not None
        and current > result["sma50"]
        and current > result["sma200"]
        and result["macd"] > result["macd_signal"]
    )

    bearish = (
        result["sma50"] is not None
        and result["sma200"] is not None
        and current < result["sma50"]
        and current < result["sma200"]
        and result["macd"] < result["macd_signal"]
    )

    if bullish:
        result["trend"] = "BULLISH"
    elif bearish:
        result["trend"] = "BEARISH"
    elif current > result["sma20"]:
        result["trend"] = "RECOVERING"
    else:
        result["trend"] = "WEAK / SIDEWAYS"

    return result


def analyze_sentiment(headlines):
    """Context-aware phrase matching with negation handling."""
    total = 0
    positive = []
    negative = []

    negation_words = {
        "not", "no", "without", "never", "fails", "failed"
    }

    for headline in headlines:
        text = headline.lower()
        score = 0

        for phrase, weight in BEARISH_KEYWORDS.items():
            if phrase in text:
                score += weight
                negative.append(phrase)

        for phrase, weight in BULLISH_KEYWORDS.items():
            if phrase in text:
                score += weight
                positive.append(phrase)

        # Avoid treating "not approved" as positive approval.
        words = re.findall(r"\b[\w-]+\b", text)

        for index, word in enumerate(words):
            if word in {"approval", "approved", "upgrade", "wins"}:
                context = words[max(0, index - 2):index]

                if any(w in negation_words for w in context):
                    score -= 2

        total += score

    return {
        "score": total,
        "positive": list(dict.fromkeys(positive)),
        "negative": list(dict.fromkeys(negative)),
        "headlines": headlines,
    }


def is_financial(symbol):
    return symbol in BANK_TICKERS or symbol in NBFC_TICKERS


def check_defensive_criteria(info, symbol):
    """Separate financial-institution checks from ordinary companies."""
    roe = info.get("returnOnEquity")
    div_yield = info.get("dividendYield")
    pe = info.get("trailingPE")
    pb = info.get("priceToBook")

    if not valid_number(roe):
        return False, {"reason": "Missing ROE"}

    if not valid_number(div_yield) or div_yield <= 0:
        return False, {"reason": "No verified dividend yield"}

    if not valid_number(pb) or pb <= 0:
        return False, {"reason": "Missing P/B"}

    details = {
        "roe": float(roe),
        "div_yield": float(div_yield) * 100,
        "pb": float(pb),
        "is_financial": is_financial(symbol),
    }

    if symbol in BANK_TICKERS:
        roa = info.get("returnOnAssets")

        if roe < MIN_BANK_ROE:
            return False, {
                "reason": f"Bank ROE below {MIN_BANK_ROE:.0%}",
                **details
            }

        if not valid_number(roa):
            return False, {
                "reason": "Missing bank ROA",
                **details
            }

        if roa < MIN_BANK_ROA:
            return False, {
                "reason": "Low bank ROA",
                **details
            }

        if pb > MAX_BANK_PB:
            return False, {
                "reason": "Bank P/B above threshold",
                **details
            }

        details["roa"] = float(roa)
        return True, details

    if symbol in NBFC_TICKERS:
        if roe < MIN_BANK_ROE:
            return False, {
                "reason": "Low NBFC ROE",
                **details
            }

        if pb > MAX_BANK_PB:
            return False, {
                "reason": "NBFC P/B above threshold",
                **details
            }

        return True, details

    if roe < MIN_ROE:
        return False, {
            "reason": "Low ROE",
            **details
        }

    if not valid_number(pe) or pe <= 0:
        return False, {
            "reason": "Missing or invalid P/E",
            **details
        }

    raw_de = info.get("debtToEquity")

    if not valid_number(raw_de):
        return False, {
            "reason": "Missing Debt-to-Equity",
            **details
        }

    de_ratio = float(raw_de) / 100.0

    if de_ratio > MAX_DEBT_TO_EQUITY:
        return False, {
            "reason": "High Debt-to-Equity",
            **details
        }

    current_ratio = info.get("currentRatio")

    if not valid_number(current_ratio):
        return False, {
            "reason": "Missing Current Ratio",
            **details
        }

    if current_ratio < MIN_CURRENT_RATIO:
        return False, {
            "reason": "Low Current Ratio",
            **details
        }

    graham_product = float(pe) * float(pb)

    if graham_product > MAX_GRAHAM_PRODUCT:
        return False, {
            "reason": "P/E x P/B above 22.5",
            **details
        }

    details.update({
        "de_ratio": de_ratio,
        "current_ratio": float(current_ratio),
        "pe": float(pe),
        "graham_product": graham_product,
    })

    return True, details


def calculate_graham_value(info):
    eps = info.get("trailingEps")
    book_value = info.get("bookValue")

    if (
        not valid_number(eps)
        or not valid_number(book_value)
        or eps <= 0
        or book_value <= 0
    ):
        return None

    return round(
        math.sqrt(MAX_GRAHAM_PRODUCT * eps * book_value),
        2
    )


def calculate_risk_score(technical, sentiment, details):
    """Heuristic risk score. Not a probability of loss."""
    score = 0

    if not technical.get("available"):
        return None

    if technical.get("trend") == "BEARISH":
        score += 25

    elif technical.get("trend") == "WEAK / SIDEWAYS":
        score += 10

    rsi = technical.get("rsi")

    if rsi is not None and rsi < 30:
        score += 5

    volatility = technical.get("volatility")

    if volatility is not None and volatility > 0.50:
        score += 15

    drawdown = technical.get("max_drawdown", 0)

    if drawdown < DRAWDOWN_WARNING:
        score += 15

    if sentiment.get("score", 0) <= -2:
        score += 20

    if details.get("reason"):
        score += 10

    return min(score, 100)


def analyze_stock(snapshot, theme):
    """Produce one normalized investment-analysis record."""
    info = snapshot["info"]
    symbol = snapshot["symbol"]
    cmp = snapshot["cmp"]

    technical = calculate_technical(snapshot["history"])
    sentiment = analyze_sentiment(snapshot["news"])

    passed, details = check_defensive_criteria(info, symbol)

    financial = is_financial(symbol)

    graham = None
    mos = None
    buy_low = None
    buy_high = None

    if not financial:
        graham = calculate_graham_value(info)

        if graham:
            mos = (1 - cmp / graham) * 100
            buy_low = round(graham * (1 - IDEAL_MOS), 2)
            buy_high = round(graham * (1 - MIN_MOS), 2)

    # Do not treat an InvIT/ETF as a Graham-valued ordinary company.
    special = (
        theme == "InvIT"
        or info.get("quoteType") == "ETF"
        or symbol == "GOLDBEES.NS"
    )

    bearish_news = sentiment["score"] <= -2

    return_5d = technical.get("return_5d")

    technical_downside = (
        technical.get("trend") == "BEARISH"
        and return_5d is not None
        and return_5d <= -2
    )

    going_down = bearish_news or technical_downside

    risk_score = calculate_risk_score(
        technical,
        sentiment,
        details,
    )

    buy_candidate = (
        not special
        and not financial
        and passed
        and mos is not None
        and mos >= MIN_MOS * 100
        and not going_down
        and risk_score is not None
        and risk_score < 60
    )

    # Financial institutions are screened separately, not assigned
    # an unsupported Graham-based buy target.
    return {
        "ticker": symbol.replace(".NS", ""),
        "symbol": symbol,
        "theme": theme,
        "name": snapshot["name"],
        "cmp": cmp,
        "price_change_pct": snapshot["price_change_pct"],
        "history_date": snapshot["history_date"],
        "financial": financial,
        "special": special,
        "graham": graham,
        "mos": mos,
        "buy_low": buy_low,
        "buy_high": buy_high,
        "passed": passed,
        "details": details,
        "technical": technical,
        "sentiment": sentiment,
        "going_down": going_down,
        "risk_score": risk_score,
        "buy_candidate": buy_candidate,
        "news_headline": (
            snapshot["news"][0]
            if snapshot["news"]
            else "No verified recent headline"
        ),
    }
