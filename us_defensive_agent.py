import os
import math
import time
import json
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, date
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURATION & DEFENSIVE THRESHOLDS
# ==========================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
WATCHLIST_FILE = "us_watchlist.txt"
EST = ZoneInfo("America/New_York")

# US Defensive Stock Criteria
MIN_MARKET_CAP_USD = 10_000_000_000   # $10 Billion minimum size
MAX_PE_STANDARD = 20.0                # Max P/E for standard companies
MAX_PE_HIGH_ROE = 25.0                # Max P/E if ROE >= 20%
MIN_ROE_PCT = 12.0                    # Minimum Return on Equity (12%)
MIN_CURRENT_RATIO = 1.4               # Liquidity buffer (non-banks)
MAX_DEBT_TO_EQUITY = 1.1              # Debt/Equity <= 1.1 (non-banks)
BASE_MARGIN_OF_SAFETY = 0.15          # 15% baseline discount below Fair Ceiling

# US Defensive ETF Criteria
MAX_ETF_EXPENSE_RATIO_PCT = 0.25      # Max 0.25% annual expense ratio
MAX_ETF_PE = 26.0                     # Reasonable index P/E ceiling

# Earnings & Dividend Safety Guardrails
EARNINGS_BLACKOUT_DAYS = 14           # Wait if earnings are within 14 days
MAX_PAYOUT_RATIO_PCT = 75.0           # Max sustainable earnings payout ratio (%)

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

DEFAULT_US_WATCHLIST = [
    # Defensive & Core ETFs
    "SCHD",  # Schwab U.S. Dividend Equity ETF
    "VOO",   # Vanguard S&P 500 ETF
    "XLP",   # Consumer Staples Sector ETF
    "XLV",   # Health Care Sector ETF
    # Individual US Defensive Stocks
    "JNJ",   # Johnson & Johnson
    "PG",    # Procter & Gamble
    "KO",    # Coca-Cola
    "PEP",   # PepsiCo
    "WMT",   # Walmart
    "MSFT",  # Microsoft
    "GOOGL", # Alphabet
    "BRK-B", # Berkshire Hathaway
    "JPM",   # JPMorgan Chase
    "UNH",   # UnitedHealth Group
    "ABBV",  # AbbVie
    "CVX",   # Chevron
    "VZ",    # Verizon
    "MCD",   # McDonald's
]

# ==========================================
# 2. TELEGRAM & WATCHLIST HELPERS
# ==========================================
def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print(msg)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    chunks = [msg[i:i + 3900] for i in range(0, len(msg), 3900)]
    for chunk in chunks:
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            resp.raise_for_status()
        except Exception as e:
            print(f"Telegram send error: {e}")

def load_us_watchlist() -> list[str]:
    if not os.path.exists(WATCHLIST_FILE):
        with open(WATCHLIST_FILE, "w") as f:
            f.write("\n".join(DEFAULT_US_WATCHLIST) + "\n")
        return DEFAULT_US_WATCHLIST

    with open(WATCHLIST_FILE, "r") as f:
        tickers = [
            line.strip().upper()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]
    return list(dict.fromkeys(tickers))

# ==========================================
# 3. AI NEWS PREDICTION & HEADLINE EXTRACTION
# ==========================================
class NewsPrediction(BaseModel):
    sentiment: str = Field(description="BULLISH, NEUTRAL, or BEARISH")
    impact_score: int = Field(description="Integer from -5 (severe negative catalyst) to +5 (strong positive catalyst)")
    predicted_bias: str = Field(description="UPWARD_RECOVERY, RANGE_BOUND, or DOWNSIDE_RISK")
    summary: str = Field(description="Concise 1-sentence catalyst & price outlook summary based on the headlines")

def fetch_recent_news(stock: yf.Ticker, limit: int = 5) -> list[dict]:
    """Extracts recent news titles, publishers, and short summaries from yfinance."""
    articles = []
    try:
        raw_news = stock.news or []
        for item in raw_news[:limit]:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            provider = content.get("provider") or {}
            publisher = (
                provider.get("displayName")
                if isinstance(provider, dict)
                else (content.get("publisher") or "News")
            )
            summary = (content.get("summary") or content.get("description") or "").strip()
            if title:
                articles.append({
                    "title": title,
                    "publisher": publisher or "News",
                    "summary": summary[:160],
                })
    except Exception as e:
        print(f"News fetch warning: {e}")
    return articles

def analyze_news_prediction(
    ticker: str, name: str, price: float, buy_zone: float, articles: list[dict]
) -> NewsPrediction | None:
    """Uses Gemini to evaluate news sentiment and predict short-to-medium term catalyst direction."""
    if not client or not articles:
        return None

    headline_snippets = [
        f"[{a['publisher']}] {a['title']}" + (f" — {a['summary']}" if a["summary"] else "")
        for a in articles
    ]

    prompt = f"""
    You are a defensive equity research analyst evaluating recent news catalysts for {name} ({ticker}).
    Current Price: ${price} \vert{} Defensive Buy Zone Ceiling:${buy_zone}

    Analyze the recent headlines below and predict their near-term price impact:
    - Distinguish between temporary market noise (which creates defensive buying opportunities) vs. structural business deterioration (dividend cuts, major lawsuits, guidance slashes, credit downgrades).
    - Emit BULLISH (+2 to +5) if catalysts support upside recovery.
    - Emit NEUTRAL (-1 to +1) if headlines are routine noise.
    - Emit BEARISH (-2 to -5) if breaking news poses real downside risk.

    Recent Headlines:
    {json.dumps(headline_snippets, indent=2)}
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NewsPrediction,
                temperature=0.1,
            ),
        )
        return NewsPrediction.model_validate_json(response.text)
    except Exception as e:
        print(f"Gemini news prediction failed for {ticker}: {e}")
        return None

def format_news_details(news_pred: NewsPrediction | None, articles: list[dict] | None) -> str:
    """Formats the AI news outlook plus the top 2 concrete headlines for Telegram."""
    if not news_pred and not articles:
        return ""

    out = []
    if news_pred:
        badge = "📈" if news_pred.sentiment == "BULLISH" else ("📉" if news_pred.sentiment == "BEARISH" else "➖")
        out.append(
            f"\n  {badge} <b>AI News Outlook ({news_pred.sentiment}, {news_pred.impact_score:+d}/5 | "
            f"{news_pred.predicted_bias}):</b> {news_pred.summary}"
        )

    if articles:
        out.append("  📰 <b>Latest Headlines:</b>")
        for art in articles[:2]:
            out.append(f"    • <i>[{art['publisher']}]</i> {art['title']}")

    return "\n".join(out)

# ==========================================
# 4. US MACRO REGIME & DYNAMIC MARGIN OF SAFETY
# ==========================================
def fetch_us_macro_regime() -> dict:
    mos = BASE_MARGIN_OF_SAFETY
    adjustments = []

    sp500_price = None
    sp500_200dma = None
    sp500_regime = "UNKNOWN"
    vix_val = None
    tnx_yield = None

    try:
        sp = yf.download("^GSPC", period="1y", interval="1d", progress=False)
        if not sp.empty:
            if isinstance(sp.columns, pd.MultiIndex):
                sp.columns = sp.columns.get_level_values(0)
            close = sp["Close"].dropna()
            sp500_price = round(float(close.iloc[-1]), 2)
            sp500_200dma = round(float(close.rolling(window=min(200, len(close))).mean().iloc[-1]), 2)
            if sp500_price < sp500_200dma:
                sp500_regime = "BEARISH (< 200-DMA)"
                mos += 0.05
                adjustments.append("+5% S&P<200DMA")
            else:
                sp500_regime = "BULLISH (> 200-DMA)"
    except Exception as e:
        print(f"Warning: ^GSPC fetch failed ({e})")

    try:
        vix_df = yf.download("^VIX", period="5d", interval="1d", progress=False)
        if not vix_df.empty:
            if isinstance(vix_df.columns, pd.MultiIndex):
                vix_df.columns = vix_df.columns.get_level_values(0)
            vix_val = round(float(vix_df["Close"].dropna().iloc[-1]), 2)
            if vix_val >= 30.0:
                mos += 0.06
                adjustments.append("+6% Panic VIX")
            elif vix_val >= 22.0:
                mos += 0.03
                adjustments.append("+3% Elevated VIX")
    except Exception as e:
        print(f"Warning: ^VIX fetch failed ({e})")

    try:
        tnx_df = yf.download("^TNX", period="5d", interval="1d", progress=False)
        if not tnx_df.empty:
            if isinstance(tnx_df.columns, pd.MultiIndex):
                tnx_df.columns = tnx_df.columns.get_level_values(0)
            raw_tnx = float(tnx_df["Close"].dropna().iloc[-1])
            tnx_yield = round(raw_tnx / 10.0 if raw_tnx > 20.0 else raw_tnx, 2)
            if tnx_yield >= 5.0:
                mos += 0.04
                adjustments.append("+4% 10Y>=5.0%")
            elif tnx_yield >= 4.5:
                mos += 0.02
                adjustments.append("+2% 10Y>=4.5%")
    except Exception as e:
        print(f"Warning: ^TNX fetch failed ({e})")

    dynamic_mos = round(min(max(mos, 0.12), 0.30), 2)

    if dynamic_mos >= 0.22:
        pacing_advice = "Deploy in small 25% tranches (high macro caution)."
    elif dynamic_mos >= 0.18:
        pacing_advice = "Deploy in 50% tranches (moderate macro volatility)."
    else:
        pacing_advice = "Normal tranche sizing allowed (favorable macro)."

    return {
        "sp500_price": sp500_price,
        "sp500_200dma": sp500_200dma,
        "sp500_regime": sp500_regime,
        "vix": vix_val,
        "tnx_yield": tnx_yield,
        "dynamic_mos": dynamic_mos,
        "mos_pct": int(round(dynamic_mos * 100)),
        "adjustments": adjustments,
        "pacing_advice": pacing_advice,
    }

# ==========================================
# 5. TECHNICAL INDICATORS (200-DMA, 52W HIGH & 14-RSI)
# ==========================================
def fetch_technicals(ticker: str) -> dict:
    hist = yf.download(ticker, period="1y", interval="1d", progress=False)
    if hist.empty or len(hist) < 30:
        return {"rsi_14": None, "dma_200": None, "pct_from_200dma": None, "drawdown_52w": None}

    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)

    close = hist["Close"].dropna()
    high_52w = float(hist["High"].dropna().max())
    dma_200 = float(close.rolling(window=min(200, len(close))).mean().iloc[-1])
    last_close = float(close.iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss
    rsi_series = 100 - (100 / (1 + rs))
    rsi_14 = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else None

    pct_from_200dma = ((last_close - dma_200) / dma_200) * 100 if dma_200 > 0 else 0.0
    drawdown_52w = ((last_close - high_52w) / high_52w) * 100 if high_52w > 0 else 0.0

    return {
        "rsi_14": round(rsi_14, 1) if rsi_14 is not None else None,
        "dma_200": round(dma_200, 2),
        "pct_from_200dma": round(pct_from_200dma, 1),
        "drawdown_52w": round(drawdown_52w, 1),
    }

# ==========================================
# 6. UPCOMING EARNINGS & DIVIDEND SAFETY CHECKS
# ==========================================
def get_upcoming_earnings_info(stock: yf.Ticker, info: dict) -> dict:
    today_est = datetime.now(EST).date()
    next_date = None

    try:
        cal = stock.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            ed_list = cal["Earnings Date"]
            if not isinstance(ed_list, list):
                ed_list = [ed_list]
            future_dates = []
            for d in ed_list:
                if isinstance(d, datetime):
                    d_date = d.date()
                elif isinstance(d, date):
                    d_date = d
                else:
                    d_date = pd.to_datetime(d).date()
                if d_date >= today_est:
                    future_dates.append(d_date)
            if future_dates:
                next_date = min(future_dates)
    except Exception:
        pass

    if next_date is None:
        ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
        if ts:
            try:
                d_date = datetime.fromtimestamp(ts, tz=EST).date()
                if d_date >= today_est:
                    next_date = d_date
            except Exception:
                pass

    if next_date is None:
        return {"earnings_date": "N/A", "days_to_earnings": None, "earnings_warning": False}

    days_left = (next_date - today_est).days
    return {
        "earnings_date": next_date.strftime("%Y-%m-%d"),
        "days_to_earnings": days_left,
        "earnings_warning": bool(0 <= days_left <= EARNINGS_BLACKOUT_DAYS),
    }

def evaluate_dividend_safety(stock: yf.Ticker, info: dict, sector: str, is_financial: bool) -> dict:
    div_rate = info.get("dividendRate") or 0
    div_yield_raw = info.get("dividendYield") or 0
    div_yield = round(div_yield_raw if div_yield_raw > 0.25 else div_yield_raw * 100, 2)

    if div_rate <= 0 and div_yield <= 0:
        return {
            "div_yield": 0.0,
            "payout_ratio": None,
            "fcf_coverage": None,
            "div_safety": "NO_DIVIDEND",
            "div_flag": None,
        }

    payout_raw = info.get("payoutRatio")
    payout_pct = round(payout_raw * 100, 1) if payout_raw is not None else None

    fcf = info.get("freeCashflow")
    shares = info.get("sharesOutstanding")
    fcf_coverage = None
    if not is_financial and fcf and shares and div_rate > 0:
        total_div_obligation = div_rate * shares
        if total_div_obligation > 0:
            fcf_coverage = round(fcf / total_div_obligation, 2)

    div_cut_detected = False
    try:
        divs = stock.dividends
        if divs is not None and not divs.empty:
            annual_divs = divs.resample("YE").sum()
            if len(annual_divs) >= 3:
                prev_full = float(annual_divs.iloc[-3])
                last_full = float(annual_divs.iloc[-2])
                if prev_full > 0 and last_full < (prev_full * 0.95):
                    div_cut_detected = True
    except Exception:
        pass

    max_payout = 85
