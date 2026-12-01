import os
import html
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
from google.genai.errors import ServerError, ClientError, APIError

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

FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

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
def esc(text) -> str:
    """Safely escapes <, >, and & for Telegram HTML parse_mode."""
    return html.escape(str(text), quote=False) if text is not None else ""

def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("WARNING: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing; printing locally only.", flush=True)
        print(msg, flush=True)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    chunks = [msg[i:i + 3900] for i in range(0, len(msg), 3900)]
    for idx, chunk in enumerate(chunks, start=1):
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            if not resp.ok:
                print(f"Telegram API error on chunk {idx}: {resp.status_code} {resp.text}", flush=True)
            resp.raise_for_status()
            print(f"Telegram chunk {idx}/{len(chunks)} delivered.", flush=True)
        except Exception as e:
            print(f"Telegram send error on chunk {idx}: {e}", flush=True)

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
    return list(dict.fromkeys(tickers)) if tickers else DEFAULT_US_WATCHLIST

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
        print(f"News fetch warning: {e}", flush=True)
    return articles

def analyze_news_prediction(
    ticker: str, name: str, price: float, buy_zone: float, articles: list[dict]
) -> NewsPrediction | None:
    """Uses Gemini fallback chain to evaluate news sentiment and predict catalyst direction."""
    if not client or not articles:
        return None

    headline_snippets = [
        f"[{a['publisher']}] {a['title']}" + (f" — {a['summary']}" if a["summary"] else "")
        for a in articles
    ]

    prompt = (
        f"You are a defensive equity research analyst evaluating recent news catalysts for {name} ({ticker}).\n"
        f"Current Price: ${price} | Defensive Buy Zone Ceiling: ${buy_zone}\n\n"
        "Analyze the recent headlines below and predict their near-term price impact:\n"
        "- Distinguish between temporary market noise (which creates defensive buying opportunities) vs. "
        "structural business deterioration (dividend cuts, major lawsuits, guidance slashes, credit downgrades).\n"
        "- Emit BULLISH (+2 to +5) if catalysts support upside recovery.\n"
        "- Emit NEUTRAL (-1 to +1) if headlines are routine noise.\n"
        "- Emit BEARISH (-2 to -5) if breaking news poses real downside risk.\n\n"
        "Recent Headlines:\n"
        + json.dumps(headline_snippets, indent=2)
    )

    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=NewsPrediction,
                        temperature=0.1,
                    ),
                )
                return NewsPrediction.model_validate_json(response.text)
            except (ServerError, ClientError, APIError) as e:
                last_error = e
                status_code = getattr(e, "code", None)
                if status_code == 404:
                    print(f"[{model_name}] Model unavailable (404). Switching fallback...", flush=True)
                    break
                if status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                print(f"[{model_name}] API error for {ticker}: {e}", flush=True)
                return None
            except Exception as e:
                last_error = e
                time.sleep(2 ** attempt)
                continue

    print(f"Gemini news prediction failed for {ticker} after retries: {last_error}", flush=True)
    return None

def format_news_details(news_pred: NewsPrediction | None, articles: list[dict] | None) -> str:
    """Formats the AI news outlook plus top 2 headlines with full HTML escaping."""
    if not news_pred and not articles:
        return ""

    out = []
    if news_pred:
        badge = "📈" if news_pred.sentiment == "BULLISH" else ("📉" if news_pred.sentiment == "BEARISH" else "➖")
        out.append(
            f"\n  {badge} <b>AI News Outlook ({esc(news_pred.sentiment)}, {news_pred.impact_score:+d}/5 | "
            f"{esc(news_pred.predicted_bias)}):</b> {esc(news_pred.summary)}"
        )

    if articles:
        out.append("  📰 <b>Latest Headlines:</b>")
        for art in articles[:2]:
            out.append(f"    • <i>[{esc(art['publisher'])}]</i> {esc(art['title'])}")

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
                sp500_regime = "BEARISH (below 200-DMA)"
                mos += 0.05
                adjustments.append("+5% S&P below 200-DMA")
            else:
                sp500_regime = "BULLISH (above 200-DMA)"
    except Exception as e:
        print(f"Warning: ^GSPC fetch failed ({e})", flush=True)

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
        print(f"Warning: ^VIX fetch failed ({e})", flush=True)

    try:
        tnx_df = yf.download("^TNX", period="5d", interval="1d", progress=False)
        if not tnx_df.empty:
            if isinstance(tnx_df.columns, pd.MultiIndex):
                tnx_df.columns = tnx_df.columns.get_level_values(0)
            raw_tnx = float(tnx_df["Close"].dropna().iloc[-1])
            tnx_yield = round(raw_tnx / 10.0 if raw_tnx > 20.0 else raw_tnx, 2)
            if tnx_yield >= 5.0:
                mos += 0.04
                adjustments.append("+4% 10Y >= 5.0%")
            elif tnx_yield >= 4.5:
                mos += 0.02
                adjustments.append("+2% 10Y >= 4.5%")
    except Exception as e:
        print(f"Warning: ^TNX fetch failed ({e})", flush=True)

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

    max_payout = 85.0 if ("Real Estate" in sector or "Utilities" in sector) else MAX_PAYOUT_RATIO_PCT
    flags = []

    if payout_pct is not None and payout_pct > max_payout:
        flags.append(f"High Payout {payout_pct}% > {max_payout}%")
    if fcf_coverage is not None and fcf_coverage < 1.1:
        flags.append(f"Weak FCF Div Cover {fcf_coverage}x")
    if div_cut_detected:
        flags.append("Recent Div Cut")

    safety_status = "⚠️ CAUTION" if flags else "✅ SAFE"

    return {
        "div_yield": div_yield,
        "payout_ratio": payout_pct,
        "fcf_coverage": fcf_coverage,
        "div_safety": safety_status,
        "div_flag": "; ".join(flags) if flags else None,
    }

# ==========================================
# 7. ETF & DEFENSIVE STOCK EVALUATION ENGINE
# ==========================================
def evaluate_us_etf(stock: yf.Ticker, ticker: str, info: dict, price: float, tech: dict, required_mos: float) -> dict:
    name = info.get("shortName") or ticker
    pe = info.get("trailingPE")
    div_raw = info.get("yield") or info.get("dividendYield") or 0
    div_yield = round(div_raw if div_raw > 0.25 else div_raw * 100, 2)

    exp_raw = info.get("netExpenseRatio") or info.get("annualReportExpenseRatio") or 0
    exp_pct = round(exp_raw if exp_raw > 0.01 else exp_raw * 100, 2)

    failures = []
    if exp_pct > MAX_ETF_EXPENSE_RATIO_PCT:
        failures.append(f"High Fee {exp_pct}% > {MAX_ETF_EXPENSE_RATIO_PCT}%")
    if pe is not None and pe > MAX_ETF_PE:
        failures.append(f"Expensive Index P/E {round(pe, 1)} > {MAX_ETF_PE}")

    dma_200 = tech["dma_200"]
    discount_factor = 0.98 if required_mos >= 0.20 else 1.00
    buy_zone = round(dma_200 * discount_factor, 2) if dma_200 else round(price * 0.95, 2)

    rsi = tech["rsi_14"]
    dd_52w = tech["drawdown_52w"] or 0.0
    in_buy_zone = bool(
        (price <= buy_zone)
        or (rsi is not None and rsi <= 42)
        or (dd_52w <= -6.0)
    )

    articles = []
    news_pred = None
    if failures:
        decision = "AVOID"
        action_guidance = f"Avoid — {', '.join(failures)}."
    elif in_buy_zone:
        articles = fetch_recent_news(stock, limit=5)
        news_pred = analyze_news_prediction(ticker, name, price, buy_zone, articles)
        if news_pred and (news_pred.impact_score <= -3 or news_pred.sentiment == "BEARISH"):
            decision = "WAIT"
            action_guidance = f"Wait and see — bearish macro/sector headlines despite pullback to ${price}."
        else:
            decision = "BUY"
            pct_str = f"{tech['pct_from_200dma']:+}%" if tech["pct_from_200dma"] is not None else "N/A"
            action_guidance = (
                f"Time to buy — trading on dip (RSI {rsi}, {pct_str} vs 200-DMA) "
                f"with low {exp_pct}% fee."
            )
    else:
        decision = "WAIT"
        gap_pct = round(((price - buy_zone) / price) * 100, 1)
        action_guidance = f"Wait and see — {gap_pct}% above target dip zone (≤ ${buy_zone})."

    return {
        "asset_type": "ETF",
        "decision": decision,
        "action_guidance": action_guidance,
        "ticker": ticker,
        "name": name,
        "price": round(float(price), 2),
        "pe": round(float(pe), 1) if pe else None,
        "exp_ratio": exp_pct,
        "div_yield": div_yield,
        "buy_zone": buy_zone,
        "rsi_14": rsi,
        "dma_200": dma_200,
        "pct_from_200dma": tech["pct_from_200dma"],
        "drawdown_52w": dd_52w,
        "failures": failures,
        "articles": articles,
        "news_pred": news_pred,
    }

def evaluate_us_asset(ticker: str, required_mos: float) -> dict | None:
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("navPrice")
        if not price:
            return None

        tech = fetch_technicals(ticker)
        quote_type = (info.get("quoteType") or "").upper()

        if quote_type == "ETF":
            return evaluate_us_etf(stock, ticker, info, float(price), tech, required_mos)

        name = info.get("shortName") or ticker
        sector = info.get("sector") or "Unknown"
        is_financial = "Financial" in sector

        market_cap = info.get("marketCap") or 0
        pe = info.get("trailingPE") or info.get("forwardPE")
        pb = info.get("priceToBook")
        eps = info.get("trailingEps")
        bvps = info.get("bookValue")
        roe_raw = info.get("returnOnEquity")
        roe = round(roe_raw * 100, 1) if roe_raw is not None else None
        fcf = info.get("freeCashflow")
        current_ratio = info.get("currentRatio")
        de_raw = info.get("debtToEquity")
        debt_to_equity = round(de_raw / 100, 2) if de_raw is not None else None

        earnings_info = get_upcoming_earnings_info(stock, info)
        div_info = evaluate_dividend_safety(stock, info, sector, is_financial)

        graham_number = None
        if eps and bvps and eps > 0 and bvps > 0:
            graham_number = round(math.sqrt(22.5 * eps * bvps), 2)

        if is_financial and bvps and bvps > 0:
            pb_cap = 1.8 if (roe and roe >= 14) else 1.3
            fair_ceiling = round(bvps * pb_cap, 2)
        elif eps and eps > 0:
            pe_cap = MAX_PE_HIGH_ROE if (roe and roe >= 20) else MAX_PE_STANDARD
            earnings_ceiling = eps * pe_cap
            if graham_number:
                fair_ceiling = round((graham_number + earnings_ceiling) / 2, 2)
            else:
                fair_ceiling = round(earnings_ceiling, 2)
        else:
            fair_ceiling = graham_number

        buy_zone_price = round(fair_ceiling * (1 - required_mos), 2) if fair_ceiling else None

        failures = []
        if market_cap < MIN_MARKET_CAP_USD:
            failures.append(f"Small Cap ${market_cap/1e9:.1f}B < $10B")

        max_allowed_pe = MAX_PE_HIGH_ROE if (roe and roe >= 20) else MAX_PE_STANDARD
        if pe is None or pe <= 0 or pe > max_allowed_pe:
            failures.append(f"Expensive P/E {round(pe,1) if pe else 'N/A'} > {max_allowed_pe}")

        if roe is None or roe < MIN_ROE_PCT:
            failures.append(f"Low ROE {roe if roe is not None else 'N/A'}% < {MIN_ROE_PCT}%")

        if not is_financial:
            if current_ratio is not None and current_ratio < MIN_CURRENT_RATIO:
                failures.append(f"Low Liquidity (CurrRatio {current_ratio:.2f})")
            if debt_to_equity is not None and debt_to_equity > MAX_DEBT_TO_EQUITY:
                failures.append(f"High Debt (D/E {debt_to_equity:.2f} > {MAX_DEBT_TO_EQUITY})")
            if fcf is not None and fcf <= 0:
                failures.append("Negative Free Cash Flow")

        if div_info["div_flag"]:
            failures.append(div_info["div_flag"])

        rsi = tech["rsi_14"]
        is_defensive_pass = len(failures) == 0
        in_mos_buy_zone = bool(buy_zone_price and price <= buy_zone_price)
        oversold_limit = 35 if required_mos >= 0.20 else 38
        is_oversold_pullback = bool(rsi is not None and rsi <= oversold_limit)
        has_earnings_risk = earnings_info["earnings_warning"]

        articles = []
        news_pred = None
        if not is_defensive_pass:
            decision = "AVOID"
            action_guidance = f"Avoid — fails defensive safety rules ({', '.join(failures)})."
        elif in_mos_buy_zone or is_oversold_pullback:
            articles = fetch_recent_news(stock, limit=5)
            news_pred = analyze_news_prediction(
                ticker, name, round(float(price), 2), buy_zone_price or round(float(price), 2), articles
            )
            if has_earnings_risk:
                decision = "WAIT"
                action_guidance = (
                    f"Wait and see — price is attractive (≤ ${buy_zone_price}), "
                    f"but earnings report in {earnings_info['days_to_earnings']} days ({earnings_info['earnings_date']})."
                )
            elif news_pred and (news_pred.impact_score <= -3 or news_pred.sentiment == "BEARISH"):
                decision = "WAIT"
                action_guidance = (
                    f"Wait and see — cheap valuation (≤ ${buy_zone_price}), "
                    f"but bearish news catalyst detected ({news_pred.impact_score:+d}/5)."
                )
            else:
                decision = "BUY"
                action_guidance = (
                    f"Time to buy — trades inside safety buy zone (≤ ${buy_zone_price}) "
                    f"with safe dividend ({div_info['div_yield']}%) & no near-term earnings trap."
                )
        else:
            decision = "WAIT"
            gap_pct = round(((price - buy_zone_price) / price) * 100, 1) if buy_zone_price else 0.0
            action_guidance = (
                f"Wait and see — strong fundamentals, but currently {gap_pct}% above "
                f"defensive buy zone (wait for ≤ ${buy_zone_price})."
            )

        return {
            "asset_type": "STOCK",
            "decision": decision,
            "action_guidance": action_guidance,
            "ticker": ticker,
            "name": name,
            "sector": sector,
            "price": round(float(price), 2),
            "pe": round(float(pe), 1) if pe else None,
            "pb": round(float(pb), 2) if pb else None,
            "roe": roe,
            "div_yield": div_info["div_yield"],
            "payout_ratio": div_info["payout_ratio"],
            "fcf_coverage": div_info["fcf_coverage"],
            "div_safety": div_info["div_safety"],
            "earnings_date": earnings_info["earnings_date"],
            "days_to_earnings": earnings_info["days_to_earnings"],
            "graham_number": graham_number,
            "fair_ceiling": fair_ceiling,
            "buy_zone": buy_zone_price,
            "rsi_14": rsi,
            "dma_200": tech["dma_200"],
            "pct_from_200dma": tech["pct_from_200dma"],
            "failures": failures,
            "articles": articles,
            "news_pred": news_pred,
        }
    except Exception as e:
        print(f"Error scanning {ticker}: {e}", flush=True)
        return None

# ==========================================
# 8. MAIN SCANNER & CLEAR ACTION REPORT
# ==========================================
def run_us_defensive_scan():
    tickers = load_us_watchlist()
    macro = fetch_us_macro_regime()
    now_est = datetime.now(EST).strftime("%Y-%m-%d %H:%M EST")

    print(
        f"Scanning {len(tickers)} US assets at {now_est} | Dynamic MoS: {macro['mos_pct']}% | "
        f"Telegram configured: {bool(TELEGRAM_TOKEN and TELEGRAM_CHAT_ID)}",
        flush=True,
    )

    results = []
    for t in tickers:
        data = evaluate_us_asset(t, required_mos=macro["dynamic_mos"])
        if data:
            results.append(data)
        time.sleep(0.5)

    buy_list = [r for r in results if r["decision"] == "BUY"]
    wait_list = [r for r in results if r["decision"] == "WAIT"]
    avoid_list = [r for r in results if r["decision"] == "AVOID"]

    adj_str = f" ({esc(', '.join(macro['adjustments']))})" if macro["adjustments"] else " (Baseline)"
    lines = [
        f"🇺🇸 <b>US DEFENSIVE ACTION REPORT</b>",
        f"<i>{esc(now_est)}</i>\n",
        f"📋 <b>TODAY'S DECISION SUMMARY:</b>",
        f"🟢 <b>TIME TO BUY:</b> {len(buy_list)}  |  🟡 <b>WAIT &amp; SEE:</b> {len(wait_list)}  |  🔴 <b>AVOID:</b> {len(avoid_list)}",
        f"🧭 <b>Position Sizing:</b> {esc(macro['pacing_advice'])}\n",
        f"🌐 <b>MACRO BACKDROP:</b>",
        f"• S&amp;P 500: {macro['sp500_price']} ({esc(macro['sp500_regime'])}) | VIX: {macro['vix']} | 10Y: {macro['tnx_yield']}%",
        f"• Required Margin of Safety: <b>{macro['mos_pct']}%</b>{adj_str}\n",
    ]

    # 1. TIME TO BUY
    lines.append("🟢 <b>1. TIME TO BUY (ACCUMULATE NOW):</b>")
    if buy_list:
        for r in buy_list:
            tag = "[ETF]" if r["asset_type"] == "ETF" else "[STOCK]"
            news_str = format_news_details(r.get("news_pred"), r.get("articles"))
            if r["asset_type"] == "ETF":
                pct_str = f"{r['pct_from_200dma']:+}%" if r["pct_from_200dma"] is not None else "N/A"
                metrics = (
                    f"Yield: {r['div_yield']}% | Fee: {r['exp_ratio']}% | P/E: {r['pe']} | "
                    f"RSI: {r['rsi_14']} | 200DMA: {pct_str}"
                )
            else:
                earn_str = f"{r['days_to_earnings']}d away" if r["days_to_earnings"] is not None else "N/A"
                metrics = (
                    f"P/E: {r['pe']} | ROE: {r['roe']}% | Div: {r['div_yield']}% [{r['div_safety']}] | "
                    f"RSI: {r['rsi_14']} | Earnings: {earn_str}"
                )
            lines.append(
                f"• <b>{esc(r['ticker'])}</b> {tag} — <b>${r['price']}</b> (Buy Zone ≤ ${r['buy_zone']})\n"
                f"  👉 <i>{esc(r['action_guidance'])}</i>\n"
                f"  📊 {esc(metrics)}{news_str}"
            )
    else:
        lines.append("• None today — hold cash and wait for better entry prices.")
    lines.append("")

    # 2. WAIT AND SEE
    lines.append("🟡 <b>2. WAIT AND SEE (GOOD QUALITY — HOLD OFF FOR NOW):</b>")
    if wait_list:
        for r in wait_list:
            tag = "[ETF]" if r["asset_type"] == "ETF" else "[STOCK]"
            news_str = format_news_details(r.get("news_pred"), r.get("articles"))
            lines.append(
                f"• <b>{esc(r['ticker'])}</b> {tag} — <b>${r['price']}</b> (Target ≤ ${r['buy_zone']})\n"
                f"  ⏳ <i>{esc(r['action_guidance'])}</i>{news_str}"
            )
    else:
        lines.append("• None.")
    lines.append("")

    # 3. AVOID
    lines.append("🔴 <b>3. AVOID (DO NOT BUY — FAILS DEFENSIVE RULES):</b>")
    if avoid_list:
        for r in avoid_list:
            tag = "[ETF]" if r["asset_type"] == "ETF" else "[STOCK]"
            lines.append(
                f"• <b>{esc(r['ticker'])}</b> {tag} — <b>${r['price']}</b>\n"
                f"  ⛔ <i>{esc(r['action_guidance'])}</i>"
            )
    else:
        lines.append("• None.")

    if not results:
        lines.append("\n⚠️ <i>Warning: Yahoo Finance returned no ticker quotes during this run.</i>")

    report = "\n".join(lines)
    print(report, flush=True)
    send_telegram(report)

if __name__ == "__main__":
    run_us_defensive_scan()
