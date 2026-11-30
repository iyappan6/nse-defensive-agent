import os
import html
import math
import time
import urllib.parse
from pathlib import Path
from datetime import datetime, timezone, timedelta
import requests
import feedparser
import yfinance as yf

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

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

# Working-capital / GML-intensive industries allowed up to 1.5x D/E under defensive screening
WORKING_CAPITAL_HEAVY_KEYWORDS = ("auto", "vehicle", "jewelry", "jewellery", "luxury")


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
    if math.isnan(last_gain) or math.isnan(last_loss):
        return None
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    return round(100 - (100 / (1 + rs)), 1)


def get_macro_snapshot(
    ticker: str,
    label: str,
    prefix: str = "₹",
    inr_conv_multiplier: float | None = None,
    inr_unit: str = "",
) -> tuple[str, bool]:
    """Fetches NaN-cleaned price, 20/50-DMA trend, RSI, target rates, and optional INR futures equivalent."""
    safe_label = html.escape(label)
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if hist.empty or "Close" not in hist:
            return f"• <b>{safe_label}:</b> Data unavailable", False

        closes = hist["Close"].dropna()
        if len(closes) < 50:
            return f"• <b>{safe_label}:</b> Insufficient clean history", False

        curr = float(closes.iloc[-1])
        prev = float(closes.iloc[-2])
        if math.isnan(curr) or math.isnan(prev) or prev == 0:
            return f"• <b>{safe_label}:</b> Invalid price data", False

        chg_pct = ((curr - prev) / prev) * 100
        sma20 = float(closes.tail(20).mean())
        sma50 = float(closes.tail(50).mean())
        low_52w = float(closes.min())
        rsi = compute_rsi(closes)

        buy_zone_low = round(low_52w * 0.99, 2)
        buy_zone_high = round(max(low_52w * 1.02, min(curr * 0.98, sma20 * 0.96)), 2)
        resistance_rate = round(max(sma50, curr * 1.04), 2)

        in_consider_rate = (
            curr <= buy_zone_high
            or curr <= (low_52w * 1.04)
            or (rsi is not None and rsi <= 35)
        )

        if in_consider_rate:
            outlook = "🟢 ATTRACTIVE RATE (In Consider Rate / Accumulate)"
        elif curr > sma20 > sma50 and (rsi is None or rsi < 70):
            outlook = "📈 LIKELY INCREASE (Uptrend above 20/50-DMA)"
        elif curr < sma20 < sma50:
            outlook = "📉 LIKELY DECREASE (Downtrend below 20/50-DMA)"
        elif rsi is not None and rsi >= 70:
            outlook = "⚠️ OVERBOUGHT (Wait for dip)"
        else:
            outlook = "⚖️ SIDEWAYS / CONSOLIDATING"

        inr_eq_str = ""
        if inr_conv_multiplier and not math.isnan(inr_conv_multiplier):
            inr_val = curr * inr_conv_multiplier
            inr_eq_str = f" (~₹{inr_val:,.0f}{html.escape(inr_unit)})"

        rsi_str = f" | RSI: {rsi}" if rsi is not None else ""
        text = (
            f"• <b>{safe_label}:</b> {prefix}{curr:,.2f}{inr_eq_str} ({chg_pct:+.2f}%){rsi_str}\n"
            f"  <i>Outlook: {html.escape(outlook)}</i>\n"
            f"  <i>Consider Rate: <b>{prefix}{buy_zone_low:,.2f} – {prefix}{buy_zone_high:,.2f}</b> "
            f"(52W Low: {prefix}{low_52w:,.2f} | Resistance: {prefix}{resistance_rate:,.2f})</i>"
        )
        return text, in_consider_rate
    except Exception as e:
        return f"• <b>{safe_label}:</b> Error ({html.escape(str(e))})", False


def build_macro_report() -> tuple[list[str], list[str]]:
    """Builds the Macro, COMEX Futures, and BeES ETF pulse block."""
    usd_inr_rate = 84.40
    try:
        fx_hist = yf.Ticker("INR=X").history(period="5d")
        if not fx_hist.empty and "Close" in fx_hist:
            fx_closes = fx_hist["Close"].dropna()
            if not fx_closes.empty:
                val = float(fx_closes.iloc[-1])
                if not math.isnan(val) and val > 0:
                    usd_inr_rate = val
    except Exception:
        pass

    # Conversion factors from USD/troy oz (31.1035g) to INR/10g and INR/1kg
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

    # 1. Upcoming or Today Ex-Dividend Dates (days_diff >= 0)
    ex_div_ts = info.get("exDividendDate")
    div_amount = info.get("dividendRate") or info.get("lastDividendValue")
    if ex_div_ts:
        try:
            ex_date = datetime.fromtimestamp(ex_div_ts, tz=timezone.utc)
            days_diff = (ex_date.date() - today_utc).days
            if 0 <= days_diff <= 45:
                timing = "TODAY" if days_diff == 0 else f"in {days_diff}d"
                amt_str = f" (₹{round(div_amount, 2)}/sh)" if div_amount else ""
                actions.append(f"💰 Ex-Dividend: {ex_date.strftime('%d %b %Y')} [{timing}]{amt_str}")
        except Exception:
            pass

    # 2. Fresh Stock Splits / Bonus Issues (recent 14 days or upcoming)
    try:
        splits = stock.splits
        if splits is not None and not splits.empty:
            cutoff = now - timedelta(days=14)
            fresh_splits = splits[splits.index >= cutoff]
            for dt, ratio in fresh_splits.items():
                ratio_val = float(ratio)
                ratio_label = f"{int(ratio_val)}:1" if ratio_val.is_integer() else f"{ratio_val:.2f}x"
                split_days = (dt.date() - today_utc).days
                timing_tag = (
                    "TODAY" if split_days == 0
                    else (f"in {split_days}d" if split_days > 0 else f"{abs(split_days)}d ago")
                )
                actions.append(f"🎁 Split/Bonus Factor: {ratio_label} on {dt.strftime('%d %b %Y')} [{timing_tag}]")
    except Exception:
        pass

    # 3. Recent Headlines for Newly Announced Bonus/Split/Buyback/Special Dividend
    for entry in rss_entries[:5]:
        title = entry.get("title", "").rsplit(" - ", 1)[0].strip()
        if any(kw in title.lower() for kw in CORP_ACTION_KEYWORDS):
            actions.append(f"📢 Corp Action: {title}")
            break

    return actions


def analyze_stock(ticker: str) -> dict | None:
    """Evaluates NSE assets using ROE-scaled bank ceilings, 19x EPS, Graham Number, and 0.85x BVPS cyclical fallback."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        price = info.get("currentPrice") or info.get("regularMarketPrice")
        eps = info.get("trailingEps")
        bvps = info.get("bookValue")
        roe = info.get("returnOnEquity")
        de_ratio = info.get("debtToEquity")
        current_ratio = info.get("currentRatio")
        sector = info.get("sector", "")
        industry = info.get("industry", "")
        name = info.get("shortName", ticker)
        div_yield = (info.get("dividendYield") or 0) * 100

        if not price or not bvps or bvps <= 0 or math.isnan(float(price)) or math.isnan(float(bvps)):
            return None

        price = float(price)
        bvps = float(bvps)

        is_invit = "INVIT" in ticker.upper()
        is_bank = (not is_invit) and ("Financial" in sector or "Bank" in industry)
        is_financial = is_invit or is_bank

        roe_pct = (roe * 100) if (roe is not None and not math.isnan(float(roe))) else None
        de_clean = (de_ratio / 100) if (de_ratio is not None and not math.isnan(float(de_ratio))) else None
        pb_ratio = round(price / bvps, 2)

        raw_pe = info.get("trailingPE")
        if raw_pe and not math.isnan(float(raw_pe)) and float(raw_pe) > 0:
            pe_val = round(float(raw_pe), 1)
        elif eps and not math.isnan(float(eps)) and float(eps) > 0:
            pe_val = round(price / float(eps), 1)
        else:
            pe_val = None

        # 1. Asset-Class Valuation Ceiling & Required Defensive Margin of Safety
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

            has_positive_eps = (eps is not None and not math.isnan(float(eps)) and float(eps) > 0)

            if not has_positive_eps:
                ceiling = 0.85 * bvps
                valuation_basis = "0.85x BVPS (Neg EPS Fallback)"
                req_mos = 25.0
                fail_reasons.append("Negative TTM EPS")
            else:
                eps_val = float(eps)
                is_asset_light = (
                    roe_pct is not None
                    and roe_pct >= 25.0
                    and de_clean is not None
                    and de_clean <= 0.20
                )

                if is_asset_light:
                    ceiling = 19.0 * eps_val
                    valuation_basis = "19x EPS (Asset-Light)"
                    req_mos = 15.0
                    max_pe = 20.0
                else:
                    ceiling = math.sqrt(22.5 * eps_val * bvps)
                    valuation_basis = "Graham Number"
                    req_mos = 25.0
                    max_pe = 15.0

                if pe_val is None or pe_val > max_pe:
                    fail_reasons.append(f"P/E {pe_val}x > {int(max_pe)}" if pe_val is not None else "No P/E")
                if roe_pct is None or roe_pct < 12.0:
                    fail_reasons.append(f"ROE {roe_pct:.1f}% < 12%" if roe_pct is not None else "No ROE")

            if de_clean is not None and de_clean > max_de:
                fail_reasons.append(f"D/E {de_clean:.2f} > {max_de}")
            if current_ratio is not None and not math.isnan(float(current_ratio)) and float(current_ratio) < 1.5:
                fail_reasons.append(f"CR {float(current_ratio):.2f} < 1.5")
            if div_yield <= 0:
                fail_reasons.append("No Dividend")

        mos_pct = (1 - (price / ceiling)) * 100
        defensive_pass = len(fail_reasons) == 0
        defensive_badge = "🛡️ DEFENSIVE PASS" if defensive_pass else f"⚠️ FAIL ({', '.join(fail_reasons)})"

        # 2. Technical Entry Signals: NaN-cleaned 14-day RSI & 200-day Simple Moving Average
        rsi = None
        sma200 = None
        tech_signal = "⚪ N/A"
        try:
            hist = stock.history(period="1y")
            if not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    rsi = compute_rsi(closes, period=14)
                    if len(closes) >= 200:
                        sma200_val = float(closes.tail(200).mean())
                        if not math.isnan(sma200_val):
                            sma200 = round(sma200_val, 2)

                above_200 = (sma200 is not None and price >= sma200)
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
            "is_financial": is_financial,
            "price": round(price, 2),
            "ceiling": round(ceiling, 2),
            "mos": round(mos_pct, 1),
            "req_mos": req_mos,
            "pe": pe_val if pe_val is not None else "N/A",
            "roe": round(roe_pct, 1) if roe_pct is not None else "N/A",
            "pb": pb_ratio,
            "de": round(de_clean, 2) if (de_clean is not None and not is_financial) else "N/A",
            "div_yield": round(div_yield, 2),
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
    """Formats a single Defensive Investor equity card with strict HTML escaping for Telegram."""
    req_mos = item["req_mos"]
    is_buy = (item["mos"] >= req_mos and item["defensive_pass"])
    status_icon = "🟢" if is_buy else "🟡" if item["mos"] > 0 else "🔴"
    metric_str = f"P/B: {item['pb']}x" if item["is_financial"] else f"D/E: {item['de']}"

    high_mult = 1.0 - (req_mos / 100.0)
    low_mult = 1.0 - ((req_mos + 5.0) / 100.0)
    buy_zone_low = round(item["ceiling"] * low_mult, 2)
    buy_zone_high = round(item["ceiling"] * high_mult, 2)

    if item["price"] <= buy_zone_high and item["defensive_pass"]:
        zone_badge = f"🎯 &gt;={int(req_mos)}% MoS BUY ZONE"
    elif item["price"] <= buy_zone_high:
        zone_badge = "⚠️ CHEAP BUT FAILS QUALITY"
    elif item["price"] <= item["ceiling"]:
        zone_badge = f"🟡 UNDERVALUED (&lt;{int(req_mos)}% MoS)"
    else:
        zone_badge = "⏳ ABOVE CEILING"

    pe_str = f"{item['pe']}x" if item["pe"] != "N/A" else "N/A"
    roe_str = f"{item['roe']}%" if item["roe"] != "N/A" else "N/A"

    safe_ticker = html.escape(str(item["ticker"]))
    safe_basis = html.escape(str(item["basis"]))
    safe_defensive = html.escape(str(item["defensive_badge"]))
    safe_tech = html.escape(str(item["tech_signal"]))
    safe_impact = html.escape(str(item["news_impact"]))

    block = [
        f"{status_icon} <b>{safe_ticker}</b> — ₹{item['price']} (Ceiling: ₹{item['ceiling']} | {safe_basis})",
        f"   Defensive Check: <b>{safe_defensive}</b>",
        f"   Target Accumulate ({int(req_mos)}–{int(req_mos + 5)}% MoS): <b>₹{buy_zone_low:.2f} – ₹{buy_zone_high:.2f}</b> [{zone_badge}]",
        f"   MoS: <b>{item['mos']}%</b> | P/E: <b>{pe_str}</b> | ROE: {roe_str} | {metric_str} | Div: {item['div_yield']}%",
        f"   Tech: <b>{safe_tech}</b> (RSI: {item['rsi']} | 200-DMA: {item['sma200']})",
        f"   News Impact: <b>{safe_impact}</b>",
    ]
    for action in item["corp_actions"]:
        block.append(f"   <b>{html.escape(action)}</b>")
    for h in item["headlines"]:
        block.append(f"   <i>{html.escape(h)}</i>")

    return "\n".join(block) + "\n"


def send_telegram_message(text: str) -> None:
    """Sends formatted alert message to Telegram, splitting safely under the 4096-char limit."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing. Printing output locally:\n")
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

            # Security gate: process commands only from your authorized TELEGRAM_CHAT_ID
            if chat_id != str(TELEGRAM_CHAT_ID) or not text.startswith("/"):
                continue

            parts = text.split()
            cmd = parts[0].split("@")[0].lower()
            arg = parts[1].upper().replace(".NS", "") if len(parts) > 1 else ""

            if cmd == "/check" and arg:
                send_telegram_message(f"🔍 Checking <b>{html.escape(arg)}</b>...")
                result = analyze_stock(f"{arg}.NS")
                if result:
                    send_telegram_message(format_stock_block(result))
                else:
                    send_telegram_message(
                        f"⚠️ Could not retrieve valid fundamentals for <b>{html.escape(arg)}</b>."
                    )

            elif cmd == "/macro":
                macro_blocks, _ = build_macro_report()
                send_telegram_message("\n".join(macro_blocks))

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
                send_telegram_message("🚀 Running full Defensive Investor scan now...")

            elif cmd in ("/start", "/help"):
                help_text = (
                    "<b>🤖 NSE Defensive Bot Commands</b>\n"
                    "• <code>/check SYMBOL</code> — Instant valuation &amp; MoS card\n"
                    "• <code>/macro</code> — Live USD/INR, Gold/Silver Futures &amp; BeES\n"
                    "• <code>/scan</code> — Run full watchlist scan immediately\n"
                    "• <code>/list</code> — View all symbols in watchlist.txt\n"
                    "• <code>/add SYMBOL</code> — Add NSE ticker to watchlist\n"
                    "• <code>/remove SYMBOL</code> — Remove NSE ticker from watchlist"
                )
                send_telegram_message(help_text)

        # Acknowledge processed updates on Telegram servers so they do not repeat
        requests.get(url, params={"offset": highest_update_id + 1}, timeout=10)
    except Exception as e:
        print(f"Telegram command polling error: {e}")

    return force_scan


def main():
    # 1. Process any pending Telegram commands (/check, /macro, /add, /remove, /list, /scan)
    force_scan = process_telegram_commands()

    # 2. Load current watchlist (reflecting any /add or /remove updates just processed)
    watchlist = load_watchlist()
    results = []
    for ticker in watchlist:
        data = analyze_stock(ticker)
        if data:
            results.append(data)
        time.sleep(0.3)

    macro_blocks, macro_triggers = build_macro_report()

    # Include stocks that are EITHER in the Defensive Buy-Zone OR have an active Corporate Action
    green_stocks = [r for r in results if r["mos"] >= r["req_mos"] and r["defensive_pass"]]
    corp_action_stocks = [r for r in results if r["corp_actions"]]
    actionable_stocks = [
        r for r in results
        if (r["mos"] >= r["req_mos"] and r["defensive_pass"]) or r["corp_actions"]
    ]

    if not actionable_stocks and not macro_triggers and not force_scan:
        print(
            f"No Buy-Zone stocks, Corporate Actions, or Macro triggers found ({len(results)}/{len(watchlist)} scanned). "
            "Suppressing Telegram alert."
        )
        return

    # Sort Buy-Zone stocks first, then by highest Margin of Safety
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
    total_parts = 2 if (actionable_financials and actionable_non_financials) else 1

    # --- MESSAGE 1: Header + Macro Pulse + Actionable Stocks ---
    macro_badge = f" | Macro Zone: {html.escape(', '.join(macro_triggers))}" if macro_triggers else ""
    trigger_summary = (
        f"🔔 <b>Triggers:</b> {len(green_stocks)} Buy-Zone (🟢) | "
        f"{len(corp_action_stocks)} Corp Action(s){macro_badge} "
        f"(Scanned: {len(results)}/{len(watchlist)})"
    )

    msg1_lines = [
        f"<b>🛡️ NSE Defensive &amp; Corp Action Alert — Part 1/{total_parts}</b>",
        trigger_summary + "\n",
        "\n".join(macro_blocks) + "\n",
    ]

    if actionable_financials:
        msg1_lines.append(f"<b>2️⃣ 🏦 ACTIONABLE BANKS, NBFCs &amp; INVITs ({len(actionable_financials)})</b>\n")
        for item in actionable_financials:
            msg1_lines.append(format_stock_block(item))

    if actionable_non_financials and not actionable_financials:
        msg1_lines.append(f"<b>2️⃣ 🏭 ACTIONABLE NON-FINANCIAL STOCKS ({len(actionable_non_financials)})</b>\n")
        for item in actionable_non_financials:
            msg1_lines.append(format_stock_block(item))

    if not actionable_stocks:
        msg1_lines.append("<i>No watchlist stocks are currently in their Buy-Zone or announcing corporate actions.</i>\n")

    send_telegram_message("\n".join(msg1_lines))

    # --- MESSAGE 2: Only sent if BOTH Actionable Financials AND Non-Financials exist ---
    if actionable_financials and actionable_non_financials:
        time.sleep(0.5)
        msg2_lines = [
            f"<b>🛡️ NSE Defensive &amp; Corp Action Alert — Part 2/{total_parts}</b>\n",
            f"<b>3️⃣ 🏭 ACTIONABLE NON-FINANCIAL STOCKS ({len(actionable_non_financials)})</b>\n",
        ]
        for item in actionable_non_financials:
            msg2_lines.append(format_stock_block(item))

        send_telegram_message("\n".join(msg2_lines))


if __name__ == "__main__":
    main()
