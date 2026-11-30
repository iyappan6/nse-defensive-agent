import os
import math
import json
import pytz
import requests
import yfinance as yf
import xml.etree.ElementTree as ET
from urllib.parse import quote
from datetime import datetime, timezone

# Credentials & Trigger Context from GitHub Actions Secrets
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
TRIGGER_SCHEDULE = os.environ.get("GITHUB_EVENT_SCHEDULE", "")

# 41-Stock Private-Sector, South Indian Banks, InvIT & Gold Watchlist (PSUs Excluded)
NSE_TICKERS = {
    # --- South Indian Private-Sector Banks ---
    "FEDERALBNK.NS": "South India Bank",
    "KARURVYSYA.NS": "South India Bank",
    "CUB.NS": "South India Bank",
    "TMB.NS": "South India Bank",
    "SOUTHBANK.NS": "South India Bank",
    "KTKBANK.NS": "South India Bank",

    # --- Infrastructure Investment Trust (InvIT) ---
    "PGINVIT.NS": "InvIT",

    # --- Gold-Backed Financials, Jewellery & Gold ETFs ---
    "MUTHOOTFIN.NS": "Gold",
    "MANAPPURAM.NS": "Gold",
    "TITAN.NS": "Gold",
    "GOLDIAM.NS": "Gold / US Exporter",
    "GOLDBEES.NS": "Gold ETF",

    # --- Major US Exporters & USD-Appreciation Beneficiaries ---
    "TCS.NS": "US Exporter",
    "INFY.NS": "US Exporter",
    "HCLTECH.NS": "US Exporter",
    "WIPRO.NS": "US Exporter",
    "TECHM.NS": "US Exporter",
    "LTIM.NS": "US Exporter",
    "MPHASIS.NS": "US Exporter",
    "SUNPHARMA.NS": "US Exporter",
    "DRREDDY.NS": "US Exporter",
    "CIPLA.NS": "US Exporter",
    "LUPIN.NS": "US Exporter",
    "BHARATFORG.NS": "US Exporter",
    "GOKEX.NS": "US Exporter",

    # --- Auto (Passenger EV + Commercial Vehicles) & EV Components ---
    "TMPV.NS": "EV / Passenger",
    "TMCV.NS": "Commercial Veh",
    "M&M.NS": "EV",
    "BAJAJ-AUTO.NS": "EV",
    "EXIDEIND.NS": "EV",
    "ARE&M.NS": "EV",
    "MOTHERSON.NS": "EV",
    "TATAPOWER.NS": "EV Infra",

    # --- Core Private Defensive Large-Caps (National Private Banks, FMCG, Infra) ---
    "HDFCBANK.NS": "Core",
    "ICICIBANK.NS": "Core",
    "KOTAKBANK.NS": "Core",
    "AXISBANK.NS": "Core",
    "ITC.NS": "Core",
    "HINDUNILVR.NS": "Core",
    "JYOTHYLAB.NS": "Core",
    "LT.NS": "Core",
}

# Financial News Sentiment Lexicon (Weighted for Indian Equities)
BEARISH_KEYWORDS = {
    "downgrade": -2, "sell rating": -2, "plunge": -2, "slump": -2, "crash": -2,
    "fraud": -3, "scam": -3, "probe": -2, "rbi ban": -3, "penalty": -2,
    "fine": -1, "loss": -2, "net loss": -3, "default": -3, "npa": -2,
    "bad loan": -2, "miss": -2, "misses": -2, "weak": -1, "fall": -1,
    "falls": -1, "drop": -1, "drops": -1, "decline": -1, "cut": -1,
    "cuts": -1, "margin pressure": -2, "headwind": -1, "tariff": -2,
    "layoff": -1, "resigns": -2, "recall": -2, "warning": -2, "bearish": -2
}

BULLISH_KEYWORDS = {
    "upgrade": 2, "buy rating": 2, "surge": 2, "rally": 1, "jump": 2,
    "profit jump": 2, "record": 2, "order win": 2, "wins order": 2,
    "expansion": 1, "beat": 2, "beats": 2, "strong": 1, "growth": 1,
    "approval": 2, "usfda nod": 2, "dividend": 1, "bonus": 2, "bullish": 2
}

# Benjamin Graham Defensive Investor Thresholds
MIN_MOS = 0.25               # 25% Margin of Safety below Graham Number
IDEAL_MOS = 0.35             # 35% deep-value accumulation floor
MIN_ROE = 0.15               # 15% minimum ROE (non-financials)
MAX_DEBT_TO_EQUITY = 0.50    # 0.50x max Debt-to-Equity (non-financials)
MIN_CURRENT_RATIO = 1.50     # 1.50x minimum Current Ratio (non-financials)
MAX_GRAHAM_PRODUCT = 22.5    # P/E * P/B <= 22.5 (non-financials)

# Banking & NBFC Specific Defensive Thresholds
MIN_BANK_ROE = 0.13          # 13% minimum ROE for Banks/NBFCs
MAX_BANK_PB = 2.20           # 2.20x maximum Price-to-Book for Banks/NBFCs

STATE_FILE = "agent_memory.json"
IST = pytz.timezone("Asia/Kolkata")


def load_memory():
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("date") == today_str:
                    data.setdefault("bearish_alerted", [])
                    return data
        except (json.JSONDecodeError, OSError):
            pass
    return {"date": today_str, "alerted": [], "bearish_alerted": [], "daily_summary_sent": False}


def save_memory(memory):
    with open(STATE_FILE, "w") as f:
        json.dump(memory, f, indent=2)


def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram credentials in environment variables.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": str(TELEGRAM_CHAT_ID).strip(),
        "text": message,
        "parse_mode": "Markdown"
    }

    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            print(f"Telegram API error: HTTP {resp.status_code}")
    except requests.RequestException:
        print("Network error while contacting Telegram API.")


def fetch_headlines(ticker_obj, clean_ticker, company_name):
    """
    Fetches up to 5 latest headlines from yfinance, with Google News India RSS fallback.
    """
    headlines = []
    try:
        raw_news = ticker_obj.news or []
        for item in raw_news[:5]:
            title = item.get("title") or (item.get("content") or {}).get("title")
            if title:
                headlines.append(title.strip())
    except Exception:
        pass

    # Fallback / supplement via Google News RSS if fewer than 3 headlines returned
    if len(headlines) < 3:
        query = quote(f"{company_name or clean_ticker} NSE stock news")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            resp = requests.get(rss_url, timeout=8)
            if resp.status_code == 200:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:5]:
                    title_el = item.find("title")
                    if title_el is not None and title_el.text:
                        clean_title = title_el.text.rsplit(" - ", 1)[0].strip()
                        if clean_title not in headlines:
                            headlines.append(clean_title)
                    if len(headlines) >= 5:
                        break
        except Exception:
            pass

    return headlines[:5]


def analyze_news_and_downside_risk(ticker_obj, info, clean_ticker, cmp):
    """
    Scores news sentiment and combines it with 5-day price momentum & 20-DMA
    to warn if a stock is likely to move downward.
    """
    company_name = info.get("shortName") or clean_ticker
    headlines = fetch_headlines(ticker_obj, clean_ticker, company_name)

    score = 0
    neg_triggers = []
    pos_triggers = []
    top_bearish_headline = ""

    for h in headlines:
        h_lower = h.lower()
        h_score = 0
        for kw, weight in BEARISH_KEYWORDS.items():
            if kw in h_lower:
                h_score += weight
                if kw not in neg_triggers:
                    neg_triggers.append(kw)
        for kw, weight in BULLISH_KEYWORDS.items():
            if kw in h_lower:
                h_score += weight
                if kw not in pos_triggers:
                    pos_triggers.append(kw)
        score += h_score
        if h_score < 0 and not top_bearish_headline:
            top_bearish_headline = h[:85] + ("..." if len(h) > 85 else "")

    # Check short-term price momentum (5-day change & 20-day moving average)
    pct_5d = 0.0
    below_20dma = False
    try:
        hist = ticker_obj.history(period="1mo")
        if len(hist) >= 5:
            close_5d_ago = float(hist["Close"].iloc[-5])
            pct_5d = ((cmp - close_5d_ago) / close_5d_ago) * 100
        if len(hist) >= 20:
            sma_20 = float(hist["Close"].tail(20).mean())
            below_20dma = cmp < sma_20
    except Exception:
        pass

    # Determine downside outlook
    going_down = False
    outlook_label = "Neutral"
    reason_summary = ""

    if score <= -2 or (score < 0 and pct_5d <= -2.0 and below_20dma):
        going_down = True
        outlook_label = "DOWN RISK"
        kw_str = ", ".join(neg_triggers[:3]) if neg_triggers else "negative news"
        reason_summary = f"Bearish news ({kw_str}) | 5D: {pct_5d:+.1f}%"
    elif score >= 2 and pct_5d > 0:
        outlook_label = "Bullish"
        kw_str = ", ".join(pos_triggers[:2])
        reason_summary = f"Positive news ({kw_str}) | 5D: {pct_5d:+.1f}%"
    else:
        reason_summary = f"Sentiment {score:+d} | 5D: {pct_5d:+.1f}%"

    return {
        "going_down": going_down,
        "score": score,
        "outlook": outlook_label,
        "pct_5d": pct_5d,
        "below_20dma": below_20dma,
        "headline": top_bearish_headline or (headlines[0][:85] if headlines else "No major headlines"),
        "reason_summary": reason_summary
    }


def get_corporate_action_highlights(ticker_obj, info, now_ist):
    """
    Detects upcoming/recent dividends (-7 to +14 days) and recent/upcoming
    bonus issues or stock splits (-30 to +30 days) for Telegram highlighting.
    """
    highlights = []
    today_date = now_ist.date()

    ex_div_ts = info.get("exDividendDate")
    last_div = info.get("lastDividendValue") or info.get("dividendRate")
    if ex_div_ts:
        try:
            ex_date = datetime.fromtimestamp(ex_div_ts, tz=timezone.utc).astimezone(IST).date()
            days_diff = (ex_date - today_date).days
            if -7 <= days_diff <= 14:
                amt_txt = f"₹{last_div:.2f}/sh" if last_div else "Dividend"
                if days_diff > 0:
                    highlights.append(f"Upcoming Div {amt_txt} (Ex: {ex_date.strftime('%d %b')})")
                elif days_diff == 0:
                    highlights.append(f"Ex-Div TODAY ({amt_txt})")
                else:
                    highlights.append(f"Recent Div {amt_txt} (Ex: {ex_date.strftime('%d %b')})")
        except Exception:
            pass

    try:
        splits = ticker_obj.splits
        if splits is not None and not splits.empty:
            last_split_date = splits.index[-1].date()
            ratio = float(splits.iloc[-1])
            days_since = (today_date - last_split_date).days
            if -30 <= days_since <= 30 and ratio > 1.0:
                if ratio.is_integer():
                    mult = int(ratio)
                    ratio_str = "1:1 Bonus/Split" if mult == 2 else f"{mult - 1}:1 Bonus / {mult}:1 Split"
                else:
                    ratio_str = f"{ratio:.2f}x Bonus/Split"
                tag = "Upcoming" if days_since < 0 else "Recent"
                highlights.append(f"{tag} {ratio_str} ({last_split_date.strftime('%d %b')})")
    except Exception:
        pass

    return highlights


def check_defensive_criteria(info):
    sector = (info.get("sector") or "").lower()
    is_financial = "financial" in sector

    roe = info.get("returnOnEquity")
    div_yield = info.get("dividendYield") or 0.0
    pe = info.get("trailingPE")
    pb = info.get("priceToBook")

    if div_yield <= 0:
        return False, {"reason": "No Dividend"}

    if not pe or not pb or pe <= 0 or pb <= 0:
        return False, {"reason": "Missing P/E or P/B"}

    graham_product = pe * pb

    if is_financial:
        if roe is None or roe < MIN_BANK_ROE:
            roe_disp = f"{roe * 100:.1f}%" if roe is not None else "N/A"
            return False, {"reason": f"Bank ROE ({roe_disp} < {MIN_BANK_ROE * 100:.0f}%)"}

        if pb > MAX_BANK_PB:
            return False, {"reason": f"Bank P/B ({pb:.2f}x > {MAX_BANK_PB:.1f}x)"}

        return True, {
            "roe": roe,
            "de_ratio": 0.0,
            "current_ratio": None,
            "div_yield": div_yield * 100,
            "pe": pe,
            "pb": pb,
            "graham_product": graham_product,
            "is_financial": True
        }

    if roe is None or roe < MIN_ROE:
        roe_disp = f"{roe * 100:.1f}%" if roe is not None else "N/A"
        return False, {"reason": f"Low ROE ({roe_disp})"}

    raw_de = info.get("debtToEquity")
    de_ratio = (raw_de / 100.0) if raw_de is not None else 0.0
    current_ratio = info.get("currentRatio")

    if de_ratio > MAX_DEBT_TO_EQUITY:
        return False, {"reason": f"High D/E ({de_ratio:.2f}x)"}

    if current_ratio is not None and current_ratio < MIN_CURRENT_RATIO:
        return False, {"reason": f"Low Current Ratio ({current_ratio:.2f}x)"}

    if graham_product > MAX_GRAHAM_PRODUCT:
        return False, {"reason": f"P/E×P/B ({graham_product:.1f} > 22.5)"}

    return True, {
        "roe": roe,
        "de_ratio": de_ratio,
        "current_ratio": current_ratio,
        "div_yield": div_yield * 100,
        "pe": pe,
        "pb": pb,
        "graham_product": graham_product,
        "is_financial": False
    }


def calculate_graham_intrinsic_value(info):
    eps = info.get("trailingEps")
    bvps = info.get("bookValue")
    if eps and bvps and eps > 0 and bvps > 0:
        graham_number = math.sqrt(MAX_GRAHAM_PRODUCT * eps * bvps)
        return round(graham_number, 2)
    return None


def is_daily_briefing_run(memory):
    if TRIGGER_SCHEDULE == "0 5 * * 1-5" or TRIGGER_SCHEDULE == "":
        return True
    now = datetime.now(IST)
    if now.hour == 10 and 25 <= now.minute <= 55 and not memory.get("daily_summary_sent"):
        return True
    return False


def format_quality_line(details):
    if details["is_financial"]:
        return f"ROE `{details['roe']*100:.0f}%` | Div `{details['div_yield']:.1f}%` | P/B `{details['pb']:.2f}x`"
    return f"ROE `{details['roe']*100:.0f}%` | Div `{details['div_yield']:.1f}%` | P/E×P/B `{details['graham_product']:.1f}`"


def run_scan():
    now = datetime.now(IST)
    now_str = now.strftime("%d-%b-%Y %I:%M %p IST")
    memory = load_memory()
    send_full_summary = is_daily_briefing_run(memory)

    print(f"[{now_str}] Scanning {len(NSE_TICKERS)} instruments + News Sentiment (10:30 AM Summary: {send_full_summary})...")

    all_evaluated = []
    new_buys = []
    new_downside_alerts = []
    corp_actions_feed = []
    downside_stocks = []

    for symbol, theme in NSE_TICKERS.items():
        clean_ticker = symbol.replace(".NS", "")
        try:
            ticker_obj = yf.Ticker(symbol)
            info = ticker_obj.info
            cmp = info.get("currentPrice") or info.get("regularMarketPrice")
            if not cmp:
                continue

            # 1. News Sentiment & Downside Risk Analysis
            news_eval = analyze_news_and_downside_risk(ticker_obj, info, clean_ticker, cmp)
            if news_eval["going_down"]:
                downside_stocks.append({
                    "ticker": clean_ticker,
                    "theme": theme,
                    "cmp": cmp,
                    "news": news_eval
                })
                if clean_ticker not in memory["bearish_alerted"]:
                    new_downside_alerts.append({
                        "ticker": clean_ticker,
                        "theme": theme,
                        "cmp": cmp,
                        "news": news_eval
                    })
                    memory["bearish_alerted"].append(clean_ticker)

            # 2. Dividend & Bonus / Split Highlights
            actions = get_corporate_action_highlights(ticker_obj, info, now)
            if actions:
                for act in actions:
                    corp_actions_feed.append(f"• *{clean_ticker}* `[{theme}]` — {act}")

            # 3. Handle ETFs and InvITs (e.g., GOLDBEES, PGINVIT)
            if info.get("quoteType") == "ETF" or theme == "InvIT":
                high_52w = info.get("fiftyTwoWeekHigh") or cmp
                disc_from_high = (1 - (cmp / high_52w)) * 100
                div_yield = (info.get("dividendYield") or 0.0) * 100
                label_note = f"Yield `{div_yield:.1f}%` | `{disc_from_high:.1f}%` off 52W High" if div_yield > 0 else f"`{disc_from_high:.1f}%` off 52W High"
                all_evaluated.append({
                    "ticker": clean_ticker,
                    "theme": theme,
                    "cmp": cmp,
                    "graham_val": high_52w,
                    "mos": disc_from_high,
                    "buy_low": round(high_52w * 0.85, 2),
                    "buy_high": round(high_52w * 0.92, 2),
                    "passed": True,
                    "is_special": True,
                    "special_note": label_note,
                    "actions": actions,
                    "news": news_eval,
                    "details": {"reason": "ETF / InvIT"}
                })
                continue

            graham_val = calculate_graham_intrinsic_value(info)
            if not graham_val or graham_val <= 0:
                continue

            mos = (1 - (cmp / graham_val)) * 100
            buy_low = round(graham_val * (1 - IDEAL_MOS), 2)
            buy_high = round(graham_val * (1 - MIN_MOS), 2)
            passed_defensive, details = check_defensive_criteria(info)

            item = {
                "ticker": clean_ticker,
                "theme": theme,
                "cmp": cmp,
                "graham_val": graham_val,
                "mos": mos,
                "buy_low": buy_low,
                "buy_high": buy_high,
                "passed": passed_defensive,
                "is_special": False,
                "actions": actions,
                "news": news_eval,
                "details": details
            }
            all_evaluated.append(item)

            if cmp <= buy_high and passed_defensive and clean_ticker not in memory["alerted"]:
                new_buys.append(item)
                memory["alerted"].append(clean_ticker)

        except Exception as e:
            print(f"Error scanning {symbol}: {e}")

    all_evaluated.sort(key=lambda x: x["mos"], reverse=True)

    # 1. 10:30 AM IST Tiered Defensive Investor Briefing (With News & Downside Radar)
    if send_full_summary and all_evaluated:
        buys = [s for s in all_evaluated if not s["is_special"] and s["cmp"] <= s["buy_high"] and s["passed"]]
        traps = [s for s in all_evaluated if not s["is_special"] and s["cmp"] <= s["buy_high"] and not s["passed"]]
        watches = [
            s for s in all_evaluated
            if s["is_special"] or (s["cmp"] > s["buy_high"] and s["mos"] >= 0 and s["passed"])
        ]
        passes = [s for s in all_evaluated if s not in buys + traps + watches]

        lines = [
            f"🛡️ *NSE DEFENSIVE BRIEFING — {now.strftime('%d %b %Y (%I:%M %p)')}*\n",
            f"📊 *Snapshot:* `{len(buys)} Buy` • `{len(watches)} Watch` • `{len(downside_stocks)} Down Risk` • `{len(traps)} Traps`\n"
        ]

        if downside_stocks:
            lines.append("━━━━━━━━━━━━━━━\n📉 *NEWS & DOWNSIDE RISK ALERT (Likely to Dip)*\n━━━━━━━━━━━━━━━")
            for ds in downside_stocks[:6]:
                nw = ds["news"]
                lines.append(
                    f"• *{ds['ticker']}* `[{ds['theme']}]` `₹{ds['cmp']:,.2f}` — ⚠️ *{nw['reason_summary']}*\n"
                    f"  _\"{nw['headline']}\"_"
                )
            lines.append("")

        if corp_actions_feed:
            lines.append("━━━━━━━━━━━━━━━\n🎁 *DIVIDEND & BONUS / SPLIT HIGHLIGHTS*\n━━━━━━━━━━━━━━━")
            lines.extend(corp_actions_feed)
            lines.append("")

        if buys:
            lines.append("━━━━━━━━━━━━━━━\n🟢 *BUY ZONE (≥25% MoS + Quality)*\n━━━━━━━━━━━━━━━")
            for idx, s in enumerate(buys, 1):
                q_line = format_quality_line(s["details"])
                nw = s["news"]
                news_tag = f"⚠️ *DOWN RISK* ({nw['reason_summary']})" if nw["going_down"] else f"📰 {nw['reason_summary']}"
                lines.append(
                    f"*{idx}. {s['ticker']}* `[{s['theme']}]` `₹{s['cmp']:,.2f}`\n"
                    f"• *MoS:* `{s['mos']:.1f}%` _(Ceiling: ₹{s['graham_val']:,.0f})_\n"
                    f"• *Buy Range:* `₹{s['buy_low']:,.0f} – ₹{s['buy_high']:,.0f}`\n"
                    f"• *Quality:* {q_line}\n"
                    f"• *News Outlook:* {news_tag}\n"
                )

        if watches:
            lines.append("━━━━━━━━━━━━━━━\n🟡 *QUALITY WATCHLIST & INCOME TRUSTS*\n━━━━━━━━━━━━━━━")
            for s in watches:
                warn_icon = " 📉" if s["news"]["going_down"] else ""
                if s["is_special"]:
                    lines.append(f"• *{s['ticker']}* `[{s['theme']}]`{warn_icon} `₹{s['cmp']:,.2f}` → {s['special_note']}")
                else:
                    lines.append(
                        f"• *{s['ticker']}* `[{s['theme']}]`{warn_icon} `₹{s['cmp']:,.0f}` → MoS `{s['mos']:.1f}%` | Target `≤ ₹{s['buy_high']:,.0f}`"
                    )
            lines.append("")

        if traps:
            lines.append("━━━━━━━━━━━━━━━\n⚠️ *VALUE TRAPS SKIPPED*\n━━━━━━━━━━━━━━━")
            for s in traps:
                lines.append(
                    f"• *{s['ticker']}* `[{s['theme']}]` `₹{s['cmp']:,.0f}` (`{s['mos']:.1f}%` MoS) — _{s['details']['reason']}_"
                )
            lines.append("")

        if passes:
            pass_names = ", ".join(f"{s['ticker']}" for s in passes[:10])
            extra = f" +{len(passes) - 10} more" if len(passes) > 10 else ""
            lines.append(f"🔴 *{len(passes)} Overvalued / Above Ceiling:*\n`{pass_names}{extra}`")

        send_telegram_alert("\n".join(lines))
        memory["daily_summary_sent"] = True
        print("10:30 AM Tiered Defensive Briefing with News Sentiment sent!")

    # 2. Intraday Alerts (New Buy Triggers or Fresh Bearish News)
    elif new_buys or new_downside_alerts:
        lines = [
            f"🛡️ *Intraday NSE Alert & News Radar*",
            f"🕒 _{now_str}_\n"
        ]
        if new_buys:
            lines.append("🟢 *NEW DEFENSIVE BUY TRIGGERS:*")
            for s in new_buys:
                d = s["details"]
                nw = s["news"]
                q_line = format_quality_line(d)
                news_warn = f"⚠️ *DOWN RISK:* {nw['reason_summary']}" if nw["going_down"] else f"📰 {nw['reason_summary']}"
                lines.append(
                    f"• *{s['ticker']}* `[{s['theme']}]` — CMP *₹{s['cmp']:,.2f}* | MoS *{s['mos']:.1f}%*\n"
                    f"  {q_line} | Range: `₹{s['buy_low']:,.0f}–₹{s['buy_high']:,.0f}`\n"
                    f"  {news_warn}"
                )
            lines.append("")

        if new_downside_alerts:
            lines.append("📉 *BEARISH NEWS / DOWNSIDE RISK WARNINGS:*")
            for ds in new_downside_alerts:
                nw = ds["news"]
                lines.append(
                    f"• *{ds['ticker']}* `[{ds['theme']}]` `₹{ds['cmp']:,.2f}` — ⚠️ *{nw['reason_summary']}*\n"
                    f"  _\"{nw['headline']}\"_"
                )

        send_telegram_alert("\n".join(lines))
        print("Intraday Buy/Downside alert sent!")
    else:
        print("Scan complete. No new buy or bearish news triggers.")

    save_memory(memory)


if __name__ == "__main__":
    run_scan()
