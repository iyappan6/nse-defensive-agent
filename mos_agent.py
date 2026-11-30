import os
import math
import json
import pytz
import requests
import yfinance as yf
from datetime import datetime

# Credentials & Trigger Context from GitHub Actions
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
TRIGGER_SCHEDULE = os.environ.get("GITHUB_EVENT_SCHEDULE", "")

NSE_TICKERS = [
    "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "RELIANCE.NS", "ITC.NS", "LT.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "MARUTI.NS", "COALINDIA.NS", "NTPC.NS"
]

# Benjamin Graham Defensive Investor Thresholds
MIN_MOS = 0.25               # 25% Margin of Safety below Graham Number
IDEAL_MOS = 0.35             # 35% deep-value floor
MIN_ROE = 0.15               # 15% minimum Return on Equity
MAX_DEBT_TO_EQUITY = 0.50    # 0.5x max Debt-to-Equity (non-financials)
MIN_CURRENT_RATIO = 1.50     # Liquidity buffer (1.5x-2.0x for Indian corporates)
MAX_GRAHAM_PRODUCT = 22.5    # P/E * P/B <= 22.5

STATE_FILE = "agent_memory.json"
IST = pytz.timezone("Asia/Kolkata")


def load_memory():
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            data = json.load(f)
            if data.get("date") == today_str:
                return data
    return {"date": today_str, "alerted": [], "daily_summary_sent": False}


def save_memory(memory):
    with open(STATE_FILE, "w") as f:
        json.dump(memory, f, indent=2)


def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram credentials in environment variables.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def check_defensive_criteria(info):
    """
    Applies Benjamin Graham's Defensive Investor filters:
    1. ROE >= 15%
    2. Dividend-paying track record (active dividend yield)
    3. Debt-to-Equity <= 0.50x & Current Ratio >= 1.5x (non-financials)
    4. Combined P/E * P/B <= 22.5
    """
    sector = (info.get("sector") or "").lower()
    is_financial = "financial" in sector

    # 1. Earnings Quality (ROE)
    roe = info.get("returnOnEquity")
    if roe is None or roe < MIN_ROE:
        roe_disp = f"{roe * 100:.1f}%" if roe is not None else "N/A"
        return False, {"reason": f"Low ROE ({roe_disp})"}

    # 2. Dividend Requirement
    div_yield = info.get("dividendYield") or 0.0
    if div_yield <= 0:
        return False, {"reason": "No Dividend"}

    # 3. Balance Sheet Strength (exempt Banks/NBFCs from D/E and Current Ratio)
    raw_de = info.get("debtToEquity")
    de_ratio = (raw_de / 100.0) if raw_de is not None else 0.0
    current_ratio = info.get("currentRatio")

    if not is_financial:
        if de_ratio > MAX_DEBT_TO_EQUITY:
            return False, {"reason": f"High D/E ({de_ratio:.2f}x)"}
        if current_ratio is not None and current_ratio < MIN_CURRENT_RATIO:
            return False, {"reason": f"Low Current Ratio ({current_ratio:.2f}x)"}

    # 4. Graham Valuation Product (P/E * P/B <= 22.5)
    pe = info.get("trailingPE")
    pb = info.get("priceToBook")
    if not pe or not pb or pe <= 0 or pb <= 0:
        return False, {"reason": "Missing P/E or P/B"}

    graham_product = pe * pb
    if graham_product > MAX_GRAHAM_PRODUCT:
        return False, {"reason": f"P/E×P/B ({graham_product:.1f} > 22.5)"}

    metrics = {
        "roe": roe,
        "de_ratio": de_ratio,
        "current_ratio": current_ratio,
        "div_yield": div_yield * 100,
        "pe": pe,
        "pb": pb,
        "graham_product": graham_product,
        "is_financial": is_financial
    }
    return True, metrics


def calculate_graham_intrinsic_value(info):
    """
    Computes the Graham Number: sqrt(22.5 * Trailing EPS * Book Value Per Share).
    """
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


def run_scan():
    now = datetime.now(IST)
    now_str = now.strftime("%d-%b-%Y %I:%M %p IST")
    memory = load_memory()
    send_full_summary = is_daily_briefing_run(memory)

    print(f"[{now_str}] Running Defensive Investor Scan (10:30 AM Summary Mode: {send_full_summary})...")

    all_evaluated = []
    new_buys = []

    for symbol in NSE_TICKERS:
        clean_ticker = symbol.replace(".NS", "")
        try:
            info = yf.Ticker(symbol).info
            cmp = info.get("currentPrice") or info.get("regularMarketPrice")
            if not cmp:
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
                "cmp": cmp,
                "graham_val": graham_val,
                "mos": mos,
                "buy_low": buy_low,
                "buy_high": buy_high,
                "passed": passed_defensive,
                "details": details
            }
            all_evaluated.append(item)

            if cmp <= buy_high and passed_defensive and clean_ticker not in memory["alerted"]:
                new_buys.append(item)
                memory["alerted"].append(clean_ticker)

        except Exception as e:
            print(f"Error scanning {symbol}: {e}")

    all_evaluated.sort(key=lambda x: x["mos"], reverse=True)

    # 1. 10:30 AM IST Daily Defensive Investor Briefing
    if send_full_summary and all_evaluated:
        lines = [
            f"🛡️ *10:30 AM Defensive Investor Briefing*",
            f"🗓 _{now_str}_\n"
        ]
        for s in all_evaluated:
            if s["cmp"] <= s["buy_high"] and s["passed"]:
                d = s["details"]
                icon = "🟢 *DEFENSIVE BUY*"
                meta = f"ROE {d['roe']*100:.0f}% | Div {d['div_yield']:.1f}% | P/E×P/B {d['graham_product']:.1f}"
            elif s["cmp"] <= s["buy_high"] and not s["passed"]:
                icon = f"⚠️ *FILTERED* ({s['details']['reason']})"
                meta = f"Graham Val: ₹{s['graham_val']:,.0f}"
            elif s["mos"] >= 0 and s["passed"]:
                icon = "🟡 *DEFENSIVE WATCH*"
                meta = f"Target ≤ ₹{s['buy_high']:,.0f}"
            else:
                reason = s["details"].get("reason", "Above Graham Ceiling")
                icon = f"🔴 *PASS* ({reason})"
                meta = f"Buy ≤ ₹{s['buy_high']:,.0f}"

            lines.append(
                f"{icon} | *{s['ticker']}* (₹{s['cmp']:,.2f})\n"
                f"   MoS: *{s['mos']:.1f}%* | Buy Range: `₹{s['buy_low']:,.0f}-{s['buy_high']:,.0f}` | {meta}"
            )

        send_telegram_alert("\n".join(lines))
        memory["daily_summary_sent"] = True
        print("10:30 AM Defensive Investor Summary sent!")

    # 2. Intraday Alert for New Defensive Buy Zone Triggers
    elif new_buys:
        lines = [
            f"🛡️ *New Defensive Investor Buy Alert (≥25% MoS)*",
            f"🕒 _{now_str}_\n"
        ]
        for s in new_buys:
            d = s["details"]
            de_txt = "Financial" if d["is_financial"] else f"{d['de_ratio']:.2f}x"
            lines.append(
                f"🟢 *{s['ticker']}* (Graham Number Model)\n"
                f"   • CMP: *₹{s['cmp']:,.2f}* | Graham Ceiling: ₹{s['graham_val']:,.2f}\n"
                f"   • Margin of Safety: *{s['mos']:.1f}%*\n"
                f"   • Defensive Metrics: ROE *{d['roe']*100:.1f}%* | Div *{d['div_yield']:.1f}%* | D/E *{de_txt}* | P/E×P/B *{d['graham_product']:.1f}*\n"
                f"   • Target Buy Range: `₹{s['buy_low']:,.2f} - ₹{s['buy_high']:,.2f}`"
            )
        send_telegram_alert("\n".join(lines))
        print("Defensive Buy Zone alert sent!")
    else:
        print("Scan complete. No new Defensive Investor buy triggers.")

    save_memory(memory)


if __name__ == "__main__":
    run_scan()
