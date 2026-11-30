import os
import math
import json
import pytz
import requests
import yfinance as yf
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
                    return data
        except (json.JSONDecodeError, OSError):
            pass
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


def get_corporate_action_highlights(ticker_obj, info, now_ist):
    """
    Detects upcoming/recent dividends (-7 to +14 days) and recent/upcoming
    bonus issues or stock splits (-30 to +30 days) for Telegram highlighting.
    """
    highlights = []
    today_date = now_ist.date()

    # 1. Check Ex-Dividend Date & Per-Share Payout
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

    # 2. Check Bonus Issues & Stock Splits via ticker.splits
    try:
        splits = ticker_obj.splits
        if splits is not None and not splits.empty:
            last_split_date = splits.index[-1].date()
            ratio = float(splits.iloc[-1])
            days_since = (today_date - last_split_date).days
            if -30 <= days_since <= 30 and ratio > 1.0:
                # Format multiplier (e.g., 2.0 -> 1:1 Bonus/Split, 5.0 -> 5:1 Split)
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
    """
    Evaluates quality & valuation discipline with sector-aware rules:
    - Banks / Financial Services: ROE >= 13%, P/B <= 2.2x, active dividend
    - All Other Sectors: ROE >= 15%, D/E <= 0.50x, Current Ratio >= 1.5x, P/E * P/B <= 22.5
    """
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

    # --- Branch 1: Banking & Financial Services ---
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

    # --- Branch 2: Non-Financial Sectors (IT / Pharma / Auto-EV / FMCG / Infra) ---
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

    print(f"[{now_str}] Scanning {len(NSE_TICKERS)} instruments (10:30 AM Summary Mode: {send_full_summary})...")

    all_evaluated = []
    new_buys = []
    corp_actions_feed = []

    for symbol, theme in NSE_TICKERS.items():
        clean_ticker = symbol.replace(".NS", "")
        try:
            ticker_obj = yf.Ticker(symbol)
            info = ticker_obj.info
            cmp = info.get("currentPrice") or info.get("regularMarketPrice")
            if not cmp:
                continue

            # Capture any upcoming/recent Dividend or Bonus/Split highlights
            actions = get_corporate_action_highlights(ticker_obj, info, now)
            if actions:
                for act in actions:
                    corp_actions_feed.append(f"• *{clean_ticker}* `[{theme}]` — {act}")

            # Handle ETFs and Infrastructure Investment Trusts (e.g., GOLDBEES, PGINVIT)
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
                "details": details
            }
            all_evaluated.append(item)

            if cmp <= buy_high and passed_defensive and clean_ticker not in memory["alerted"]:
                new_buys.append(item)
                memory["alerted"].append(clean_ticker)

        except Exception as e:
            print(f"Error scanning {symbol}: {e}")

    all_evaluated.sort(key=lambda x: x["mos"], reverse=True)

    # 1. 10:30 AM IST Tiered Defensive Investor Briefing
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
            f"📊 *Snapshot:* `{len(buys)} Buy` • `{len(watches)} Watch` • `{len(traps)} Traps` • `{len(passes)} Pass`\n"
        ]

        # Highlighted Dividend & Bonus / Split Radar
        if corp_actions_feed:
            lines.append("━━━━━━━━━━━━━━━\n🎁 *DIVIDEND & BONUS / SPLIT HIGHLIGHTS*\n━━━━━━━━━━━━━━━")
            lines.extend(corp_actions_feed)
            lines.append("")

        if buys:
            lines.append("━━━━━━━━━━━━━━━\n🟢 *BUY ZONE (≥25% MoS + Quality)*\n━━━━━━━━━━━━━━━")
            for idx, s in enumerate(buys, 1):
                q_line = format_quality_line(s["details"])
                action_badge = f" • 🎁 _{', '.join(s['actions'])}_" if s["actions"] else ""
                lines.append(
                    f"*{idx}. {s['ticker']}* `[{s['theme']}]` `₹{s['cmp']:,.2f}`{action_badge}\n"
                    f"• *MoS:* `{s['mos']:.1f}%` _(Ceiling: ₹{s['graham_val']:,.0f})_\n"
                    f"• *Buy Range:* `₹{s['buy_low']:,.0f} – ₹{s['buy_high']:,.0f}`\n"
                    f"• *Quality:* {q_line}\n"
                )

        if watches:
            lines.append("━━━━━━━━━━━━━━━\n🟡 *QUALITY WATCHLIST & INCOME TRUSTS*\n━━━━━━━━━━━━━━━")
            for s in watches:
                action_badge = f" 🎁" if s["actions"] else ""
                if s["is_special"]:
                    lines.append(f"• *{s['ticker']}* `[{s['theme']}]`{action_badge} `₹{s['cmp']:,.2f}` → {s['special_note']}")
                else:
                    lines.append(
                        f"• *{s['ticker']}* `[{s['theme']}]`{action_badge} `₹{s['cmp']:,.0f}` → MoS `{s['mos']:.1f}%` | Target `≤ ₹{s['buy_high']:,.0f}`"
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
            pass_names = ", ".join(f"{s['ticker']} [{s['theme']}]" for s in passes[:8])
            extra = f" +{len(passes) - 8} more" if len(passes) > 8 else ""
            lines.append(f"🔴 *{len(passes)} Overvalued / Above Ceiling:*\n`{pass_names}{extra}`")

        send_telegram_alert("\n".join(lines))
        memory["daily_summary_sent"] = True
        print("10:30 AM Tiered Defensive Briefing sent!")

    # 2. Intraday Alert for New Defensive Buy Zone Triggers
    elif new_buys:
        lines = [
            f"🛡️ *New Defensive Buy Alert (≥25% MoS)*",
            f"🕒 _{now_str}_\n"
        ]
        for s in new_buys:
            d = s["details"]
            q_line = format_quality_line(d)
            de_txt = "Bank/NBFC" if d["is_financial"] else f"D/E `{d['de_ratio']:.2f}x`"
            action_line = f"\n   • 🎁 Corporate Action: *{', '.join(s['actions'])}*" if s["actions"] else ""
            lines.append(
                f"🟢 *{s['ticker']}* `[{s['theme']}]`\n"
                f"   • CMP: *₹{s['cmp']:,.2f}* | Graham Ceiling: ₹{s['graham_val']:,.2f}\n"
                f"   • Margin of Safety: *{s['mos']:.1f}%*\n"
                f"   • Metrics: {q_line} | {de_txt}\n"
                f"   • Target Buy Range: `₹{s['buy_low']:,.2f} - ₹{s['buy_high']:,.2f}`{action_line}"
            )
        send_telegram_alert("\n".join(lines))
        print("Defensive Buy Zone alert sent!")
    else:
        print("Scan complete. No new Defensive Investor buy triggers.")

    save_memory(memory)


if __name__ == "__main__":
    run_scan()
