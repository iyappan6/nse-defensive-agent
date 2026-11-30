
import html
import logging
import time

import requests

from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    TELEGRAM_MAX_CHARS,
)

logger = logging.getLogger(__name__)


def escape(value):
    return html.escape(str(value), quote=False)


def split_message(message, limit=TELEGRAM_MAX_CHARS):
    """Split messages without breaking individual lines."""
    chunks = []
    current = ""

    for line in message.splitlines():
        candidate = current + ("\n" if current else "") + line

        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate

        if len(current) > limit:
            while len(current) > limit:
                chunks.append(current[:limit])
                current = current[limit:]

    if current:
        chunks.append(current)

    return chunks


def send_telegram_alert(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram credentials are not configured.")
        return False

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    for chunk in split_message(message):
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }

        delivered = False

        for attempt in range(3):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    timeout=20,
                )

                response.raise_for_status()
                result = response.json()

                if result.get("ok"):
                    delivered = True
                    break

                logger.error("Telegram API rejected message: %s", result)

            except requests.RequestException as exc:
                logger.error("Telegram attempt failed: %s", exc)

            time.sleep(2 ** attempt)

        if not delivered:
            return False

    return True


def corporate_actions(ticker_obj, now):
    """Detect recent and upcoming dividend and split events."""
    actions = []

    try:
        dividends = ticker_obj.dividends

        if dividends is not None and not dividends.empty:
            recent = dividends.tail(10)

            for date, amount in recent.items():
                event_date = date.date()
                days = (event_date - now.date()).days

                if -7 <= days <= 14:
                    if days < 0:
                        label = "Recent dividend"
                    elif days == 0:
                        label = "Dividend today"
                    else:
                        label = "Dividend date"

                    actions.append(
                        f"{label}: {event_date:%d %b} "
                        f"(₹{float(amount):.2f}/share)"
                    )

    except Exception as exc:
        logger.warning("Dividend history unavailable: %s", exc)

    try:
        splits = ticker_obj.splits

        if splits is not None and not splits.empty:
            date = splits.index[-1].date()
            days = (date - now.date()).days

            if -30 <= days <= 30:
                ratio = float(splits.iloc[-1])

                actions.append(
                    f"Recent/upcoming split: {ratio:g}x "
                    f"({date:%d %b})"
                )

    except Exception as exc:
        logger.warning("Split history unavailable: %s", exc)

    return actions


def market_report(market):
    lines = [
        "<b>🌏 NSE MARKET OVERVIEW</b>",
        "",
    ]

    for name, data in market.items():
        if not data.get("available"):
            lines.append(
                f"• {escape(name)}: <i>Data unavailable</i>"
            )
            continue

        lines.append(
            f"• <b>{escape(name)}</b>: "
            f"{data['price']:,.2f} "
            f"({data['change_pct']:+.2f}%)"
        )

    lines.extend([
        "",
        "<i>Prices may be delayed. Verify before trading.</i>",
    ])

    return "\n".join(lines)


def build_stock_report(stocks, market, now, session_title):
    buys = [
        s for s in stocks if s["buy_candidate"]
    ]

    bearish = [
        s for s in stocks if s["going_down"]
    ]

    technical = [
        s for s in stocks
        if s["technical"].get("available")
        and (
            s["technical"]["trend"] in ("BULLISH", "BEARISH")
            or (
                s["technical"].get("rsi") is not None
                and (
                    s["technical"]["rsi"] < 30
                    or s["technical"]["rsi"] > 70
                )
            )
        )
    ]

    lines = [
        "<b>🛡️ NSE INVESTMENT INTELLIGENCE 2.0</b>",
        f"<b>{escape(session_title)}</b>",
        f"<i>{now:%d %b %Y, %I:%M %p IST}</i>",
        "",
        (
            f"📊 Scanned: {len(stocks)} | "
            f"Buy candidates: {len(buys)} | "
            f"Downside alerts: {len(bearish)}"
        ),
        "",
    ]

    if buys:
        lines.extend([
            "━━━━━━━━━━━━━━━━",
            "<b>🟢 VALUE BUY-ZONE CANDIDATES</b>",
            "━━━━━━━━━━━━━━━━",
        ])

        for stock in sorted(
            buys,
            key=lambda x: x["mos"],
            reverse=True
        ):
            t = stock["technical"]

            lines.extend([
                (
                    f"<b>{escape(stock['ticker'])}</b> "
                    f"[{escape(stock['theme'])}]"
                ),
                f"Price: ₹{stock['cmp']:,.2f}",
                f"MoS: {stock['mos']:.1f}%",
                (
                    f"Estimated Graham value: "
                    f"₹{stock['graham']:,.2f}"
                ),
                (
                    f"Buy-zone reference: "
                    f"₹{stock['buy_low']:,.2f}–"
                    f"₹{stock['buy_high']:,.2f}"
                ),
                (
                    f"ROE: "
                    f"{stock['details']['roe'] * 100:.1f}%"
                ),
                (
                    f"Trend: {escape(t['trend'])} | "
                    f"RSI: {t['rsi']:.1f}"
                    if t.get("rsi") is not None
                    else f"Trend: {escape(t['trend'])}"
                ),
                f"Risk score: {stock['risk_score']}/100",
                "",
            ])

    if bearish:
        lines.extend([
            "━━━━━━━━━━━━━━━━",
            "<b>🔴 BEARISH / DOWNSIDE ALERTS</b>",
            "━━━━━━━━━━━━━━━━",
        ])

        for stock in bearish[:12]:
            lines.extend([
                (
                    f"<b>{escape(stock['ticker'])}</b> "
                    f"₹{stock['cmp']:,.2f}"
                ),
                (
                    f"News score: "
                    f"{stock['sentiment']['score']:+d}"
                ),
                (
                    f"5D return: "
                    f"{stock['technical'].get('return_5d')}"
                ),
                (
                    f"Headline: "
                    f"{escape(stock['news_headline'])}"
                ),
                "",
            ])

    if technical:
        lines.extend([
            "━━━━━━━━━━━━━━━━",
            "<b>📈 TECHNICAL SIGNALS</b>",
            "━━━━━━━━━━━━━━━━",
        ])

        for stock in technical[:15]:
            t = stock["technical"]
            rsi = t.get("rsi")

            lines.append(
                f"• <b>{escape(stock['ticker'])}</b>: "
                f"{escape(t['trend'])} | "
                f"RSI: {rsi:.1f}"
                if rsi is not None
                else (
                    f"• <b>{escape(stock['ticker'])}</b>: "
                    f"{escape(t['trend'])}"
                )
            )

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━",
        "<b>⚠️ IMPORTANT</b>",
        (
            "These are automated screening signals, "
            "not personalized financial advice or "
            "guaranteed buy/sell recommendations."
        ),
        (
            "Validate data freshness, financial statements, "
            "liquidity and execution prices independently."
        ),
    ])

    return "\n".join(lines), buys, bearish, technical, market


def build_corporate_report(actions):
    if not actions:
        return ""

    lines = [
        "<b>🎁 CORPORATE ACTION ALERTS</b>",
        "",
    ]

    for ticker, events in actions:
        for event in events:
            lines.append(
                f"• <b>{escape(ticker)}</b>: {escape(event)}"
            )

    return "\n".join(lines)
