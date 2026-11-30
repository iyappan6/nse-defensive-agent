
import html
import logging

import requests

from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)

logger = logging.getLogger(__name__)

# Telegram message limit is 4096 characters.
# Use a lower limit to leave room for safe formatting.
TELEGRAM_MESSAGE_LIMIT = 3900

MAX_MESSAGES = 2


def escape(value):
    """Escape text for Telegram HTML parse mode."""
    return html.escape(str(value), quote=False)


def split_message(message, limit=TELEGRAM_MESSAGE_LIMIT):
    """
    Split a report into no more than two Telegram messages.
    Never silently discard report information.
    """

    if len(message) <= limit:
        return [message]

    lines = message.splitlines()
    chunks = []
    current = ""

    for line in lines:
        candidate = (
            current + "\n" + line
            if current
            else line
        )

        if len(candidate) <= limit:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        # Handle an unusually long individual line.
        while len(line) > limit:
            chunks.append(line[:limit])
            line = line[limit:]

        current = line

    if current:
        chunks.append(current)

    if len(chunks) > MAX_MESSAGES:
        raise ValueError(
            "Report exceeds two-message capacity. "
            "Reduce the number of displayed stocks."
        )

    return chunks


def send_telegram_alert(message):
    """
    Deliver one consolidated report.
    Returns True only when all message parts are delivered.
    """

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.error(
            "Telegram credentials are missing."
        )
        return False

    try:
        chunks = split_message(message)
    except ValueError as exc:
        logger.error("%s", exc)
        return False

    url = (
        "https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    for index, chunk in enumerate(chunks, start=1):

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
                    logger.info(
                        "Telegram message %d/%d delivered.",
                        index,
                        len(chunks),
                    )
                    break

                logger.error(
                    "Telegram rejected message: %s",
                    result,
                )

            except requests.RequestException as exc:
                logger.warning(
                    "Telegram attempt %d failed: %s",
                    attempt + 1,
                    exc,
                )

            if attempt < 2:
                import time
                time.sleep(2 ** attempt)

        if not delivered:
            logger.error(
                "Telegram delivery failed for part %d.",
                index,
            )
            return False

    return True


def format_number(value, decimals=2):
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def corporate_actions_report(actions):
    """Format corporate events."""

    if not actions:
        return (
            "<b>🎁 DIVIDEND / BONUS / SPLIT</b>\n"
            "No confirmed upcoming or recent events."
        )

    lines = [
        "<b>🎁 DIVIDEND / BONUS / SPLIT</b>",
    ]

    for ticker, events in actions:
        for event in events:
            lines.append(
                f"• <b>{escape(ticker)}</b> — "
                f"{escape(event)}"
            )

    return "\n".join(lines)


def market_report(market):
    """Format indices, currency and gold."""

    lines = [
        "<b>🌏 MARKET OVERVIEW</b>",
    ]

    names = [
        "Nifty 50",
        "Bank Nifty",
        "USD/INR",
        "Gold Futures",
    ]

    for name in names:
        data = market.get(name, {})

        if not data.get("available"):
            lines.append(
                f"• {escape(name)}: Unavailable"
            )
            continue

        price = format_number(data.get("price"))
        change = format_number(
            data.get("change_pct")
        )

        lines.append(
            f"• <b>{escape(name)}</b>: "
            f"{price} ({change}%)"
        )

    return "\n".join(lines)


def stock_summary_report(stocks):
    """Show overall scan statistics."""

    available = len(stocks)

    if available == 0:
        return "<b>📊 SCAN SUMMARY</b>\nNo usable stock data."

    themes = {}

    for stock in stocks:
        theme = stock.get("theme", "Other")
        themes[theme] = themes.get(theme, 0) + 1

    lines = [
        "<b>📊 SCAN SUMMARY</b>",
        f"Successfully evaluated: {available}/41",
        "",
        "<b>Sector distribution:</b>",
    ]

    for theme, count in sorted(themes.items()):
        lines.append(
            f"• {escape(theme)}: {count}"
        )

    return "\n".join(lines)


def build_stock_report(
    stocks,
    market,
    now,
    session_title,
    actions=None,
):
    """
    Build one consolidated investment briefing.

    Returns:
        report, buys, bearish, technical, market
    """

    actions = actions or []

    buys = [
        stock for stock in stocks
        if stock.get("buy_candidate")
    ]

    bearish = [
        stock for stock in stocks
        if stock.get("going_down")
    ]

    technical = [
        stock for stock in stocks
        if stock.get("technical", {}).get("available")
        and (
            stock["technical"].get("trend")
            in ("BULLISH", "BEARISH")
            or (
                stock["technical"].get("rsi") is not None
                and (
                    stock["technical"]["rsi"] < 30
                    or stock["technical"]["rsi"] > 70
                )
            )
        )
    ]

    watches = [
        stock for stock in stocks
        if stock.get("watch_candidate")
    ]

    lines = [
        "<b>🛡️ NSE INVESTMENT INTELLIGENCE 2.0</b>",
        f"<b>{escape(session_title)}</b>",
        f"<i>{now:%d %b %Y | %I:%M %p IST}</i>",
        "",
        (
            f"📊 Scanned: <b>{len(stocks)}/41</b> | "
            f"🟢 Buy: <b>{len(buys)}</b> | "
            f"🔴 Bearish: <b>{len(bearish)}</b>"
        ),
        (
            f"📈 Technical: <b>{len(technical)}</b> | "
            f"👀 Watch: <b>{len(watches)}</b>"
        ),
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🟢 BUY ZONE CANDIDATES — TOP 5</b>",
        "━━━━━━━━━━━━━━━━━━",
    ]

    if buys:
        for index, stock in enumerate(
            sorted(
                buys,
                key=lambda item: item.get("mos", -999),
                reverse=True,
            )[:5],
            start=1,
        ):
            details = stock.get("details", {})
            tech = stock.get("technical", {})

            roe = details.get("roe")
            roe_text = (
                f"{roe * 100:.1f}%"
                if roe is not None
                else "N/A"
            )

            rsi = tech.get("rsi")
            rsi_text = (
                f"{rsi:.1f}"
                if rsi is not None
                else "N/A"
            )

            lines.extend([
                (
                    f"<b>{index}. {escape(stock['ticker'])}</b> "
                    f"[{escape(stock['theme'])}]"
                ),
                (
                    f"CMP ₹{format_number(stock['cmp'])} | "
                    f"MoS {format_number(stock['mos'])}%"
                ),
                (
                    f"Reference value ₹"
                    f"{format_number(stock['graham'])}"
                ),
                (
                    f"Buy range ₹{format_number(stock['buy_low'])}"
                    f" – ₹{format_number(stock['buy_high'])}"
                ),
                f"ROE {roe_text} | RSI {rsi_text}",
                "",
            ])
    else:
        lines.append("No qualifying buy-zone candidates.")

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🔴 BEARISH / DOWNSIDE — TOP 5</b>",
        "━━━━━━━━━━━━━━━━━━",
    ])

    if bearish:
        for stock in bearish[:5]:
            sentiment = stock.get("sentiment", {})
            tech = stock.get("technical", {})

            lines.extend([
                (
                    f"• <b>{escape(stock['ticker'])}</b> "
                    f"₹{format_number(stock['cmp'])}"
                ),
                (
                    f"News score: "
                    f"{sentiment.get('score', 'N/A')} | "
                    f"5D: {format_number(tech.get('return_5d'))}%"
                ),
                (
                    f"Reason: "
                    f"{escape(stock.get('news_headline', 'N/A'))}"
                ),
                "",
            ])
    else:
        lines.append("No major bearish signals detected.")

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>📈 TECHNICAL SIGNALS — TOP 10</b>",
        "━━━━━━━━━━━━━━━━━━",
    ])

    if technical:
        for stock in technical[:10]:
            tech = stock["technical"]

            rsi = tech.get("rsi")
            rsi_text = (
                f"{rsi:.1f}"
                if rsi is not None
                else "N/A"
            )

            lines.append(
                f"• <b>{escape(stock['ticker'])}</b>: "
                f"{escape(tech.get('trend', 'N/A'))} | "
                f"RSI {rsi_text} | "
                f"MACD {format_number(tech.get('macd'))}"
            )
    else:
        lines.append("No notable technical signals.")

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>👀 WATCHLIST — APPROACHING BUY ZONE</b>",
        "━━━━━━━━━━━━━━━━━━",
    ])

    if watches:
        for stock in sorted(
            watches,
            key=lambda item: item.get("mos", -999),
            reverse=True,
        )[:10]:
            lines.append(
                f"• <b>{escape(stock['ticker'])}</b> "
                f"₹{format_number(stock['cmp'])} | "
                f"MoS {format_number(stock['mos'])}% | "
                f"Target ₹{format_number(stock['buy_high'])}"
            )
    else:
        lines.append("No additional watchlist candidates.")

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🎁 CORPORATE ACTIONS</b>",
        "━━━━━━━━━━━━━━━━━━",
        corporate_actions_report(actions),
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🌏 MARKET / CURRENCY / GOLD</b>",
        "━━━━━━━━━━━━━━━━━━",
        market_report(market),
        "",
        stock_summary_report(stocks),
        "",
        "━━━━━━━━━━━━━━━━━━",
        "<i>Free-data sources may be delayed or incomplete. "
        "Verify financials and corporate announcements before "
        "making investment decisions. Not investment advice.</i>",
    ])

    report = "\n".join(lines)

    return report, buys, bearish, technical, market



def corporate_actions(ticker_obj, now, info=None):
    from datetime import timezone

    info = info or {}
    actions = []

    timestamp = info.get("exDividendDate")

    if timestamp:
        try:
            from config import IST

            ex_date = datetime.fromtimestamp(
                timestamp,
                tz=timezone.utc,
            ).astimezone(IST).date()

            days = (ex_date - now.date()).days

            if -7 <= days <= 14:
                amount = info.get("dividendRate")
                amount_text = (
                    f"₹{float(amount):.2f}/share"
                    if amount is not None
                    else "Amount unavailable"
                )

                label = (
                    "Upcoming ex-dividend"
                    if days > 0
                    else "Ex-dividend TODAY"
                    if days == 0
                    else "Recent ex-dividend"
                )

                actions.append(
                    f"{label}: {ex_date:%d %b} "
                    f"({amount_text})"
                )

        except (TypeError, ValueError, OverflowError):
            pass

    try:
        splits = ticker_obj.splits

        if splits is not None and not splits.empty:
            split_date = splits.index[-1].date()
            days = (split_date - now.date()).days

            if 0 <= days <= 30:
                actions.append(
                    f"Recent split: "
                    f"{float(splits.iloc[-1]):g}x "
                    f"({split_date:%d %b})"
                )

    except Exception as exc:
        logger.warning("Split data unavailable: %s", exc)

    return actions

