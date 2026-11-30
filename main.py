
import logging
import os
from datetime import datetime

from config import (
    IST,
    NSE_TICKERS,
    SCHEDULE_LABELS,
    ALERTS,
)

from market_data import (
    get_company_snapshot,
    fetch_market_data,
)

from analysis import analyze_stock

from notifications import (
    send_telegram_alert,
    corporate_actions,
    market_report,
    build_stock_report,
    build_corporate_report,
)

from storage import (
    load_memory,
    save_memory,
    should_send_transition,
    should_send_daily,
    should_send_event,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def run_scan():
    now = datetime.now(IST)

    trigger = os.getenv("GITHUB_EVENT_SCHEDULE", "")

    session = SCHEDULE_LABELS.get(
        trigger,
        f"Manual Scan ({now:%I:%M %p IST})",
    )

    today = now.strftime("%Y-%m-%d")

    memory = load_memory()

    stocks = []
    actions = []

    logger.info(
        "Starting %s across %d instruments",
        session,
        len(NSE_TICKERS),
    )

    for symbol, theme in NSE_TICKERS.items():
        try:
            logger.info("Scanning %s", symbol)

            snapshot = get_company_snapshot(symbol)

            if snapshot is None:
                logger.warning("No usable price history for %s", symbol)
                continue

            result = analyze_stock(snapshot, theme)

            stocks.append(result)

            events = corporate_actions(
                snapshot["ticker"],
                now,
            )

            for event in events:
                key = f"{result['ticker']}:{event}"

                if should_send_event(
                    memory,
                    key,
                    event,
                ):
                    actions.append(
                        (result["ticker"], [event])
                    )

        except Exception:
            logger.exception("Failed to scan %s", symbol)

    if not stocks:
        logger.error("No stocks were successfully evaluated.")
        save_memory(memory)
        return

    market = fetch_market_data()

    report, buys, bearish, technical, market = build_stock_report(
        stocks,
        market,
        now,
        session,
    )

    # Buy-zone alerts: only on entry into the buy state.
    if ALERTS["buy_zone"]:
        for stock in buys:
            key = stock["ticker"]

            if should_send_transition(
                memory,
                f"buy:{key}",
                "BUY_ZONE",
            ):
                message = (
                    f"<b>🟢 NEW VALUE CANDIDATE</b>\n\n"
                    f"<b>{stock['ticker']}</b>\n"
                    f"Price: ₹{stock['cmp']:,.2f}\n"
                    f"Margin of Safety: {stock['mos']:.1f}%\n"
                    f"Reference valuation: ₹{stock['graham']:,.2f}\n"
                    f"Risk score: {stock['risk_score']}/100\n\n"
                    "<i>Screening candidate, not an execution instruction.</i>"
                )

                send_telegram_alert(message)

    # Clear buy state when the stock leaves its buy zone.
    for stock in stocks:
        if not stock["buy_candidate"]:
            memory["previous_status"].pop(
                f"buy:{stock['ticker']}",
                None,
            )

    # Bearish alerts: one notification per stock per day.
    if ALERTS["bearish"]:
        for stock in bearish:
            if should_send_daily(
                memory,
                "last_bearish_alert",
                stock["ticker"],
                today,
            ):
                message = (
                    f"<b>🔴 BEARISH ALERT: "
                    f"{stock['ticker']}</b>\n\n"
                    f"Price: ₹{stock['cmp']:,.2f}\n"
                    f"News score: {stock['sentiment']['score']:+d}\n"
                    f"Trend: {stock['technical'].get('trend', 'N/A')}\n"
                    f"Headline: {stock['news_headline']}"
                )

                send_telegram_alert(message)

    # Technical alerts: send only when the signal changes.
    if ALERTS["technical"]:
        for stock in technical:
            t = stock["technical"]

            status = t["trend"]

            if t.get("rsi") is not None:
                if t["rsi"] < 30:
                    status += "_OVERSOLD"
                elif t["rsi"] > 70:
                    status += "_OVERBOUGHT"

            if should_send_transition(
                memory,
                f"technical:{stock['ticker']}",
                status,
            ):
                message = (
                    f"<b>📈 TECHNICAL SIGNAL</b>\n\n"
                    f"<b>{stock['ticker']}</b>\n"
                    f"Trend: {status}\n"
                    f"Price: ₹{stock['cmp']:,.2f}\n"
                    f"RSI: {t.get('rsi', 'N/A')}\n"
                    f"MACD: {t['macd']:.3f}\n"
                    f"MACD Signal: {t['macd_signal']:.3f}"
                )

                send_telegram_alert(message)

    # Corporate actions.
    if ALERTS["corporate_actions"] and actions:
        send_telegram_alert(
            build_corporate_report(actions)
        )

    # Main market and stock briefing.
    send_telegram_alert(report)

    if ALERTS["market_overview"]:
        send_telegram_alert(market_report(market))

    if ALERTS["currency_gold"]:
        currency = market.get("USD/INR", {})
        gold = market.get("Gold Futures", {})

        lines = [
            "<b>💱 CURRENCY & GOLD MONITOR</b>",
            "",
        ]

        for name, data in [
            ("USD/INR", currency),
            ("Gold Futures", gold),
        ]:
            if data.get("available"):
                lines.append(
                    f"• <b>{name}</b>: "
                    f"{data['price']:,.2f} "
                    f"({data['change_pct']:+.2f}%)"
                )
            else:
                lines.append(
                    f"• <b>{name}</b>: Unavailable"
                )

        send_telegram_alert("\n".join(lines))

    # Track overall status for the next run.
    memory["scan_summary"] = {
        "date": today,
        "session": session,
        "scanned": len(stocks),
        "buy_candidates": len(buys),
        "bearish": len(bearish),
    }

    save_memory(memory)

    logger.info(
        "Scan complete: %d stocks, %d candidates, %d bearish",
        len(stocks),
        len(buys),
        len(bearish),
    )


if __name__ == "__main__":
    run_scan()
