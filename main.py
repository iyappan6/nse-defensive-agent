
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
    build_stock_report,
)

from storage import (
    load_memory,
    save_memory,
    should_send_event,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def get_session(now):
    trigger = os.getenv(
        "GITHUB_EVENT_SCHEDULE",
        "",
    )

    return SCHEDULE_LABELS.get(
        trigger,
        f"Manual Scan ({now:%I:%M %p IST})",
    )


def scan_watchlist(now, memory):
    """Scan the complete original 41-stock watchlist."""

    stocks = []
    actions = []
    failures = []

    for symbol, theme in NSE_TICKERS.items():

        try:
            logger.info("Scanning %s", symbol)

            snapshot = get_company_snapshot(symbol)

            if snapshot is None:
                logger.warning(
                    "No usable market data for %s",
                    symbol,
                )
                failures.append(symbol)
                continue

            result = analyze_stock(
                snapshot,
                theme,
            )

            if not result:
                failures.append(symbol)
                continue

            stocks.append(result)

            # Corporate events are obtained from the
            # existing snapshot's Yahoo ticker and info.
            ticker_obj = snapshot.get("ticker")
            info = snapshot.get("info", {})

            if ticker_obj is not None:
                from notifications import corporate_actions_report
                from notifications import corporate_actions

                events = corporate_actions(
                    ticker_obj,
                    now,
                    info,
                )

                for event in events:
                    event_key = (
                        f"{symbol}:{event}"
                    )

                    if should_send_event(
                        memory,
                        event_key,
                        event,
                    ):
                        actions.append(
                            (symbol.replace(".NS", ""), [event])
                        )

        except Exception:
            logger.exception(
                "Failed to process %s",
                symbol,
            )
            failures.append(symbol)

    return stocks, actions, failures


def filter_report_sections(
    stocks,
    actions,
):
    """Respect configured alert categories."""

    if not ALERTS.get("buy_zone", True):
        for stock in stocks:
            stock["buy_candidate"] = False

    if not ALERTS.get("bearish", True):
        for stock in stocks:
            stock["going_down"] = False

    if not ALERTS.get("technical", True):
        for stock in stocks:
            stock["technical"] = {
                "available": False,
                "trend": "N/A",
            }

    if not ALERTS.get("corporate_actions", True):
        actions.clear()


def add_data_quality_footer(
    report,
    stocks,
    failures,
):
    """Disclose incomplete watchlist coverage."""

    scanned = len(stocks)
    failed = len(failures)

    quality = (
        "\n\n<b>🔎 DATA QUALITY</b>\n"
        f"Successfully evaluated: {scanned}/41\n"
        f"Unavailable/failed: {failed}/41"
    )

    if failures:
        failed_names = ", ".join(
            item.replace(".NS", "")
            for item in failures[:15]
        )

        quality += (
            f"\nUnavailable: {failed_names}"
        )

        if len(failures) > 15:
            quality += (
                f" and {len(failures) - 15} more"
            )

    return report + quality


def run_scan():

    now = datetime.now(IST)
    today = now.strftime("%Y-%m-%d")

    session = get_session(now)

    memory = load_memory()

    logger.info(
        "Starting %s. Watchlist size: %d",
        session,
        len(NSE_TICKERS),
    )

    # 1. Scan all instruments.
    stocks, actions, failures = scan_watchlist(
        now,
        memory,
    )

    if not stocks:
        logger.error(
            "No stock data available. "
            "Skipping normal investment report."
        )

        failure_message = (
            "<b>⚠️ NSE INVESTMENT AGENT</b>\n\n"
            f"Session: {session}\n"
            "No usable stock data was retrieved.\n"
            f"Failed instruments: {len(failures)}"
        )

        send_telegram_alert(failure_message)

        save_memory(memory)
        return

    # 2. Respect alert settings.
    filter_report_sections(
        stocks,
        actions,
    )

    # 3. Get market, currency and gold data.
    market = fetch_market_data()

    # 4. Generate ONE comprehensive report.
    report, buys, bearish, technical, market = (
        build_stock_report(
            stocks,
            market,
            now,
            session,
            actions,
        )
    )

    # 5. Add data coverage and freshness information.
    report = add_data_quality_footer(
        report,
        stocks,
        failures,
    )

    # 6. Deliver only one or two Telegram messages.
    delivered = send_telegram_alert(report)

    if not delivered:
        logger.error(
            "Consolidated report delivery failed."
        )

    # 7. Save persistent scan information.
    memory["scan_summary"] = {
        "date": today,
        "session": session,
        "total_watchlist": len(NSE_TICKERS),
        "successfully_scanned": len(stocks),
        "failed": len(failures),
        "buy_candidates": len(buys),
        "bearish_candidates": len(bearish),
        "technical_signals": len(technical),
        "telegram_delivered": delivered,
    }

    # 8. Save memory.
    save_memory(memory)

    logger.info(
        "Scan completed. "
        "Scanned=%d Buy=%d Bearish=%d Technical=%d "
        "Delivered=%s",
        len(stocks),
        len(buys),
        len(bearish),
        len(technical),
        delivered,
    )


if __name__ == "__main__":
    run_scan()
