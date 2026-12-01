import os
import html
import sqlite3
import requests
from datetime import datetime
from zoneinfo import ZoneInfo

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0

DATABASES = [
    {
        "label": "Single-Leg",
        "path": "single_leg_trades.db",
        "contract_col": "contract_symbol",
        "side_expr": "side || ' 1x '",
        "entry_col": "entry_price",
        "target_col": "target_price",
        "sl_col": "stop_loss",
        "exit_col": "exit_price",
    },
    {
        "label": "Naked/Spread",
        "path": "naked_options_trades.db",
        "contract_col": "structure_name",
        "side_expr": "'SELL 1x '",
        "entry_col": "credit_received",
        "target_col": "target_buyback",
        "sl_col": "stop_loss_price",
        "exit_col": "exit_buyback",
    },
    {
        "label": "SPX Multi-Leg",
        "path": "spx_trades.db",
        "contract_col": "structure_name",
        "side_expr": "''",
        "entry_col": "entry_price",
        "target_col": "target_price",
        "sl_col": "stop_loss",
        "exit_col": "exit_price",
    },
]

def esc(val) -> str:
    return html.escape(str(val), quote=False) if val is not None else ""

def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for chunk in [msg[i:i + 3900] for i in range(0, len(msg), 3900)]:
        resp = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=12,
        )
        resp.raise_for_status()

def build_and_send_summary():
    open_lines = []
    closed_rows = []
    total_realized_pnl = 0.0
    total_wins = 0
    total_closed = 0

    for db in DATABASES:
        if not os.path.exists(db["path"]):
            continue

        conn = sqlite3.connect(db["path"])
        conn.row_factory = sqlite3.Row
        c = conn.cursor()

        # Fetch OPEN (Bought / Active) trades
        opens = c.execute(
            f"""
            SELECT id, timestamp, {db['side_expr']} || {db['contract_col']} AS contract,
                   expiry_date, {db['entry_col']} AS entry, {db['target_col']} AS target,
                   {db['sl_col']} AS stop_loss
            FROM trades
            WHERE status = 'OPEN'
            ORDER BY id DESC
            """
        ).fetchall()

        for r in opens:
            open_lines.append(
                f"• <b>[{esc(db['label'])}]</b> {esc(r['contract'])}\n"
                f"  Entry: <b>${r['entry']:.2f}</b> | Target: ${r['target']:.2f} | "
                f"Stop: ${r['stop_loss']:.2f} | Exp: <code>{esc(r['expiry_date'])}</code>"
            )

        # Fetch CLOSED (Sold / Bought-Back) trades
        closed = c.execute(
            f"""
            SELECT id, exit_timestamp, {db['contract_col']} AS contract,
                   {db['entry_col']} AS entry, {db['exit_col']} AS exit_val,
                   pnl_usd, exit_reason
            FROM trades
            WHERE status = 'CLOSED'
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()

        stats = c.execute(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END), 0), COALESCE(SUM(pnl_usd), 0) FROM trades WHERE status = 'CLOSED'"
        ).fetchone()
        conn.close()

        total_closed += int(stats[0])
        total_wins += int(stats[1])
        total_realized_pnl += float(stats[2])

        for r in closed:
            pnl = float(r["pnl_usd"] or 0.0)
            entry = float(r["entry"] or 0.0)
            pnl_pct = (pnl / (entry * 100.0) * 100.0) if entry > 0 else 0.0
            icon = "✅" if pnl >= 0 else "❌"
            closed_rows.append((
                r["exit_timestamp"] or "",
                f"{icon} <b>[{esc(db['label'])}]</b> {esc(r['contract'])} — "
                f"<b>${pnl:+,.2f} ({pnl_pct:+.1f}%)</b> [{esc(r['exit_reason'])}]"
            ))

    closed_rows.sort(key=lambda x: x[0], reverse=True)
    win_rate = round((total_wins / total_closed) * 100.0, 1) if total_closed > 0 else 0.0
    now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M EST")

    msg = (
        f"📊 <b>[OPTIONS PORTFOLIO SUMMARY — BOUGHT &amp; SOLD]</b>\n"
        f"<b>As of:</b> {now_str}\n"
        f"<b>Combined Realized P&amp;L:</b> <b>${total_realized_pnl:+,.2f}</b> | "
        f"<b>Win Rate:</b> <b>{win_rate}%</b> ({total_wins}/{total_closed} closed)\n\n"
        f"🟢 <b>OPEN / BOUGHT POSITIONS ({len(open_lines)}):</b>\n"
        + ("\n".join(open_lines) if open_lines else "• No open positions currently held.")
        + "\n\n"
        f"🏁 <b>RECENTLY SOLD / CLOSED TRADES ({min(len(closed_rows), 8)}):</b>\n"
        + ("\n".join(line for _, line in closed_rows[:8]) if closed_rows else "• No closed trades recorded yet.")
    )

    print(msg)
    send_telegram(msg)

if __name__ == "__main__":
    build_and_send_summary()
