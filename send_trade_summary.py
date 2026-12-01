import os
import html
import json
import sqlite3
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from datetime import datetime
from zoneinfo import ZoneInfo

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
EST = ZoneInfo("America/New_York")
STARTING_CAPITAL = 5000.0
CONTRACT_MULTIPLIER = 100
RISK_FREE_RATE = 0.042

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

def resolve_row_price(row: pd.Series, fallback: float) -> float:
    bid = float(row["bid"]) if pd.notna(row.get("bid")) and float(row["bid"]) > 0 else 0.0
    ask = float(row["ask"]) if pd.notna(row.get("ask")) and float(row["ask"]) > 0 else 0.0
    last = float(row["lastPrice"]) if pd.notna(row.get("lastPrice")) and float(row["lastPrice"]) > 0 else 0.0
    if bid > 0.01 and ask > bid:
        return round((bid + ask) / 2.0, 2)
    if last > 0.01:
        return round(last, 2)
    return round(fallback, 2)

def bs_theoretical_price(spot: float, strike: float, dte: int, vix_val: float, is_call: bool) -> float:
    T = max(dte, 0.25) / 365.0
    sigma = max(vix_val / 100.0, 0.11)
    d1 = (np.log(spot / strike) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if is_call:
        val = spot * norm.cdf(d1) - strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)
    else:
        val = strike * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    return round(max(float(val), 0.05), 2)

def fetch_live_position_mark(db_label: str, row: sqlite3.Row, chain_cache: dict, spx_ctx: dict) -> tuple[float, float, float, bool]:
    """
    Returns (live_mark, unrealized_pnl_usd, unrealized_pnl_pct, is_credit).
    Works across Single-Leg, Naked/Spread, and SPX Multi-Leg schemas.
    """
    keys = set(row.keys())
    entry = float(row["entry"] or 0.0)
    contracts = int(row["contracts"] if "contracts" in keys and row["contracts"] else 1)

    if db_label == "Single-Leg":
        is_credit = (row["side"] == "SELL")
        ticker = row["ticker"]
        exp = row["expiry_date"]
        cache_key = (ticker, exp)
        if cache_key not in chain_cache:
            chain_cache[cache_key] = yf.Ticker(ticker).option_chain(exp)
        ch = chain_cache[cache_key]
        df = ch.calls if row["opt_type"] == "CALL" else ch.puts
        match = df[df["contractSymbol"] == row["contract_symbol"]]
        opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - float(row["strike"])).abs().idxmin()]
        live_mark = resolve_row_price(opt_row, entry)

    elif db_label == "Naked/Spread":
        is_credit = True
        ticker = row["ticker"]
        exp = row["expiry_date"]
        cache_key = (ticker, exp)
        if cache_key not in chain_cache:
            chain_cache[cache_key] = yf.Ticker(ticker).option_chain(exp)
        ch = chain_cache[cache_key]
        df = ch.puts if row["opt_type"] == "PUT" else ch.calls
        legs = json.loads(row["legs_json"]) if ("legs_json" in keys and row["legs_json"]) else []
        if not legs:
            legs = [{"side": "SELL", "strike": float(row["strike"]), "contractSymbol": "", "entry_mid": entry}]

        net_short = 0.0
        for leg in legs:
            match = df[df["contractSymbol"] == leg.get("contractSymbol", "")]
            opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - float(leg["strike"])).abs().idxmin()]
            px = resolve_row_price(opt_row, float(leg.get("entry_mid", entry)))
            net_short += px if leg["side"] == "SELL" else -px
        live_mark = round(max(net_short, 0.02), 2)

    else:  # SPX Multi-Leg
        is_credit = bool(row["is_credit"]) if "is_credit" in keys else False
        exp = row["expiry_date"]
        legs = json.loads(row["legs_json"]) if ("legs_json" in keys and row["legs_json"]) else []
        if legs and str(legs[0].get("contractSymbol", "")).startswith(("SPXW_CAL_", "SPXW_SYNTH_")):
            if "spot" not in spx_ctx:
                gspc = yf.Ticker("^GSPC").history(period="2d", interval="5m")
                vix = yf.Ticker("^VIX").history(period="2d", interval="15m")
                spx_ctx["spot"] = float(gspc["Close"].iloc[-1]) if not gspc.empty else 6000.0
                spx_ctx["vix"] = float(vix["Close"].iloc[-1]) if not vix.empty else 15.5
            dte = max((datetime.strptime(exp, "%Y-%m-%d").date() - datetime.now(EST).date()).days, 0)
            net_long = 0.0
            for leg in legs:
                px = bs_theoretical_price(spx_ctx["spot"], float(leg["strike"]), dte, spx_ctx["vix"], leg["opt_type"] == "CALL")
                net_long += px if leg["side"] == "BUY" else -px
            live_mark = round(max(-net_long if is_credit else net_long, 0.05), 2)
        else:
            cache_key = ("^SPX", exp)
            if cache_key not in chain_cache:
                chain_cache[cache_key] = yf.Ticker("^SPX").option_chain(exp)
            ch = chain_cache[cache_key]
            net_long = 0.0
            for leg in legs:
                df = ch.calls if leg["opt_type"] == "CALL" else ch.puts
                match = df[df["contractSymbol"] == leg.get("contractSymbol", "")]
                opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - float(leg["strike"])).abs().idxmin()]
                px = resolve_row_price(opt_row, float(leg.get("entry_mid", entry)))
                net_long += px if leg["side"] == "BUY" else -px
            live_mark = round(max(-net_long if is_credit else net_long, 0.05), 2)

    if is_credit:
        unreal_usd = (entry - live_mark) * contracts * CONTRACT_MULTIPLIER
        unreal_pct = ((entry - live_mark) / entry) * 100.0 if entry > 0 else 0.0
    else:
        unreal_usd = (live_mark - entry) * contracts * CONTRACT_MULTIPLIER
        unreal_pct = ((live_mark - entry) / entry) * 100.0 if entry > 0 else 0.0

    return live_mark, round(unreal_usd, 2), round(unreal_pct, 1), is_credit

def build_and_send_summary():
    open_lines = []
    closed_rows = []
    total_realized_pnl = 0.0
    total_unrealized_pnl = 0.0
    total_wins = 0
    total_closed = 0
    chain_cache = {}
    spx_ctx = {}

    for db in DATABASES:
        if not os.path.exists(db["path"]):
            continue

        conn = sqlite3.connect(db["path"])
        conn.row_factory = sqlite3.Row
        c = conn.cursor()

        opens = c.execute(
            f"""
            SELECT *, {db['side_expr']} || {db['contract_col']} AS contract,
                   {db['entry_col']} AS entry, {db['target_col']} AS target,
                   {db['sl_col']} AS stop_loss
            FROM trades
            WHERE status = 'OPEN'
            ORDER BY id DESC
            """
        ).fetchall()

        for r in opens:
            try:
                live_mark, unreal_usd, unreal_pct, _ = fetch_live_position_mark(db["label"], r, chain_cache, spx_ctx)
                total_unrealized_pnl += unreal_usd
                pnl_icon = "🟢" if unreal_usd >= 0 else "🔴"
                mark_str = f"Live: <b>${live_mark:.2f}</b> | Unrealized: {pnl_icon} <b>${unreal_usd:+,.2f} ({unreal_pct:+.1f}%)</b>"
            except Exception as e:
                mark_str = f"Live Quote: <i>Unavailable ({esc(str(e)[:40])})</i>"

            open_lines.append(
                f"• <b>[{esc(db['label'])}]</b> {esc(r['contract'])}\n"
                f"  Entry: ${r['entry']:.2f} | {mark_str}\n"
                f"  Target: ${r['target']:.2f} | Stop: ${r['stop_loss']:.2f} | Exp: <code>{esc(r['expiry_date'])}</code>"
            )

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
    net_equity = round(STARTING_CAPITAL + total_realized_pnl + total_unrealized_pnl, 2)
    now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M EST")

    msg = (
        f"📊 <b>[LIVE OPTIONS PORTFOLIO — BOUGHT &amp; SOLD]</b>\n"
        f"<b>As of:</b> {now_str}\n"
        f"<b>Net Equity ($5k Start):</b> <b>${net_equity:,.2f}</b>\n"
        f"<b>Unrealized P&amp;L:</b> <b>${total_unrealized_pnl:+,.2f}</b> | "
        f"<b>Realized P&amp;L:</b> <b>${total_realized_pnl:+,.2f}</b> ({win_rate}% Win Rate, {total_wins}/{total_closed})\n\n"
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
