import os
import html
import json
import sqlite3
from pathlib import Path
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

BASE_DIR = Path(__file__).resolve().parent

DATABASES = [
    {"label": "Multi-Leg", "path": str(BASE_DIR / "multileg_trades.db")},
    {"label": "Paper Trades", "path": str(BASE_DIR / "paper_trades.db")},
    {"label": "Single-Leg", "path": str(BASE_DIR / "single_leg_trades.db")},
    {"label": "SPX Multi-Leg", "path": str(BASE_DIR / "spx_trades.db")},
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


def get_table_columns(conn: sqlite3.Connection, table: str = "trades") -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r[1] for r in rows}


def pick_first(row: sqlite3.Row, candidates: list[str], default=None):
    keys = set(row.keys())
    for col in candidates:
        if col in keys and row[col] is not None:
            return row[col]
    return default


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


def format_contract_label(row: sqlite3.Row) -> str:
    name = pick_first(row, ["structure_name", "contract_symbol", "symbol"])
    if name:
        side = pick_first(row, ["side"], "")
        prefix = f"{side} 1x " if side and not str(name).startswith(("BUY", "SELL", "SPX")) else ""
        return f"{prefix}{name}"
    ticker = pick_first(row, ["ticker"], "OPT")
    strike = pick_first(row, ["strike"], 0)
    opt_type = pick_first(row, ["opt_type", "option_type"], "")
    exp = pick_first(row, ["expiry_date", "expiration"], "")
    return f"{ticker} {exp} ${strike} {opt_type}".strip()


def fetch_live_position_mark(db_label: str, row: sqlite3.Row, chain_cache: dict, spx_ctx: dict) -> tuple[float, float, float]:
    """Returns (live_mark, unrealized_pnl_usd, unrealized_pnl_pct) for any schema variant."""
    entry = float(pick_first(row, ["entry_price", "credit_received", "fill_price"], 0.0))
    contracts = int(pick_first(row, ["contracts", "qty"], 1) or 1)
    exp = str(pick_first(row, ["expiry_date", "expiration"], ""))
    ticker = str(pick_first(row, ["ticker"], "SPX" if db_label == "SPX Multi-Leg" else ""))
    opt_type = str(pick_first(row, ["opt_type", "option_type"], "CALL")).upper()
    side = str(pick_first(row, ["side"], "SELL" if db_label in ("Multi-Leg", "Paper Trades") and pick_first(row, ["is_credit"], 0) else "BUY")).upper()
    is_credit = bool(pick_first(row, ["is_credit"], side == "SELL"))
    legs_raw = pick_first(row, ["legs_json"], None)

    if legs_raw:
        legs = json.loads(legs_raw)
        if db_label == "SPX Multi-Leg" and str(legs[0].get("contractSymbol", "")).startswith(("SPXW_CAL_", "SPXW_SYNTH_")):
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
            chain_sym = "^SPX" if db_label == "SPX Multi-Leg" else ticker
            cache_key = (chain_sym, exp)
            if cache_key not in chain_cache:
                chain_cache[cache_key] = yf.Ticker(chain_sym).option_chain(exp)
            ch = chain_cache[cache_key]
            net_long = 0.0
            for leg in legs:
                df = ch.calls if leg["opt_type"] == "CALL" else ch.puts
                match = df[df["contractSymbol"] == leg.get("contractSymbol", "")]
                opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - float(leg["strike"])).abs().idxmin()]
                px = resolve_row_price(opt_row, float(leg.get("entry_mid", entry)))
                net_long += px if leg["side"] == "BUY" else -px
            live_mark = round(max(-net_long if is_credit else net_long, 0.05), 2)
    else:
        cache_key = (ticker, exp)
        if cache_key not in chain_cache:
            chain_cache[cache_key] = yf.Ticker(ticker).option_chain(exp)
        ch = chain_cache[cache_key]
        df = ch.calls if opt_type == "CALL" else ch.puts
        sym = str(pick_first(row, ["contract_symbol", "symbol"], ""))
        match = df[df["contractSymbol"] == sym] if sym else pd.DataFrame()
        strike = float(pick_first(row, ["strike"], 0.0))
        opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - strike).abs().idxmin()]
        live_mark = resolve_row_price(opt_row, entry)

    if is_credit:
        unreal_usd = (entry - live_mark) * contracts * CONTRACT_MULTIPLIER
        unreal_pct = ((entry - live_mark) / entry) * 100.0 if entry > 0 else 0.0
    else:
        unreal_usd = (live_mark - entry) * contracts * CONTRACT_MULTIPLIER
        unreal_pct = ((live_mark - entry) / entry) * 100.0 if entry > 0 else 0.0

    return live_mark, round(unreal_usd, 2), round(unreal_pct, 1)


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
        db_path = db["path"]
        if not os.path.exists(db_path):
            print(f"[DB Skip] Missing: {db_path}")
            continue

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cols = get_table_columns(conn, "trades")
        if not cols or "status" not in cols:
            conn.close()
            continue

        pnl_col = "pnl_usd" if "pnl_usd" in cols else ("pnl" if "pnl" in cols else None)

        opens = conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC").fetchall()
        for r in opens:
            contract = format_contract_label(r)
            entry = float(pick_first(r, ["entry_price", "credit_received", "fill_price"], 0.0))
            target = float(pick_first(r, ["target_price", "target_buyback"], 0.0))
            stop_loss = float(pick_first(r, ["stop_loss", "stop_loss_price"], 0.0))
            exp = str(pick_first(r, ["expiry_date", "expiration"], "N/A"))

            try:
                live_mark, unreal_usd, unreal_pct = fetch_live_position_mark(db["label"], r, chain_cache, spx_ctx)
                total_unrealized_pnl += unreal_usd
                pnl_icon = "🟢" if unreal_usd >= 0 else "🔴"
                mark_str = f"Live: <b>${live_mark:.2f}</b> | Unrealized: {pnl_icon} <b>${unreal_usd:+,.2f} ({unreal_pct:+.1f}%)</b>"
            except Exception as e:
                mark_str = f"Live Quote: <i>Unavailable ({esc(str(e)[:40])})</i>"

            open_lines.append(
                f"• <b>[{esc(db['label'])}]</b> {esc(contract)}\n"
                f"  Entry: ${entry:.2f} | {mark_str}\n"
                f"  Target: ${target:.2f} | Stop: ${stop_loss:.2f} | Exp: <code>{esc(exp)}</code>"
            )

        closed = conn.execute("SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY id DESC LIMIT 10").fetchall()
        if pnl_col:
            stats = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(CASE WHEN {pnl_col} > 0 THEN 1 ELSE 0 END), 0), COALESCE(SUM({pnl_col}), 0) FROM trades WHERE status = 'CLOSED'"
            ).fetchone()
            total_closed += int(stats[0])
            total_wins += int(stats[1])
            total_realized_pnl += float(stats[2])
        else:
            total_closed += len(closed)
        conn.close()

        for r in closed:
            contract = format_contract_label(r)
            pnl = float(pick_first(r, ["pnl_usd", "pnl"], 0.0))
            entry = float(pick_first(r, ["entry_price", "credit_received", "fill_price"], 0.0))
            reason = str(pick_first(r, ["exit_reason"], "CLOSED"))
            exit_ts = str(pick_first(r, ["exit_timestamp", "timestamp"], ""))
            pnl_pct = (pnl / (entry * 100.0) * 100.0) if entry > 0 else 0.0
            icon = "✅" if pnl >= 0 else "❌"
            closed_rows.append((
                exit_ts,
                f"{icon} <b>[{esc(db['label'])}]</b> {esc(contract)} — "
                f"<b>${pnl:+,.2f} ({pnl_pct:+.1f}%)</b> [{esc(reason)}]"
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
