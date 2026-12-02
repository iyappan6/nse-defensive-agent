import os
import html
import json
import argparse
import sqlite3
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from datetime import datetime, time as dt_time
from zoneinfo import ZoneInfo

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

IST = ZoneInfo("Asia/Kolkata")
EST = ZoneInfo("America/New_York")

INDIA_SESSION_START_IST = dt_time(9, 0)
INDIA_SUMMARY_CUTOFF_IST = dt_time(15, 30)

STARTING_CAPITAL_USD = 5000.0
STARTING_CAPITAL_INR = 100000.0
CONTRACT_MULTIPLIER = 100
INR_LOT_SIZE = 65
RISK_FREE_RATE = 0.042

BASE_DIR = Path(__file__).resolve().parent

DATABASES = [
    {"label": "Intraday Stocks", "table": "stock_trades", "market": "INDIA", "currency": "INR", "path": str(BASE_DIR / "intraday_stock_trades.db")},
    {"label": "Nifty Multi-Leg", "table": "trades", "market": "INDIA", "currency": "INR", "path": str(BASE_DIR / "multileg_trades.db")},
    {"label": "Paper Trades", "table": "trades", "market": "AUTO", "currency": "AUTO", "path": str(BASE_DIR / "paper_trades.db")},
    {"label": "Single-Leg", "table": "trades", "market": "US", "currency": "USD", "path": str(BASE_DIR / "single_leg_trades.db")},
    {"label": "SPX Multi-Leg", "table": "trades", "market": "US", "currency": "USD", "path": str(BASE_DIR / "spx_trades.db")},
]


def esc(val) -> str:
    return html.escape(str(val), quote=False) if val is not None else ""


def curr_sym(currency: str) -> str:
    return "₹" if currency == "INR" else "$"


def detect_active_session(requested: str = "auto") -> str:
    """Returns 'INDIA' during NSE/Nifty window (09:00-15:30 IST) and 'US' otherwise."""
    req = (requested or "auto").strip().upper()
    if req in ("INDIA", "NSE", "NIFTY", "INR"):
        return "INDIA"
    if req in ("US", "USA", "SPX", "USD"):
        return "US"
    if req == "ALL":
        return "ALL"

    now_ist = datetime.now(IST)
    if now_ist.weekday() < 5 and INDIA_SESSION_START_IST <= now_ist.time() <= INDIA_SUMMARY_CUTOFF_IST:
        return "INDIA"
    return "US"


def classify_row_market(db_cfg: dict, row: sqlite3.Row) -> tuple[str, str]:
    """Resolves (market, currency) per row so mixed paper_trades.db rows never cross-contaminate."""
    if db_cfg["market"] != "AUTO":
        return db_cfg["market"], db_cfg["currency"]

    blob = " ".join(
        str(row[k]) for k in row.keys()
        if k in {"ticker", "symbol", "structure_name", "contract_symbol", "currency"} and row[k] is not None
    ).upper()
    if "NIFTY" in blob or ".NS" in blob or "INR" in blob or "NSEI" in blob:
        return "INDIA", "INR"
    return "US", "USD"


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing; printing locally:\n" + msg, flush=True)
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
        if col in keys and row[col] is not None and str(row[col]).strip() != "":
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
    T = max(float(dte), 0.25) / 365.0
    sigma = max(float(vix_val) / 100.0, 0.11)
    s_val = max(float(spot), 1.0)
    k_val = max(float(strike), 1.0)
    d1 = (np.log(s_val / k_val) + (RISK_FREE_RATE + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if is_call:
        val = s_val * norm.cdf(d1) - k_val * np.exp(-RISK_FREE_RATE * T) * norm.cdf(d2)
    else:
        val = k_val * np.exp(-RISK_FREE_RATE * T) * norm.cdf(-d2) - s_val * norm.cdf(-d1)
    return round(max(float(val), 0.05), 2)


def get_latest_close(symbol: str, market_cache: dict) -> float | None:
    if symbol not in market_cache:
        hist = yf.Ticker(symbol).history(period="2d", interval="5m")
        closes = hist["Close"].dropna() if (hist is not None and not hist.empty and "Close" in hist) else pd.Series(dtype=float)
        market_cache[symbol] = float(closes.iloc[-1]) if not closes.empty else None
    return market_cache[symbol]


def infer_ticker(db_label: str, currency: str, row: sqlite3.Row) -> str:
    raw = str(pick_first(row, ["ticker", "symbol"], "") or "").strip().upper()
    if db_label == "Intraday Stocks":
        return raw if raw else "RELIANCE.NS"
    if currency == "INR" and (not raw or raw.startswith(("NIFTY_", "BULL_CALL_", "BEAR_PUT_", "STRANGLE_", "IC_", "IBF_"))):
        return "^NSEI"
    if raw and not raw.startswith(("NIFTY_", "BULL_CALL_", "BEAR_PUT_", "STRANGLE_", "IC_", "IBF_")):
        return raw
    if db_label == "SPX Multi-Leg":
        return "^SPX"
    return "SPY"


def get_spot_and_vix(underlying: str, currency: str, spx_ctx: dict) -> tuple[float, float]:
    key = f"spot_{underlying}"
    if key not in spx_ctx:
        live = get_latest_close(underlying, spx_ctx)
        default_spot = 25850.0 if currency == "INR" else (6000.0 if underlying in ("^SPX", "^GSPC") else 200.0)
        spx_ctx[key] = float(live) if live is not None else default_spot

    vix_key = f"vix_{currency}"
    if vix_key not in spx_ctx:
        vix_sym = "^INDIAVIX" if currency == "INR" else "^VIX"
        vhist = yf.Ticker(vix_sym).history(period="2d", interval="15m")
        vcloses = vhist["Close"].dropna() if (vhist is not None and not vhist.empty and "Close" in vhist) else pd.Series(dtype=float)
        spx_ctx[vix_key] = float(vcloses.iloc[-1]) if not vcloses.empty else 15.0
    return spx_ctx[key], spx_ctx[vix_key]


def parse_dte(exp: str) -> int:
    if not exp:
        return 2
    for fmt in ("%Y-%m-%d", "%d%b%y", "%y%m%d"):
        try:
            dt = datetime.strptime(exp.strip(), fmt).date()
            return max((dt - datetime.now(EST).date()).days, 0)
        except ValueError:
            continue
    return 2


def format_contract_label(db_label: str, currency: str, row: sqlite3.Row) -> str:
    cs = curr_sym(currency)
    if db_label == "Intraday Stocks":
        sym = str(pick_first(row, ["symbol"], "STOCK"))
        side = str(pick_first(row, ["side"], "BUY"))
        qty = int(pick_first(row, ["qty"], 1) or 1)
        pat = str(pick_first(row, ["chart_pattern"], "") or "")
        pat_tag = f" [{pat}]" if pat and pat != "NONE" else ""
        return f"{side} {qty}x {sym}{pat_tag}"

    name = pick_first(row, ["structure_name", "contract_symbol", "symbol"])
    if name:
        side = pick_first(row, ["side"], "")
        prefix = f"{side} 1x " if side and not str(name).startswith(("BUY", "SELL", "SPX", "NIFTY")) else ""
        return f"{prefix}{name}"
    ticker = pick_first(row, ["ticker"], "OPT")
    strike = pick_first(row, ["strike"], 0)
    opt_type = pick_first(row, ["opt_type", "option_type"], "")
    exp = pick_first(row, ["expiry_date", "expiration"], "")
    return f"{ticker} {exp} {cs}{strike} {opt_type}".strip()


def fetch_live_position_mark(db_label: str, currency: str, row: sqlite3.Row, chain_cache: dict, spx_ctx: dict) -> tuple[float, float, float]:
    entry = float(pick_first(row, ["entry_price", "credit_received", "fill_price"], 0.0) or 0.0)

    if db_label == "Intraday Stocks":
        sym = infer_ticker(db_label, currency, row)
        qty = int(pick_first(row, ["qty"], 1) or 1)
        side = str(pick_first(row, ["side"], "BUY") or "BUY").upper()
        spot = get_latest_close(sym, spx_ctx)
        live_mark = round(float(spot), 2) if spot is not None else round(max(entry, 0.05), 2)
        if side == "SHORT":
            unreal = (entry - live_mark) * qty
            unreal_pct = ((entry - live_mark) / entry) * 100.0 if entry > 0 else 0.0
        else:
            unreal = (live_mark - entry) * qty
            unreal_pct = ((live_mark - entry) / entry) * 100.0 if entry > 0 else 0.0
        return live_mark, round(unreal, 2), round(unreal_pct, 1)

    multiplier = INR_LOT_SIZE if currency == "INR" else CONTRACT_MULTIPLIER
    contracts = int(pick_first(row, ["contracts", "qty"], 1) or 1)
    exp = str(pick_first(row, ["expiry_date", "expiration"], "") or "").strip()
    ticker = infer_ticker(db_label, currency, row)
    opt_type = str(pick_first(row, ["opt_type", "option_type"], "CALL") or "CALL").upper()
    is_call = opt_type in ("CE", "CALL")
    side = str(pick_first(row, ["side"], "SELL" if pick_first(row, ["is_credit"], 0) else "BUY") or "BUY").upper()
    is_credit = bool(pick_first(row, ["is_credit"], side == "SELL"))
    legs_raw = pick_first(row, ["legs_json"], None)
    dte = parse_dte(exp)

    if legs_raw:
        legs = json.loads(legs_raw)
        chain_sym = "^SPX" if db_label == "SPX Multi-Leg" else ticker
        ch = None
        if exp and not chain_sym.startswith("^"):
            cache_key = (chain_sym, exp)
            if cache_key not in chain_cache:
                try:
                    chain_cache[cache_key] = yf.Ticker(chain_sym).option_chain(exp)
                except Exception:
                    chain_cache[cache_key] = None
            ch = chain_cache[cache_key]

        net_long = 0.0
        for leg in legs:
            leg_call = str(leg.get("opt_type", "CALL")).upper() in ("CE", "CALL")
            strike = float(leg.get("strike", 0.0) or 0.0)
            fallback_px = float(leg.get("entry_mid", entry if entry > 0 else 1.0))
            px = None

            if ch is not None:
                df = ch.calls if leg_call else ch.puts
                if df is not None and not df.empty:
                    match = df[df["contractSymbol"] == leg.get("contractSymbol", "")]
                    opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - strike).abs().idxmin()]
                    px = resolve_row_price(opt_row, fallback_px)

            if px is None and strike > 0:
                spot, vix = get_spot_and_vix(
                    chain_sym if chain_sym.startswith("^") else ("^GSPC" if db_label == "SPX Multi-Leg" else chain_sym),
                    currency,
                    spx_ctx,
                )
                px = bs_theoretical_price(spot, strike, dte, vix, leg_call)

            if px is None:
                px = fallback_px

            net_long += px if str(leg.get("side", "BUY")).upper() == "BUY" else -px

        live_mark = round(max(-net_long if is_credit else net_long, 0.05), 2)
    else:
        ch = None
        if exp and not ticker.startswith("^"):
            cache_key = (ticker, exp)
            if cache_key not in chain_cache:
                try:
                    chain_cache[cache_key] = yf.Ticker(ticker).option_chain(exp)
                except Exception:
                    chain_cache[cache_key] = None
            ch = chain_cache[cache_key]

        strike = float(pick_first(row, ["strike"], 0.0) or 0.0)
        sym = str(pick_first(row, ["contract_symbol", "symbol"], "") or "")
        live_mark = None

        if ch is not None:
            df = ch.calls if is_call else ch.puts
            if df is not None and not df.empty:
                match = df[df["contractSymbol"] == sym] if sym else pd.DataFrame()
                opt_row = match.iloc[0] if not match.empty else df.loc[(df["strike"] - strike).abs().idxmin()]
                live_mark = resolve_row_price(opt_row, entry if entry > 0 else 1.0)

        if live_mark is None and strike > 0:
            spot, vix = get_spot_and_vix(ticker, currency, spx_ctx)
            live_mark = bs_theoretical_price(spot, strike, dte, vix, is_call)

        if live_mark is None:
            live_mark = round(max(entry, 0.05), 2)

    if is_credit:
        unreal_val = (entry - live_mark) * contracts * multiplier
        unreal_pct = ((entry - live_mark) / entry) * 100.0 if entry > 0 else 0.0
    else:
        unreal_val = (live_mark - entry) * contracts * multiplier
        unreal_pct = ((live_mark - entry) / entry) * 100.0 if entry > 0 else 0.0

    return live_mark, round(unreal_val, 2), round(unreal_pct, 1)


def render_market_block(market: str, currency: str, open_lines: list[str], closed_rows: list[tuple[str, str]], stats: dict) -> str:
    cs = curr_sym(currency)
    start_cap = STARTING_CAPITAL_INR if currency == "INR" else STARTING_CAPITAL
    closed_cnt = stats["closed"]
    wins_cnt = stats["wins"]
    win_rate = round((wins_cnt / closed_cnt) * 100.0, 1) if closed_cnt > 0 else 0.0
    net_equity = round(start_cap + stats["realized"] + stats["unrealized"], 2)

    if market == "INDIA":
        now_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
        header = "🇮🇳 <b>[NSE / NIFTY &amp; STOCKS DAILY SUMMARY — INR]</b>"
        cap_label = "₹100k Start"
    else:
        now_str = datetime.now(EST).strftime("%Y-%m-%d %H:%M EST")
        header = "🇺🇸 <b>[US OPTIONS &amp; SPX DAILY SUMMARY — USD]</b>"
        cap_label = "$5k Start"

    closed_rows.sort(key=lambda x: x[0], reverse=True)
    return (
        f"{header}\n"
        f"<b>As of:</b> {now_str}\n"
        f"<b>Net Equity ({cap_label}):</b> <b>{cs}{net_equity:,.2f}</b>\n"
        f"<b>Unrealized P&amp;L:</b> <b>{cs}{stats['unrealized']:+,.2f}</b> | "
        f"<b>Realized P&amp;L:</b> <b>{cs}{stats['realized']:+,.2f}</b> ({win_rate}% Win Rate, {wins_cnt}/{closed_cnt})\n\n"
        f"🟢 <b>OPEN POSITIONS ({len(open_lines)}):</b>\n"
        + ("\n".join(open_lines) if open_lines else "• No open positions currently held.")
        + "\n\n"
        f"🏁 <b>RECENTLY CLOSED TRADES ({min(len(closed_rows), 8)}):</b>\n"
        + ("\n".join(line for _, line in closed_rows[:8]) if closed_rows else "• No closed trades recorded yet.")
    )


def build_and_send_summary(session_arg: str = "auto"):
    active_session = detect_active_session(session_arg)
    target_markets = ["INDIA", "US"] if active_session == "ALL" else [active_session]

    buckets = {
        "INDIA": {"currency": "INR", "open": [], "closed": [], "stats": {"realized": 0.0, "unrealized": 0.0, "wins": 0, "closed": 0}},
        "US": {"currency": "USD", "open": [], "closed": [], "stats": {"realized": 0.0, "unrealized": 0.0, "wins": 0, "closed": 0}},
    }
    chain_cache = {}
    spx_ctx = {}

    for db in DATABASES:
        if db["market"] != "AUTO" and db["market"] not in target_markets:
            continue

        db_path = db["path"]
        table_name = db["table"]
        if not os.path.exists(db_path):
            print(f"[DB Skip] Missing: {db_path}", flush=True)
            continue

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cols = get_table_columns(conn, table_name)
        if not cols or "status" not in cols:
            conn.close()
            continue

        opens = conn.execute(f"SELECT * FROM {table_name} WHERE status = 'OPEN' ORDER BY id DESC").fetchall()
        for r in opens:
            row_market, currency = classify_row_market(db, r)
            if row_market not in target_markets:
                continue

            cs = curr_sym(currency)
            contract = format_contract_label(db["label"], currency, r)
            entry = float(pick_first(r, ["entry_price", "credit_received", "fill_price"], 0.0) or 0.0)
            target = float(pick_first(r, ["target_price", "target_buyback"], 0.0) or 0.0)
            stop_loss = float(pick_first(r, ["stop_loss", "stop_loss_price"], 0.0) or 0.0)
            exp = str(pick_first(r, ["expiry_date", "expiration"], "INTRADAY" if db["label"] == "Intraday Stocks" else "N/A") or "N/A")

            live_mark, unreal_val, unreal_pct = fetch_live_position_mark(db["label"], currency, r, chain_cache, spx_ctx)
            buckets[row_market]["stats"]["unrealized"] += unreal_val
            pnl_icon = "🟢" if unreal_val >= 0 else "🔴"

            buckets[row_market]["open"].append(
                f"• <b>[{esc(db['label'])}]</b> {esc(contract)}\n"
                f"  Entry: {cs}{entry:.2f} | Live: <b>{cs}{live_mark:.2f}</b> | "
                f"Unrealized: {pnl_icon} <b>{cs}{unreal_val:+,.2f} ({unreal_pct:+.1f}%)</b>\n"
                f"  Target: {cs}{target:.2f} | Stop: {cs}{stop_loss:.2f} | Exp: <code>{esc(exp)}</code>"
            )

        all_closed = conn.execute(f"SELECT * FROM {table_name} WHERE status = 'CLOSED' ORDER BY id DESC").fetchall()
        conn.close()

        for idx, r in enumerate(all_closed):
            row_market, currency = classify_row_market(db, r)
            if row_market not in target_markets:
                continue

            cs = curr_sym(currency)
            pnl = float(pick_first(r, ["pnl_usd", "pnl"], 0.0) or 0.0)
            buckets[row_market]["stats"]["closed"] += 1
            if pnl > 0:
                buckets[row_market]["stats"]["wins"] += 1
            buckets[row_market]["stats"]["realized"] += pnl

            if idx < 10:
                contract = format_contract_label(db["label"], currency, r)
                entry = float(pick_first(r, ["entry_price", "credit_received", "fill_price"], 0.0) or 0.0)
                if db["label"] == "Intraday Stocks":
                    mult = float(pick_first(r, ["qty"], 1.0) or 1.0)
                elif currency == "INR":
                    mult = float(pick_first(r, ["qty"], INR_LOT_SIZE) or INR_LOT_SIZE)
                else:
                    mult = float(pick_first(r, ["contracts"], 1) or 1) * CONTRACT_MULTIPLIER

                reason = str(pick_first(r, ["exit_reason"], "CLOSED") or "CLOSED")
                exit_ts = str(pick_first(r, ["exit_timestamp", "timestamp"], "") or "")
                pnl_pct = (pnl / (entry * mult) * 100.0) if (entry > 0 and mult > 0) else 0.0
                icon = "✅" if pnl >= 0 else "❌"
                buckets[row_market]["closed"].append((
                    exit_ts,
                    f"{icon} <b>[{esc(db['label'])}]</b> {esc(contract)} — "
                    f"<b>{cs}{pnl:+,.2f} ({pnl_pct:+.1f}%)</b> [{esc(reason)}]"
                ))

    sections = [
        render_market_block(m, buckets[m]["currency"], buckets[m]["open"], buckets[m]["closed"], buckets[m]["stats"])
        for m in target_markets
    ]
    final_msg = "\n\n━━━━━━━━━━━━━━━━━━\n\n".join(sections)
    print(final_msg, flush=True)
    send_telegram(final_msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Session-Aware INR & USD Daily Portfolio Summary")
    parser.add_argument("--session", default="auto", choices=["auto", "india", "us", "all"], help="Filter summary by market session")
    args = parser.parse_args()
    build_and_send_summary(session_arg=args.session)
