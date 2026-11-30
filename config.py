
import os
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

STATE_FILE = os.getenv("STATE_FILE", "agent_memory.json")

# Original 41-instrument universe
NSE_TICKERS = {
    # South Indian private-sector banks
    "FEDERALBNK.NS": "South India Bank",
    "KARURVYSYA.NS": "South India Bank",
    "CUB.NS": "South India Bank",
    "TMB.NS": "South India Bank",
    "SOUTHBANK.NS": "South India Bank",
    "KTKBANK.NS": "South India Bank",

    # Infrastructure Investment Trust
    "PGINVIT.NS": "InvIT",

    # Gold-backed financials, jewellery and ETFs
    "MUTHOOTFIN.NS": "Gold",
    "MANAPPURAM.NS": "Gold",
    "TITAN.NS": "Gold",
    "GOLDIAM.NS": "Gold / US Exporter",
    "GOLDBEES.NS": "Gold ETF",

    # US exporters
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

    # EV, automotive and components
    "TMPV.NS": "EV / Passenger",
    "TMCV.NS": "Commercial Veh",
    "M&M.NS": "EV",
    "BAJAJ-AUTO.NS": "EV",
    "EXIDEIND.NS": "EV",
    "ARE&M.NS": "EV",
    "MOTHERSON.NS": "EV",
    "TATAPOWER.NS": "EV Infra",

    # Core private-sector defensive companies
    "HDFCBANK.NS": "Core",
    "ICICIBANK.NS": "Core",
    "KOTAKBANK.NS": "Core",
    "AXISBANK.NS": "Core",
    "ITC.NS": "Core",
    "HINDUNILVR.NS": "Core",
    "JYOTHYLAB.NS": "Core",
    "LT.NS": "Core",
}

SCHEDULE_LABELS = {
    "30 4 * * 1-5": "10:00 AM Morning Briefing",
    "30 6 * * 1-5": "12:00 PM Midday Briefing",
    "0 10 * * 1-5": "3:30 PM Market Close Wrap",
}

# Fundamental thresholds
MIN_MOS = 0.25
IDEAL_MOS = 0.35
MIN_ROE = 0.15
MAX_DEBT_TO_EQUITY = 0.50
MIN_CURRENT_RATIO = 1.50
MAX_GRAHAM_PRODUCT = 22.5

# Financial institution thresholds
MIN_BANK_ROE = 0.13
MIN_BANK_ROA = 0.01
MAX_BANK_PB = 2.20

# Technical thresholds
RSI_PERIOD = 14
SMA_SHORT = 20
SMA_MEDIUM = 50
SMA_LONG = 200

# Risk thresholds
MAX_ACCEPTABLE_VOLATILITY = 0.50
DRAWDOWN_WARNING = -0.20

# Data settings
HISTORY_PERIOD = "1y"
HISTORY_INTERVAL = "1d"
NEWS_LIMIT = 5
REQUEST_TIMEOUT = 15

# Telegram
TELEGRAM_MAX_CHARS = 3800

# Alert switches
ALERTS = {
    "buy_zone": True,
    "bearish": True,
    "corporate_actions": True,
    "technical": True,
    "market_overview": True,
    "currency_gold": True,
}

# Market instruments
MARKET_TICKERS = {
    "^NSEI": "Nifty 50",
    "^NSEBANK": "Bank Nifty",
    "^INDIAVIX": "India VIX",
    "INR=X": "USD/INR",
    "GC=F": "Gold Futures",
}
