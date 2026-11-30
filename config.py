
import os
from pathlib import Path

# ============================================================
# NSE INVESTMENT AGENT V2.0 — CONFIGURATION
# ============================================================

PROJECT_NAME = "NSE Investment Agent"
VERSION = "2.0"

# ------------------------------------------------------------
# TIMEZONE
# ------------------------------------------------------------

TIMEZONE = "Asia/Kolkata"

# ------------------------------------------------------------
# TELEGRAM
# ------------------------------------------------------------

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

TELEGRAM_TIMEOUT = 20
TELEGRAM_MAX_LENGTH = 3900
MAX_TELEGRAM_MESSAGES = 2

# ------------------------------------------------------------
# DATA SOURCES
# ------------------------------------------------------------

HISTORY_PERIOD = "1y"
HISTORY_INTERVAL = "1d"

NEWS_LIMIT = 5
REQUEST_TIMEOUT = 15

MAX_RETRIES = 3
RETRY_DELAY = 2

# ------------------------------------------------------------
# INVESTMENT THRESHOLDS
# ------------------------------------------------------------

MIN_MOS = 0.25
IDEAL_MOS = 0.35

MIN_ROE = 0.15

MAX_DEBT_TO_EQUITY = 0.50
MIN_CURRENT_RATIO = 1.50

MAX_GRAHAM_PRODUCT = 22.5

# ------------------------------------------------------------
# BANK THRESHOLDS
# ------------------------------------------------------------

MIN_BANK_ROE = 0.13
MIN_BANK_ROA = 0.01

MAX_BANK_PB = 2.20

# ------------------------------------------------------------
# NBFC THRESHOLDS
# ------------------------------------------------------------

MIN_NBFC_ROE = 0.13
MAX_NBFC_PB = 2.20

# ------------------------------------------------------------
# TECHNICAL INDICATORS
# ------------------------------------------------------------

RSI_PERIOD = 14

SMA_SHORT = 20
SMA_MEDIUM = 50
SMA_LONG = 200

EMA_FAST = 12
EMA_SLOW = 26
MACD_SIGNAL = 9

RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

DRAWDOWN_WARNING = -0.25

MAX_ANNUAL_VOLATILITY = 0.50

# ------------------------------------------------------------
# RISK MANAGEMENT
# ------------------------------------------------------------

MAX_RISK_SCORE = 60

RISK_BEARISH_TREND = 25
RISK_WEAK_TREND = 10
RISK_HIGH_VOLATILITY = 15
RISK_HIGH_DRAWDOWN = 15
RISK_BEARISH_NEWS = 20
RISK_INCOMPLETE_DATA = 10

# ------------------------------------------------------------
# ALERT SETTINGS
# ------------------------------------------------------------

ENABLE_BUY_ALERTS = True
ENABLE_BEARISH_ALERTS = True
ENABLE_CORPORATE_ACTION_ALERTS = True
ENABLE_TECHNICAL_ALERTS = True
ENABLE_MARKET_ALERTS = True
ENABLE_CURRENCY_ALERTS = True
ENABLE_GOLD_ALERTS = True

# Only send a new alert when a meaningful change occurs.
ALERT_COOLDOWN_HOURS = 12

# Maximum stocks shown in each notification section.
MAX_BUY_STOCKS = 8
MAX_BEARISH_STOCKS = 6
MAX_WATCH_STOCKS = 10
MAX_CORPORATE_ACTIONS = 8
MAX_TECHNICAL_SIGNALS = 8

# ------------------------------------------------------------
# MARKET ALERT THRESHOLDS
# ------------------------------------------------------------

NIFTY_ALERT_CHANGE = 1.0
BANK_NIFTY_ALERT_CHANGE = 1.5
VIX_ALERT_CHANGE = 10.0

USD_INR_ALERT_CHANGE = 0.50
GOLD_ALERT_CHANGE = 1.0

# ------------------------------------------------------------
# DATA QUALITY
# ------------------------------------------------------------

MIN_HISTORY_ROWS = 30

REQUIRE_VALID_PRICE = True
ALLOW_INCOMPLETE_FUNDAMENTALS = True
ALLOW_INCOMPLETE_NEWS = True
ALLOW_INCOMPLETE_TECHNICAL = True

# Never classify missing information as a successful
# investment quality assessment.
MISSING_DATA_IS_NOT_A_PASS = True

# ------------------------------------------------------------
# FILE STORAGE
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

STATE_FILE = BASE_DIR / "agent_memory.json"

LOG_FILE = BASE_DIR / "agent.log"

# ------------------------------------------------------------
# MARKET SYMBOLS
# ------------------------------------------------------------

MARKET_SYMBOLS = {
    "^NSEI": "Nifty 50",
    "^NSEBANK": "Bank Nifty",
    "^INDIAVIX": "India VIX",
    "INR=X": "USD/INR",
    "GC=F": "Gold Futures",
}

# ------------------------------------------------------------
# GOOGLE NEWS
# ------------------------------------------------------------

NEWS_LANGUAGE = "en-IN"
NEWS_COUNTRY = "IN"
NEWS_EDITION = "IN:en"

# ------------------------------------------------------------
# LOGGING
# ------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

def validate_config():
    """Validate essential configuration settings."""

    errors = []

    if not 0 < MIN_MOS < 1:
        errors.append("MIN_MOS must be between 0 and 1")

    if not 0 < IDEAL_MOS < 1:
        errors.append("IDEAL_MOS must be between 0 and 1")

    if IDEAL_MOS < MIN_MOS:
        errors.append(
            "IDEAL_MOS should be greater than or equal to MIN_MOS"
        )

    if MAX_TELEGRAM_MESSAGES not in (1, 2):
        errors.append(
            "MAX_TELEGRAM_MESSAGES must be 1 or 2"
        )

    if TELEGRAM_MAX_LENGTH > 4096:
        errors.append(
            "Telegram message limit must not exceed 4096"
        )

    if errors:
        raise ValueError(
            "Configuration errors:\n- "
            + "\n- ".join(errors)
        )

    return True


if __name__ == "__main__":
    validate_config()
    print(f"{PROJECT_NAME} V{VERSION}")
    print("Configuration validated successfully.")
    print(f"State file: {STATE_FILE}")
