# ============================================================
# bot/config.py — GITHUB ACTIONS COMPATIBLE VERSION
# ALL sensitive config read from environment variables
# (GitHub Secrets → env vars in workflow)
# ✅ UPDATED : KRONOS_SIGNAL_THRESHOLD → 0.0020 (0.20%)
# ✅ ADDED   : KRONOS_FORECAST_MAX_AGE = 180
# ✅ FIXED   : KRONOS_COMMIT_HASH → correct HuggingFace revision
# ✅ FIXED   : KRONOS_TOKENIZER_ID → NeoQuasar/Kronos-Tokenizer-2k
# ✅ FIXED   : KRONOS_SAMPLES → 3 (matches original exactly)
# ✅ ADDED   : UPSTOX_V3_URL for all v3 candle endpoints
# ============================================================
import os
import pytz
from datetime import time

# ── Timezone: IST ONLY — NEVER UTC ──────────────────────────
IST = pytz.timezone("Asia/Kolkata")

# ── Environment Detection ────────────────────────────────────
RUNNING_ON_GITHUB = (
    os.getenv("RUNNING_ON_GITHUB", "false").lower() == "true"
)

# ── Kronos Model Config ──────────────────────────────────────
# Model weights: NeoQuasar/Kronos-mini (4.1M params)
# Tokenizer   : NeoQuasar/Kronos-Tokenizer-2k (context 2048)
# These are TWO separate HuggingFace repos — never mix them.
KRONOS_MODEL_ID         = "NeoQuasar/Kronos-mini"
KRONOS_TOKENIZER_ID     = "NeoQuasar/Kronos-Tokenizer-2k"   # ✅ FIXED
KRONOS_COMMIT_HASH      = "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"  # HF revision

# Forecast parameters — match original nifty_options_bot.py exactly
KRONOS_CONTEXT_BARS     = 256       # Max 5-min candles fed to model
KRONOS_MIN_CONTEXT      = 120       # Minimum bars required to run
KRONOS_FORECAST_BARS    = 3         # Forecast 3 bars ahead = 15 min
KRONOS_SAMPLES          = 3         # ✅ FIXED: was 5, original uses 3
KRONOS_TEMPERATURE      = 1.0
KRONOS_TOP_P            = 0.9

# ✅ 0.20% threshold (overrides original 0.10%)
# Filters noise better for Kronos-mini 4.1M / 15-min horizon
KRONOS_SIGNAL_THRESHOLD = 0.0015    # 0.15% min move to generate signal

# ✅ Discard forecasts older than 3 minutes
KRONOS_FORECAST_MAX_AGE = 180       # seconds (3 minutes)

# ── Index Config ─────────────────────────────────────────────
INDEX_SYMBOL            = "NIFTY"
INDEX_LOT_SIZE          = 65        # Revised Jan 2026 (was 75)
INDEX_EXPIRY_DAY        = "TUESDAY" # Weekly expiry every Tuesday
INDEX_TIMEFRAME         = "5minute" # 5-min candles from Upstox
NIFTY_STRIKE_STEP       = 50        # NIFTY strikes in multiples of 50

# ── Capital & Position Sizing ─────────────────────────────────
TOTAL_CAPITAL           = 15000.00  # ₹15,000 total capital
FIXED_LOTS              = 1         # Always 1 lot — fixed, no scaling
UNITS_PER_LOT           = 65        # = INDEX_LOT_SIZE

# ── Targets & Stop Loss ───────────────────────────────────────
TARGET_1_PCT            = 0.20      # T1: +20% from entry premium
TARGET_2_PCT            = 0.40      # T2: +40% from entry premium
STOP_LOSS_PCT           = 0.20      # SL: -20% from entry premium
PROFIT_LOCK_AMOUNT      = 1000.00   # ₹1,000+ net → lock & trail SL

# ── Trailing SL ───────────────────────────────────────────────
TRAIL_SL_STEP_PCT       = 0.05      # Trail SL up by 5% steps
TRAIL_SL_BUFFER_PCT     = 0.10      # Keep SL 10% below current price

# ── Risk Management ───────────────────────────────────────────
MAX_LOSS_PER_TRADE      = 1500.00   # ₹1,500 max loss per trade
MAX_LOSS_PER_DAY        = 3000.00   # ₹3,000 daily loss kill switch
CAPITAL_KILL_SWITCH     = 5000.00   # Stop if capital ≤ ₹5,000
MAX_TRADES_PER_DAY      = 3         # Max 3 trades per day
MAX_OPEN_POSITIONS      = 1         # Only 1 open trade at a time

# ── Trading Session Timing (IST) ──────────────────────────────
MARKET_OPEN             = time(9,  15)  # Market opens 9:15 AM IST
TRADE_START_TIME        = time(9,  45)  # NO trades before 9:45 AM IST
TRADE_END_TIME          = time(14, 55)  # Last signal allowed at 2:55 PM
SQUARE_OFF_TIME         = time(15, 15)  # Force close at 3:15 PM IST

# Signal check every 60 seconds — never miss a trade opportunity
SIGNAL_INTERVAL_SECONDS  = 60          # Check every 60 seconds

# ── Post-Trade Cooldown ───────────────────────────────────────
# After a trade closes, wait before allowing next signal.
# Prevents immediately re-entering on same candle.
POST_TRADE_COOLDOWN_SECS = 300         # 5 minutes cooldown after exit

# ── Upstox API — from GitHub Secrets ─────────────────────────
UPSTOX_API_KEY      = os.getenv("UPSTOX_API_KEY", "")
UPSTOX_API_SECRET   = os.getenv("UPSTOX_API_SECRET", "")
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")

# v2: market-quote/ltp (spot + option LTP) — confirmed working
UPSTOX_BASE_URL     = "https://api.upstox.com/v2"

# ✅ ADDED: v3: all historical-candle endpoints (5-min fetch)
UPSTOX_V3_URL       = "https://api.upstox.com/v3"

NIFTY_SPOT_KEY      = "NSE_INDEX|Nifty 50"
NIFTY_OPTIONS_KEY   = "NFO_OPT|NIFTY"

# ── Telegram — from GitHub Secrets ───────────────────────────
TELEGRAM_BOT_TOKEN  = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID    = os.getenv("TELEGRAM_CHAT_ID", "")

# ── Logs & State Paths ────────────────────────────────────────
BASE_DIR             = os.path.dirname(os.path.dirname(__file__))
LOG_DIR              = os.path.join(BASE_DIR, "logs")
STATE_DIR            = os.path.join(BASE_DIR, "state")
TRADE_LOG_FILE       = os.path.join(LOG_DIR, "trade_log.csv")
DAILY_SUMMARY_FILE   = os.path.join(LOG_DIR, "daily_summary.json")
KRONOS_ACCURACY_FILE = os.path.join(LOG_DIR, "kronos_accuracy.csv")
PAPER_TRADE_LOG      = os.path.join(LOG_DIR, "paper_trades.csv")
DAILY_STATE_FILE     = os.path.join(STATE_DIR, "daily_state.json")

# ── Trading Mode — from GitHub Workflow ───────────────────────
PAPER_MODE   = os.getenv("PAPER_MODE",   "true").lower() != "false"
LIVE_TRADING = os.getenv("LIVE_TRADING", "false").lower() == "true"

# ── Estimated Transaction Costs (per lot) ────────────────────
BROKERAGE_PER_TRADE  = 40.00    # ₹20 per order × 2 legs
STT_PCT              = 0.0625   # 0.0625% on sell side
EXCHANGE_CHARGE_PCT  = 0.0005   # 0.05% on premium
GST_PCT              = 0.18     # 18% on brokerage + exchange
STAMP_DUTY_PCT       = 0.003    # 0.003% on buy side
SEBI_CHARGE_PCT      = 0.0001   # ₹10 per crore
SLIPPAGE_PER_LEG     = 1.00     # ₹1 per unit per leg

# ── Startup Config Validation ─────────────────────────────────
def validate_config():
    """
    Called at bot startup.
    Validates all required GitHub Secrets are present.
    Raises ValueError with clear message if anything missing.
    """
    errors = []

    if not UPSTOX_API_KEY:
        errors.append("UPSTOX_API_KEY not set in GitHub Secrets")
    if not UPSTOX_ACCESS_TOKEN:
        errors.append(
            "UPSTOX_ACCESS_TOKEN not set — "
            "update fresh token every morning before triggering!"
        )
    if not TELEGRAM_BOT_TOKEN:
        errors.append("TELEGRAM_BOT_TOKEN not set in GitHub Secrets")
    if not TELEGRAM_CHAT_ID:
        errors.append("TELEGRAM_CHAT_ID not set in GitHub Secrets")

    if errors:
        raise ValueError(
            "❌ MISSING GITHUB SECRETS:\n" +
            "\n".join(f"  → {e}" for e in errors)
        )

    print("✅ All GitHub Secrets validated successfully")
    print(f"   Mode      : {'📄 PAPER' if PAPER_MODE else '🔴 LIVE'}")
    print(f"   Capital   : ₹{TOTAL_CAPITAL:,.2f}")
    print(f"   Lot size  : {INDEX_LOT_SIZE} units")
    print(f"   Samples   : {KRONOS_SAMPLES} (Kronos forecast paths)")
    print(f"   Signal    : Every {SIGNAL_INTERVAL_SECONDS}s")
    print(
        f"   Threshold : {KRONOS_SIGNAL_THRESHOLD*100:.2f}% "
        f"(≈{int(KRONOS_SIGNAL_THRESHOLD * 24000)} pts at 24000)"
    )
    print(f"   Cooldown  : {POST_TRADE_COOLDOWN_SECS}s after each trade")
    print(f"   V3 URL    : {UPSTOX_V3_URL}")
    print(f"   GitHub    : {RUNNING_ON_GITHUB}")
