"""
Central configuration for the Trading Signal Agent.
All tuneable parameters live here so they can be changed in one place.
"""

# ── Symbol lists ────────────────────────────────────────────────
FOREX_SYMBOLS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD",
]

CRYPTO_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
]

# ── Indian Indices (NSE) ────────────────────────────────────────
INDIAN_INDICES = [
    "NIFTY50",
    "NIFTYBANK",
    "NIFTYIT",
    "NIFTYMIDCAP",
    "NIFTYAUTO",
    "NIFTYPHARMA",
]

# ── Top Nifty 50 Stocks (NSE) ───────────────────────────────────
INDIAN_STOCKS = [
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
    "HINDUNILVR",
    "SBIN",
    "WIPRO",
    "LT",
    "MARUTI",
    "AXISBANK",
    "KOTAKBANK",
    "BAJFINANCE",
    "TITAN",
    "ASIANPAINT",
    "ULTRACEMCO",
    "ONGC",
    "NTPC",
    "POWERGRID",
    "SUNPHARMA",
]

ALL_SYMBOLS = FOREX_SYMBOLS + CRYPTO_SYMBOLS + INDIAN_INDICES + INDIAN_STOCKS

# ── Market groups for cascading UI dropdowns ─────────────────────────────────
MARKET_GROUPS = {
    "Forex":          FOREX_SYMBOLS,
    "Crypto":         CRYPTO_SYMBOLS,
    "Indian Indices": INDIAN_INDICES,
    "Indian Stocks":  INDIAN_STOCKS,
}

DEFAULT_SYMBOL = "EUR/USD"

# ── Timeframes ──────────────────────────────────────────────────
TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1w", "1d"]
DEFAULT_TIMEFRAME = "5m"

# ── Expiry / prediction horizon options (minutes) ──────────────────────
EXPIRY_OPTIONS = [1, 5, 15, 30, 60, 240, 480, 1440]  # minutes
DEFAULT_EXPIRY = 15  # minutes

# ── Indicator parameters ────────────────────────────────────────
RSI_PERIOD = 14

EMA_FAST = 50
EMA_SLOW = 200

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

BB_PERIOD = 20
BB_STD = 2

# ── Signal thresholds ──────────────────────────────────────────
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# ── Data source ─────────────────────────────────────────────────
# "yfinance" → Yahoo Finance (forex + crypto, free, no key required)
# "ccxt"  → Binance via ccxt  (crypto pairs, free, no key needed)
# "twelvedata" → Twelve Data REST API (forex + crypto, needs API key)
DATA_SOURCE = "yfinance"
CCXT_EXCHANGE = "binance"

TWELVEDATA_API_KEY = ""  # set if using Twelve Data

# Number of candles to fetch per request
CANDLE_LIMIT = 200

# Strict mode: keep this False to enforce real market data only.
# When False, the app will error if all live providers fail.
ALLOW_MOCK_DATA_FALLBACK = False

# ── Alerts ──────────────────────────────────────────────────────
ENABLE_DESKTOP_ALERT = True
ENABLE_SOUND_ALERT = False

# Telegram (optional)
ENABLE_TELEGRAM_ALERT = False
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

# ── Refresh ─────────────────────────────────────────────────────
REFRESH_INTERVAL_SECONDS = 5  # dashboard auto-refresh

# ── Logging ─────────────────────────────────────────────────────
LOG_FILE = "signals.log"

# ── Risk Management (Phase 5) ────────────────────────────────────
MAX_TRADES_PER_DAY      = 10      # max signals acted on in a calendar day
MAX_CONSECUTIVE_LOSSES  = 3       # stop trading after this many consecutive losses
RISK_PER_TRADE_PCT      = 2.0     # % of capital risked per trade (informational)

# Trading session filter.
# "ALL"       → trade any time
# "LONDON"    → 08:00–17:00 UTC
# "NEW_YORK"  → 13:00–22:00 UTC
# "ASIAN"     → 00:00–09:00 UTC
SESSION_FILTER          = "ALL"
SESSION_TIMEZONE        = "UTC"

# ── Mobile Push Alerts (Phase 6) ────────────────────────────────
# ntfy.sh  — free, no account required
# Set NTFY_TOPIC to any unique string (e.g. "mytrading_abc123")
ENABLE_NTFY_ALERT  = False
NTFY_TOPIC         = ""           # e.g. "mytrading_abc123"
NTFY_SERVER        = "https://ntfy.sh"

# Pushover — requires free account at pushover.net
ENABLE_PUSHOVER_ALERT  = False
PUSHOVER_USER_KEY      = ""
PUSHOVER_API_TOKEN     = ""

# ── MTF Confluence ──────────────────────────────────────────────
MTF_CONFLUENCE_ENABLED = True
# TF ladder: for each primary TF, which 3 TFs to evaluate
MTF_TF_LADDER = {
    "1m":  ["1m",  "5m",  "15m"],
    "3m":  ["3m",  "15m", "1h"],
    "5m":  ["5m",  "15m", "1h"],
    "15m": ["15m", "1h",  "4h"],
    "30m": ["30m", "1h",  "4h"],
    "1h":  ["1h",  "4h",  "1d"],
    "1d":  ["1d",  "1d",  "1d"],
}
MTF_MIN_AGREEMENT = 2   # minimum TFs that must agree (out of 3) for confluence bonus

# ── Order Book ──────────────────────────────────────────────────
ORDER_BOOK_DEPTH = 20   # number of bid/ask levels to fetch

# ── Volume Profile (VPOC / VAH / VAL) ───────────────────────────
VPOC_BINS            = 50    # price-range bins for volume profile
VPOC_VALUE_AREA_PCT  = 0.70  # 70 % value area

# ── NSE Open Interest ────────────────────────────────────────────
NSE_OI_SYMBOLS = ["NIFTY50", "NIFTYBANK"]  # symbols eligible for NSE OI fetch

# ── Signal Strength / Win-Rate Heatmap ──────────────────────────
WIN_RATE_LOOKBACK_HOURS = 24  # rolling window for per-symbol win-rate

# ── Signal Quality Gate (Win-Rate Protection) ───────────────────
# Applies in Live + Scanner tabs to reduce low-quality trades.
ENABLE_QUALITY_GATE = True

# Baseline minimum confidence by direction.
QUALITY_MIN_CONFIDENCE_BUY = 75
QUALITY_MIN_CONFIDENCE_SELL = 65

# Regime-specific confidence floors (fallback to baseline if regime missing).
QUALITY_MIN_CONFIDENCE_BY_REGIME = {
    "TRENDING": 80,
    "VOLATILE": 75,
    "RANGING": 90,
}

# Optional hard blocks.
QUALITY_BLOCK_RANGING = True
QUALITY_BLOCK_BUY_IN_RANGING = False

# Require minimum MTF agreement for actionable signals (0 disables).
QUALITY_REQUIRE_MTF_AGREEMENT = 2

# ── Intelligence Layer ───────────────────────────────────────────
# Optional OpenAI key for GPT-enhanced signal explanations (Feature 18).
# Leave blank to use the free rule-based explanation engine.
OPENAI_API_KEY = ""

# ── Free AI / LLM APIs ───────────────────────────────────────────
# Groq — free at console.groq.com (14,400 req/day · LLaMA 3.3 70B)
GROQ_API_KEY = ""

# Google Gemini 1.5 Flash — free at aistudio.google.com (1,500 req/day)
GEMINI_API_KEY = ""

# ── Free News APIs ───────────────────────────────────────────────
# NewsAPI.org — free dev plan (100 req/day)
NEWSAPI_KEY = ""

# ── Free Financial Data APIs ─────────────────────────────────────
# Alpha Vantage — free tier 25 req/day · fundamentals for Indian stocks
ALPHA_VANTAGE_KEY = ""

# FRED (St. Louis Fed) — unlimited free, macro data (rates, inflation)
FRED_API_KEY = ""

