# Trading Signal Agent — Development Specification (v2)

> **Status:** v2.0 fully implemented and running locally.
> All sections marked `[BUILT]` are complete and committed.

---

## 1. Project Overview

A **personal trading signal agent** that analyses live market charts and generates trading suggestions for short-duration trades (e.g., 5-minute expiry).

Used alongside platforms such as IQ Option and Olymp Trade.

The agent:
* Fetches live OHLCV data from Yahoo Finance / ccxt / Twelve Data
* Runs a full indicator stack including Ichimoku, Fibonacci, StochRSI, ATR, OBV, divergence
* Detects the market regime and weights signals accordingly
* Confirms the signal against a higher timeframe (MTF)
* Generates BUY / SELL / HOLD with confidence %, expiry, stop-loss, and take-profit
* Displays everything in a 3-tab Streamlit dashboard
* Fires desktop / sound / Telegram / ntfy / Pushover alerts
* Runs multi-strategy backtests with equity curves and trade logs
* Generates next-day bull / base / bear scenario projections

**Trade execution is done manually by the user.**

---

## 2. Target Use Case

Trading type: Short-term option trading (binary-style, 1–15 min expiry)

Typical workflow:
1. User selects asset and timeframe in the sidebar
2. System analyses data (auto-refreshes every 1 second)
3. System generates a BUY / SELL / HOLD signal with a full breakdown
4. User places trade manually on IQ Option / Olymp Trade

---

## 3. Core Features `[BUILT]`

### 3.1 Market Monitoring

Monitors:
* Forex: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD
* Crypto: BTC/USDT, ETH/USDT

---

### 3.2 Indicator Stack

| Indicator | Parameters | Output columns |
|---|---|---|
| RSI | period 14 | `rsi` |
| EMA fast/slow | 50 / 200 | `ema_fast`, `ema_slow` |
| MACD | 12/26/9 | `macd`, `macd_signal`, `macd_hist` |
| Bollinger Bands | period 20, std 2 | `bb_upper`, `bb_lower`, `bb_mid` |
| ATR | period 14 | `atr`, `atr_pct`, `stop_loss_atr`, `tp_atr` |
| StochRSI | period 14 | `stoch_rsi_k`, `stoch_rsi_d` |
| Ichimoku | standard | `ichi_tenkan`, `ichi_kijun`, `ichi_senkou_a/b`, `ichi_chikou`, `ichi_above/below_cloud`, `ichi_cloud_top/bot` |
| Fibonacci | lookback 100 | `fib_0`, `fib_236`, `fib_382`, `fib_500`, `fib_618`, `fib_786`, `fib_100` |
| OBV / Volume | — | `obv`, `volume_sma`, `volume_ratio`, `volume_trend` |
| Divergence | lookback 20 | `rsi_bull_div`, `rsi_bear_div`, `macd_bull_div`, `macd_bear_div` |
| ADX | period 14 | `adx` |
| Candle patterns | — | `pattern` (Hammer, Shooting Star, Doji, Engulfing, Star) |
| S/R swing pivots | 5-bar, min 2 touches | `sr_levels` list |

---

### 3.3 Market Regime Detection

`strategy/regime_selector.py` → `detect_regime(df)` → `suggest_strategy(regime)`

| Regime | Conditions | Suggested strategy |
|---|---|---|
| TRENDING | ADX > 25, EMA fast > slow | EMA Pullback / 200 MA Crossover |
| RANGING | ADX < 20 | S/R Retest / VWAP Confluence |
| VOLATILE | ATR > 2× 20-period average | Reduce size / widen stops |
| UNKNOWN | Insufficient data | — |

---

### 3.4 Signal Generation

`strategy/signal_logic.py` → `evaluate(df, expiry, htf_df=None)` → `Signal`

Confidence scoring (all factors summed, then clamped to 0–100):

| Factor | Points |
|---|---|
| RSI oversold / overbought | ±15 |
| MACD histogram crossover | ±15 |
| EMA fast/slow alignment | ±8–10 |
| Bollinger Band squeeze / touch | ±10 |
| S/R level proximity (within 0.15%) | ±12 |
| StochRSI oversold / overbought | ±12 |
| Ichimoku cloud position | ±12 |
| Ichimoku TK cross | ±8 |
| Fibonacci level proximity | ±10 |
| Candle pattern bonus | ±5–15 |
| Volume spike bonus / low volume penalty | ±6–8 |
| RSI / MACD divergence | ±18 |
| HTF trend alignment | −15 to +12 |

Signal fires BUY/SELL at confidence ≥ 40 (VOLATILE regime: ≥ 55).

`Signal` dataclass fields:
```python
direction: str           # "BUY" | "SELL" | "HOLD"
expiry_minutes: int
confidence: float        # 0–100
reason: str
regime: str
pattern: str
stop_loss: float | None  # ATR-based (1.5× ATR below entry for BUY)
take_profit: float | None  # ATR-based (2.5× ATR above entry for BUY)
atr: float | None
```

---

### 3.5 Higher-Timeframe (MTF) Confirmation

`data/mtf_fetcher.py` → `get_htf_df(symbol, primary_tf)` → enriched DataFrame or None

| Primary TF | HTF Used |
|---|---|
| 1m | 1h |
| 5m | 1h |
| 15m | 1h |
| 1h | 1d |
| 1d | 1d |

HTF data is refreshed every 60 seconds (cached in session state). A +12 confidence bonus is added when aligned; −15 penalty when counter-trend.

---

### 3.6 Risk Management

`strategy/risk_manager.py` → `RiskManager`

| Setting | Default | Description |
|---|---|---|
| `MAX_TRADES_PER_DAY` | 10 | Daily signal cap |
| `MAX_CONSECUTIVE_LOSSES` | 3 | Loss streak circuit-breaker |
| `RISK_PER_TRADE_PCT` | 2.0 | Informational risk % per trade |
| `SESSION_FILTER` | ALL | `ALL` / `LONDON` / `NEW_YORK` / `ASIAN` |

State tracked in `st.session_state` (resets on browser refresh). When block triggers, signal is downgraded to HOLD with `[BLOCKED]` reason.

---

### 3.7 Live Chart `[BUILT]`

* Candlestick with Bollinger Bands, EMA 50/200
* **Ichimoku Cloud** — Tenkan/Kijun lines + shaded Senkou A/B fill
* **Fibonacci retracement levels** (23.6%–78.6%) as dotted horizontals with annotations
* S/R levels from 15-minute swing pivots (dotted lines, touch count, refreshed every 2 min)
* TradingView-style live price badge on right axis (green/red)
* `uirevision="constant"` prevents chart re-animation on refresh
* Chart parameters `show_ichimoku` and `show_fibonacci` default `True`

---

### 3.8 User Interface `[BUILT]`

**Tab 1 — Live Signals**
- Sidebar: Symbol, Timeframe, Expiry, Risk Controls
- Left column (5/6): Candlestick chart + S/R caption
- Right column (1/6): 3 sections:
  - 💰 Live Price — colored card with price and Δ%
  - 📊 Current Signal — direction, confidence, expiry, reason, regime badge
  - 📉 Indicators — RSI, Trend, MACD hist, ADX, Pattern, StochRSI K, ATR SL/TP, Volume ratio, Ichimoku position, Divergence alerts, HTF direction
- Bottom: Signal Log expander (last 20 entries)

**Tab 2 — Backtesting**
- Symbol, timeframe, candle limit, RR ratio selectors
- Strategy dropdown: 6 options (5 individual + Compare All)
- Metrics: win rate, accuracy badge, equity curve, trade chart, trade log

**Tab 3 — Next Day Scenario**
- Bull / Base / Bear scenarios with probabilities, targets, key levels

---

### 3.9 Alerts `[BUILT]`

`alerts/notifier.py` → `send_alerts(symbol, signal)`

| Channel | Setting | Notes |
|---|---|---|
| Desktop toast | `ENABLE_DESKTOP_ALERT` | via `plyer` |
| Sound | `ENABLE_SOUND_ALERT` | `winsound` / terminal bell |
| Telegram | `ENABLE_TELEGRAM_ALERT` | requires BOT_TOKEN + CHAT_ID |
| ntfy.sh | `ENABLE_NTFY_ALERT` | free, no account; install app + subscribe to topic |
| Pushover | `ENABLE_PUSHOVER_ALERT` | requires USER_KEY + API_TOKEN |

All channels fire through `send_alerts()`; HOLD signals are silently skipped.

---

### 3.10 Backtesting Engine `[BUILT]`

Five strategies:

**1 — 200 MA Crossover** — split-lot 70/30, 1:2 + 1:5 RR

**2 — EMA Pullback (9/21/50)** — pullback to EMA 21 with stack confirmation

**3 — S/R Retest** — swing pivot detection, cluster within 0.15%, retest bounce

**4 — VWAP + EMA Confluence** — session VWAP + RSI 40–65 + EMA 9 > 21

**5 — Opening Range Breakout** — 15-min opening range, first breakout candle, one trade/day

Metrics per strategy: total trades, wins, losses, win rate, accuracy badge, equity curve, trade log.

Compare All mode: side-by-side win-rate cards + 5 equity curves.

---

### 3.11 Next Day Scenario Analysis `[BUILT]`

Inputs: last 60 daily candles, EMA 9/21/50, RSI 14, MACD 12/26/9, candle patterns.

Outputs: Bull / Base / Bear scenarios (probability %, price target / range, reasoning).

Key levels: Floor Pivot Points (PP, R1, R2, S1, S2) from last completed daily candle.

---

## 4. Technical Stack

| Component | Library |
|---|---|
| Language | Python 3.10+ (tested 3.12.10) |
| UI | Streamlit 1.55+ |
| Charting | Plotly 6+ |
| Data (Forex) | yfinance |
| Data (Crypto) | ccxt (Binance) |
| Data (alt) | Twelve Data (optional, API key) |
| Indicators | `ta` (technical-analysis) |
| Data handling | pandas, numpy |
| Desktop alerts | plyer |
| SSL fix | truststore + PowerShell |
| Containerisation | Docker (python:3.12-slim) |
| Version control | Git (local) |

---

## 5. Project Structure

```
TradingProject/
├── main.py                    Entry point
├── requirements.txt
├── Dockerfile
├── README.md
├── SPEC.md                    This file
├── .gitignore
├── config/
│   └── settings.py            All parameters (indicators, risk, alerts, data source)
├── data/
│   ├── data_fetcher.py        Multi-source OHLCV fetcher + SSL fix
│   └── mtf_fetcher.py         Higher-timeframe data fetcher
├── indicators/
│   └── indicators.py          Full indicator stack (RSI/EMA/MACD/BB/ATR/StochRSI/
│                              Ichimoku/Fib/OBV/Divergence/ADX/Patterns/S&R)
├── strategy/
│   ├── signal_logic.py        Signal evaluation — all indicators + HTF alignment
│   ├── regime_selector.py     Market regime detection
│   ├── risk_manager.py        Daily cap, loss streak, session filter
│   ├── backtest.py            200 MA Crossover
│   ├── ema_pullback.py        EMA Pullback (9/21/50)
│   ├── sr_retest.py           S/R Retest
│   ├── vwap_ema.py            VWAP + EMA Confluence
│   ├── orb.py                 Opening Range Breakout
│   └── scenario.py            Next day scenario analysis
├── alerts/
│   └── notifier.py            Desktop / sound / Telegram / ntfy / Pushover
└── ui/
    └── dashboard.py           Streamlit dashboard (3 tabs)
```

---

## 6. Configuration Reference

File: `config/settings.py`

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_SYMBOL` | EUR/USD | Symbol on load |
| `DEFAULT_TIMEFRAME` | 1m | Timeframe on load |
| `DEFAULT_EXPIRY` | 5 | Expiry minutes on load |
| `CANDLE_LIMIT` | 200 | Candles for backtesting |
| `EMA_FAST` / `EMA_SLOW` | 50 / 200 | EMA periods |
| `RSI_PERIOD` | 14 | RSI period |
| `MACD_FAST/SLOW/SIGNAL` | 12/26/9 | MACD periods |
| `BB_PERIOD` / `BB_STD` | 20 / 2 | Bollinger Bands |
| `DATA_SOURCE` | yfinance | yfinance / ccxt / twelvedata |
| `ALLOW_MOCK_DATA_FALLBACK` | False | Error if live data fails |
| `TWELVEDATA_API_KEY` | "" | Required for Twelve Data |
| `ENABLE_DESKTOP_ALERT` | True | OS desktop notification |
| `ENABLE_SOUND_ALERT` | False | Sound on signal |
| `ENABLE_TELEGRAM_ALERT` | False | Telegram message |
| `TELEGRAM_BOT_TOKEN` | "" | Telegram credentials |
| `TELEGRAM_CHAT_ID` | "" | Telegram credentials |
| `ENABLE_NTFY_ALERT` | False | ntfy.sh push |
| `NTFY_TOPIC` | "" | ntfy topic name |
| `NTFY_SERVER` | https://ntfy.sh | ntfy server URL |
| `ENABLE_PUSHOVER_ALERT` | False | Pushover push |
| `PUSHOVER_USER_KEY` | "" | Pushover credentials |
| `PUSHOVER_API_TOKEN` | "" | Pushover credentials |
| `MAX_TRADES_PER_DAY` | 10 | Daily signal cap |
| `MAX_CONSECUTIVE_LOSSES` | 3 | Loss streak circuit-breaker |
| `RISK_PER_TRADE_PCT` | 2.0 | % capital per trade (informational) |
| `SESSION_FILTER` | ALL | ALL / LONDON / NEW_YORK / ASIAN |
| `LOG_FILE` | signals.log | Signal history file |

---

## 7. Data Sources

| Source | Use case | Auth |
|---|---|---|
| yfinance | Forex + Crypto | None |
| ccxt (Binance) | Crypto only | None |
| Twelve Data | Forex + Crypto | API key |

---

## 8. Supported Timeframes

| Timeframe | Candles shown | Cache TTL | HTF |
|---|---|---|---|
| 1m | Yesterday + today | 5 s | 1h |
| 5m | Yesterday + today | 5 s | 1h |
| 15m | Yesterday + today | 5 s | 1h |
| 1h | Yesterday + today | 5 s | 1d |
| 1d | Last 365 days | 60 s | 1d |

---

## 9. SSL / Corporate Network

Handled automatically via 3-layer fix:
1. `truststore` — injects Windows cert store into Python SSL
2. PowerShell — exports all trusted CA certs to a temp PEM file
3. Env vars — sets `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, `SSL_CERT_FILE`

No manual configuration needed on a standard Windows corporate machine.

---

## 10. Logging

File: `signals.log`

Format:
```
2026-04-01 10:15:00  EUR/USD     BUY    conf=78%  RSI oversold (28) · Price near support · Bullish candle
```

> **Status:** v1.0 fully implemented and running locally.
> Sections marked `[BUILT]` are already complete. Sections marked `[SPEC]` are planned.

---

## 1. Project Overview

This project is a **personal trading signal agent** that analyzes market charts and generates trading suggestions for short-duration trades (e.g., 5-minute expiry).

The system will be used alongside platforms such as:

* IQ Option
* Olymp Trade

The agent will:

* Analyze live market data
* Detect indicators and patterns
* Generate Buy/Sell signals
* Suggest expiry time (e.g., 5 minutes)
* Display results in a simple UI dashboard
* Run backtests on historical data across multiple strategies
* Generate next-day scenario projections

**Important:**
The system provides **signals only**.
Trade execution is done manually by the user.

---

## 2. Primary Goal

Build a local application that:

* Runs on a laptop
* Monitors selected assets
* Generates real-time trading signals
* Displays results in a simple dashboard
* Sends alerts when signals occur
* Allows backtesting of strategies with win rate and equity tracking

---

## 3. Target Use Case

Trading type: Short-term option trading

Examples:

* Buy EURUSD for 5 minutes
* Sell GBPUSD for 5 minutes
* Trade based on candle signals

Typical workflow:

1. User selects asset and timeframe
2. System analyzes market data (auto-refreshes every 1 second)
3. System generates BUY / SELL / HOLD signal with confidence and reason
4. User places trade manually on IQ Option / Olymp Trade

---

## 4. Core Features

### 4.1 Market Monitoring `[BUILT]`

Monitors:

* Forex pairs: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD
* Crypto pairs: BTC/USDT, ETH/USDT

---

### 4.2 Indicator Analysis `[BUILT]`

Calculates:

* RSI (period 14)
* EMA fast / slow (50 / 200)
* MACD (12 / 26 / 9)
* Bollinger Bands (period 20, std 2)
* Support / Resistance levels (15-minute swing pivot detection)
* Candle pattern recognition (bullish / bearish body analysis)

---

### 4.3 Signal Generation `[BUILT]`

Core strategy logic:

**BUY** when:
- RSI < 30 (oversold)
- AND price near support level (within 0.15%)
- AND bullish candle (close > open)

**SELL** when:
- RSI > 70 (overbought)
- AND price near resistance level (within 0.15%)
- AND bearish candle (close < open)

**HOLD** otherwise

Output:

| Field      | Values                        |
|------------|-------------------------------|
| Signal     | BUY / SELL / HOLD             |
| Expiry     | 1 min / 5 min / 15 min        |
| Confidence | 0–100% (weighted score)       |
| Reason     | Human-readable explanation    |

Example output:

```
Signal:     BUY
Expiry:     5 minutes
Confidence: 78%
Reason:     RSI oversold (28) · Price near support · Bullish candle
```

---

### 4.4 Live Chart `[BUILT]`

* Candlestick chart with Bollinger Bands, EMA 50, EMA 200
* TradingView-style live price badge on right axis (green/red)
* Dashed horizontal price line tracking current price
* S/R levels from 15-minute swing pivots overlaid as dotted lines with labels
* Shows last full trading day + current day by default
* Chart uses `uirevision` to prevent re-animation on every refresh
* Data cached 5 seconds (intraday) or 60 seconds (1d timeframe)
* S/R levels refreshed every 2 minutes

---

### 4.5 User Interface `[BUILT]`

Three tabs:

**Tab 1 — Live Signals**
- Sidebar: Symbol selector, Timeframe selector (1m / 5m / 15m / 1h / 1d), Expiry selector
- Left (5/6 width): Full candlestick chart + S/R caption
- Right (1/6 width): Three sections:
  - 💰 Live Price — colored card with price and change %
  - 📊 Current Signal — direction, confidence, expiry, reason
  - 📉 Indicators — RSI (color-coded), Trend, MACD hist
- Bottom (full width): Signal Log expander (last 20 log entries)
- Auto-refreshes every 1 second

**Tab 2 — Backtesting**
- Symbol, timeframe, candle limit, RR ratio selectors
- Strategy dropdown: 6 options (5 individual + Compare All)
- Single strategy: metrics, accuracy badge, equity curve, trade chart, trade log
- Compare All: win-rate cards + equity curves for all 5 strategies side-by-side

**Tab 3 — Next Day Scenario**
- Fetches last 60 daily candles
- Generates 3 scenarios: Bull / Base / Bear
- Each scenario has: probability, target price, key levels, reasoning
- Floor pivot point calculation from last completed daily candle
- EMA alignment, RSI, MACD, candle pattern scoring

---

### 4.6 Alerts `[BUILT]`

| Alert Type         | Status   |
|--------------------|----------|
| Desktop notification | Enabled |
| Sound alert        | Disabled (configurable) |
| Telegram alert     | Optional (requires BOT_TOKEN + CHAT_ID) |

---

### 4.7 Backtesting Engine `[BUILT]`

Five strategies available:

**Strategy 1 — 200 MA Crossover**
- Entry: price crosses above/below 200-period MA
- Split-lot exit: 70% at 1:2 RR, 30% at 1:5 RR
- Tracks: FULL_WIN (both targets), PARTIAL_WIN (first target only), LOSS

**Strategy 2 — EMA Pullback (9 / 21 / 50)**
- Entry: price pulls back to EMA 21 while EMA 9 > EMA 21 > EMA 50 (uptrend)
- Confirmation: bullish candle on touch
- SL: below EMA 50; TP: 2× risk

**Strategy 3 — S/R Retest**
- Detects swing pivot levels (5-bar each side), clusters within 0.15%
- Requires ≥ 2 touches to confirm level
- Entry: clean break (close 0.05% beyond level) + retest bounce
- SL: 0.12% beyond level; TP: 1:2 RR

**Strategy 4 — VWAP + EMA Confluence**
- Session-anchored VWAP (daily reset at midnight UTC)
- Entry: price within 0.15% of VWAP, EMA 9 > EMA 21, RSI 40–65, closes above VWAP
- SL: VWAP − 1 ATR; TP: entry + 2× ATR

**Strategy 5 — Opening Range Breakout (ORB)**
- Opening range = High/Low of first 15 minutes of session
- Entry: first candle closing beyond range
- Daily trend filter: BUY only if day opens above prev close; SELL if below
- One trade per day; SL = opposite range side; TP = 2× range

**Compare All mode:**
- Runs all 5 strategies simultaneously
- Side-by-side win-rate summary cards
- 5 equity curves displayed (3 + 2 column layout)
- Full detail section per strategy below

Metrics tracked per strategy:
- Total trades, wins, losses, win rate
- Accuracy badge (Excellent ≥65%, Good ≥55%, Fair ≥45%, Poor <45%)
- Equity curve (cumulative P&L chart)
- Trade entry/exit chart overlay on price
- Trade log table (entry time, price, direction, result, P&L)

---

### 4.8 Next Day Scenario Analysis `[BUILT]`

Inputs:
- Last 60 daily candles
- EMA 9 / 21 / 50 on daily
- RSI 14 on daily
- MACD 12/26/9 on daily
- Last 2 candle types and body strength
- Bullish/Bearish Engulfing pattern detection

Outputs 3 weighted scenarios:
- Bull scenario (probability %, price target, key resistance)
- Base scenario (probability %, range, pivot levels)
- Bear scenario (probability %, price target, key support)

Key levels: Floor Pivot Points (PP, R1, R2, S1, S2) from last completed daily candle

---

## 5. System Architecture

```
Streamlit UI (dashboard.py)
       ↓
Signal Engine (signal_logic.py)
       ↓
Indicator Engine (indicators.py)
       ↓
Data Fetcher (data_fetcher.py)
       ↓
yfinance / ccxt / Twelve Data
```

Data refresh cycle:
- Fragment re-runs every 1 second
- Candle data refreshed every 5 seconds (intraday) / 60 seconds (1d)
- S/R levels refreshed every 2 minutes
- Chart does not re-animate between refreshes (uirevision)

---

## 6. Technical Stack

| Component        | Library / Tool            |
|------------------|---------------------------|
| Language         | Python 3.10+              |
| UI Framework     | Streamlit 1.55+           |
| Charting         | Plotly 6+                 |
| Data (Forex)     | yfinance                  |
| Data (Crypto)    | ccxt (Binance)            |
| Data (alt)       | Twelve Data (optional)    |
| Indicators       | ta (technical analysis)   |
| Data handling    | pandas, numpy             |
| Desktop alerts   | plyer                     |
| SSL fix          | truststore + PowerShell   |
| Version control  | Git (local)               |

---

## 7. Folder Structure

```
TradingProject/
├── main.py                    Entry point
├── requirements.txt
├── README.md                  Setup and launch instructions
├── SPEC.md                    This file
├── .gitignore
├── .vscode/
│   └── settings.json          VS Code workspace settings
├── config/
│   └── settings.py            All configuration parameters
├── data/
│   └── data_fetcher.py        Multi-source OHLCV fetcher + SSL fix
├── indicators/
│   └── indicators.py          RSI, EMA, MACD, BB, S/R levels
├── strategy/
│   ├── signal_logic.py        Live signal evaluation
│   ├── backtest.py            200 MA Crossover backtest
│   ├── ema_pullback.py        EMA Pullback (9/21/50) backtest
│   ├── sr_retest.py           S/R Retest backtest
│   ├── vwap_ema.py            VWAP + EMA Confluence backtest
│   ├── orb.py                 Opening Range Breakout backtest
│   └── scenario.py            Next day scenario analysis
├── alerts/
│   └── notifier.py            Desktop / sound / Telegram alerts
└── ui/
    └── dashboard.py           Streamlit dashboard (3 tabs)
```

---

## 8. Data Sources

| Source        | Use case          | Auth required |
|---------------|-------------------|---------------|
| yfinance      | Forex + Crypto    | None          |
| ccxt (Binance)| Crypto only       | None          |
| Twelve Data   | Forex + Crypto    | API key       |

Default: `yfinance`

Configurable via `config/settings.py → DATA_SOURCE`

---

## 9. Supported Timeframes

| Timeframe | Candles shown     | Cache TTL |
|-----------|-------------------|-----------|
| 1m        | Yesterday + today | 5 s       |
| 5m        | Yesterday + today | 5 s       |
| 15m       | Yesterday + today | 5 s       |
| 1h        | Yesterday + today | 5 s       |
| 1d        | Last 365 days     | 60 s      |

Primary focus: 1-minute chart, 5-minute expiry trades

---

## 10. Indicator Settings

| Indicator       | Parameter        | Value    |
|-----------------|------------------|----------|
| RSI             | Period           | 14       |
| EMA Fast        | Period           | 50       |
| EMA Slow        | Period           | 200      |
| MACD            | Fast / Slow / Sig| 12/26/9  |
| Bollinger Bands | Period / Std Dev | 20 / 2   |
| S/R Swing pivot | Bars each side   | 5        |
| S/R Min touches | Minimum          | 2        |

All configurable in `config/settings.py`

---

## 11. Configuration Settings

File: `config/settings.py`

| Setting                   | Default      | Description                        |
|---------------------------|--------------|------------------------------------|
| `DEFAULT_SYMBOL`          | EUR/USD      | Symbol shown on load               |
| `DEFAULT_TIMEFRAME`       | 1m           | Timeframe shown on load            |
| `DEFAULT_EXPIRY`          | 5            | Expiry minutes on load             |
| `CANDLE_LIMIT`            | 200          | Candles for backtesting            |
| `DATA_SOURCE`             | yfinance     | yfinance / ccxt / twelvedata       |
| `ENABLE_SOUND_ALERT`      | False        | Sound on signal                    |
| `ENABLE_DESKTOP_ALERT`    | True         | OS desktop notification            |
| `ENABLE_TELEGRAM_ALERT`   | False        | Telegram message on signal         |
| `TELEGRAM_BOT_TOKEN`      | ""           | Required for Telegram              |
| `TELEGRAM_CHAT_ID`        | ""           | Required for Telegram              |
| `ALLOW_MOCK_DATA_FALLBACK`| False        | Error if live data fails           |
| `TWELVEDATA_API_KEY`      | ""           | Required for Twelve Data source    |

---

## 12. SSL / Corporate Network

The app automatically handles corporate SSL inspection proxies via a 3-layer fix:

1. `truststore` — injects Windows cert store into Python's SSL
2. PowerShell — exports all trusted CA certs to a temp PEM file
3. Env vars — sets `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, `SSL_CERT_FILE`

No manual configuration required on a standard Windows corporate machine.

---

## 13. Logging

File: `signals.log`

Format:
```
2026-03-31 10:15:00 | EURUSD | BUY | Confidence: 78% | RSI oversold · Bullish candle at support
```

Log is displayed in the Signal Log expander (bottom of Live tab), showing the last 20 entries.

---

## 14. Performance

| Metric              | Target      | Actual          |
|---------------------|-------------|-----------------|
| UI refresh rate     | Every 1–5 s | Every 1 s       |
| Data fetch latency  | < 2 s       | ~0.5–1.5 s      |
| Chart stability     | No jumping  | Stable (uirevision) |
| S/R refresh         | Every 2 min | Every 2 min     |

---

## 15. Non-Goals

The system will NOT:

* Automatically place trades
* Connect directly to broker accounts
* Guarantee profit
* Provide financial advice

---

## 16. Roadmap

### Phase 1 — MVP `[COMPLETE]`
- [x] Live market data fetch
- [x] RSI, EMA, MACD, Bollinger Bands, S/R indicators
- [x] BUY / SELL / HOLD signal with confidence and reason
- [x] Streamlit dashboard (3 tabs)
- [x] Desktop + Telegram alerts
- [x] Signal logging

### Phase 2 — Backtesting `[COMPLETE]`
- [x] 200 MA Crossover strategy (split-lot 70/30)
- [x] EMA Pullback (9/21/50) strategy
- [x] S/R Retest strategy
- [x] VWAP + EMA Confluence strategy
- [x] Opening Range Breakout strategy
- [x] Compare All mode (side-by-side 5 strategies)
- [x] Win rate tracking
- [x] Equity curve visualization
- [x] Trade log table

### Phase 3 — Scenario Analysis `[COMPLETE]`
- [x] Next day scenario (Bull / Base / Bear)
- [x] Floor pivot point levels
- [x] Pattern detection (Engulfing)
- [x] Scenario probability scoring

### Phase 4 — ML & Pattern Recognition `[PLANNED]`
- [ ] Machine learning signal model
- [ ] Advanced candle pattern recognition
- [ ] Market regime detection (trending vs ranging)
- [ ] Strategy auto-selection based on regime

### Phase 5 — Risk Management `[PLANNED]`
- [ ] Risk per trade setting
- [ ] Maximum trades per day limit
- [ ] Stop trading after N consecutive losses
- [ ] Session time control (e.g., London / NY session only)

### Phase 6 — Cloud & Mobile `[PLANNED]`
- [ ] Cloud deployment (e.g., Railway, Render)
- [ ] Mobile push notifications
- [ ] Web dashboard accessible from phone
- [ ] Multi-device signal sync

---

## 17. Version History

| Version | Date       | Description                                      |
|---------|------------|--------------------------------------------------|
| v1.0    | 2026-03-31 | Full MVP + backtesting (5 strategies) + scenario |
