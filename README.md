# Trading Signal Agent v2.1

A real-time trading dashboard built with Streamlit, Plotly, and yfinance. Provides live signals with advanced technical analysis, multi-timeframe confirmation, multi-strategy backtesting, and next-day scenario analysis for **Forex, Crypto, and Indian NSE markets** (indices + stocks).

---

## Features

### Live Signals Tab
- Candlestick chart with **Bollinger Bands**, **EMA 50/200** overlays, **S/R levels** (15 m swing pivots), live price badge
- **Ichimoku Cloud** overlay — Tenkan/Kijun lines + shaded Senkou A/B cloud (bullish/bearish)
- **Fibonacci retracement levels** (23.6% / 38.2% / 50% / 61.8% / 78.6%) as dotted horizontal lines
- Chart displays **~1 week of historical data** per timeframe
- Signal panel: **BUY / SELL / HOLD** with confidence %, prediction horizon, and reason
- **Market regime detection** (TRENDING / RANGING / VOLATILE) with suggested strategy
- **Candle pattern recognition** (Hammer, Shooting Star, Doji, Engulfing, Morning/Evening Star)
- **Cascading Market → Symbol dropdown** — select Forex / Crypto / Indian Indices / Indian Stocks, then pick from the filtered symbol list
- Indicator panel: RSI, MACD, ADX, StochRSI, ATR Stop/TP, Volume, Ichimoku, Divergence alerts, HTF trend
- Signal cards: uniform fixed-height (72 px) layout across all rows — consistent alignment at all screen sizes
- Signal log (last 20 entries) — auto-refreshes every 1 second

### Backtesting Tab
- **Market dropdown** filters the symbol list before selecting — same UX as Live Signals tab
- 5 strategies + **Compare All** mode:
  - 200 MA Crossover, EMA Pullback (9/21/50), S/R Retest, VWAP + EMA Confluence, Opening Range Breakout
- Up to **10,000 candles**, full TIMEFRAMES list including 3m and 1d

### Next Day Scenario Tab
- Bull / Bear / Sideways scenario projections with key levels

### Multi-Symbol Scanner Tab
- **Market dropdown** filters symbols to scan (Forex / Crypto / Indian Indices / Indian Stocks)
- Colour-coded table: Signal · Confidence · Regime · Supertrend · Δ% · Price
- Signal heatmap view

### 🕯 Chart & Candle Patterns Tab *(new)*
- **Pattern Reference Gallery** — every pattern has a card with an **inline SVG diagram** + description + bias  
- **7 Candle Patterns** (1–3 bars): Hammer · Shooting Star · Doji · Bullish Engulfing · Bearish Engulfing · Morning Star · Evening Star  
- **11 Chart Patterns** (multi-bar): Head & Shoulders · Inv H&S · Double Top · Double Bottom · Triple Top · Triple Bottom · Ascending Triangle · Descending Triangle · Symmetrical Triangle · Rising Wedge · Falling Wedge  
- **Live scan**: select Market / Symbol / Timeframe / Candles → annotated Plotly chart with per-pattern markers, frequency table, and recent occurrences list

### Prediction Horizon
- **8 horizon options**: 1 min → 5 min → 15 min → 30 min → 1 hour → 4 hours → 8 hours → **1 day**
- Displayed in human-readable format; drives ATR-scaled stop-loss and take-profit targets

---

## Supported Markets

| Market | Symbols |
|---|---|
| **Forex** | EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD |
| **Crypto** | BTC/USDT, ETH/USDT |
| **Indian Indices** | NIFTY50, NIFTYBANK, NIFTYIT, NIFTYMIDCAP, NIFTYAUTO, NIFTYPHARMA |
| **Indian Stocks** | RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, HINDUNILVR, SBIN, WIPRO, LT, MARUTI, AXISBANK, KOTAKBANK, BAJFINANCE, TITAN, ASIANPAINT, ULTRACEMCO, ONGC, NTPC, POWERGRID, SUNPHARMA |

---

## Signal Engine

The signal evaluator (`strategy/signal_logic.py`) uses all of the following to compute a confidence score:

| Factor | Points |
|---|---|
| RSI oversold / overbought | ±15 |
| MACD histogram crossover | ±15 |
| EMA fast/slow alignment | ±8–10 |
| Bollinger Band squeeze/touch | ±10 |
| S/R level proximity | ±12 |
| StochRSI oversold / overbought | ±12 |
| Ichimoku cloud position | ±12 |
| Ichimoku TK cross | ±8 |
| Fibonacci level proximity | ±10 |
| Candle pattern bonus | ±5–15 |
| Volume spike bonus / low volume penalty | ±6–8 |
| RSI / MACD divergence | ±18 |
| HTF trend alignment | −15 to +12 |

Regime-aware weights: trending markets emphasise EMA/MACD; ranging markets emphasise RSI/S/R.  
Signal fires BUY/SELL when confidence ≥ 40 (volatile regime: ≥ 55).

---

## Requirements

- Python **3.10+** (tested on 3.12.10)
- Windows (SSL fix uses PowerShell to export corporate CA certs — works on standard Windows too)

---

## Setup & Launch

### 1. Clone / open the project

```
cd c:\Users\kondapur.pavan\TradingProject
```

### 2. Create a virtual environment (first time only)

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

> If you get a script execution error, run this once in an admin PowerShell:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### 4. Install dependencies (first time only)

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the app

```powershell
python -m streamlit run main.py --server.headless true
```

Then open your browser at:

```
http://localhost:8501
```

---

## Stopping the app

Press **Ctrl + C** in the terminal where Streamlit is running, or:

```powershell
Stop-Process -Name python -Force -ErrorAction SilentlyContinue
```

---

## Mobile / Push Notifications

Configure in `config/settings.py`:

| Setting | Description |
|---|---|
| `NTFY_TOPIC` | ntfy.sh topic name for free push notifications |
| `PUSHOVER_TOKEN` | Pushover application token |
| `PUSHOVER_USER` | Pushover user key |

Leave blank to disable. ntfy.sh requires no account — install the app and subscribe to your topic.

---

## Risk Management

The built-in `RiskManager` (`strategy/risk_manager.py`) enforces:

| Setting | Default | Description |
|---|---|---|
| `MAX_TRADES_PER_DAY` | `10` | Stops alerting after N signals per day |
| `MAX_CONSECUTIVE_LOSSES` | `3` | Halts trading after N consecutive losses |
| `RISK_PER_TRADE_PCT` | `2.0` | % of capital to risk per trade (informational) |
| `SESSION_FILTER` | `ALL` | Restrict signals to a trading session (`ALL` / `LONDON` / `NEW_YORK` / `ASIAN`) |

When a risk gate blocks a signal, the direction is downgraded to HOLD with a `[BLOCKED]` reason shown in the UI.

---

## Configuration

All tuneable parameters are in `config/settings.py`:

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_SYMBOL` | `EUR/USD` | Symbol shown on load |
| `DEFAULT_TIMEFRAME` | `5m` | Chart timeframe on load |
| `CANDLE_LIMIT` | `200` | Candles for backtesting |
| `EMA_FAST` | `50` | Fast EMA period |
| `EMA_SLOW` | `200` | Slow EMA period |
| `DATA_SOURCE` | `yfinance` | `yfinance` / `ccxt` / `twelvedata` |
| `ENABLE_SOUND_ALERT` | `False` | Desktop sound on signal |
| `ENABLE_DESKTOP_ALERT` | `True` | OS desktop notification |
| `ALLOW_MOCK_DATA_FALLBACK` | `False` | Error if live data fails |
| `TWELVEDATA_API_KEY` | `""` | Required only if using Twelve Data |

---

## Supported Symbols

**Forex:** EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD

**Crypto:** BTC/USDT, ETH/USDT

---

## Project Structure

```
TradingProject/
├── main.py                   # Entry point
├── requirements.txt
├── Dockerfile                # Docker image (python:3.12-slim)
├── config/
│   └── settings.py           # All configuration parameters + risk/alert settings
├── data/
│   ├── data_fetcher.py       # yfinance / ccxt / Twelve Data fetcher + SSL fix
│   └── mtf_fetcher.py        # Multi-timeframe (HTF) data fetcher
├── indicators/
│   └── indicators.py         # RSI, EMA, MACD, BB, ATR, StochRSI, Ichimoku,
│                             #   Fibonacci, OBV, volume ratio, divergence detection,
│                             #   7 candle patterns, 11 chart patterns, SMC, VPVR
├── strategy/
│   ├── signal_logic.py       # Live signal evaluation — all indicators + HTF alignment
│   ├── regime_selector.py    # Market regime detection (TRENDING/RANGING/VOLATILE)
│   ├── risk_manager.py       # Daily signal/loss limits, confidence gate
│   ├── backtest.py           # 200 MA Crossover backtest
│   ├── ema_pullback.py       # EMA Pullback (9/21/50) backtest
│   ├── sr_retest.py          # S/R Retest backtest
│   ├── vwap_ema.py           # VWAP + EMA Confluence backtest
│   ├── orb.py                # Opening Range Breakout backtest
│   └── scenario.py           # Next day scenario analysis
├── alerts/
│   └── notifier.py           # Desktop / sound / ntfy / Pushover alerts
└── ui/
    └── dashboard.py          # Streamlit dashboard (9 tabs)
```

---

## Higher-Timeframe (HTF) Mapping

The MTF fetcher automatically selects the HTF to validate the primary timeframe trend:

| Primary TF | HTF Used |
|---|---|
| 1m | 1h |
| 5m | 1h |
| 15m | 1h |
| 1h | 1d |
| 1d | 1d |

A +12 confidence bonus is added when the primary signal aligns with the HTF trend; a −15 penalty is applied when counter-trend.

---

## Running with Docker

```powershell
docker build -t trading-agent .
docker run -p 8501:8501 trading-agent
```

Then open `http://localhost:8501`.

---

## Deploy Externally (Recommended)

### Option 1: Render (simple for small traffic)

This repo includes [render.yaml](render.yaml), so deployment is one-click after connecting GitHub.

Steps:
1. Push this project to GitHub.
2. In Render: New + -> Blueprint.
3. Select this repository and deploy.
4. Render builds from [Dockerfile](Dockerfile) and gives you a public URL.

Notes:
1. Use Starter plan for basic crowd.
2. Keep `--server.address 0.0.0.0` and `--server.port 8501` (already set in [Dockerfile](Dockerfile)).

### Option 2: Railway

Steps:
1. Push to GitHub.
2. Create New Project in Railway from the repo.
3. Railway auto-detects [Dockerfile](Dockerfile) and deploys.
4. Open the generated public domain.

### Security for external usage

Before sharing the URL publicly:
1. Keep API keys empty in [config/settings.py](config/settings.py) unless required.
2. Do not expose write/admin endpoints (this app currently has none).
3. Consider adding a simple login gate if sharing outside trusted users.

---

## Corporate Network / SSL Notes

The app automatically handles corporate SSL inspection proxies. It:
1. Injects the Windows cert store into Python's SSL via `truststore`
2. Exports all trusted CA certs to a temp PEM file via PowerShell
3. Sets `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, `SSL_CERT_FILE` so yfinance works

No manual configuration needed on a standard Windows corporate machine.
