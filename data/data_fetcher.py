"""
Market data fetcher.
Supports yfinance (default), ccxt (Binance) and Twelve Data.
Returns a pandas DataFrame with columns: timestamp, open, high, low, close, volume.
"""

import os
import ssl
import base64
import tempfile
import atexit
import subprocess

import pandas as pd
import ccxt
import numpy as np

from config import settings


# ── SSL fix must be applied BEFORE yfinance / curl_cffi is imported ─────────

def _apply_ssl_fixes() -> None:
    """
    Fix SSL certificate verification on Windows corporate networks.

    Corporate proxies do SSL inspection with their own CA cert, which is
    trusted by the Windows cert store but NOT by Python's OpenSSL or
    curl_cffi's bundled libcurl.

    Three layers:
      1. truststore  → patches Python ssl for requests/aiohttp/ccxt.
      2. PowerShell  → exports ALL Windows trusted CAs (Root + CA stores,
                       LocalMachine + CurrentUser) to a temp PEM file.
      3. Env vars    → CURL_CA_BUNDLE, REQUESTS_CA_BUNDLE, SSL_CERT_FILE
                       are set so curl_cffi (yfinance) uses the PEM file.
    """
    # Layer 1 – inject Windows cert store into Python ssl
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    # Layer 2 – export Windows cert stores to PEM via PowerShell
    try:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".pem", delete=False, prefix="trading_ssl_"
        )
        tmp_path = tmp.name
        tmp.close()

        ps_script = (
            r"""
$stores = @('Cert:\LocalMachine\Root','Cert:\LocalMachine\CA',
            'Cert:\CurrentUser\Root', 'Cert:\CurrentUser\CA')
$lines = [System.Collections.Generic.List[string]]::new()
foreach ($s in $stores) {
    try {
        Get-ChildItem $s -ErrorAction SilentlyContinue | ForEach-Object {
            $b64 = [System.Convert]::ToBase64String(
                       $_.RawData,
                       [System.Base64FormattingOptions]::InsertLineBreaks)
            $lines.Add('-----BEGIN CERTIFICATE-----')
            $lines.Add($b64)
            $lines.Add('-----END CERTIFICATE-----')
        }
    } catch {}
}
"""
            + f"$lines | Out-File -FilePath '{tmp_path}' -Encoding ASCII"
        )

        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            timeout=30,
        )

        # Append certifi's well-known public CA bundle too
        try:
            import certifi
            with open(certifi.where(), "r") as cf:
                with open(tmp_path, "a") as tf:
                    tf.write("\n" + cf.read())
        except Exception:
            pass

        atexit.register(
            lambda p=tmp_path: os.unlink(p) if os.path.exists(p) else None
        )

        # Layer 3 – tell curl and requests to use our combined bundle
        os.environ["CURL_CA_BUNDLE"] = tmp_path
        os.environ["REQUESTS_CA_BUNDLE"] = tmp_path
        os.environ["SSL_CERT_FILE"] = tmp_path

    except Exception:
        pass


# Apply BEFORE importing yfinance so curl_cffi reads CURL_CA_BUNDLE correctly
_apply_ssl_fixes()

# yfinance must be imported AFTER SSL env vars are set
import yfinance as yf  # noqa: E402



# Mapping for Indian NSE indices to Yahoo Finance tickers
_INDIAN_INDEX_MAP: dict[str, str] = {
    "NIFTY50":     "^NSEI",
    "NIFTYBANK":   "^NSEBANK",
    "NIFTYIT":     "^CNXIT",
    "NIFTYMIDCAP": "^CNXMIDCAP",
    "NIFTYAUTO":   "^CNXAUTO",
    "NIFTYPHARMA": "^CNXPHARMA",
}


def _to_yfinance_symbol(symbol: str) -> str:
    """
    Convert project symbols to Yahoo Finance tickers.
    Examples:
      EUR/USD     -> EURUSD=X
      BTC/USDT    -> BTC-USD
      NIFTY50     -> ^NSEI
      RELIANCE    -> RELIANCE.NS
    """
    # Indian index
    if symbol in _INDIAN_INDEX_MAP:
        return _INDIAN_INDEX_MAP[symbol]
    # NSE stock (no '/' in name)
    if "/" not in symbol:
        return f"{symbol}.NS"
    # Forex / crypto
    base, quote = symbol.split("/")
    if quote in {"USD", "JPY", "EUR", "GBP", "AUD", "CAD", "CHF"}:
        return f"{base}{quote}=X"
    if quote == "USDT":
        return f"{base}-USD"
    return f"{base}-{quote}"


def _yfinance_fetch(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Yahoo Finance."""
    interval_map = {"1m": "1m", "3m": "2m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1w": "1wk", "1d": "1d"}
    period_map   = {"1m": "7d", "3m": "60d", "5m": "60d", "15m": "60d", "30m": "60d", "1h": "730d", "1w": "5y", "1d": "5y"}

    interval = interval_map.get(timeframe, "1m")
    period = period_map.get(timeframe, "7d")
    ticker = _to_yfinance_symbol(symbol)

    df = yf.download(
        tickers=ticker,
        interval=interval,
        period=period,
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"No data returned from yfinance for {symbol} ({ticker})")

    # yfinance may return MultiIndex columns when group_by behavior changes.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    ).reset_index()

    # yfinance index column is typically Datetime, sometimes Date.
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "timestamp"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "timestamp"})

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if "volume" not in df.columns:
        df["volume"] = 0

    # Keep unified schema and requested candle count.
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.tail(limit).reset_index(drop=True)
    return df


def _mock_fetch(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Generate synthetic OHLCV candles so UI remains usable offline."""
    freq_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h"}
    freq = freq_map.get(timeframe, "1min")
    end = pd.Timestamp.utcnow().floor("min")
    idx = pd.date_range(end=end, periods=limit, freq=freq, tz="UTC")

    base_price = 1.10 if symbol in {"EUR/USD", "GBP/USD", "AUD/USD"} else 100.0
    steps = np.random.normal(loc=0.0, scale=0.0015, size=limit)
    close = base_price + np.cumsum(steps)
    open_ = np.concatenate(([close[0]], close[:-1]))

    spread = np.abs(np.random.normal(loc=0.0008, scale=0.0004, size=limit))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = np.random.randint(100, 3000, size=limit)

    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


_CCXT_CRYPTO_QUOTES = {"USDT", "BTC", "ETH", "BUSD", "BNB", "USDC"}


def _ccxt_fetch(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance via ccxt (crypto only)."""
    _, quote = symbol.split("/")
    if quote not in _CCXT_CRYPTO_QUOTES:
        raise ValueError(
            f"ccxt/Binance does not carry {symbol} (forex — use yfinance or twelvedata)"
        )
    exchange = getattr(ccxt, settings.CCXT_EXCHANGE)({"enableRateLimit": True})
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def _twelvedata_fetch(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Twelve Data REST API."""
    import requests

    interval_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h"}
    interval = interval_map.get(timeframe, "1min")

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol.replace("/", ""),
        "interval": interval,
        "outputsize": limit,
        "apikey": settings.TWELVEDATA_API_KEY,
        "format": "JSON",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if "values" not in data:
        raise ValueError(f"Twelve Data error: {data.get('message', data)}")

    df = pd.DataFrame(data["values"])
    df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_candles(
    symbol: str = settings.DEFAULT_SYMBOL,
    timeframe: str = settings.DEFAULT_TIMEFRAME,
    limit: int = settings.CANDLE_LIMIT,
) -> pd.DataFrame:
    """
    Unified entry point.  Returns a DataFrame with columns:
        timestamp, open, high, low, close, volume
    """
    source = settings.DATA_SOURCE

    providers = {
        "yfinance": _yfinance_fetch,
        "ccxt": _ccxt_fetch,
        "twelvedata": _twelvedata_fetch,
    }

    if source not in providers:
        raise ValueError(f"Unknown DATA_SOURCE: {source}")

    order = [source] + [name for name in providers.keys() if name != source]
    errors = []

    for name in order:
        try:
            return providers[name](symbol, timeframe, limit)
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if settings.ALLOW_MOCK_DATA_FALLBACK:
        return _mock_fetch(symbol, timeframe, limit)

    raise ValueError("All data providers failed: " + " | ".join(errors))
