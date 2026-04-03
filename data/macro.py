"""
Macro & fundamentals data layer.

All sources are free with optional API keys:
  · Fear & Greed Index  — api.alternative.me  (no key, unlimited)
  · FRED macro data     — api.stlouisfed.org  (free key, unlimited)
  · Alpha Vantage       — alphavantage.co     (free key, 25 req/day)
  · NSE FII/DII         — nseindia.com unofficial endpoint (no key)
"""

from __future__ import annotations

from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fear & Greed Index  (Crypto + general market mood)
# ─────────────────────────────────────────────────────────────────────────────

def get_fear_greed() -> dict:
    """
    Fetch the current Fear & Greed index from alternative.me.

    Returns
    -------
    dict with keys:
        value       : int   0-100  (0 = extreme fear, 100 = extreme greed)
        label       : str          e.g. "Greed", "Fear"
        timestamp   : str          ISO date string from the API
        error       : str | None
    """
    _empty: dict = {"value": None, "label": "Unknown", "timestamp": "", "error": None}
    try:
        import requests
        resp = requests.get(
            "https://api.alternative.me/fng/?limit=1&format=json",
            timeout=8,
        )
        if resp.status_code != 200:
            _empty["error"] = f"HTTP {resp.status_code}"
            return _empty
        data = resp.json().get("data", [{}])[0]
        val = int(data.get("value", 0))
        return {
            "value":     val,
            "label":     data.get("value_classification", "Unknown"),
            "timestamp": data.get("timestamp", ""),
            "error":     None,
        }
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty


def fear_greed_color(value: int | None) -> str:
    """Return a hex color for the given F&G value."""
    if value is None:
        return "#888888"
    if value >= 75:
        return "#26a69a"   # extreme greed — teal
    if value >= 55:
        return "#66bb6a"   # greed — green
    if value >= 45:
        return "#ffa726"   # neutral — amber
    if value >= 25:
        return "#ef9a9a"   # fear — light red
    return "#ef5350"       # extreme fear — red


# ─────────────────────────────────────────────────────────────────────────────
# 2. FRED Macro Indicators
# ─────────────────────────────────────────────────────────────────────────────

# Series IDs to names — extend freely
_FRED_SERIES: dict[str, str] = {
    "DFF":     "Fed Funds Rate (%)",
    "T10YIE":  "10-yr Inflation Expectation (%)",
    "DTWEXBGS":"US Dollar Index (Broad)",
    "BAMLH0A0HYM2": "US High-Yield Spread (bps)",
    "VIXCLS":  "VIX (CBOE Volatility)",
}


def get_fred_macro(fred_key: str = "", series_ids: list[str] | None = None) -> dict:
    """
    Fetch the latest value for each FRED series.

    Parameters
    ----------
    fred_key   : FRED API key (free at fred.stlouisfed.org).  Without a key
                 the request still works but is rate-limited to 1 req/s.
    series_ids : list of FRED series IDs.  Defaults to ``_FRED_SERIES``.

    Returns
    -------
    dict  {series_id: {"name": ..., "value": float | None, "date": str, "error": str | None}}
    """
    ids = series_ids or list(_FRED_SERIES.keys())
    results: dict[str, Any] = {}

    try:
        import requests
    except ImportError:
        for sid in ids:
            results[sid] = {"name": _FRED_SERIES.get(sid, sid), "value": None,
                            "date": "", "error": "requests not installed"}
        return results

    for sid in ids:
        name = _FRED_SERIES.get(sid, sid)
        params: dict[str, str] = {
            "series_id":       sid,
            "sort_order":      "desc",
            "limit":           "5",
            "file_type":       "json",
        }
        if fred_key:
            params["api_key"] = fred_key
        else:
            # public access without key (works but slower)
            params["api_key"] = "anonymous"
        try:
            resp = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params=params,
                timeout=10,
            )
            if resp.status_code != 200:
                results[sid] = {"name": name, "value": None, "date": "",
                                "error": f"HTTP {resp.status_code}"}
                continue
            obs = resp.json().get("observations", [])
            # FRED returns "." for missing values
            for ob in obs:
                raw = ob.get("value", ".")
                if raw != ".":
                    results[sid] = {
                        "name":  name,
                        "value": float(raw),
                        "date":  ob.get("date", ""),
                        "error": None,
                    }
                    break
            else:
                results[sid] = {"name": name, "value": None, "date": "", "error": "No data"}
        except Exception as exc:
            results[sid] = {"name": name, "value": None, "date": "", "error": str(exc)}

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. Alpha Vantage — Fundamentals (P/E, EPS, Market Cap)
# ─────────────────────────────────────────────────────────────────────────────

# Map dashboard symbols → Alpha Vantage tickers for Indian stocks
_AV_TICKER_MAP: dict[str, str] = {
    "RELIANCE":   "RELIANCE.BSE",
    "TCS":        "TCS.BSE",
    "INFY":       "INFY",             # listed on NYSE too
    "HDFCBANK":   "HDFCBANK.BSE",
    "ICICIBANK":  "ICICIBANK.BSE",
    "HINDUNILVR": "HINDUNILVR.BSE",
    "SBIN":       "SBIN.BSE",
    "WIPRO":      "WIT",              # NYSE ADR
    "LT":         "LT.BSE",
    "MARUTI":     "MARUTI.BSE",
    "AXISBANK":   "AXISBANK.BSE",
    "KOTAKBANK":  "KOTAKBANK.BSE",
    "BAJFINANCE": "BAJFINANCE.BSE",
    "TITAN":      "TITAN.BSE",
    "ASIANPAINT": "ASIANPAINT.BSE",
    "ULTRACEMCO": "ULTRACEMCO.BSE",
    "ONGC":       "ONGC.BSE",
    "NTPC":       "NTPC.BSE",
    "POWERGRID":  "POWERGRID.BSE",
    "SUNPHARMA":  "SUNPHARMA.BSE",
    # Forex / Crypto symbols don't have fundamentals — return empty
}

_FIELDS = [
    "Symbol", "Name", "Sector", "Industry",
    "MarketCapitalization", "PERatio", "ForwardPE",
    "EPS", "BookValue", "DividendYield",
    "52WeekHigh", "52WeekLow", "AnalystTargetPrice",
    "PriceToBookRatio", "EVToEBITDA",
]


def get_alpha_vantage_fundamentals(symbol: str, av_key: str = "") -> dict:
    """
    Fetch company overview from Alpha Vantage OVERVIEW endpoint.

    Returns
    -------
    dict with selected fields + ``error`` key.
    Forex / Crypto symbols return ``{"error": "Not applicable"}`` immediately.
    """
    _empty: dict = {k: None for k in _FIELDS}
    _empty["error"] = None

    # Skip non-equity symbols
    if "/" in symbol or symbol.startswith("NIFTY"):
        _empty["error"] = "Not applicable (index/forex/crypto)"
        return _empty

    if not av_key:
        _empty["error"] = "No Alpha Vantage key configured"
        return _empty

    av_ticker = _AV_TICKER_MAP.get(symbol, symbol)
    try:
        import requests
        resp = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "OVERVIEW", "symbol": av_ticker, "apikey": av_key},
            timeout=12,
        )
        if resp.status_code != 200:
            _empty["error"] = f"HTTP {resp.status_code}"
            return _empty
        data = resp.json()
        if "Note" in data:
            _empty["error"] = "Alpha Vantage rate limit reached"
            return _empty
        if not data.get("Symbol"):
            _empty["error"] = f"No data for {av_ticker}"
            return _empty
        result: dict = {k: data.get(k, "N/A") for k in _FIELDS}
        result["error"] = None
        return result
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty


# ─────────────────────────────────────────────────────────────────────────────
# 4. NSE FII / DII Activity  (unofficial endpoint — no key required)
# ─────────────────────────────────────────────────────────────────────────────

def get_nse_fii_dii() -> dict:
    """
    Fetch latest FII & DII net cash figures from NSE India's unofficial JSON endpoint.

    Returns
    -------
    dict with keys:
        date        : str
        fii_net     : float  (positive = net buyers, negative = net sellers, crore INR)
        dii_net     : float
        fii_buy     : float
        fii_sell    : float
        dii_buy     : float
        dii_sell    : float
        error       : str | None
    """
    _empty: dict = {
        "date": "", "fii_net": None, "dii_net": None,
        "fii_buy": None, "fii_sell": None,
        "dii_buy": None, "dii_sell": None,
        "error": None,
    }
    try:
        import requests
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Referer": "https://www.nseindia.com/",
            "Accept-Language": "en-US,en;q=0.9",
        }
        # NSE requires a session cookie from the main page first
        sess = requests.Session()
        sess.get("https://www.nseindia.com/", headers=headers, timeout=10)
        resp = sess.get(
            "https://www.nseindia.com/api/fiidiiTradeReact",
            headers=headers,
            timeout=10,
        )
        if resp.status_code != 200:
            _empty["error"] = f"NSE HTTP {resp.status_code}"
            return _empty
        rows = resp.json()
        if not rows:
            _empty["error"] = "Empty FII/DII response"
            return _empty
        # The endpoint returns a list; pick the first row (most recent trading day)
        row = rows[0] if isinstance(rows, list) else rows
        def _f(key: str) -> float | None:
            v = row.get(key, None)
            try:
                return float(str(v).replace(",", "")) if v not in (None, "", "-") else None
            except (TypeError, ValueError):
                return None
        return {
            "date":      str(row.get("date", "")).split("T")[0],
            "fii_net":   _f("fiiNetDum"),
            "dii_net":   _f("diiNetDum"),
            "fii_buy":   _f("fiiBuyValue"),
            "fii_sell":  _f("fiiSellValue"),
            "dii_buy":   _f("diiBuyValue"),
            "dii_sell":  _f("diiSellValue"),
            "error":     None,
        }
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty
