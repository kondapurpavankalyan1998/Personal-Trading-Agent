"""
Options flow analysis using yfinance options chains.

Detects unusual call / put activity to use as directional confirmation.
Forex and crypto pairs do not have their own listed options, so we map
each symbol to a liquid ETF proxy that trades on US exchanges.
"""

from __future__ import annotations

import math

import pandas as pd


# ── Symbol → ETF proxy mapping ────────────────────────────────────────────────
# These ETFs track the respective currencies / crypto assets and have
# actively-traded options chains that reflect institutional positioning.
_OPTIONS_MAP: dict[str, str] = {
    "EUR/USD":  "FXE",    # Invesco CurrencyShares Euro ETF
    "GBP/USD":  "FXB",    # Invesco CurrencyShares British Pound ETF
    "USD/JPY":  "FXY",    # Invesco CurrencyShares Japanese Yen ETF
    "AUD/USD":  "FXA",    # Invesco CurrencyShares Australian Dollar ETF
    "USD/CAD":  "FXC",    # Invesco CurrencyShares Canadian Dollar ETF
    "BTC/USDT": "IBIT",   # iShares Bitcoin Trust ETF
    "ETH/USDT": "ETHA",   # iShares Ethereum Trust ETF
}

_EMPTY: dict = {
    "pcr":       float("nan"),
    "bias":      "N/A",
    "signal":    "NEUTRAL",
    "unusual":   [],
    "call_vol":  0,
    "put_vol":   0,
    "call_oi":   0,
    "put_oi":    0,
    "proxy":     "",
    "expiry":    "",
    "available": False,
    "error":     None,
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_unusual(chain_df: pd.DataFrame, side: str, top_n: int = 3) -> list[dict]:
    """Return the top contracts where volume significantly exceeds open interest."""
    df = chain_df[chain_df["volume"].fillna(0) > 0].copy()
    if df.empty:
        return []
    df["vol_oi_ratio"] = df["volume"] / df["openInterest"].replace(0, float("nan"))
    df = df.dropna(subset=["vol_oi_ratio"])
    df = df.sort_values("vol_oi_ratio", ascending=False).head(top_n)

    result: list[dict] = []
    for _, row in df.iterrows():
        result.append({
            "type":     side,
            "strike":   round(float(row.get("strike", 0)), 2),
            "volume":   int(row.get("volume", 0)),
            "open_int": int(row.get("openInterest", 0)),
            "vol_oi":   round(float(row["vol_oi_ratio"]), 1),
            "impl_vol": round(float(row.get("impliedVolatility", 0)) * 100, 1),
        })
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def get_options_flow(symbol: str) -> dict:
    """
    Fetch the nearest-expiry options chain for the ETF proxy of *symbol*.

    Returns
    -------
    dict with keys:
        pcr        : float  – put / call volume ratio (nan if unavailable)
        bias       : str    – human-readable directional bias
        signal     : str    – "BUY" | "SELL" | "NEUTRAL"
        unusual    : list[dict] – top unusual-activity contracts
        call_vol   : int
        put_vol    : int
        call_oi    : int
        put_oi     : int
        proxy      : str    – ETF ticker used
        expiry     : str    – expiration date analysed
        available  : bool
        error      : str | None
    """
    proxy = _OPTIONS_MAP.get(symbol)
    if not proxy:
        r = dict(_EMPTY)
        r["error"] = f"No options proxy configured for '{symbol}'"
        return r

    try:
        import yfinance as yf          # lazy import

        tk          = yf.Ticker(proxy)
        expirations = tk.options

        if not expirations:
            r = dict(_EMPTY)
            r["proxy"] = proxy
            r["error"] = "No options expirations found for this proxy"
            return r

        # Nearest expiry is always the most liquid
        exp   = expirations[0]
        chain = tk.option_chain(exp)

        calls = chain.calls.copy()
        puts  = chain.puts.copy()

        call_vol = int(calls["volume"].fillna(0).sum())
        put_vol  = int(puts["volume"].fillna(0).sum())
        call_oi  = int(calls["openInterest"].fillna(0).sum())
        put_oi   = int(puts["openInterest"].fillna(0).sum())

        pcr = put_vol / call_vol if call_vol > 0 else float("nan")

        if math.isnan(pcr):
            bias, sig = "Neutral (no call volume data)", "NEUTRAL"
        elif pcr < 0.7:
            bias = f"Bullish — call-heavy flow (PCR {pcr:.2f} < 0.70)"
            sig  = "BUY"
        elif pcr > 1.3:
            bias = f"Bearish — put-heavy flow (PCR {pcr:.2f} > 1.30)"
            sig  = "SELL"
        else:
            bias = f"Neutral — balanced put/call ratio ({pcr:.2f})"
            sig  = "NEUTRAL"

        unusual = (
            _find_unusual(calls, "CALL", top_n=3) +
            _find_unusual(puts,  "PUT",  top_n=3)
        )
        unusual.sort(key=lambda x: x["vol_oi"], reverse=True)

        return {
            "pcr":       round(pcr, 3) if not math.isnan(pcr) else float("nan"),
            "bias":      bias,
            "signal":    sig,
            "unusual":   unusual[:5],
            "call_vol":  call_vol,
            "put_vol":   put_vol,
            "call_oi":   call_oi,
            "put_oi":    put_oi,
            "proxy":     proxy,
            "expiry":    exp,
            "available": True,
            "error":     None,
        }

    except Exception as exc:
        r = dict(_EMPTY)
        r["proxy"]     = proxy
        r["available"] = False
        r["error"]     = str(exc)
        return r
