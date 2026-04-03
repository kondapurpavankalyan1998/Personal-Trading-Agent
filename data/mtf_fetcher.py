"""
Multi-timeframe (MTF) data helper.

Fetches a higher-timeframe DataFrame and runs all indicators on it,
so the live signal engine can use HTF trend context for filtering.
"""

from __future__ import annotations

import pandas as pd

from data.data_fetcher import fetch_candles
from indicators.indicators import compute_all

# Map each primary timeframe to the HTF to use for context
_HTF_MAP: dict[str, str] = {
    "1m":  "1h",
    "5m":  "1h",
    "15m": "4h",   # yfinance doesn't support 4h natively — falls back to 1h
    "1h":  "1d",
    "1d":  "1d",   # already daily — no higher TF
}

_HTF_CANDLES = 200  # how many HTF candles to fetch


def get_htf_df(symbol: str, primary_tf: str) -> pd.DataFrame | None:
    """
    Return a compute_all()-enriched DataFrame for the higher timeframe,
    or None if the fetch fails or primary_tf has no useful HTF.
    """
    htf = _HTF_MAP.get(primary_tf, "1h")
    if htf == primary_tf:
        return None  # no useful higher frame available

    # yfinance doesn't have a 4h interval — use 1h instead
    if htf == "4h":
        htf = "1h"

    try:
        df = fetch_candles(symbol, htf, _HTF_CANDLES)
        if df is None or df.empty:
            return None
        return compute_all(df)
    except Exception:
        return None
