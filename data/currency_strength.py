"""
Currency Strength Meter.

Computes relative strength for the 8 major currencies (EUR, USD, GBP, JPY,
AUD, CAD, CHF, NZD) by fetching recent daily candles across major cross-pairs
and aggregating percentage returns.

Usage
-----
    from data.currency_strength import get_currency_strength
    scores = get_currency_strength()   # dict[str, float]  — values 0–100
"""

from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from data.data_fetcher import fetch_candles

# ── Pair catalogue ────────────────────────────────────────────────────────────
# Each entry is (yfinance ticker, base_currency, quote_currency)
_PAIR_TABLE: list[tuple[str, str, str]] = [
    ("EURUSD=X", "EUR", "USD"),
    ("GBPUSD=X", "GBP", "USD"),
    ("USDJPY=X", "USD", "JPY"),
    ("AUDUSD=X", "AUD", "USD"),
    ("USDCAD=X", "USD", "CAD"),
    ("USDCHF=X", "USD", "CHF"),
    ("NZDUSD=X", "NZD", "USD"),
    ("EURGBP=X", "EUR", "GBP"),
    ("EURJPY=X", "EUR", "JPY"),
    ("GBPJPY=X", "GBP", "JPY"),
    ("AUDJPY=X", "AUD", "JPY"),
    ("CADJPY=X", "CAD", "JPY"),
    ("CHFJPY=X", "CHF", "JPY"),
    ("EURAUD=X", "EUR", "AUD"),
    ("GBPAUD=X", "GBP", "AUD"),
]

_CURRENCIES = ("EUR", "USD", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")


def get_currency_strength(lookback: int = 14) -> dict[str, float]:
    """
    Return relative strength for each major currency, normalised to 0–100.

    Method
    ------
    For each pair fetch ``lookback + 5`` daily candles and compute the total
    % return over the last ``lookback`` bars.  The base currency is credited
    with +return, the quote currency with −return.  Each currency's score is
    the average of its credits, then min-max scaled to 0–100.

    Parameters
    ----------
    lookback:
        Number of daily candles used to compute returns (default 14).

    Returns
    -------
    dict mapping currency code → strength score (0.0 – 100.0).
    Returns {cur: 50.0} for all currencies if all data fetches fail.
    """
    raw: dict[str, list[float]] = {c: [] for c in _CURRENCIES}

    for ticker, base, quote in _PAIR_TABLE:
        if base not in raw and quote not in raw:
            continue
        try:
            df = fetch_candles(ticker, "1d", lookback + 5)
            if df is None or len(df) < 2:
                continue
            closes = df["close"].dropna()
            if len(closes) < 2:
                continue
            pct = float(
                (closes.iloc[-1] - closes.iloc[max(-lookback, -len(closes))])
                / closes.iloc[max(-lookback, -len(closes))]
                * 100
            )
            if math.isnan(pct) or math.isinf(pct):
                continue
            if base in raw:
                raw[base].append(pct)
            if quote in raw:
                raw[quote].append(-pct)
        except Exception:
            continue

    strengths: dict[str, float] = {}
    for cur in _CURRENCIES:
        vals = raw[cur]
        strengths[cur] = sum(vals) / len(vals) if vals else 0.0

    # Normalise to 0–100
    min_s = min(strengths.values())
    max_s = max(strengths.values())
    span  = max_s - min_s
    if span < 1e-10:
        return {c: 50.0 for c in _CURRENCIES}

    return {c: round((v - min_s) / span * 100, 1) for c, v in strengths.items()}
