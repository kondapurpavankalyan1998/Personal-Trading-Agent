"""
Market regime detection and strategy selection.

Regime is driven by the ADX value computed by indicators.add_adx():
  • ADX > 25  →  TRENDING   (momentum strategies work well)
  • ADX 20-25 →  VOLATILE   (wait for breakout confirmation)
  • ADX < 20  →  RANGING    (mean-reversion / S/R strategies work well)
"""

from __future__ import annotations

import pandas as pd


# ── Regime detection ────────────────────────────────────────────────────────


def detect_regime(df: pd.DataFrame) -> str:
    """
    Return the market regime for the latest bar.

    Returns
    -------
    'TRENDING' | 'VOLATILE' | 'RANGING' | 'UNKNOWN'
    """
    if "adx" not in df.columns or df["adx"].isna().all():
        return "UNKNOWN"

    adx = df["adx"].iloc[-1]
    if pd.isna(adx):
        return "UNKNOWN"
    if adx > 25:
        return "TRENDING"
    if adx >= 20:
        return "VOLATILE"
    return "RANGING"


# ── Strategy suggestion ──────────────────────────────────────────────────────

# Maps each regime to the backtest strategy name and a short rationale.
_REGIME_STRATEGY: dict[str, tuple[str, str]] = {
    "TRENDING":  ("EMA Pullback",       "Strong trend — ride momentum with EMA pullbacks"),
    "VOLATILE":  ("200 MA Crossover",   "Breakout confirmation with 200 MA context"),
    "RANGING":   ("S/R Retest",         "Price oscillates — trade reversals at key levels"),
    "UNKNOWN":   ("VWAP + EMA",         "Default balanced strategy"),
}


def suggest_strategy(regime: str) -> tuple[str, str]:
    """
    Return (strategy_name, rationale) for the given regime string.

    Example
    -------
    >>> suggest_strategy('TRENDING')
    ('EMA Pullback', 'Strong trend — ride momentum with EMA pullbacks')
    """
    return _REGIME_STRATEGY.get(regime, _REGIME_STRATEGY["UNKNOWN"])
