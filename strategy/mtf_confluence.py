"""
Multi-Timeframe (MTF) Signal Confluence Gate.

Evaluates the *same* symbol on up to 3 timeframes and requires at least
``settings.MTF_MIN_AGREEMENT`` of them to agree before boosting confidence.

Usage
-----
    from strategy.mtf_confluence import get_mtf_confluence

    result = get_mtf_confluence(symbol, primary_tf, expiry)
    # result["direction"]       "BUY" | "SELL" | "HOLD"
    # result["agreement"]       int  0-3  (how many TFs agree with primary)
    # result["bonus_score"]     float  (confidence bonus to add to primary signal)
    # result["tf_signals"]      dict  {tf: direction}
    # result["tf_confidence"]   dict  {tf: float}
    # result["label"]           str   UI-ready label e.g. "MTF 2/3 BUY [5m✅ 15m✅ 1h❌]"
"""

from __future__ import annotations

import pandas as pd

from config import settings
from data.data_fetcher import fetch_candles
from indicators.indicators import compute_all
from strategy.signal_logic import evaluate, Signal

# ── TF ladder: for each primary TF, which 3 TFs to evaluate ─────
_DEFAULT_LADDER: dict[str, list[str]] = {
    "1m":  ["1m",  "5m",  "15m"],
    "3m":  ["3m",  "15m", "1h"],
    "5m":  ["5m",  "15m", "1h"],
    "15m": ["15m", "1h",  "4h"],
    "30m": ["30m", "1h",  "4h"],
    "1h":  ["1h",  "4h",  "1d"],
    "4h":  ["4h",  "1d",  "1d"],
    "1d":  ["1d",  "1d",  "1d"],
}

# yfinance doesn't support 4h — substitute with 1h
_TF_FALLBACK: dict[str, str] = {"4h": "1h"}


def _resolve_tf(tf: str) -> str:
    return _TF_FALLBACK.get(tf, tf)


def get_mtf_confluence(
    symbol: str,
    primary_tf: str,
    expiry: int = 15,
) -> dict:
    """
    Evaluate *symbol* on the 3 TFs of the MTF ladder for *primary_tf*.

    Returns a result dict — see module docstring for keys.
    Never raises; returns a neutral result on any error.
    """
    enabled = getattr(settings, "MTF_CONFLUENCE_ENABLED", True)
    if not enabled:
        return _neutral(primary_tf)

    ladder_cfg = getattr(settings, "MTF_TF_LADDER", _DEFAULT_LADDER)
    tfs = ladder_cfg.get(primary_tf, _DEFAULT_LADDER.get(primary_tf, [primary_tf]))
    # deduplicate while preserving order
    seen: set = set()
    tfs_dedup: list[str] = []
    for t in tfs:
        rt = _resolve_tf(t)
        if rt not in seen:
            seen.add(rt)
            tfs_dedup.append(rt)

    tf_signals:    dict[str, str]   = {}
    tf_confidence: dict[str, float] = {}

    for tf in tfs_dedup:
        try:
            df = fetch_candles(symbol, tf, settings.CANDLE_LIMIT)
            if df is None or df.empty:
                tf_signals[tf]    = "HOLD"
                tf_confidence[tf] = 0.0
                continue
            df = compute_all(df)
            sig: Signal = evaluate(df, expiry)
            tf_signals[tf]    = sig.direction
            tf_confidence[tf] = float(sig.confidence)
        except Exception:
            tf_signals[tf]    = "HOLD"
            tf_confidence[tf] = 0.0

    # Determine primary direction from the first TF in the ladder
    primary_resolved = _resolve_tf(primary_tf)
    if primary_resolved in tf_signals:
        primary_dir = tf_signals[primary_resolved]
    elif tf_signals:
        primary_dir = list(tf_signals.values())[0]
    else:
        return _neutral(primary_tf)

    if primary_dir == "HOLD":
        return _neutral(primary_tf, tf_signals, tf_confidence)

    # Count agreement: how many non-primary TFs agree with primary direction
    agreeing = sum(
        1 for tf, d in tf_signals.items() if d == primary_dir
    )
    # Note: primary TF itself counts, so agreement range is 1-3

    min_agree = getattr(settings, "MTF_MIN_AGREEMENT", 2)

    # Bonus: +8 per agreeing TF beyond 1, capped at +20
    bonus_score = min(float((agreeing - 1) * 10), 20.0) if agreeing >= min_agree else 0.0

    # Build the UI label e.g. "MTF 2/3 BUY [5m✅ 15m✅ 1h❌]"
    checks = []
    for tf in tfs_dedup:
        icon = "✅" if tf_signals.get(tf) == primary_dir else "❌"
        checks.append(f"{tf}{icon}")
    label = f"MTF {agreeing}/{len(tfs_dedup)} {primary_dir} [{' '.join(checks)}]"

    return {
        "direction":      primary_dir,
        "agreement":      agreeing,
        "total_tfs":      len(tfs_dedup),
        "min_agreement":  min_agree,
        "confluence_met": agreeing >= min_agree,
        "bonus_score":    bonus_score,
        "tf_signals":     tf_signals,
        "tf_confidence":  tf_confidence,
        "label":          label,
    }


def _neutral(
    primary_tf: str,
    tf_signals:    dict | None = None,
    tf_confidence: dict | None = None,
) -> dict:
    label = f"MTF N/A [{primary_tf}]"
    return {
        "direction":      "HOLD",
        "agreement":      0,
        "total_tfs":      0,
        "min_agreement":  getattr(settings, "MTF_MIN_AGREEMENT", 2),
        "confluence_met": False,
        "bonus_score":    0.0,
        "tf_signals":     tf_signals or {},
        "tf_confidence":  tf_confidence or {},
        "label":          label,
    }
