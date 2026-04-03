"""
Signal generation engine.
Evaluates the latest indicator row and returns a signal dict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

from config import settings


@dataclass
class Signal:
    direction: str          # "BUY" | "SELL" | "HOLD"
    expiry_minutes: int     # recommended expiry
    confidence: float       # 0-100
    reason: str             # human-readable explanation
    regime: str = "UNKNOWN" # market regime at signal time
    pattern: str = ""       # detected candle pattern (if any)
    stop_loss: float = 0.0  # ATR-based suggested stop
    take_profit: float = 0.0  # ATR-based suggested TP
    atr: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _near(price: float, level: float, tolerance_pct: float = 0.15) -> bool:
    """Return True if price is within tolerance_pct % of level."""
    if math.isnan(level) or level == 0:
        return False
    return abs(price - level) / level * 100 <= tolerance_pct


def _safe(val, default=float("nan")):
    """Return val if not NaN, else default."""
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return val


# Candle patterns that favour BUY
_BULLISH_PATTERNS = {"Hammer", "Bullish Engulfing", "Morning Star"}
# Candle patterns that favour SELL
_BEARISH_PATTERNS = {"Shooting Star", "Bearish Engulfing", "Evening Star"}
# Indecision patterns — reduce conviction
_NEUTRAL_PATTERNS = {"Doji"}

# Fibonacci levels that act as S/R
_FIB_LEVELS = ("fib_236", "fib_382", "fib_500", "fib_618", "fib_786")


def evaluate(df: pd.DataFrame, expiry: int = settings.DEFAULT_EXPIRY,
             htf_df: Optional[pd.DataFrame] = None) -> Signal:
    """
    Full-featured signal engine.

    Scoring sources (all additive):
    - RSI extremes (regime-weighted)
    - S/R proximity (regime-weighted)
    - Candle direction + named pattern bonus
    - MACD histogram direction (regime-weighted)
    - Bollinger Band touch
    - Stochastic RSI extremes
    - Ichimoku Cloud position + TK cross
    - Fibonacci level proximity
    - Volume spike confirmation (bonus) / low volume (penalty)
    - RSI & MACD divergence bonus
    - EMA trend alignment bonus (trending regime)
    - Higher-timeframe EMA200 alignment (if htf_df supplied)

    Confidence threshold:
    - VOLATILE (ADX 20-25): 55
    - Otherwise: 40

    ATR-based stop/TP levels included in returned Signal.
    """
    if df.empty or len(df) < 2:
        return Signal("HOLD", expiry, 0, "Not enough data")

    last = df.iloc[-1]

    # ── Extract indicator values ─────────────────────────────────────────────
    rsi        = _safe(last.get("rsi"),        50.0)
    close      = float(last["close"])
    support    = _safe(last.get("support"),    float("nan"))
    resistance = _safe(last.get("resistance"), float("nan"))
    candle     = int(_safe(last.get("candle_dir"), 0))
    macd_hist  = _safe(last.get("macd_hist"),  0.0)
    bb_lower   = _safe(last.get("bb_lower"),   float("nan"))
    bb_upper   = _safe(last.get("bb_upper"),   float("nan"))
    pattern    = str(last.get("pattern", "") or "")
    regime     = str(last.get("adx_regime", "ranging") or "ranging")
    adx_val    = _safe(last.get("adx"),        float("nan"))
    ema_fast   = _safe(last.get("ema_fast"),   float("nan"))
    ema_slow   = _safe(last.get("ema_slow"),   float("nan"))

    # Volume
    vol_ratio  = _safe(last.get("volume_ratio"), 1.0)
    vol_trend  = str(last.get("volume_trend", "normal") or "normal")
    obv        = _safe(last.get("obv"), float("nan"))

    # ATR
    atr_val    = _safe(last.get("atr"), float("nan"))
    sl_atr     = _safe(last.get("stop_loss_atr"), float("nan"))
    tp_atr     = _safe(last.get("tp_atr"),        float("nan"))

    # Stochastic RSI
    k          = _safe(last.get("stoch_rsi_k"), 0.5)
    d          = _safe(last.get("stoch_rsi_d"), 0.5)

    # Ichimoku
    above_cloud = bool(_safe(last.get("ichi_above_cloud"), False))
    below_cloud = bool(_safe(last.get("ichi_below_cloud"), False))
    tenkan      = _safe(last.get("ichi_tenkan"), float("nan"))
    kijun       = _safe(last.get("ichi_kijun"),  float("nan"))

    # Divergence
    rsi_bull_div  = int(_safe(last.get("rsi_bull_div"),  0))
    rsi_bear_div  = int(_safe(last.get("rsi_bear_div"),  0))
    macd_bull_div = int(_safe(last.get("macd_bull_div"), 0))
    macd_bear_div = int(_safe(last.get("macd_bear_div"), 0))

    # Supertrend / VWAP / Chart Pattern / SMC (extracted once, used in both buy & sell sections)
    st_dir    = int(_safe(last.get("supertrend_dir"), 0))
    vwap_val  = _safe(last.get("vwap"), float("nan"))
    chart_pat = str(last.get("chart_pattern") or "")
    candle_dir = candle  # alias for readability below

    # ── Regime-based base weights ────────────────────────────────────────────
    if regime == "trending":
        rsi_w, sr_w, candle_w, macd_w, bb_w = 15, 10, 20, 25, 8
        regime_label = "TRENDING"
    else:
        rsi_w, sr_w, candle_w, macd_w, bb_w = 30, 22, 18,  8, 8
        regime_label = "RANGING"

    # ── Pattern bonus ────────────────────────────────────────────────────────
    pattern_buy_bonus  = 15 if pattern in _BULLISH_PATTERNS else (-5 if pattern in _NEUTRAL_PATTERNS else 0)
    pattern_sell_bonus = 15 if pattern in _BEARISH_PATTERNS else (-5 if pattern in _NEUTRAL_PATTERNS else 0)

    # ── Volume multiplier ────────────────────────────────────────────────────
    # High volume: bonus +8 on aligned direction; low volume: -6 penalty
    vol_buy_bonus  = 8 if vol_trend == "high" else (-6 if vol_trend == "low" else 0)
    vol_sell_bonus = 8 if vol_trend == "high" else (-6 if vol_trend == "low" else 0)

    # ── HTF alignment (1h) ───────────────────────────────────────────────────
    htf_trend = 0  # 0 = neutral, 1 = bullish, -1 = bearish
    if htf_df is not None and not htf_df.empty:
        htf_last = htf_df.iloc[-1]
        htf_ema_f = _safe(htf_last.get("ema_fast"), float("nan"))
        htf_ema_s = _safe(htf_last.get("ema_slow"), float("nan"))
        if not math.isnan(htf_ema_f) and not math.isnan(htf_ema_s):
            htf_trend = 1 if htf_ema_f > htf_ema_s else -1

    # ── BUY scoring ──────────────────────────────────────────────────────────
    buy_score   = 0
    buy_reasons = []

    if not math.isnan(rsi) and rsi < settings.RSI_OVERSOLD:
        buy_score += rsi_w
        buy_reasons.append(f"RSI oversold ({rsi:.1f})")

    if _near(close, support):
        buy_score += sr_w
        buy_reasons.append("Near support")

    if candle == 1:
        buy_score += candle_w
        buy_reasons.append("Bullish candle")

    if not math.isnan(macd_hist) and macd_hist > 0:
        buy_score += macd_w
        buy_reasons.append("MACD positive")

    if not math.isnan(bb_lower) and close <= bb_lower:
        buy_score += bb_w
        buy_reasons.append("At lower BB")

    # Stochastic RSI oversold
    if not math.isnan(k) and k < 0.2:
        buy_score += 12
        buy_reasons.append(f"StochRSI oversold ({k*100:.0f})")

    # Ichimoku — price above cloud + bullish TK cross
    if above_cloud:
        buy_score += 12
        buy_reasons.append("Above Ichimoku cloud")
    if not math.isnan(tenkan) and not math.isnan(kijun) and tenkan > kijun:
        buy_score += 8
        buy_reasons.append("TK bullish cross")

    # Fibonacci proximity (price bouncing off a Fib support)
    for fib_col in _FIB_LEVELS:
        fib_val = _safe(last.get(fib_col), float("nan"))
        if _near(close, fib_val, 0.12) and close <= fib_val:
            buy_score += 10
            buy_reasons.append(f"Near Fib {fib_col[4:]}%")
            break  # only count once

    # Pattern bonus
    if pattern_buy_bonus > 0:
        buy_score += pattern_buy_bonus
        buy_reasons.append(f"Pattern: {pattern}")
    elif pattern_buy_bonus < 0:
        buy_score += pattern_buy_bonus  # Doji penalty

    # Volume bonus/penalty
    buy_score += vol_buy_bonus
    if vol_trend == "high":
        buy_reasons.append("Vol spike")
    elif vol_trend == "low":
        buy_reasons.append("Low vol ⚠")

    # Divergence bonus
    if rsi_bull_div or macd_bull_div:
        buy_score += 18
        buy_reasons.append("Bullish divergence")

    # EMA trend alignment
    if regime == "trending":
        if not math.isnan(ema_fast) and close > ema_fast:
            buy_score += 10
            buy_reasons.append("Above EMA")
        if not math.isnan(ema_fast) and not math.isnan(ema_slow) and ema_fast > ema_slow:
            buy_score += 8
            buy_reasons.append("EMA bullish stack")

    # HTF filter: if HTF is bearish, penalise buy signals
    if htf_trend == 1:
        buy_score += 12
        buy_reasons.append("1h trend UP")
    elif htf_trend == -1:
        buy_score -= 15

    # ── Supertrend ───────────────────────────────────────────────────────────
    if st_dir == 1:
        buy_score += 14
        buy_reasons.append("Supertrend bullish")
    elif st_dir == -1:
        buy_score -= 8

    # ── VWAP proximity ───────────────────────────────────────────────────────
    if _near(close, vwap_val, 0.15) and candle_dir == 1:
        buy_score += 10
        buy_reasons.append("VWAP support")

    # ── Pivot point proximity ────────────────────────────────────────────────
    pivot_s1 = _safe(last.get("pivot_s1"), float("nan"))
    if _near(close, pivot_s1, 0.15):
        buy_score += 8
        buy_reasons.append("Near Pivot S1")

    # ── Chart patterns (multi-bar) ───────────────────────────────────────────
    _BULL_CHART_PATTERNS = {"Inv Head & Shoulders", "Double Bottom", "Ascending Triangle"}
    if chart_pat in _BULL_CHART_PATTERNS:
        buy_score += 15
        buy_reasons.append(f"Pattern: {chart_pat}")

    # ── SMC signals ──────────────────────────────────────────────────────────
    if int(_safe(last.get("smc_bos_bull"), 0)) == 1:
        buy_score += 10
        buy_reasons.append("BOS bullish")
    if not math.isnan(_safe(last.get("smc_fvg_bull_hi"), float("nan"))):
        buy_score += 8
        buy_reasons.append("Bullish FVG")
    ob_bull_lo = _safe(last.get("smc_ob_bull_lo"), float("nan"))
    ob_bull_hi = _safe(last.get("smc_ob_bull_hi"), float("nan"))
    if not math.isnan(ob_bull_lo) and ob_bull_lo <= close <= ob_bull_hi:
        buy_score += 12
        buy_reasons.append("Bullish Order Block")

    # ── SELL scoring ─────────────────────────────────────────────────────────
    sell_score   = 0
    sell_reasons = []

    if not math.isnan(rsi) and rsi > settings.RSI_OVERBOUGHT:
        sell_score += rsi_w
        sell_reasons.append(f"RSI overbought ({rsi:.1f})")

    if _near(close, resistance):
        sell_score += sr_w
        sell_reasons.append("Near resistance")

    if candle == -1:
        sell_score += candle_w
        sell_reasons.append("Bearish candle")

    if not math.isnan(macd_hist) and macd_hist < 0:
        sell_score += macd_w
        sell_reasons.append("MACD negative")

    if not math.isnan(bb_upper) and close >= bb_upper:
        sell_score += bb_w
        sell_reasons.append("At upper BB")

    # Stochastic RSI overbought
    if not math.isnan(k) and k > 0.8:
        sell_score += 12
        sell_reasons.append(f"StochRSI overbought ({k*100:.0f})")

    # Ichimoku — price below cloud + bearish TK cross
    if below_cloud:
        sell_score += 12
        sell_reasons.append("Below Ichimoku cloud")
    if not math.isnan(tenkan) and not math.isnan(kijun) and tenkan < kijun:
        sell_score += 8
        sell_reasons.append("TK bearish cross")

    # Fibonacci — price at Fib resistance
    for fib_col in _FIB_LEVELS:
        fib_val = _safe(last.get(fib_col), float("nan"))
        if _near(close, fib_val, 0.12) and close >= fib_val:
            sell_score += 10
            sell_reasons.append(f"At Fib {fib_col[4:]}%")
            break

    # Pattern bonus
    if pattern_sell_bonus > 0:
        sell_score += pattern_sell_bonus
        sell_reasons.append(f"Pattern: {pattern}")
    elif pattern_sell_bonus < 0:
        sell_score += pattern_sell_bonus

    # Volume bonus/penalty
    sell_score += vol_sell_bonus
    if vol_trend == "high":
        sell_reasons.append("Vol spike")
    elif vol_trend == "low":
        sell_reasons.append("Low vol ⚠")

    # Divergence bonus
    if rsi_bear_div or macd_bear_div:
        sell_score += 18
        sell_reasons.append("Bearish divergence")

    # EMA trend alignment
    if regime == "trending":
        if not math.isnan(ema_fast) and close < ema_fast:
            sell_score += 10
            sell_reasons.append("Below EMA")
        if not math.isnan(ema_fast) and not math.isnan(ema_slow) and ema_fast < ema_slow:
            sell_score += 8
            sell_reasons.append("EMA bearish stack")

    # HTF filter
    if htf_trend == -1:
        sell_score += 12
        sell_reasons.append("1h trend DOWN")
    elif htf_trend == 1:
        sell_score -= 15

    # ── Supertrend ───────────────────────────────────────────────────────────
    st_dir = int(_safe(last.get("supertrend_dir"), 0))
    if st_dir == -1:
        sell_score += 14
        sell_reasons.append("Supertrend bearish")
    elif st_dir == 1:
        sell_score -= 8

    # ── VWAP proximity ───────────────────────────────────────────────────────
    vwap_val = _safe(last.get("vwap"), float("nan"))
    if _near(close, vwap_val, 0.15) and candle_dir == -1:
        sell_score += 10
        sell_reasons.append("VWAP resistance")

    # ── Pivot point proximity ────────────────────────────────────────────────
    pivot_r1 = _safe(last.get("pivot_r1"), float("nan"))
    if _near(close, pivot_r1, 0.15):
        sell_score += 8
        sell_reasons.append("Near Pivot R1")

    # ── Chart patterns (multi-bar) ───────────────────────────────────────────
    _BEAR_CHART_PATTERNS = {"Head & Shoulders", "Double Top", "Descending Triangle"}
    chart_pat = str(last.get("chart_pattern") or "")
    if chart_pat in _BEAR_CHART_PATTERNS:
        sell_score += 15
        sell_reasons.append(f"Pattern: {chart_pat}")

    # ── SMC signals ──────────────────────────────────────────────────────────
    if int(_safe(last.get("smc_bos_bear"), 0)) == 1:
        sell_score += 10
        sell_reasons.append("BOS bearish")
    if not math.isnan(_safe(last.get("smc_fvg_bear_hi"), float("nan"))):
        sell_score += 8
        sell_reasons.append("Bearish FVG")
    ob_bear_lo = _safe(last.get("smc_ob_bear_lo"), float("nan"))
    ob_bear_hi = _safe(last.get("smc_ob_bear_hi"), float("nan"))
    if not math.isnan(ob_bear_lo) and ob_bear_lo <= close <= ob_bear_hi:
        sell_score += 12
        sell_reasons.append("Bearish Order Block")

    # ── ATR-based stop/TP ────────────────────────────────────────────────────
    if not math.isnan(atr_val) and atr_val > 0:
        computed_sl = close - 1.5 * atr_val
        computed_tp = close + 2.5 * atr_val
        computed_sl_sell = close + 1.5 * atr_val
        computed_tp_sell = close - 2.5 * atr_val
    else:
        computed_sl = 0.0
        computed_tp = 0.0
        computed_sl_sell = 0.0
        computed_tp_sell = 0.0

    # ── Confidence threshold adapts to regime ────────────────────────────────
    is_volatile = (not math.isnan(adx_val)) and (20 <= adx_val <= 25)
    min_confidence = 55 if is_volatile else 40
    regime_display = "VOLATILE" if is_volatile else regime_label

    # ── Decision ─────────────────────────────────────────────────────────────
    if buy_score >= sell_score and buy_score >= min_confidence:
        reason = " + ".join(buy_reasons) + f"  [{regime_display}]"
        return Signal("BUY",  expiry, min(buy_score,  100), reason,
                      regime_display, pattern,
                      stop_loss=round(computed_sl, 5),
                      take_profit=round(computed_tp, 5),
                      atr=round(atr_val if not math.isnan(atr_val) else 0.0, 5))
    elif sell_score > buy_score and sell_score >= min_confidence:
        reason = " + ".join(sell_reasons) + f"  [{regime_display}]"
        return Signal("SELL", expiry, min(sell_score, 100), reason,
                      regime_display, pattern,
                      stop_loss=round(computed_sl_sell, 5),
                      take_profit=round(computed_tp_sell, 5),
                      atr=round(atr_val if not math.isnan(atr_val) else 0.0, 5))
    else:
        return Signal("HOLD", expiry, max(buy_score, sell_score),
                      f"No strong signal  [{regime_display}]",
                      regime_display, pattern)

