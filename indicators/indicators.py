"""
Technical indicator calculations.
All functions accept a DataFrame with OHLCV columns and return the same
DataFrame with extra indicator columns appended.
"""

import numpy as np
import pandas as pd
import ta

from config import settings


def add_rsi(df: pd.DataFrame) -> pd.DataFrame:
    df["rsi"] = ta.momentum.RSIIndicator(
        close=df["close"], window=settings.RSI_PERIOD
    ).rsi()
    return df


def add_ema(df: pd.DataFrame) -> pd.DataFrame:
    df["ema_fast"] = ta.trend.EMAIndicator(
        close=df["close"], window=settings.EMA_FAST
    ).ema_indicator()
    df["ema_slow"] = ta.trend.EMAIndicator(
        close=df["close"], window=settings.EMA_SLOW
    ).ema_indicator()
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    macd = ta.trend.MACD(
        close=df["close"],
        window_slow=settings.MACD_SLOW,
        window_fast=settings.MACD_FAST,
        window_sign=settings.MACD_SIGNAL,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    return df


def add_bollinger(df: pd.DataFrame) -> pd.DataFrame:
    bb = ta.volatility.BollingerBands(
        close=df["close"],
        window=settings.BB_PERIOD,
        window_dev=settings.BB_STD,
    )
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_middle"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()
    return df


def add_support_resistance(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """Rolling min/max as simple support/resistance proxy."""
    df["support"] = df["low"].rolling(window=lookback).min()
    df["resistance"] = df["high"].rolling(window=lookback).max()
    return df


def detect_candle_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """
    Candle analysis:
      candle_dir   : +1 bullish, -1 bearish, 0 neutral
      pattern      : named pattern string for the latest candle
    Patterns detected: Hammer, Shooting Star, Doji, Bullish Engulfing,
                       Bearish Engulfing, Morning Star (3-bar), Evening Star (3-bar)
    """
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]

    body      = (c - o).abs()
    avg_body  = body.rolling(window=10).mean()
    candle_rng = h - l

    # Basic direction
    df["candle_dir"] = 0
    df.loc[(c - o) >  avg_body * 0.3, "candle_dir"] =  1
    df.loc[(c - o) < -avg_body * 0.3, "candle_dir"] = -1

    # Named pattern (computed row-by-row on the last few candles only for speed)
    patterns = [""] * len(df)
    for i in range(2, len(df)):
        o0, h0, l0, c0 = o.iloc[i],   h.iloc[i],   l.iloc[i],   c.iloc[i]
        o1, h1, l1, c1 = o.iloc[i-1], h.iloc[i-1], l.iloc[i-1], c.iloc[i-1]
        o2, h2, l2, c2 = o.iloc[i-2], h.iloc[i-2], l.iloc[i-2], c.iloc[i-2]
        b0 = abs(c0 - o0)
        r0 = h0 - l0 if (h0 - l0) > 0 else 1e-9
        upper_wick0 = h0 - max(o0, c0)
        lower_wick0 = min(o0, c0) - l0

        # Doji — body < 10 % of range
        if b0 < 0.1 * r0:
            patterns[i] = "Doji"
        # Hammer — bullish reversal: small body at top, long lower wick
        elif lower_wick0 >= 2 * b0 and upper_wick0 <= 0.3 * b0 and c1 < o1:
            patterns[i] = "Hammer"
        # Shooting Star — bearish reversal: small body at bottom, long upper wick
        elif upper_wick0 >= 2 * b0 and lower_wick0 <= 0.3 * b0 and c1 > o1:
            patterns[i] = "Shooting Star"
        # Bullish Engulfing
        elif c1 < o1 and c0 > o0 and c0 >= o1 and o0 <= c1:
            patterns[i] = "Bullish Engulfing"
        # Bearish Engulfing
        elif c1 > o1 and c0 < o0 and c0 <= o1 and o0 >= c1:
            patterns[i] = "Bearish Engulfing"
        # Morning Star (3-bar bullish reversal)
        elif (c2 < o2 and                         # bar-2 bearish
              abs(c1 - o1) < 0.3 * avg_body.iloc[i] and  # bar-1 small body
              c0 > o0 and c0 > (o2 + c2) / 2):   # bar-0 closes above midpoint
            patterns[i] = "Morning Star"
        # Evening Star (3-bar bearish reversal)
        elif (c2 > o2 and
              abs(c1 - o1) < 0.3 * avg_body.iloc[i] and
              c0 < o0 and c0 < (o2 + c2) / 2):
            patterns[i] = "Evening Star"

    df["pattern"] = patterns
    return df


def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Add ADX (Average Directional Index) for market regime detection.
      adx        : trend strength (>25 = trending, <20 = ranging)
      adx_regime : 'trending' or 'ranging'
    """
    try:
        adx_ind = ta.trend.ADXIndicator(
            high=df["high"], low=df["low"], close=df["close"], window=period
        )
        df["adx"] = adx_ind.adx()
    except Exception:
        df["adx"] = float("nan")

    df["adx_regime"] = df["adx"].apply(
        lambda v: "trending" if (not pd.isna(v) and v > 25) else "ranging"
    )
    return df


def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume-based indicators:
      volume_sma    : 20-bar SMA of volume
      volume_ratio  : current volume / volume_sma  (>1.5 = spike)
      obv           : On Balance Volume
      volume_trend  : 'high' | 'normal' | 'low'
    """
    if "volume" not in df.columns or df["volume"].isna().all():
        for col in ("volume_sma", "volume_ratio", "obv", "volume_trend"):
            df[col] = float("nan")
        return df

    vol = df["volume"].fillna(0)
    df["volume_sma"] = vol.rolling(window=20).mean()
    df["volume_ratio"] = vol / df["volume_sma"].replace(0, float("nan"))

    try:
        df["obv"] = ta.volume.OnBalanceVolumeIndicator(
            close=df["close"], volume=vol
        ).on_balance_volume()
    except Exception:
        df["obv"] = float("nan")

    def _vtrend(r):
        if pd.isna(r):
            return "normal"
        if r >= 1.5:
            return "high"
        if r < 0.7:
            return "low"
        return "normal"

    df["volume_trend"] = df["volume_ratio"].apply(_vtrend)
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    ATR (Average True Range) for volatility measurement.
      atr           : raw ATR value
      atr_pct       : ATR as % of close price
      stop_loss_atr : suggested stop = close - 1.5×ATR (for longs)
      tp_atr        : suggested take-profit = close + 2.5×ATR (for longs)
    """
    try:
        df["atr"] = ta.volatility.AverageTrueRange(
            high=df["high"], low=df["low"], close=df["close"], window=period
        ).average_true_range()
    except Exception:
        df["atr"] = float("nan")

    df["atr_pct"] = df["atr"] / df["close"] * 100
    df["stop_loss_atr"] = df["close"] - 1.5 * df["atr"]
    df["tp_atr"]        = df["close"] + 2.5 * df["atr"]
    return df


def add_stoch_rsi(df: pd.DataFrame, period: int = 14, smooth1: int = 3, smooth2: int = 3) -> pd.DataFrame:
    """
    Stochastic RSI oscillator — more sensitive than plain RSI.
      stoch_rsi_k : %K line (0-1 range, multiply by 100 for display)
      stoch_rsi_d : %D line (signal)
    """
    try:
        srsi = ta.momentum.StochRSIIndicator(
            close=df["close"], window=period,
            smooth1=smooth1, smooth2=smooth2
        )
        df["stoch_rsi_k"] = srsi.stochrsi_k()
        df["stoch_rsi_d"] = srsi.stochrsi_d()
    except Exception:
        df["stoch_rsi_k"] = float("nan")
        df["stoch_rsi_d"] = float("nan")
    return df


def add_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ichimoku Cloud components:
      ichi_tenkan  : Tenkan-sen (Conversion Line, 9-period)
      ichi_kijun   : Kijun-sen  (Base Line, 26-period)
      ichi_senkou_a: Senkou Span A (leading, avg of Tenkan+Kijun)
      ichi_senkou_b: Senkou Span B (leading, 52-period midpoint)
      ichi_chikou  : Chikou Span  (lagging close)
      ichi_above_cloud : True if close > both Senkou spans
    """
    try:
        ichi = ta.trend.IchimokuIndicator(
            high=df["high"], low=df["low"],
            window1=9, window2=26, window3=52
        )
        df["ichi_tenkan"]   = ichi.ichimoku_conversion_line()
        df["ichi_kijun"]    = ichi.ichimoku_base_line()
        df["ichi_senkou_a"] = ichi.ichimoku_a()
        df["ichi_senkou_b"] = ichi.ichimoku_b()
        df["ichi_chikou"]   = df["close"].shift(-26)

        cloud_top = df[["ichi_senkou_a", "ichi_senkou_b"]].max(axis=1)
        cloud_bot = df[["ichi_senkou_a", "ichi_senkou_b"]].min(axis=1)
        df["ichi_above_cloud"] = df["close"] > cloud_top
        df["ichi_below_cloud"] = df["close"] < cloud_bot
        df["ichi_cloud_top"]   = cloud_top
        df["ichi_cloud_bot"]   = cloud_bot
    except Exception:
        for col in ("ichi_tenkan", "ichi_kijun", "ichi_senkou_a", "ichi_senkou_b",
                    "ichi_chikou", "ichi_above_cloud", "ichi_below_cloud",
                    "ichi_cloud_top", "ichi_cloud_bot"):
            df[col] = float("nan")
    return df


def add_fibonacci(df: pd.DataFrame, lookback: int = 100) -> pd.DataFrame:
    """
    Fibonacci retracement levels computed from the swing high/low
    over the last `lookback` bars.

    Columns added (scalar values broadcast to every row for easy access):
      fib_high, fib_low, fib_0, fib_236, fib_382, fib_500, fib_618, fib_786, fib_100
    """
    window = df.tail(lookback) if len(df) >= lookback else df
    hi = float(window["high"].max())
    lo = float(window["low"].min())
    diff = hi - lo

    df["fib_high"]  = hi
    df["fib_low"]   = lo
    df["fib_0"]     = hi
    df["fib_236"]   = hi - 0.236 * diff
    df["fib_382"]   = hi - 0.382 * diff
    df["fib_500"]   = hi - 0.500 * diff
    df["fib_618"]   = hi - 0.618 * diff
    df["fib_786"]   = hi - 0.786 * diff
    df["fib_100"]   = lo
    return df


def detect_divergence(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Detect RSI and MACD divergence over the last `lookback` bars.

    Columns added (on the latest bar only — prior bars stay 0):
      rsi_bull_div  : +1 if bullish RSI divergence detected, else 0
      rsi_bear_div  : -1 if bearish RSI divergence detected, else 0
      macd_bull_div : +1 if bullish MACD-hist divergence, else 0
      macd_bear_div : -1 if bearish MACD-hist divergence, else 0

    Bullish divergence  : price makes LOWER low, indicator makes HIGHER low
    Bearish divergence  : price makes HIGHER high, indicator makes LOWER high
    """
    for col in ("rsi_bull_div", "rsi_bear_div", "macd_bull_div", "macd_bear_div"):
        df[col] = 0

    if len(df) < lookback + 2:
        return df

    window = df.tail(lookback)
    price_hi = float(window["close"].max())
    price_lo = float(window["close"].min())
    curr_close = float(df["close"].iloc[-1])
    prev_close = float(window["close"].iloc[0])

    # ── RSI divergence ────────────────────────────────────────
    if "rsi" in df.columns:
        rsi_now = df["rsi"].iloc[-1]
        rsi_win = window["rsi"]
        if not pd.isna(rsi_now) and not rsi_win.isna().all():
            rsi_hi = float(rsi_win.max())
            rsi_lo = float(rsi_win.min())
            rsi_prev = float(rsi_win.iloc[0])

            # Bullish: price lower low, RSI higher low
            if curr_close < prev_close and rsi_now > rsi_prev:
                df.iloc[-1, df.columns.get_loc("rsi_bull_div")] = 1
            # Bearish: price higher high, RSI lower high
            if curr_close > prev_close and rsi_now < rsi_prev:
                df.iloc[-1, df.columns.get_loc("rsi_bear_div")] = -1

    # ── MACD histogram divergence ─────────────────────────────
    if "macd_hist" in df.columns:
        mh_now = df["macd_hist"].iloc[-1]
        mh_win = window["macd_hist"]
        if not pd.isna(mh_now) and not mh_win.isna().all():
            mh_prev = float(mh_win.iloc[0])
            if curr_close < prev_close and mh_now > mh_prev:
                df.iloc[-1, df.columns.get_loc("macd_bull_div")] = 1
            if curr_close > prev_close and mh_now < mh_prev:
                df.iloc[-1, df.columns.get_loc("macd_bear_div")] = -1

    return df


def find_sr_levels(
    df:          pd.DataFrame,
    lookback:    int   = 5,       # bars each side for pivot detection
    merge_pct:   float = 0.0012,  # cluster levels within 0.12 % of each other
    max_levels:  int   = 8,       # return up to this many strongest levels
) -> list[tuple[float, str, int]]:
    """
    Identify key support and resistance levels via swing-pivot detection.

    Algorithm
    ---------
    1. Find pivot highs (local high with `lookback` bars higher on each side)
       and pivot lows (local low with `lookback` bars lower on each side).
    2. Cluster nearby pivots within `merge_pct` of each other.
    3. Score each cluster by how many candles touched (high/low within tolerance).
    4. Return the `max_levels` most-touched levels, each classified as
       'support' (below current close) or 'resistance' (above current close).

    Returns
    -------
    List of (price, kind, touch_count) sorted by price descending.
    """
    if len(df) < lookback * 3 + 2:
        return []

    highs = df["high"].values.astype(float)
    lows  = df["low"].values.astype(float)
    n     = len(df)

    pivots: list[float] = []
    for i in range(lookback, n - lookback):
        h = highs[i]
        l = lows[i]
        # Pivot high — higher than all bars in the lookback window on both sides
        if h >= highs[i - lookback : i].max() and h >= highs[i + 1 : i + lookback + 1].max():
            pivots.append(h)
        # Pivot low — lower than all bars in the lookback window on both sides
        if l <= lows[i - lookback : i].min() and l <= lows[i + 1 : i + lookback + 1].min():
            pivots.append(l)

    if not pivots:
        return []

    # Sort all pivot prices and cluster nearby ones
    pivots_sorted = sorted(set(pivots))
    clusters: list[list[float]] = [[pivots_sorted[0]]]
    for p in pivots_sorted[1:]:
        center = sum(clusters[-1]) / len(clusters[-1])
        if center > 0 and abs(p - center) / center <= merge_pct:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    # Score each cluster: count how many candle extremes touched the level
    scored: list[tuple[float, int]] = []
    for cl in clusters:
        center = sum(cl) / len(cl)
        tol    = center * merge_pct
        touches = int(sum(
            1 for i in range(n)
            if abs(highs[i] - center) <= tol or abs(lows[i] - center) <= tol
        ))
        scored.append((center, touches))

    # Keep the N most-touched levels
    scored.sort(key=lambda x: -x[1])
    top = scored[:max_levels]

    # Classify vs current close and sort by price descending
    current = float(df["close"].iloc[-1])
    result = [
        (price, "resistance" if price > current else "support", touches)
        for price, touches in top
    ]
    result.sort(key=lambda x: -x[0])
    return result


# ── Supertrend ───────────────────────────────────────────────────────────────

def add_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """ATR-based Supertrend. Adds 'supertrend' (price level) and
    'supertrend_dir' (+1 = price above = bullish, -1 = price below = bearish)."""
    if "atr" not in df.columns:
        df = add_atr(df, period)

    close_arr = df["close"].values.astype(float)
    high_arr  = df["high"].values.astype(float)
    low_arr   = df["low"].values.astype(float)
    atr_arr   = df["atr"].values.astype(float)

    n     = len(df)
    hl2   = (high_arr + low_arr) / 2
    raw_u = hl2 + multiplier * atr_arr
    raw_l = hl2 - multiplier * atr_arr

    upper   = raw_u.copy()
    lower   = raw_l.copy()
    st_line = np.zeros(n, dtype=float)
    st_dir  = np.ones(n, dtype=int)

    st_line[0] = upper[0]
    st_dir[0]  = -1

    for i in range(1, n):
        upper[i] = raw_u[i] if (raw_u[i] < upper[i-1] or close_arr[i-1] > upper[i-1]) else upper[i-1]
        lower[i] = raw_l[i] if (raw_l[i] > lower[i-1] or close_arr[i-1] < lower[i-1]) else lower[i-1]

        if st_line[i-1] == upper[i-1]:          # was bearish
            if close_arr[i] > upper[i]:
                st_dir[i]  =  1
                st_line[i] = lower[i]
            else:
                st_dir[i]  = -1
                st_line[i] = upper[i]
        else:                                    # was bullish
            if close_arr[i] < lower[i]:
                st_dir[i]  = -1
                st_line[i] = upper[i]
            else:
                st_dir[i]  =  1
                st_line[i] = lower[i]

    df["supertrend"]     = st_line
    df["supertrend_dir"] = st_dir
    return df


# ── Session-Anchored VWAP ────────────────────────────────────────────────────

def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Session-anchored VWAP (resets each calendar day). Adds 'vwap' column."""
    if "volume" not in df.columns or df["volume"].isna().all():
        df["vwap"] = float("nan")
        return df

    typical = (df["high"] + df["low"] + df["close"]) / 3
    tpv     = typical * df["volume"].fillna(0)

    if "timestamp" in df.columns:
        dates      = pd.to_datetime(df["timestamp"]).dt.date
        df["_vd"]  = dates
        df["_tpv"] = tpv
        df["_v"]   = df["volume"].fillna(0)
        df["vwap"] = (
            df.groupby("_vd")["_tpv"].cumsum()
            / df.groupby("_vd")["_v"].cumsum().replace(0, float("nan"))
        )
        df.drop(columns=["_vd", "_tpv", "_v"], inplace=True, errors="ignore")
    else:
        df["vwap"] = tpv.cumsum() / df["volume"].fillna(0).cumsum().replace(0, float("nan"))

    return df


# ── Pivot Points ─────────────────────────────────────────────────────────────

def add_pivot_points(df: pd.DataFrame) -> pd.DataFrame:
    """Floor pivot points from previous session's H/L/C.
    Adds pivot_pp, pivot_r1–r3, pivot_s1–s3."""
    _pp_cols = ["pivot_pp", "pivot_r1", "pivot_r2", "pivot_r3",
                "pivot_s1", "pivot_s2", "pivot_s3"]
    for c in _pp_cols:
        df[c] = float("nan")

    if len(df) < 2:
        return df

    if "timestamp" in df.columns:
        tmp = df.copy()
        tmp["_date"] = pd.to_datetime(tmp["timestamp"]).dt.date
        daily = (
            tmp.groupby("_date")
            .agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
            .reset_index()
        )
        if len(daily) < 2:
            return df
        for i in range(1, len(daily)):
            H = float(daily["dh"].iloc[i - 1])
            L = float(daily["dl"].iloc[i - 1])
            C = float(daily["dc"].iloc[i - 1])
            PP = (H + L + C) / 3
            mask = pd.to_datetime(df["timestamp"]).dt.date == daily["_date"].iloc[i]
            df.loc[mask, "pivot_pp"] = PP
            df.loc[mask, "pivot_r1"] = 2 * PP - L
            df.loc[mask, "pivot_r2"] = PP + (H - L)
            df.loc[mask, "pivot_r3"] = H + 2 * (PP - L)
            df.loc[mask, "pivot_s1"] = 2 * PP - H
            df.loc[mask, "pivot_s2"] = PP - (H - L)
            df.loc[mask, "pivot_s3"] = L - 2 * (H - PP)
    else:
        H  = df["high"].shift(1)
        L  = df["low"].shift(1)
        C  = df["close"].shift(1)
        PP = (H + L + C) / 3
        df["pivot_pp"] = PP
        df["pivot_r1"] = 2 * PP - L
        df["pivot_r2"] = PP + (H - L)
        df["pivot_r3"] = H + 2 * (PP - L)
        df["pivot_s1"] = 2 * PP - H
        df["pivot_s2"] = PP - (H - L)
        df["pivot_s3"] = L - 2 * (H - PP)

    return df


# ── Chart Pattern Detection ───────────────────────────────────────────────────

def detect_chart_patterns(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    """Detect multi-bar chart patterns on the most recent `lookback` bars.
    Adds 'chart_pattern' column (str) to the LAST row only."""
    df["chart_pattern"] = ""
    if len(df) < lookback:
        return df

    w     = df.tail(lookback)
    highs = w["high"].values.astype(float)
    lows  = w["low"].values.astype(float)
    tol   = 0.004  # 0.4 % tolerance

    def _peaks(arr: np.ndarray, dist: int = 5) -> list:
        out = []
        for i in range(dist, len(arr) - dist):
            if arr[i] >= max(arr[max(0, i - dist):i + dist + 1]):
                out.append((i, arr[i]))
        return out

    def _troughs(arr: np.ndarray, dist: int = 5) -> list:
        out = []
        for i in range(dist, len(arr) - dist):
            if arr[i] <= min(arr[max(0, i - dist):i + dist + 1]):
                out.append((i, arr[i]))
        return out

    peaks   = _peaks(highs)
    troughs = _troughs(lows)
    pattern = ""

    # Head & Shoulders
    if len(peaks) >= 3 and not pattern:
        p1, p2, p3 = peaks[-3], peaks[-2], peaks[-1]
        if (p2[1] > p1[1] * (1 + tol) and p2[1] > p3[1] * (1 + tol)
                and abs(p1[1] - p3[1]) / (p2[1] + 1e-9) < 0.10):
            pattern = "Head & Shoulders"

    # Triple Top
    if len(peaks) >= 3 and not pattern:
        p1, p2, p3 = peaks[-3], peaks[-2], peaks[-1]
        if (abs(p1[1] - p2[1]) / (max(p1[1], p2[1]) + 1e-9) < tol * 1.5
                and abs(p2[1] - p3[1]) / (max(p2[1], p3[1]) + 1e-9) < tol * 1.5):
            pattern = "Triple Top"

    # Double Top
    if len(peaks) >= 2 and not pattern:
        p1, p2 = peaks[-2], peaks[-1]
        if abs(p1[1] - p2[1]) / (max(p1[1], p2[1]) + 1e-9) < tol * 1.5:
            pattern = "Double Top"

    # Inverse Head & Shoulders
    if len(troughs) >= 3 and not pattern:
        t1, t2, t3 = troughs[-3], troughs[-2], troughs[-1]
        if (t2[1] < t1[1] * (1 - tol) and t2[1] < t3[1] * (1 - tol)
                and abs(t1[1] - t3[1]) / (abs(t2[1]) + 1e-9) < 0.10):
            pattern = "Inv Head & Shoulders"

    # Triple Bottom
    if len(troughs) >= 3 and not pattern:
        t1, t2, t3 = troughs[-3], troughs[-2], troughs[-1]
        if (abs(t1[1] - t2[1]) / (max(t1[1], t2[1]) + 1e-9) < tol * 1.5
                and abs(t2[1] - t3[1]) / (max(t2[1], t3[1]) + 1e-9) < tol * 1.5):
            pattern = "Triple Bottom"

    # Double Bottom
    if len(troughs) >= 2 and not pattern:
        t1, t2 = troughs[-2], troughs[-1]
        if abs(t1[1] - t2[1]) / (max(t1[1], t2[1]) + 1e-9) < tol * 1.5:
            pattern = "Double Bottom"

    # Ascending Triangle (flat highs, rising lows)
    if len(peaks) >= 2 and len(troughs) >= 2 and not pattern:
        flat_hi  = abs(peaks[-1][1] - peaks[-2][1]) / (peaks[-1][1] + 1e-9) < 0.015
        rising_lo = troughs[-1][1] > troughs[-2][1]
        if flat_hi and rising_lo:
            pattern = "Ascending Triangle"

    # Descending Triangle (flat lows, falling highs)
    if len(peaks) >= 2 and len(troughs) >= 2 and not pattern:
        flat_lo    = abs(troughs[-1][1] - troughs[-2][1]) / (troughs[-1][1] + 1e-9) < 0.015
        falling_hi = peaks[-1][1] < peaks[-2][1]
        if flat_lo and falling_hi:
            pattern = "Descending Triangle"

    # Symmetrical Triangle (falling highs + rising lows, converging)
    if len(peaks) >= 2 and len(troughs) >= 2 and not pattern:
        if peaks[-1][1] < peaks[-2][1] and troughs[-1][1] > troughs[-2][1]:
            pattern = "Symmetrical Triangle"

    # Rising Wedge (rising highs + rising lows, lows rising faster → converging, bearish)
    if len(peaks) >= 2 and len(troughs) >= 2 and not pattern:
        rising_hi = peaks[-1][1] > peaks[-2][1]
        rising_lo = troughs[-1][1] > troughs[-2][1]
        hi_slope  = (peaks[-1][1]   - peaks[-2][1])   / (peaks[-2][1]   + 1e-9)
        lo_slope  = (troughs[-1][1] - troughs[-2][1]) / (troughs[-2][1] + 1e-9)
        if rising_hi and rising_lo and lo_slope > hi_slope:
            pattern = "Rising Wedge"

    # Falling Wedge (falling highs + falling lows, highs falling faster → converging, bullish)
    if len(peaks) >= 2 and len(troughs) >= 2 and not pattern:
        falling_hi = peaks[-1][1]   < peaks[-2][1]
        falling_lo = troughs[-1][1] < troughs[-2][1]
        hi_drop    = (peaks[-2][1]   - peaks[-1][1])   / (peaks[-2][1]   + 1e-9)
        lo_drop    = (troughs[-2][1] - troughs[-1][1]) / (troughs[-2][1] + 1e-9)
        if falling_hi and falling_lo and hi_drop > lo_drop:
            pattern = "Falling Wedge"

    df.at[df.index[-1], "chart_pattern"] = pattern
    return df


# ── Smart Money Concepts ─────────────────────────────────────────────────────

def detect_smc(df: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    """Smart Money Concepts: Order Blocks, Fair Value Gaps, Break of Structure.
    All values are written to the LAST bar of the DataFrame."""
    _defaults: dict = {
        "smc_ob_bull_hi": float("nan"), "smc_ob_bull_lo": float("nan"),
        "smc_ob_bear_hi": float("nan"), "smc_ob_bear_lo": float("nan"),
        "smc_fvg_bull_hi": float("nan"), "smc_fvg_bull_lo": float("nan"),
        "smc_fvg_bear_hi": float("nan"), "smc_fvg_bear_lo": float("nan"),
        "smc_bos_bull": 0, "smc_bos_bear": 0,
    }
    for col, val in _defaults.items():
        df[col] = val

    if len(df) < max(lookback, 4):
        return df

    w   = df.tail(lookback)
    hi  = w["high"].values.astype(float)
    lo  = w["low"].values.astype(float)
    op  = w["open"].values.astype(float)
    cl  = w["close"].values.astype(float)
    n   = len(w)
    idx = df.index[-1]

    # Fair Value Gaps (FVG)
    for i in range(2, n):
        if lo[i] > hi[i - 2]:          # Bullish FVG
            df.at[idx, "smc_fvg_bull_lo"] = hi[i - 2]
            df.at[idx, "smc_fvg_bull_hi"] = lo[i]
        if hi[i] < lo[i - 2]:          # Bearish FVG
            df.at[idx, "smc_fvg_bear_hi"] = lo[i - 2]
            df.at[idx, "smc_fvg_bear_lo"] = hi[i]

    # Order Blocks (last found wins)
    for i in range(1, n - 1):
        if cl[i] < op[i] and cl[i + 1] > hi[i]:   # Bullish OB
            df.at[idx, "smc_ob_bull_lo"] = lo[i]
            df.at[idx, "smc_ob_bull_hi"] = hi[i]
        if cl[i] > op[i] and cl[i + 1] < lo[i]:   # Bearish OB
            df.at[idx, "smc_ob_bear_lo"] = lo[i]
            df.at[idx, "smc_ob_bear_hi"] = hi[i]

    # Break of Structure
    lookback_bos = max(5, n - 5)
    swing_hi = float(w["high"].iloc[:lookback_bos].max())
    swing_lo = float(w["low"].iloc[:lookback_bos].min())
    if cl[-1] > swing_hi:
        df.at[idx, "smc_bos_bull"] = 1
    elif cl[-1] < swing_lo:
        df.at[idx, "smc_bos_bear"] = 1

    return df


# ── Volume Profile ────────────────────────────────────────────────────────────

def compute_volume_profile(df: pd.DataFrame, bins: int = 24) -> dict:
    """Compute VPVR histogram — for chart rendering, not stored in df.
    Returns dict with 'centers', 'volumes', 'poc', 'max_vol', or {} on error."""
    if "volume" not in df.columns or df["volume"].isna().all():
        return {}

    price_lo = float(df["low"].min())
    price_hi = float(df["high"].max())
    if price_lo >= price_hi:
        return {}

    edges   = np.linspace(price_lo, price_hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    vols    = np.zeros(bins)

    for _, row in df.iterrows():
        bar_lo = float(row["low"])
        bar_hi = float(row["high"])
        vol    = float(row.get("volume") or 0)
        if np.isnan(vol) or vol == 0 or bar_hi <= bar_lo:
            continue
        span = bar_hi - bar_lo
        for b in range(bins):
            lo_b = edges[b]
            hi_b = edges[b + 1]
            overlap = max(0.0, min(bar_hi, hi_b) - max(bar_lo, lo_b)) / span
            vols[b] += vol * overlap

    poc_idx = int(np.argmax(vols))
    total_vol = float(vols.sum())
    vah = float(centers[poc_idx])
    val = float(centers[poc_idx])
    if total_vol > 0:
        target = total_vol * 0.70
        accum  = float(vols[poc_idx])
        lo_idx = poc_idx
        hi_idx = poc_idx
        while accum < target:
            can_up   = hi_idx + 1 < bins
            can_down = lo_idx - 1 >= 0
            if not can_up and not can_down:
                break
            up_vol   = float(vols[hi_idx + 1]) if can_up   else -1.0
            down_vol = float(vols[lo_idx - 1]) if can_down else -1.0
            if up_vol >= down_vol:
                hi_idx += 1
                accum  += up_vol
            else:
                lo_idx -= 1
                accum  += down_vol
        vah = float(centers[hi_idx])
        val = float(centers[lo_idx])
    return {
        "centers": centers.tolist(),
        "volumes": vols.tolist(),
        "poc":     float(centers[poc_idx]),
        "max_vol": float(vols.max()),
        "vah":     vah,
        "val":     val,
    }


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Run every indicator in sequence and return the enriched DataFrame."""
    df = add_rsi(df)
    df = add_ema(df)
    df = add_macd(df)
    df = add_bollinger(df)
    df = add_support_resistance(df)
    df = detect_candle_pattern(df)
    df = add_adx(df)
    df = add_volume_indicators(df)
    df = add_atr(df)
    df = add_stoch_rsi(df)
    df = add_ichimoku(df)
    df = add_fibonacci(df)
    df = detect_divergence(df)
    df = add_supertrend(df)
    df = add_vwap(df)
    df = add_pivot_points(df)
    df = detect_chart_patterns(df)
    df = detect_smc(df)
    return df
