"""
Next-Day Scenario Analysis engine.

Fetches the last 60 daily candles, analyses the most recent 2 completed
trading days, and produces three weighted scenarios (Bull / Base / Bear)
for the following session.

Scoring is based on:
  - EMA alignment  (9 / 21 / 50)
  - RSI position
  - MACD histogram direction
  - Last 2 daily candle types and body strength
  - Bullish / Bearish Engulfing pattern detection

Key levels come from classic Floor Pivot Points calculated from the most
recent completed daily candle.

Output is PURELY technical analysis — NOT financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from data.data_fetcher import fetch_candles


# ── Indicator helpers ─────────────────────────────────────────────────────────

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d    = s.diff()
    gain = d.clip(lower=0).rolling(n).mean()
    loss = (-d).clip(lower=0).rolling(n).mean()
    rs   = gain / loss.replace(0, float("nan"))
    return 100.0 - 100.0 / (1.0 + rs)


def _macd(s: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9):
    ml  = _ema(s, fast) - _ema(s, slow)
    sig_line = _ema(ml, sig)
    return ml, sig_line, ml - sig_line


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, pc = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ── Candle pattern helpers ────────────────────────────────────────────────────

def _candle_type(o: float, h: float, l: float, c: float) -> str:
    rng  = h - l
    if rng < 1e-10:
        return "Flat"
    body = abs(c - o)
    bp   = body / rng          # body as fraction of range
    uw   = h - max(o, c)       # upper wick
    lw   = min(o, c) - l       # lower wick

    if bp < 0.15:
        return "Doji (Indecision)"
    if lw > body * 2.0 and uw < body * 0.5:
        return "Hammer" if c >= o else "Hanging Man"
    if uw > body * 2.0 and lw < body * 0.5:
        return "Shooting Star" if c <= o else "Inv. Hammer"
    if bp > 0.65:
        return "Strong Bullish" if c > o else "Strong Bearish"
    return "Bullish" if c >= o else "Bearish"


def _engulfing(po: float, pc: float, co: float, cc: float) -> str:
    """Detect Bullish or Bearish Engulfing between two candles."""
    prev_bull = pc > po
    curr_bull = cc > co
    if curr_bull and not prev_bull and cc > po and co < pc:
        return "Bullish Engulfing"
    if not curr_bull and prev_bull and cc < po and co > pc:
        return "Bearish Engulfing"
    return ""


def _day_summary(row: pd.Series, prev_close: float | None) -> dict:
    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    rng     = h - l
    body    = abs(c - o)
    bp      = body / rng if rng > 1e-10 else 0.0
    pct_chg = (c - prev_close) / prev_close * 100 if prev_close else 0.0
    return dict(
        date        = str(row["timestamp"])[:10],
        open        = o,
        high        = h,
        low         = l,
        close       = c,
        pct_change  = round(pct_chg, 3),
        range_pts   = round(rng, 6),
        body_pct    = round(bp, 2),
        candle_type = _candle_type(o, h, l, c),
        direction   = "Bullish" if c >= o else "Bearish",
    )


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class Scenario:
    label:        str
    probability:  int        # 0-100
    trigger:      str        # what price action confirms this
    target:       float      # price target
    invalidation: str        # what would negate this scenario
    reasoning:    str        # short technical justification


@dataclass
class ScenarioResult:
    symbol:    str
    as_of:     str           # date of most recent completed daily candle

    day1:      dict          # day -2 summary dict
    day2:      dict          # day -1 (yesterday) summary dict
    pattern:   str           # engulfing pattern name, or ""

    # Indicators (from most recent candle)
    trend:     str           # Uptrend / Downtrend / Sideways
    ema9:      float
    ema21:     float
    ema50:     float
    rsi:       float
    rsi_zone:  str
    momentum:  str           # Building ↑ / Fading ↑ / Building ↓ / Fading ↓
    volatility: str          # High / Normal / Low
    atr:       float

    # Key levels (Floor Pivot Points from day2)
    pivot:     float
    r1:        float
    r2:        float
    s1:        float
    s2:        float

    # Scenarios
    bull:      Scenario
    base:      Scenario
    bear:      Scenario

    # Overall bias
    bias:      str           # Bullish / Bearish / Neutral
    strength:  str           # Strong / Moderate / Weak
    summary:   str           # 1-2 sentence plain-English summary

    # Raw candles for charting (last 15 daily candles)
    candles:   pd.DataFrame = field(default_factory=pd.DataFrame)


# ── Main engine ───────────────────────────────────────────────────────────────

def analyze_scenario(symbol: str) -> ScenarioResult | None:
    """
    Analyse the last 2 daily candles and produce next-day scenarios.
    Returns None if there is insufficient data.
    """
    df = fetch_candles(symbol, "1d", 80)
    if df is None or len(df) < 25:
        return None

    df = df.copy().reset_index(drop=True)

    # Compute indicators
    df["ema9"]  = _ema(df["close"], 9)
    df["ema21"] = _ema(df["close"], 21)
    df["ema50"] = _ema(df["close"], 50)
    df["rsi"]   = _rsi(df["close"])
    _, _, df["macd_hist"] = _macd(df["close"])
    df["atr"]   = _atr(df)
    df = df.dropna().reset_index(drop=True)

    if len(df) < 4:
        return None

    # Most recent 3 candles: use last as "today/yesterday", second-last as day1/day2
    r0  = df.iloc[-1]   # most recent completed day (day2 = yesterday)
    r1  = df.iloc[-2]   # day before (day1 = 2 days ago)
    r2  = df.iloc[-3]   # 3 days ago (needed for day1 % change)

    day2 = _day_summary(r0, float(r1["close"]))
    day1 = _day_summary(r1, float(r2["close"]))

    # Engulfing across day1→day2
    pattern = _engulfing(
        float(r1["open"]), float(r1["close"]),
        float(r0["open"]), float(r0["close"]),
    )

    # Technical values from most recent candle
    e9   = float(r0["ema9"])
    e21  = float(r0["ema21"])
    e50  = float(r0["ema50"])
    rsi  = float(r0["rsi"])
    mh   = float(r0["macd_hist"])
    mh_p = float(r1["macd_hist"])
    atr  = float(r0["atr"])

    # Trend from EMA alignment
    if e9 > e21 > e50:
        trend = "Uptrend"
    elif e9 < e21 < e50:
        trend = "Downtrend"
    else:
        trend = "Sideways"

    # RSI zone
    if rsi >= 70:
        rsi_zone = "Overbought"
    elif rsi >= 58:
        rsi_zone = "Bullish Zone"
    elif rsi >= 42:
        rsi_zone = "Neutral"
    elif rsi >= 30:
        rsi_zone = "Bearish Zone"
    else:
        rsi_zone = "Oversold"

    # MACD state
    if mh >= 0 and mh >= mh_p:
        macd_state = "Bullish Rising"
    elif mh >= 0:
        macd_state = "Bullish Weakening"
    elif mh < 0 and mh <= mh_p:
        macd_state = "Bearish Falling"
    else:
        macd_state = "Bearish Weakening"

    # Momentum label
    momentum_map = {
        "Bullish Rising":    "Building ↑",
        "Bullish Weakening": "Fading ↑",
        "Bearish Falling":   "Building ↓",
        "Bearish Weakening": "Fading ↓",
    }
    momentum = momentum_map[macd_state]

    # Volatility vs 20-day avg ATR
    avg_atr = float(df["atr"].tail(20).mean())
    if atr > avg_atr * 1.30:
        volatility = "High"
    elif atr < avg_atr * 0.70:
        volatility = "Low"
    else:
        volatility = "Normal"

    # ── Floor Pivot Points (from yesterday's OHLC) ───────────────────────────
    ph, pl, pc_ = float(r0["high"]), float(r0["low"]), float(r0["close"])
    pivot = (ph + pl + pc_) / 3
    r1_lvl = 2 * pivot - pl
    r2_lvl = pivot + (ph - pl)
    s1_lvl = 2 * pivot - ph
    s2_lvl = pivot - (ph - pl)

    # ── Probability scoring ───────────────────────────────────────────────────
    bull_score = bear_score = 0

    # 1. EMA trend (0–3)
    if trend == "Uptrend":
        bull_score += 3
    elif trend == "Downtrend":
        bear_score += 3
    elif e9 > e21 or e21 > e50:
        bull_score += 1
    else:
        bear_score += 1

    # 2. RSI (0–2)
    if rsi >= 70:
        bull_score += 1     # strong but watch for exhaustion
    elif rsi >= 55:
        bull_score += 2
    elif rsi <= 30:
        bear_score += 1
    elif rsi <= 45:
        bear_score += 2

    # 3. MACD (0–2)
    if macd_state == "Bullish Rising":
        bull_score += 2
    elif macd_state == "Bullish Weakening":
        bull_score += 1
    elif macd_state == "Bearish Falling":
        bear_score += 2
    else:
        bear_score += 1

    # 4. Day2 candle strength (0–2)
    if day2["direction"] == "Bullish":
        bull_score += 2 if day2["body_pct"] > 0.60 else 1
    else:
        bear_score += 2 if day2["body_pct"] > 0.60 else 1

    # 5. Day1 candle direction (0–1)
    bull_score += (1 if day1["direction"] == "Bullish" else 0)
    bear_score += (1 if day1["direction"] == "Bearish" else 0)

    # 6. Engulfing pattern (0–2)
    if pattern == "Bullish Engulfing":
        bull_score += 2
    elif pattern == "Bearish Engulfing":
        bear_score += 2

    # ── Convert scores to probabilities ──────────────────────────────────────
    net       = bull_score - bear_score
    base_prob = max(10, 38 - abs(net) * 3)
    remaining = 100 - base_prob
    total_sc  = bull_score + bear_score
    if total_sc == 0:
        bull_prob = bear_prob = remaining // 2
    else:
        bull_prob = round(remaining * bull_score / total_sc)
        bear_prob = 100 - base_prob - bull_prob

    # ── Overall bias ──────────────────────────────────────────────────────────
    if net >= 5:
        bias, strength = "Bullish", "Strong"
    elif net >= 2:
        bias, strength = "Bullish", "Moderate"
    elif net == 1:
        bias, strength = "Bullish", "Weak"
    elif net == 0:
        bias, strength = "Neutral", "Weak"
    elif net == -1:
        bias, strength = "Bearish", "Weak"
    elif net >= -4:
        bias, strength = "Bearish", "Moderate"
    else:
        bias, strength = "Bearish", "Strong"

    # ── Scenario targets ──────────────────────────────────────────────────────
    close_now = float(r0["close"])
    bull_tgt  = r1_lvl if r1_lvl > close_now else close_now + atr
    bear_tgt  = s1_lvl if s1_lvl < close_now else close_now - atr

    def _pfmt(v: float) -> str:
        if v >= 1000:
            return f"{v:,.2f}"
        if v >= 10:
            return f"{v:.4f}"
        return f"{v:.5f}"

    # ── Scenario reasoning strings ────────────────────────────────────────────
    pattern_note = f" {pattern} pattern detected — adds confluence." if pattern else ""
    base_ema = "fully aligned" if trend in ("Uptrend", "Downtrend") else "mixed"

    bull_reason = (
        f"EMAs {base_ema} {'bullish' if trend == 'Uptrend' else '(partial bullish setup)'}. "
        f"RSI {rsi:.1f} in {rsi_zone.lower()} zone. "
        f"MACD histogram {macd_state.lower()}. "
        f"Yesterday closed as {day2['candle_type'].lower()} "
        f"({day2['pct_change']:+.2f}%).{pattern_note}"
    )
    bear_reason = (
        f"EMAs {base_ema} {'bearish' if trend == 'Downtrend' else '(partial bearish setup)'}. "
        f"RSI {rsi:.1f} in {rsi_zone.lower()} zone. "
        f"MACD histogram {macd_state.lower()}. "
        f"Yesterday closed as {day2['candle_type'].lower()} "
        f"({day2['pct_change']:+.2f}%).{pattern_note}"
    )
    base_reason = (
        f"Price may consolidate around pivot {_pfmt(pivot)}. "
        f"With {volatility.lower()} volatility (ATR {_pfmt(atr)}), chop between "
        f"S1 {_pfmt(s1_lvl)} and R1 {_pfmt(r1_lvl)} is possible without a clear catalyst."
    )

    bull = Scenario(
        label       = "Bull Case 🐂",
        probability = bull_prob,
        trigger     = f"Break & hold above R1 {_pfmt(r1_lvl)}",
        target      = bull_tgt,
        invalidation= f"Rejection at R1 or break below S1 {_pfmt(s1_lvl)}",
        reasoning   = bull_reason,
    )
    bear = Scenario(
        label       = "Bear Case 🐻",
        probability = bear_prob,
        trigger     = f"Break & hold below S1 {_pfmt(s1_lvl)}",
        target      = bear_tgt,
        invalidation= f"Reclaim above pivot {_pfmt(pivot)}",
        reasoning   = bear_reason,
    )
    base_ = Scenario(
        label       = "Base Case ⚖️",
        probability = base_prob,
        trigger     = f"Price stays between S1 {_pfmt(s1_lvl)} and R1 {_pfmt(r1_lvl)}",
        target      = pivot,
        invalidation= f"Strong break of {_pfmt(r1_lvl)} or {_pfmt(s1_lvl)}",
        reasoning   = base_reason,
    )

    # ── Plain-English summary ─────────────────────────────────────────────────
    if bias == "Bullish":
        summary = (
            f"{strength} bullish technical bias. "
            f"A break above R1 {_pfmt(r1_lvl)} opens the door to R2 {_pfmt(r2_lvl)}. "
            f"Key support: S1 {_pfmt(s1_lvl)}."
        )
    elif bias == "Bearish":
        summary = (
            f"{strength} bearish technical bias. "
            f"A break below S1 {_pfmt(s1_lvl)} exposes S2 {_pfmt(s2_lvl)}. "
            f"Key resistance: R1 {_pfmt(r1_lvl)}."
        )
    else:
        summary = (
            f"Mixed signals — consolidation likely. "
            f"Watch for a decisive break outside {_pfmt(s1_lvl)} – {_pfmt(r1_lvl)} "
            f"to establish a directional trade."
        )

    # 15 most recent candles for chart
    candles = df.tail(15)[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    return ScenarioResult(
        symbol     = symbol,
        as_of      = day2["date"],
        day1       = day1,
        day2       = day2,
        pattern    = pattern,
        trend      = trend,
        ema9       = e9,
        ema21      = e21,
        ema50      = e50,
        rsi        = rsi,
        rsi_zone   = rsi_zone,
        momentum   = momentum,
        volatility = volatility,
        atr        = atr,
        pivot      = pivot,
        r1         = r1_lvl,
        r2         = r2_lvl,
        s1         = s1_lvl,
        s2         = s2_lvl,
        bull       = bull,
        base       = base_,
        bear       = bear,
        bias       = bias,
        strength   = strength,
        summary    = summary,
        candles    = candles,
    )
