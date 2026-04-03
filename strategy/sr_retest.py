"""
Backtesting engine — Support/Resistance Retest strategy.

Logic:
  1. Identify a key S/R level that has AT LEAST `min_touches` candle touches
     (swing high = resistance, swing low = support).
  2. Detect a CLEAN BREAK: a candle that closes beyond the level by at least
     `breakout_pct` (0.05 % default — avoids wicks / noise).
  3. On the FIRST candle that retests the broken level (price returns to within
     `retest_pct` of the level and closes back in the breakout direction),
     enter a trade.
  4. SL: `sl_pct` beyond the level (default 0.12 %)
     TP: flat 2× risk (1:2 RR) — no split-lot for this strategy.

Why it works:
  Broken resistance flips to support and vice versa.
  Institutional orders cluster at these zones → high-probability bounce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


# ── Constants ─────────────────────────────────────────────────────────────────

SWING_LOOK    = 5       # bars each side to call a swing high/low
MIN_TOUCHES   = 2       # minimum prior touches to qualify a level
MERGE_PCT     = 0.0015  # cluster levels within 0.15 % of each other
BREAKOUT_PCT  = 0.0005  # clean break = close beyond level by 0.05 %
RETEST_PCT    = 0.0012  # retest = within 0.12 % of level
SL_PCT        = 0.0012  # SL = 0.12 % beyond the level
TP_RR         = 2.0     # flat 1:2 take-profit


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SRTrade:
    index:         int
    timestamp:     pd.Timestamp
    direction:     Literal["BUY", "SELL"]
    entry:         float
    stop_loss:     float
    take_profit:   float
    risk:          float
    level:         float          # the S/R level that was retested
    outcome:       Literal["WIN", "LOSS", "OPEN"] = "OPEN"
    exit_price:    float = 0.0
    pnl_r:         float = 0.0


@dataclass
class SRResult:
    symbol:    str
    timeframe: str
    rr:        float

    trades: list[SRTrade] = field(default_factory=list)

    @property
    def _closed(self):
        return [t for t in self.trades if t.outcome != "OPEN"]

    @property
    def total(self) -> int:
        return len(self._closed)

    @property
    def full_wins(self) -> int:
        return sum(1 for t in self._closed if t.outcome == "WIN")

    @property
    def partial_wins(self) -> int:
        return 0   # no split exit in this strategy

    @property
    def wins(self) -> int:
        return self.full_wins

    @property
    def losses(self) -> int:
        return sum(1 for t in self._closed if t.outcome == "LOSS")

    @property
    def win_rate(self) -> float:
        return (self.wins / self.total * 100) if self.total else 0.0

    @property
    def net_r(self) -> float:
        return sum(t.pnl_r for t in self._closed)

    @property
    def avg_r_per_trade(self) -> float:
        return self.net_r / self.total if self.total else 0.0

    @property
    def sharpe_ratio(self) -> float:
        pnls = [t.pnl_r for t in self._closed]
        if len(pnls) < 2:
            return 0.0
        import statistics
        mean = sum(pnls) / len(pnls)
        std  = statistics.stdev(pnls)
        return round((mean / std) * (252 ** 0.5) if std > 0 else 0.0, 2)

    @property
    def max_drawdown_r(self) -> float:
        cum = 0.0; peak = 0.0; max_dd = 0.0
        for t in self._closed:
            cum += t.pnl_r
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        return round(max_dd, 2)

    @property
    def profit_factor(self) -> float:
        gross_win  = sum(t.pnl_r for t in self._closed if t.pnl_r > 0)
        gross_loss = abs(sum(t.pnl_r for t in self._closed if t.pnl_r < 0))
        return round(gross_win / gross_loss if gross_loss > 0 else float("inf"), 2)

    def trades_df(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        rows = []
        for t in self.trades:
            rows.append({
                "Timestamp":  t.timestamp,
                "Dir":        t.direction,
                "Lots":       1,
                "Entry":      round(t.entry, 6),
                "SL":         round(t.stop_loss, 6),
                "TP1 (1:2)":  round(t.take_profit, 6),
                "TP2 (1:5)":  round(t.take_profit, 6),
                "Risk (pts)": round(t.risk, 6),
                "Exit TP1":   round(t.exit_price, 6),
                "Exit Runner":round(t.exit_price, 6),
                "Level":      round(t.level, 6),
                "Outcome":    "FULL_WIN" if t.outcome == "WIN" else t.outcome,
                "P&L (R)":    round(t.pnl_r, 2),
            })
        return pd.DataFrame(rows)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_levels(df: pd.DataFrame, look: int, min_touches: int, merge_pct: float):
    """Return list of (price, 'support'|'resistance') with enough touches."""
    highs = []
    lows  = []
    n     = len(df)

    for i in range(look, n - look):
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]
        if (df["high"].iloc[i - look:i] < h).all() and (df["high"].iloc[i + 1:i + look + 1] < h).all():
            highs.append(h)
        if (df["low"].iloc[i - look:i]  > l).all() and (df["low"].iloc[i + 1:i + look + 1]  > l).all():
            lows.append(l)

    def _cluster(prices, kind):
        prices = sorted(prices)
        clusters = []
        for p in prices:
            placed = False
            for c in clusters:
                if abs(p - c[0]) / c[0] <= merge_pct:
                    c[1] += 1
                    placed = True
                    break
            if not placed:
                clusters.append([p, 1])
        return [(c[0], kind) for c in clusters if c[1] >= min_touches]

    return _cluster(highs, "resistance") + _cluster(lows, "support")


# ── Core engine ───────────────────────────────────────────────────────────────

def run_sr_retest_backtest(
    symbol:        str,
    timeframe:     str   = "5m",
    rr:            float = TP_RR,
    candle_limit:  int   = 1000,
    min_touches:   int   = MIN_TOUCHES,
    breakout_pct:  float = BREAKOUT_PCT,
    retest_pct:    float = RETEST_PCT,
    sl_pct:        float = SL_PCT,
    swing_look:    int   = SWING_LOOK,
    merge_pct:     float = MERGE_PCT,
) -> SRResult:
    from data.data_fetcher import fetch_candles
    result = SRResult(symbol=symbol, timeframe=timeframe, rr=rr)

    df = fetch_candles(symbol, timeframe, candle_limit)
    if df.empty or len(df) < 50:
        return result

    df = df.copy().reset_index(drop=True)
    n  = len(df)

    in_trade      = False
    trade_idx     = None

    # We slide through. For each candle:
    #   - Re-derive levels from PAST candles only (no look-ahead).
    #   - Check breakout → set waiting_retest flag.
    #   - On retest candle enter.
    #   - Manage open trade to TP / SL.

    broken_levels: list[dict] = []  # {"level": float, "kind": str, "dir": str}

    for i in range(swing_look * 2 + 1, n):
        row  = df.iloc[i]
        close = float(row["close"])
        high  = float(row["high"])
        low   = float(row["low"])

        # ── Manage open trade ────────────────────────────────────────────
        if in_trade:
            trade = result.trades[trade_idx]
            direction = trade.direction
            hit_tp = (high >= trade.take_profit) if direction == "BUY" else (low  <= trade.take_profit)
            hit_sl = (low  <= trade.stop_loss)   if direction == "BUY" else (high >= trade.stop_loss)
            if hit_tp and hit_sl:
                hit_tp, hit_sl = False, True   # conservative

            if hit_tp:
                trade.outcome    = "WIN"
                trade.exit_price = trade.take_profit
                trade.pnl_r      = rr
                in_trade         = False
            elif hit_sl:
                trade.outcome    = "LOSS"
                trade.exit_price = trade.stop_loss
                trade.pnl_r      = -1.0
                in_trade         = False
            continue

        # ── Derive levels from candles 0..i-1 (no look-ahead) ────────────
        past_df = df.iloc[: i]
        levels  = _find_levels(past_df, swing_look, min_touches, merge_pct)

        # ── Detect fresh breakouts this candle ───────────────────────────
        for level, kind in levels:
            already = any(b["level"] == level for b in broken_levels)
            if already:
                continue
            if kind == "resistance" and close > level * (1 + breakout_pct):
                broken_levels.append({"level": level, "kind": kind, "dir": "BUY"})
            elif kind == "support" and close < level * (1 - breakout_pct):
                broken_levels.append({"level": level, "kind": kind, "dir": "SELL"})

        # ── Check for retest entries ─────────────────────────────────────
        if not in_trade and broken_levels:
            for bl in list(broken_levels):
                lvl = bl["level"]
                direction = bl["dir"]
                # Price must return to within retest_pct of the level
                near = abs(close - lvl) / lvl <= retest_pct
                if not near:
                    continue
                # Confirmation: close back in the breakout direction
                if direction == "BUY"  and close < lvl:
                    continue  # price went back below — not a confirmed bounce
                if direction == "SELL" and close > lvl:
                    continue

                entry = close
                risk  = lvl * sl_pct
                if risk < 1e-9:
                    continue

                if direction == "BUY":
                    sl = lvl * (1 - sl_pct)
                    tp = entry + risk * rr
                else:
                    sl = lvl * (1 + sl_pct)
                    tp = entry - risk * rr

                trade = SRTrade(
                    index=i, timestamp=row["timestamp"],
                    direction=direction, entry=entry,
                    stop_loss=sl, take_profit=tp,
                    risk=risk, level=lvl,
                )
                result.trades.append(trade)
                in_trade  = True
                trade_idx = len(result.trades) - 1
                broken_levels.remove(bl)
                break   # one trade per candle

    return result
