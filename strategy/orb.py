"""
Backtesting engine — Opening Range Breakout (ORB) strategy.

Logic:
  1. For each trading day identify the OPENING RANGE = High/Low of the first
     `orb_minutes` minutes (default 15 min).  The range is built from all
     candles whose timestamp falls within the first `orb_minutes` of that day.
  2. After the range is confirmed (first candle starting AFTER `orb_minutes`),
     wait for price to break OUT OF the range:
       - Close > ORB High → BUY
       - Close < ORB Low  → SELL
  3. Only the FIRST breakout per day is traded.
  4. Daily trend filter (optional, on by default):
       - Only take BUY  if that day's open > previous day's close
       - Only take SELL if that day's open < previous day's close
  5. SL: opposite side of the ORB range
     TP: entry ± (2 × ORB range size)

Requires intraday candles (1m / 5m recommended).  Supply at least 500 candles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


# ── Constants ─────────────────────────────────────────────────────────────────

ORB_MINUTES       = 15    # opening-range window in minutes
TP_RR             = 2.0   # TP = 2× the range size
USE_TREND_FILTER  = True  # skip counter-trend ORB trades


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ORBTrade:
    index:       int
    timestamp:   pd.Timestamp
    direction:   Literal["BUY", "SELL"]
    entry:       float
    stop_loss:   float
    take_profit: float
    risk:        float        # = ORB range size  (High − Low)
    orb_high:    float
    orb_low:     float
    outcome:     Literal["WIN", "LOSS", "OPEN"] = "OPEN"
    exit_price:  float = 0.0
    pnl_r:       float = 0.0


@dataclass
class ORBResult:
    symbol:    str
    timeframe: str
    rr:        float

    trades: list[ORBTrade] = field(default_factory=list)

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
        return 0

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
                "Timestamp":   t.timestamp,
                "Dir":         t.direction,
                "Lots":        1,
                "Entry":       round(t.entry, 6),
                "SL":          round(t.stop_loss, 6),
                "TP1 (1:2)":   round(t.take_profit, 6),
                "TP2 (1:5)":   round(t.take_profit, 6),
                "Risk (pts)":  round(t.risk, 6),
                "Exit TP1":    round(t.exit_price, 6),
                "Exit Runner": round(t.exit_price, 6),
                "ORB High":    round(t.orb_high, 6),
                "ORB Low":     round(t.orb_low, 6),
                "Outcome":     "FULL_WIN" if t.outcome == "WIN" else t.outcome,
                "P&L (R)":     round(t.pnl_r, 2),
            })
        return pd.DataFrame(rows)


# ── Core engine ───────────────────────────────────────────────────────────────

def run_orb_backtest(
    symbol:            str,
    timeframe:         str   = "5m",
    rr:                float = TP_RR,
    candle_limit:      int   = 1000,
    orb_minutes:       int   = ORB_MINUTES,
    use_trend_filter:  bool  = USE_TREND_FILTER,
) -> ORBResult:
    from data.data_fetcher import fetch_candles
    result = ORBResult(symbol=symbol, timeframe=timeframe, rr=rr)

    df = fetch_candles(symbol, timeframe, candle_limit)
    if df.empty or len(df) < 30:
        return result

    df = df.copy().reset_index(drop=True)
    df["ts"]   = pd.to_datetime(df["timestamp"])
    df["date"] = df["ts"].dt.date
    df["minu"] = df["ts"].dt.hour * 60 + df["ts"].dt.minute

    in_trade    = False
    trade_idx   = None
    prev_close  = None   # last candle of the previous day

    for day, day_df in df.groupby("date", sort=True):
        day_df = day_df.reset_index(drop=True)

        # ── Build ORB from the first `orb_minutes` window ────────────────
        orb_candles = day_df[day_df["minu"] < orb_minutes]
        post_orb    = day_df[day_df["minu"] >= orb_minutes]

        if orb_candles.empty or post_orb.empty:
            # Store last close for trend filter before moving to next day
            if not day_df.empty:
                prev_close = float(day_df["close"].iloc[-1])
            continue

        orb_high = float(orb_candles["high"].max())
        orb_low  = float(orb_candles["low"].min())
        orb_range = orb_high - orb_low

        if orb_range <= 0:
            prev_close = float(day_df["close"].iloc[-1])
            continue

        day_open        = float(day_df["close"].iloc[0])
        traded_today    = False
        in_trade_today  = False

        for _, row in post_orb.iterrows():
            close = float(row["close"])
            high  = float(row["high"])
            low   = float(row["low"])

            # ── Manage open trade ─────────────────────────────────────────
            if in_trade:
                trade = result.trades[trade_idx]
                direction = trade.direction
                hit_tp = (high >= trade.take_profit) if direction == "BUY" else (low  <= trade.take_profit)
                hit_sl = (low  <= trade.stop_loss)   if direction == "BUY" else (high >= trade.stop_loss)
                if hit_tp and hit_sl:
                    hit_tp, hit_sl = False, True

                if hit_tp:
                    trade.outcome    = "WIN"
                    trade.exit_price = trade.take_profit
                    trade.pnl_r      = rr
                    in_trade         = False
                    in_trade_today   = False
                elif hit_sl:
                    trade.outcome    = "LOSS"
                    trade.exit_price = trade.stop_loss
                    trade.pnl_r      = -1.0
                    in_trade         = False
                    in_trade_today   = False
                continue

            # ── Only enter once per day ───────────────────────────────────
            if traded_today:
                continue

            # ── Check for breakout ───────────────────────────────────────
            broke_up   = close > orb_high
            broke_down = close < orb_low

            if not (broke_up or broke_down):
                continue

            direction = "BUY" if broke_up else "SELL"

            # ── Daily trend filter ────────────────────────────────────────
            if use_trend_filter and prev_close is not None:
                if direction == "BUY"  and day_open <= prev_close:
                    continue
                if direction == "SELL" and day_open >= prev_close:
                    continue

            # ── Entry ─────────────────────────────────────────────────────
            entry = close
            risk  = orb_range

            if direction == "BUY":
                sl = orb_low
                tp = entry + rr * risk
            else:
                sl = orb_high
                tp = entry - rr * risk

            trade = ORBTrade(
                index=int(row.name), timestamp=row["timestamp"],
                direction=direction, entry=entry,
                stop_loss=sl, take_profit=tp,
                risk=risk, orb_high=orb_high, orb_low=orb_low,
            )
            result.trades.append(trade)
            in_trade       = True
            trade_idx      = len(result.trades) - 1
            traded_today   = True
            in_trade_today = True

        # Update prev_close at end of each day
        prev_close = float(day_df["close"].iloc[-1])

    return result
