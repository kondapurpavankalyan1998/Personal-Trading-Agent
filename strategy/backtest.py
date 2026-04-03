"""
Backtesting engine — 200-period MA crossover with split-lot exit strategy.

Entry rules:
  BUY  → candle closes ABOVE the 200 MA (crossover up)
  SELL → candle closes BELOW the 200 MA (crossover down)

Exit rules — 5 lots, two-stage exit:
  TP1  90% of position (4.5 lots) → 1:2 Risk-Reward
  TP2  10% of position (0.5 lots) → 1:5 Risk-Reward (runner, carried forward)
  SL   distance from entry close to the 200 MA value at entry candle

Outcomes:
  FULL_WIN    → TP1 + TP2 both hit     pnl = 0.9×2R + 0.1×5R = +2.3 R
  PARTIAL_WIN → TP1 hit, SL hits runner pnl = 0.9×2R − 0.1×1R = +1.7 R
  LOSS        → SL hit before TP1       pnl = −1.0 R (all 5 lots)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from data.data_fetcher import fetch_candles


# ── Strategy constants ───────────────────────────────────────────────────────

TOTAL_LOTS = 5
TP1_PCT    = 0.70   # 70 % booked at first target (3.5 lots)
TP1_RR     = 2.0    # 1:2 risk-reward for TP1
TP2_RR     = 5.0    # 1:5 risk-reward for runner (1.5 lots)


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Trade:
    index:          int
    timestamp:      pd.Timestamp
    direction:      Literal["BUY", "SELL"]
    entry:          float
    stop_loss:      float
    take_profit_1:  float     # 90 % exit — 1:2 RR
    take_profit_2:  float     # 10 % runner — 1:5 RR
    risk:           float     # distance entry → SL (1 R)
    lots:           int       # total lots
    lots_tp1:       float     # lots booked at TP1  (90 %)
    lots_runner:    float     # lots carried as runner (10 %)
    outcome:        Literal["FULL_WIN", "PARTIAL_WIN", "LOSS", "OPEN"] = "OPEN"
    exit_tp1:       float = 0.0   # price where TP1 portion exited
    exit_runner:    float = 0.0   # price where runner exited
    pnl_r:          float = 0.0   # net R result


@dataclass
class BacktestResult:
    symbol:    str
    timeframe: str
    ma_period: int
    rr1:       float   # TP1 RR
    rr2:       float   # TP2 (runner) RR
    tp1_pct:   float   # fraction booked at TP1
    lots:      int

    trades: list[Trade] = field(default_factory=list)

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def _closed(self) -> list[Trade]:
        return [t for t in self.trades if t.outcome != "OPEN"]

    @property
    def total(self) -> int:
        return len(self._closed)

    @property
    def full_wins(self) -> int:
        return sum(1 for t in self.trades if t.outcome == "FULL_WIN")

    @property
    def partial_wins(self) -> int:
        return sum(1 for t in self.trades if t.outcome == "PARTIAL_WIN")

    @property
    def wins(self) -> int:
        """Profitable trades = FULL_WIN + PARTIAL_WIN."""
        return self.full_wins + self.partial_wins

    @property
    def losses(self) -> int:
        return sum(1 for t in self.trades if t.outcome == "LOSS")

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
                "Lots":        t.lots,
                "Entry":       round(t.entry, 6),
                "SL":          round(t.stop_loss, 6),
                "TP1 (1:2)":   round(t.take_profit_1, 6),
                "TP2 (1:5)":   round(t.take_profit_2, 6),
                "Risk (pts)":  round(t.risk, 6),
                "Exit TP1":    round(t.exit_tp1, 6),
                "Exit Runner": round(t.exit_runner, 6),
                "Outcome":     t.outcome,
                "P&L (R)":     round(t.pnl_r, 2),
            })
        return pd.DataFrame(rows)


# ── Core engine ──────────────────────────────────────────────────────────────

def run_backtest(
    symbol:       str,
    timeframe:    str   = "5m",
    ma_period:    int   = 200,
    rr1:          float = TP1_RR,
    rr2:          float = TP2_RR,
    tp1_pct:      float = TP1_PCT,
    lots:         int   = TOTAL_LOTS,
    candle_limit: int   = 1000,
    min_sl_pips:  float = 0.0001,
) -> BacktestResult:
    """
    Fetch candles, compute 200 MA, simulate split-lot crossover trades.

    Each trade uses `lots` total. `tp1_pct` (70 %) exits at rr1 (1:2).
    The remaining (30 %) runner (1.5 lots) is held to rr2 (1:5) or stopped at original SL.
    """
    result = BacktestResult(
        symbol=symbol, timeframe=timeframe, ma_period=ma_period,
        rr1=rr1, rr2=rr2, tp1_pct=tp1_pct, lots=lots,
    )

    df = fetch_candles(symbol, timeframe, candle_limit)
    if df.empty or len(df) < ma_period + 10:
        return result

    df = df.copy()
    df["ma200"]       = df["close"].rolling(window=ma_period).mean()
    df["above_ma"]    = df["close"] > df["ma200"]
    df["prev_above"]  = df["above_ma"].shift(1)
    df = df.dropna(subset=["ma200", "prev_above"]).reset_index(drop=True)

    lots_tp1    = lots * tp1_pct        # 4.5
    lots_runner = lots * (1.0 - tp1_pct)  # 0.5

    in_trade  = False
    tp1_hit   = False
    trade_idx = None

    for i, row in df.iterrows():

        # ── Entry ──────────────────────────────────────────────────────────
        if not in_trade:
            crossed_up   =     row["above_ma"] and not row["prev_above"]
            crossed_down = not row["above_ma"] and     row["prev_above"]
            if not (crossed_up or crossed_down):
                continue

            direction = "BUY" if crossed_up else "SELL"
            entry     = float(row["close"])
            ma_val    = float(row["ma200"])
            risk      = abs(entry - ma_val)
            if risk < min_sl_pips:
                continue

            sl  = ma_val
            tp1 = entry + risk * rr1 if direction == "BUY" else entry - risk * rr1
            tp2 = entry + risk * rr2 if direction == "BUY" else entry - risk * rr2

            trade = Trade(
                index=i, timestamp=row["timestamp"], direction=direction,
                entry=entry, stop_loss=sl,
                take_profit_1=tp1, take_profit_2=tp2,
                risk=risk, lots=lots,
                lots_tp1=lots_tp1, lots_runner=lots_runner,
            )
            result.trades.append(trade)
            in_trade  = True
            tp1_hit   = False
            trade_idx = len(result.trades) - 1
            continue

        # ── Manage open trade ───────────────────────────────────────────────
        trade = result.trades[trade_idx]
        high  = float(row["high"])
        low   = float(row["low"])

        if not tp1_hit:
            # Phase 1 — waiting for TP1 or SL
            hit_tp1 = (high >= trade.take_profit_1) if direction == "BUY" else (low <= trade.take_profit_1)
            hit_sl  = (low  <= trade.stop_loss)     if direction == "BUY" else (high >= trade.stop_loss)
            if hit_tp1 and hit_sl:
                hit_tp1, hit_sl = False, True   # conservative: SL wins

            if hit_tp1:
                trade.exit_tp1 = trade.take_profit_1
                tp1_hit = True                  # advance to runner phase
            elif hit_sl:
                trade.outcome    = "LOSS"
                trade.exit_tp1   = trade.stop_loss
                trade.exit_runner = trade.stop_loss
                trade.pnl_r      = -1.0
                in_trade         = False

        else:
            # Phase 2 — runner, waiting for TP2 or SL
            hit_tp2 = (high >= trade.take_profit_2) if direction == "BUY" else (low <= trade.take_profit_2)
            hit_sl  = (low  <= trade.stop_loss)     if direction == "BUY" else (high >= trade.stop_loss)
            if hit_tp2 and hit_sl:
                hit_tp2, hit_sl = False, True   # conservative

            if hit_tp2:
                trade.outcome     = "FULL_WIN"
                trade.exit_runner = trade.take_profit_2
                # 90% booked at 2R + 10% at 5R
                trade.pnl_r       = tp1_pct * rr1 + (1.0 - tp1_pct) * rr2
                in_trade          = False
            elif hit_sl:
                trade.outcome     = "PARTIAL_WIN"
                trade.exit_runner = trade.stop_loss
                # 90% booked at 2R − 10% stopped at 1R
                trade.pnl_r       = tp1_pct * rr1 - (1.0 - tp1_pct) * 1.0
                in_trade          = False

    return result
