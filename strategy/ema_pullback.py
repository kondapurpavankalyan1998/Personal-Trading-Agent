"""
Backtesting engine — EMA Pullback strategy (9 / 21 / 50 EMA).

Entry rules:
  BUY  → 9 EMA > 21 EMA > 50 EMA  (uptrend aligned)
          candle low  touches within 0.15 % of the 21 EMA
          candle closes ABOVE the 21 EMA  (rejection / bounce confirmed)
          RSI 40 – 65  (neutral zone, not overbought)

  SELL → 9 EMA < 21 EMA < 50 EMA  (downtrend aligned)
          candle high touches within 0.15 % of the 21 EMA
          candle closes BELOW the 21 EMA  (rejection confirmed)
          RSI 35 – 60  (neutral zone, not oversold)

Stop Loss  : just beyond the 50 EMA at trade entry
Take Profit: split-lot, same as 200 MA strategy
  TP1  70 % of position (3.5 lots) → 1:2 RR
  TP2  30 % of position (1.5 lots) → 1:5 RR  (runner)

Outcomes:
  FULL_WIN    + 2.9 R  (0.70 × 2 + 0.30 × 5)
  PARTIAL_WIN + 1.1 R  (0.70 × 2 − 0.30 × 1)
  LOSS        − 1.0 R
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from data.data_fetcher import fetch_candles


# ── Strategy constants ────────────────────────────────────────────────────────

TOTAL_LOTS    = 5
TP1_PCT       = 0.70
TP1_RR        = 2.0
TP2_RR        = 5.0

EMA_FAST      = 9
EMA_MID       = 21
EMA_SLOW      = 50

PULLBACK_TOL  = 0.0015   # 0.15 % — candle extreme must be within this of 21 EMA

RSI_PERIOD    = 14
RSI_BUY_MIN   = 40
RSI_BUY_MAX   = 65
RSI_SELL_MIN  = 35
RSI_SELL_MAX  = 60


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class EPTrade:
    index:          int
    timestamp:      pd.Timestamp
    direction:      Literal["BUY", "SELL"]
    entry:          float
    stop_loss:      float
    take_profit_1:  float
    take_profit_2:  float
    risk:           float
    lots:           int
    lots_tp1:       float
    lots_runner:    float
    outcome:        Literal["FULL_WIN", "PARTIAL_WIN", "LOSS", "OPEN"] = "OPEN"
    exit_tp1:       float = 0.0
    exit_runner:    float = 0.0
    pnl_r:          float = 0.0


@dataclass
class EPResult:
    symbol:    str
    timeframe: str
    rr1:       float
    rr2:       float
    tp1_pct:   float
    lots:      int

    trades: list[EPTrade] = field(default_factory=list)

    # ── Computed properties ──────────────────────────────────────────────────

    @property
    def _closed(self) -> list[EPTrade]:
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta).clip(lower=0).rolling(period).mean()
    rs    = gain / loss.replace(0, float("nan"))
    return 100.0 - (100.0 / (1.0 + rs))


# ── Core engine ───────────────────────────────────────────────────────────────

def run_ema_pullback_backtest(
    symbol:        str,
    timeframe:     str   = "5m",
    rr1:           float = TP1_RR,
    rr2:           float = TP2_RR,
    tp1_pct:       float = TP1_PCT,
    lots:          int   = TOTAL_LOTS,
    candle_limit:  int   = 1000,
    min_sl_pips:   float = 0.0001,
    pullback_tol:  float = PULLBACK_TOL,
) -> EPResult:
    """
    Fetch candles, compute 9/21/50 EMAs + RSI, simulate EMA-pullback trades.

    Entry: EMA alignment + price touches 21 EMA + rejection candle + RSI filter.
    SL at 50 EMA. TP split-lot: 70 % at 1:2 RR, 30 % runner at 1:5 RR.
    """
    result = EPResult(
        symbol=symbol, timeframe=timeframe,
        rr1=rr1, rr2=rr2, tp1_pct=tp1_pct, lots=lots,
    )

    df = fetch_candles(symbol, timeframe, candle_limit)
    if df.empty or len(df) < EMA_SLOW + RSI_PERIOD + 10:
        return result

    df = df.copy()
    df["ema9"]  = _ema(df["close"], EMA_FAST)
    df["ema21"] = _ema(df["close"], EMA_MID)
    df["ema50"] = _ema(df["close"], EMA_SLOW)
    df["rsi"]   = _rsi(df["close"])
    df = df.dropna(subset=["ema9", "ema21", "ema50", "rsi"]).reset_index(drop=True)

    lots_tp1    = lots * tp1_pct
    lots_runner = lots * (1.0 - tp1_pct)

    in_trade  = False
    tp1_hit   = False
    trade_idx = None
    direction = None

    for i, row in df.iterrows():

        # ── Look for entry ─────────────────────────────────────────────────
        if not in_trade:
            e9    = float(row["ema9"])
            e21   = float(row["ema21"])
            e50   = float(row["ema50"])
            rsi   = float(row["rsi"])
            low   = float(row["low"])
            high  = float(row["high"])
            close = float(row["close"])

            # BUY setup
            if (
                e9 > e21 > e50
                and low <= e21 * (1.0 + pullback_tol)   # low touched near / at 21 EMA
                and close > e21                          # closed above 21 EMA (rejection)
                and RSI_BUY_MIN <= rsi <= RSI_BUY_MAX
            ):
                direction = "BUY"
                sl = e50 - min_sl_pips                   # SL just below 50 EMA

            # SELL setup
            elif (
                e9 < e21 < e50
                and high >= e21 * (1.0 - pullback_tol)  # high touched near / at 21 EMA
                and close < e21                          # closed below 21 EMA (rejection)
                and RSI_SELL_MIN <= rsi <= RSI_SELL_MAX
            ):
                direction = "SELL"
                sl = e50 + min_sl_pips                   # SL just above 50 EMA

            else:
                continue

            entry = close
            risk  = abs(entry - sl)
            if risk < min_sl_pips:
                continue

            tp1 = entry + risk * rr1 if direction == "BUY" else entry - risk * rr1
            tp2 = entry + risk * rr2 if direction == "BUY" else entry - risk * rr2

            trade = EPTrade(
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
            hit_tp1 = (high >= trade.take_profit_1) if direction == "BUY" else (low  <= trade.take_profit_1)
            hit_sl  = (low  <= trade.stop_loss)     if direction == "BUY" else (high >= trade.stop_loss)
            if hit_tp1 and hit_sl:
                hit_tp1, hit_sl = False, True        # conservative: SL wins

            if hit_tp1:
                trade.exit_tp1 = trade.take_profit_1
                tp1_hit        = True
            elif hit_sl:
                trade.outcome     = "LOSS"
                trade.exit_tp1    = trade.stop_loss
                trade.exit_runner = trade.stop_loss
                trade.pnl_r       = -1.0
                in_trade          = False

        else:
            # Phase 2 — runner, waiting for TP2 or SL
            hit_tp2 = (high >= trade.take_profit_2) if direction == "BUY" else (low  <= trade.take_profit_2)
            hit_sl  = (low  <= trade.stop_loss)     if direction == "BUY" else (high >= trade.stop_loss)
            if hit_tp2 and hit_sl:
                hit_tp2, hit_sl = False, True        # conservative

            if hit_tp2:
                trade.outcome     = "FULL_WIN"
                trade.exit_runner = trade.take_profit_2
                trade.pnl_r       = tp1_pct * rr1 + (1.0 - tp1_pct) * rr2
                in_trade          = False
            elif hit_sl:
                trade.outcome     = "PARTIAL_WIN"
                trade.exit_runner = trade.stop_loss
                trade.pnl_r       = tp1_pct * rr1 - (1.0 - tp1_pct) * 1.0
                in_trade          = False

    return result
