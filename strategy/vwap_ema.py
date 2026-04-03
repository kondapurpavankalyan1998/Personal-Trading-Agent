"""
Backtesting engine — VWAP + EMA Confluence strategy.

Logic:
  Bullish setup:
    - Price is ABOVE VWAP
    - 9 EMA is ABOVE 21 EMA  (short-term uptrend)
    - Price pulls back to within `pullback_pct` of VWAP
    - Entry candle closes ABOVE VWAP (bounce confirmation)
    - RSI 40–65  (not overbought)

  Bearish setup:
    - Price is BELOW VWAP
    - 9 EMA is BELOW 21 EMA  (short-term downtrend)
    - Price pulls back to within `pullback_pct` of VWAP
    - Entry candle closes BELOW VWAP (rejection confirmation)
    - RSI 35–60  (not oversold)

  VWAP is reset at the start of each trading session (midnight UTC).
  SL: 1× ATR(14) beyond VWAP at entry
  TP: flat 2× risk (1:2 RR)

Note: Works best on liquid instruments during active sessions.
      On weekend/thin forex data the session reset still applies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
import numpy as np


# ── Constants ─────────────────────────────────────────────────────────────────

EMA_FAST      = 9
EMA_MID       = 21
PULLBACK_PCT  = 0.0015   # 0.15 % — price must be this close to VWAP
RSI_BUY_MIN   = 40
RSI_BUY_MAX   = 65
RSI_SELL_MIN  = 35
RSI_SELL_MAX  = 60
ATR_PERIOD    = 14
TP_RR         = 2.0


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class VWAPTrade:
    index:         int
    timestamp:     pd.Timestamp
    direction:     Literal["BUY", "SELL"]
    entry:         float
    stop_loss:     float
    take_profit:   float
    risk:          float
    vwap_at_entry: float
    outcome:       Literal["WIN", "LOSS", "OPEN"] = "OPEN"
    exit_price:    float = 0.0
    pnl_r:         float = 0.0


@dataclass
class VWAPResult:
    symbol:    str
    timeframe: str
    rr:        float

    trades: list[VWAPTrade] = field(default_factory=list)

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
                "VWAP":        round(t.vwap_at_entry, 6),
                "Outcome":     "FULL_WIN" if t.outcome == "WIN" else t.outcome,
                "P&L (R)":     round(t.pnl_r, 2),
            })
        return pd.DataFrame(rows)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta).clip(lower=0).rolling(period).mean()
    rs    = gain / loss.replace(0, float("nan"))
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    high, low, prev_close = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _compute_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Session-anchored VWAP. Reset at midnight UTC each day.
    VWAP = cumulative(typical_price × volume) / cumulative(volume).
    If volume column is missing or all-zero we use a count-based (unweighted) rolling mean.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0

    has_vol = "volume" in df.columns and df["volume"].sum() > 0

    if has_vol:
        vol = df["volume"].astype(float)
    else:
        vol = pd.Series(1.0, index=df.index)

    ts = pd.to_datetime(df["timestamp"])
    dates = ts.dt.date

    vwap = pd.Series(index=df.index, dtype=float)
    for day, grp in df.groupby(dates, sort=False):
        idx   = grp.index
        tp    = typical.loc[idx]
        v     = vol.loc[idx]
        cum_v = v.cumsum()
        cum_tv = (tp * v).cumsum()
        safe_vol = cum_v.replace(0, float("nan"))
        vwap.loc[idx] = cum_tv / safe_vol

    return vwap


# ── Core engine ───────────────────────────────────────────────────────────────

def run_vwap_ema_backtest(
    symbol:       str,
    timeframe:    str   = "5m",
    rr:           float = TP_RR,
    candle_limit: int   = 1000,
    pullback_pct: float = PULLBACK_PCT,
) -> VWAPResult:
    from data.data_fetcher import fetch_candles
    result = VWAPResult(symbol=symbol, timeframe=timeframe, rr=rr)

    df = fetch_candles(symbol, timeframe, candle_limit)
    if df.empty or len(df) < 30:
        return result

    df = df.copy().reset_index(drop=True)

    df["ema9"]  = _ema(df["close"], EMA_FAST)
    df["ema21"] = _ema(df["close"], EMA_MID)
    df["rsi"]   = _rsi(df["close"])
    df["atr"]   = _atr(df)
    df["vwap"]  = _compute_vwap(df)

    df = df.dropna(subset=["ema9", "ema21", "rsi", "atr", "vwap"]).reset_index(drop=True)

    in_trade  = False
    trade_idx = None

    for i, row in df.iterrows():
        close = float(row["close"])
        high  = float(row["high"])
        low   = float(row["low"])
        vwap  = float(row["vwap"])
        atr   = float(row["atr"])
        ema9  = float(row["ema9"])
        ema21 = float(row["ema21"])
        rsi   = float(row["rsi"])

        # ── Manage open trade ────────────────────────────────────────────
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
            elif hit_sl:
                trade.outcome    = "LOSS"
                trade.exit_price = trade.stop_loss
                trade.pnl_r      = -1.0
                in_trade         = False
            continue

        if atr <= 0:
            continue

        # ── BUY setup ────────────────────────────────────────────────────
        bullish_bias  = (close > vwap) and (ema9 > ema21)
        near_vwap     = abs(close - vwap) / vwap <= pullback_pct
        pullback_done = close >= vwap   # closed back above → bounce confirmed
        rsi_ok_buy    = RSI_BUY_MIN <= rsi <= RSI_BUY_MAX

        if bullish_bias and near_vwap and pullback_done and rsi_ok_buy:
            risk  = atr
            sl    = vwap - atr
            tp    = close + risk * rr
            trade = VWAPTrade(
                index=i, timestamp=row["timestamp"],
                direction="BUY", entry=close,
                stop_loss=sl, take_profit=tp,
                risk=risk, vwap_at_entry=vwap,
            )
            result.trades.append(trade)
            in_trade  = True
            trade_idx = len(result.trades) - 1
            continue

        # ── SELL setup ───────────────────────────────────────────────────
        bearish_bias  = (close < vwap) and (ema9 < ema21)
        near_vwap     = abs(close - vwap) / vwap <= pullback_pct
        pullback_done = close <= vwap   # closed back below → rejection confirmed
        rsi_ok_sell   = RSI_SELL_MIN <= rsi <= RSI_SELL_MAX

        if bearish_bias and near_vwap and pullback_done and rsi_ok_sell:
            risk  = atr
            sl    = vwap + atr
            tp    = close - risk * rr
            trade = VWAPTrade(
                index=i, timestamp=row["timestamp"],
                direction="SELL", entry=close,
                stop_loss=sl, take_profit=tp,
                risk=risk, vwap_at_entry=vwap,
            )
            result.trades.append(trade)
            in_trade  = True
            trade_idx = len(result.trades) - 1

    return result
