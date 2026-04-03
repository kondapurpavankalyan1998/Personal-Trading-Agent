"""
Trade Journal — persists signal decisions to a local CSV file.
Each BUY/SELL logged from the Live tab is stored here.
"""
from __future__ import annotations

import datetime as dt
import os

import pandas as pd

_JOURNAL_FILE = os.path.join(os.path.dirname(__file__), "..", "trade_journal.csv")

_COLUMNS = [
    "timestamp", "symbol", "timeframe", "direction",
    "confidence", "entry_price", "stop_loss", "take_profit",
    "expiry_min", "regime", "reason", "notes", "outcome", "exit_price",
]


def log_trade(
    symbol: str,
    timeframe: str,
    direction: str,
    confidence: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    expiry_min: int,
    regime: str,
    reason: str,
    notes: str = "",
    outcome: str = "OPEN",
    exit_price: float = 0.0,
) -> None:
    """Append a trade to the journal CSV."""
    row = {
        "timestamp":   dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
        "symbol":      symbol,
        "timeframe":   timeframe,
        "direction":   direction,
        "confidence":  round(float(confidence), 1),
        "entry_price": round(float(entry_price), 6),
        "stop_loss":   round(float(stop_loss), 6),
        "take_profit": round(float(take_profit), 6),
        "expiry_min":  int(expiry_min),
        "regime":      regime,
        "reason":      str(reason)[:120],
        "notes":       notes,
        "outcome":     outcome,
        "exit_price":  round(float(exit_price), 6),
    }
    df_new = pd.DataFrame([row], columns=_COLUMNS)
    if os.path.exists(_JOURNAL_FILE):
        df_new.to_csv(_JOURNAL_FILE, mode="a", header=False, index=False)
    else:
        df_new.to_csv(_JOURNAL_FILE, index=False)


def load_journal() -> pd.DataFrame:
    """Load all journal entries. Returns empty DataFrame if file not found."""
    if os.path.exists(_JOURNAL_FILE):
        try:
            df = pd.read_csv(_JOURNAL_FILE)
            for col in _COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[_COLUMNS].reset_index(drop=True)
        except Exception:
            pass
    return pd.DataFrame(columns=_COLUMNS)


def update_outcome(row_idx: int, outcome: str, notes: str = "") -> bool:
    """Update the outcome (and optional notes) of a trade by row index."""
    if not os.path.exists(_JOURNAL_FILE):
        return False
    try:
        df = pd.read_csv(_JOURNAL_FILE)
        if 0 <= row_idx < len(df):
            df.at[row_idx, "outcome"] = outcome
            if notes:
                df.at[row_idx, "notes"] = notes
            df.to_csv(_JOURNAL_FILE, index=False)
            return True
    except Exception:
        pass
    return False


def clear_journal() -> None:
    """Delete the entire journal file."""
    if os.path.exists(_JOURNAL_FILE):
        os.remove(_JOURNAL_FILE)


def auto_resolve_open_trades() -> int:
    """Automatically resolve OPEN trades whose horizon has expired.

    For each OPEN trade where ``entry_time + expiry_min <= utcnow()``,
    fetches OHLCV candles and checks which level was hit first:
      * BUY  — high >= take_profit → WIN;  low <= stop_loss → LOSS
      * SELL — low  <= take_profit → WIN;  high >= stop_loss → LOSS
    If no candle data is available, marks the trade as EXPIRED.
    Returns the number of trades resolved.
    """
    if not os.path.exists(_JOURNAL_FILE):
        return 0
    try:
        df = pd.read_csv(_JOURNAL_FILE)
    except Exception:
        return 0

    try:
        import yfinance as yf
        from data.data_fetcher import _to_yfinance_symbol
    except ImportError:
        return 0

    _interval_map = {
        "1m": "1m", "3m": "2m", "5m": "5m", "15m": "15m",
        "30m": "30m", "1h": "60m", "1d": "1d",
    }

    resolved = 0
    now_utc = dt.datetime.utcnow()

    for idx, row in df.iterrows():
        if str(row.get("outcome", "OPEN")) != "OPEN":
            continue
        try:
            entry_time = dt.datetime.strptime(str(row["timestamp"]), "%Y-%m-%d %H:%M")
            expiry_min = int(row["expiry_min"])
            close_time = entry_time + dt.timedelta(minutes=expiry_min)
            if close_time > now_utc:
                continue  # horizon not yet expired

            symbol      = str(row["symbol"])
            timeframe   = str(row["timeframe"])
            take_profit = float(row["take_profit"])
            stop_loss   = float(row["stop_loss"])
            direction   = str(row["direction"])

            interval   = _interval_map.get(timeframe, "5m")
            ticker_sym = _to_yfinance_symbol(symbol)

            hist = yf.download(
                tickers=ticker_sym,
                interval=interval,
                start=entry_time,
                end=close_time + dt.timedelta(minutes=expiry_min),
                auto_adjust=False,
                progress=False,
            )

            # Flatten MultiIndex if present
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [c[0] if isinstance(c, tuple) else c for c in hist.columns]

            outcome    = "EXPIRED"
            exit_price = 0.0
            if not hist.empty:
                last_close = float(
                    hist["Close"].iloc[-1] if "Close" in hist.columns else hist["close"].iloc[-1]
                )
                exit_price = last_close  # default: price at horizon end
                for _, candle in hist.iterrows():
                    high = float(candle.get("High", candle.get("high", 0)) or 0)
                    low  = float(candle.get("Low",  candle.get("low",  0)) or 0)
                    if direction == "BUY":
                        if high >= take_profit:
                            outcome = "WIN";  exit_price = take_profit; break
                        if low  <= stop_loss:
                            outcome = "LOSS"; exit_price = stop_loss;   break
                    else:  # SELL
                        if low  <= take_profit:
                            outcome = "WIN";  exit_price = take_profit; break
                        if high >= stop_loss:
                            outcome = "LOSS"; exit_price = stop_loss;   break

            df.at[idx, "outcome"]    = outcome
            df.at[idx, "exit_price"] = round(exit_price, 6)
            resolved += 1
        except Exception:
            continue

    if resolved > 0:
        df.to_csv(_JOURNAL_FILE, index=False)
    return resolved
