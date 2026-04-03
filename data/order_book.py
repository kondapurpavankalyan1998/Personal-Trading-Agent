"""
Order Book / Depth of Market (DOM) helper.

For crypto symbols (containing '/'), fetches live bid/ask depth via ccxt (Binance).
For Forex and Indian symbols, returns {"available": False}.

Returns a dict with:
  available       bool
  bids            list of [price, size]  (top N)
  asks            list of [price, size]  (top N)
  bid_ask_ratio   float  (total bid vol / total ask vol)
  imbalance_pct   float  (signed %, positive = more bids)
  spread          float  (ask[0] - bid[0])
  spread_pct      float  (spread as % of mid price)
  top_bid_wall    tuple  (price, size) — largest single bid level in top N
  top_ask_wall    tuple  (price, size) — largest single ask level in top N
"""

from __future__ import annotations

import math
from config import settings


def get_order_book(symbol: str, depth: int | None = None) -> dict:
    """Fetch order book for *symbol*.

    Only available for crypto symbols that contain a '/' (e.g. "BTC/USDT").
    All other symbols (forex, Indian equities/indices) return
    ``{"available": False}`` immediately without any network call.
    """
    if "/" not in symbol:
        return {"available": False}

    _depth = depth if depth is not None else getattr(settings, "ORDER_BOOK_DEPTH", 20)

    try:
        import ccxt  # type: ignore
    except ImportError:
        return {"available": False, "error": "ccxt not installed"}

    try:
        exchange_id = getattr(settings, "CCXT_EXCHANGE", "binance")
        exchange_cls = getattr(ccxt, exchange_id, None)
        if exchange_cls is None:
            return {"available": False, "error": f"Unknown exchange: {exchange_id}"}

        exchange = exchange_cls({"enableRateLimit": True})
        ob = exchange.fetch_order_book(symbol, limit=_depth)

        bids: list = ob.get("bids", [])[:_depth]  # [[price, size], ...]
        asks: list = ob.get("asks", [])[:_depth]

        if not bids or not asks:
            return {"available": False, "error": "Empty order book"}

        total_bid_vol = sum(b[1] for b in bids)
        total_ask_vol = sum(a[1] for a in asks)
        denom = total_bid_vol + total_ask_vol
        bid_ask_ratio = total_bid_vol / total_ask_vol if total_ask_vol > 0 else float("inf")
        imbalance_pct = (total_bid_vol - total_ask_vol) / denom * 100 if denom > 0 else 0.0

        best_bid = bids[0][0]
        best_ask = asks[0][0]
        spread = best_ask - best_bid
        mid    = (best_ask + best_bid) / 2
        spread_pct = spread / mid * 100 if mid > 0 else 0.0

        top_bid_wall = max(bids, key=lambda x: x[1])
        top_ask_wall = max(asks, key=lambda x: x[1])

        return {
            "available":     True,
            "bids":          bids,
            "asks":          asks,
            "bid_ask_ratio": round(bid_ask_ratio, 3),
            "imbalance_pct": round(imbalance_pct, 2),
            "spread":        spread,
            "spread_pct":    round(spread_pct, 4),
            "top_bid_wall":  tuple(top_bid_wall),
            "top_ask_wall":  tuple(top_ask_wall),
            "best_bid":      best_bid,
            "best_ask":      best_ask,
        }

    except Exception as exc:
        return {"available": False, "error": str(exc)}
