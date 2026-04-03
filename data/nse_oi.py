"""
NSE Open Interest data for Indian indices (Nifty / BankNifty).

Uses the NSE unofficial JSON API — no API key required, but requires
browser-like request headers and a session cookie for NSE's CSRF gate.

Returns a dict with:
  available       bool
  symbol          str
  pcr             float  put/call OI ratio  (>1 = bearish sentiment)
  max_pain        float  strike with minimum combined OI loss for all participants
  call_resistance float  strike with highest call OI  (acts as overhead resistance)
  put_support     float  strike with highest put OI   (acts as floor support)
  total_call_oi   int
  total_put_oi    int
  atm_strike      float  nearest strike to current index

Only active for the symbols listed in settings.NSE_OI_SYMBOLS
(["NIFTY50", "NIFTYBANK"] by default).
"""

from __future__ import annotations

import math
import requests

from config import settings

# ── NSE symbol → option-chain API query parameter ────────────────
_NSE_SYMBOL_MAP = {
    "NIFTY50":       "NIFTY",
    "NIFTYBANK":     "BANKNIFTY",
    "NIFTYIT":       "NIFTYIT",
    "NIFTYMIDCAP":   "NIFTYMIDCAP100",
    "NIFTYAUTO":     "NIFTYAUTO",
    "NIFTYPHARMA":   "NIFTYPHARMA",
}

_OC_URL = "https://www.nseindia.com/api/option-chain-indices?symbol={}"
_NSE_HOME = "https://www.nseindia.com"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive",
}


def _get_nse_session() -> requests.Session:
    """Create a requests.Session with NSE cookies obtained by visiting the home page."""
    sess = requests.Session()
    sess.headers.update(_HEADERS)
    try:
        sess.get(_NSE_HOME, timeout=10)
    except Exception:
        pass
    return sess


def _max_pain(strikes: list[float], call_oi: dict, put_oi: dict) -> float:
    """
    Return the max-pain strike:
    For each potential expiry price = strike K, compute the total loss to all
    option holders (writers profit = holders loss).

    loss(K) = Σ_{call strikes < K} (K - Ks) * call_OI[Ks]
            + Σ_{put  strikes > K} (Ks - K) * put_OI[Ks]
    Return the K that minimises loss.
    """
    if not strikes:
        return 0.0
    min_loss = math.inf
    best_k   = strikes[0]
    for k in strikes:
        loss = 0.0
        for ks in strikes:
            c_oi = call_oi.get(ks, 0)
            p_oi = put_oi.get(ks, 0)
            if ks < k:
                loss += (k - ks) * c_oi
            if ks > k:
                loss += (ks - k) * p_oi
        if loss < min_loss:
            min_loss = loss
            best_k   = k
    return float(best_k)


def get_nse_oi(symbol: str) -> dict:
    """
    Fetch option-chain OI data for *symbol* from NSE.

    Returns ``{"available": False}`` for non-Indian or unsupported symbols.
    """
    nse_sym = _NSE_SYMBOL_MAP.get(symbol.upper())
    allowed = getattr(settings, "NSE_OI_SYMBOLS", ["NIFTY50", "NIFTYBANK"])
    if nse_sym is None or symbol.upper() not in [s.upper() for s in allowed]:
        return {"available": False}

    try:
        sess = _get_nse_session()
        resp = sess.get(
            _OC_URL.format(nse_sym),
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    try:
        records = data.get("records", {})
        oc_data = records.get("data", [])
        underlying = float(records.get("underlyingValue", 0))

        call_oi_map: dict[float, int] = {}
        put_oi_map:  dict[float, int] = {}
        total_call_oi = 0
        total_put_oi  = 0

        for entry in oc_data:
            strike = float(entry.get("strikePrice", 0))
            ce = entry.get("CE") or {}
            pe = entry.get("PE") or {}
            co = int(ce.get("openInterest", 0) or 0)
            po = int(pe.get("openInterest", 0) or 0)
            call_oi_map[strike] = call_oi_map.get(strike, 0) + co
            put_oi_map[strike]  = put_oi_map.get(strike,  0) + po
            total_call_oi += co
            total_put_oi  += po

        if total_call_oi == 0 and total_put_oi == 0:
            return {"available": False, "error": "No OI data returned"}

        strikes = sorted(set(list(call_oi_map.keys()) + list(put_oi_map.keys())))

        pcr = total_put_oi / total_call_oi if total_call_oi > 0 else 0.0

        call_resistance = max(call_oi_map, key=lambda s: call_oi_map[s]) if call_oi_map else 0.0
        put_support     = max(put_oi_map,  key=lambda s: put_oi_map[s])  if put_oi_map  else 0.0

        pain = _max_pain(strikes, call_oi_map, put_oi_map)

        # Nearest ATM strike to current underlying
        if underlying > 0 and strikes:
            atm = min(strikes, key=lambda s: abs(s - underlying))
        else:
            atm = 0.0

        return {
            "available":       True,
            "symbol":          symbol,
            "nse_symbol":      nse_sym,
            "underlying":      underlying,
            "pcr":             round(pcr, 3),
            "max_pain":        pain,
            "call_resistance": call_resistance,
            "put_support":     put_support,
            "atm_strike":      atm,
            "total_call_oi":   total_call_oi,
            "total_put_oi":    total_put_oi,
        }

    except Exception as exc:
        return {"available": False, "error": f"Parse error: {exc}"}
