"""
Economic calendar — fetches upcoming high-impact macro events.
Uses the TradingView public calendar API (no API key required).
Gracefully returns an empty DataFrame on any network/parse error.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

_TV_URL = (
    "https://economic-calendar.tradingview.com/events"
    "?from={start}&to={end}&countries=US,EU,GB,JP,AU,CA,NZ,CH"
)

_IMPACT_LABELS = {1: "🟢 Low", 2: "🟡 Medium", 3: "🔴 High"}

_EMPTY = pd.DataFrame(
    columns=["time", "country", "event", "impact", "forecast", "previous"]
)


def get_calendar(days_ahead: int = 3, min_importance: int = 2) -> pd.DataFrame:
    """
    Return a DataFrame of upcoming economic events.

    Columns
    -------
    time       : pd.Timestamp (UTC)
    country    : str  e.g. "US", "EU"
    event      : str  e.g. "Non-Farm Payrolls"
    impact     : str  e.g. "🔴 High"
    forecast   : str
    previous   : str
    """
    today = dt.date.today()
    end   = today + dt.timedelta(days=days_ahead)
    url   = _TV_URL.format(
        start=today.strftime("%Y-%m-%dT00:00:00"),
        end=end.strftime("%Y-%m-%dT23:59:59"),
    )
    try:
        resp = requests.get(
            url, timeout=10,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        )
        resp.raise_for_status()
        raw = resp.json()
        events = raw if isinstance(raw, list) else raw.get("result", raw.get("data", []))

        rows = []
        for ev in events:
            imp = int(ev.get("importance", ev.get("impact", 0)) or 0)
            if imp < min_importance:
                continue
            rows.append({
                "time":     pd.Timestamp(ev.get("date", ev.get("time", ""))),
                "country":  str(ev.get("country", "")),
                "event":    str(ev.get("title", ev.get("event", ""))),
                "impact":   _IMPACT_LABELS.get(imp, "🟡 Medium"),
                "forecast": str(ev.get("forecast") or "—"),
                "previous": str(ev.get("previous") or "—"),
            })

        if not rows:
            return _EMPTY.copy()
        df = pd.DataFrame(rows)
        df = df.sort_values("time").reset_index(drop=True)
        return df

    except Exception:
        return _EMPTY.copy()
