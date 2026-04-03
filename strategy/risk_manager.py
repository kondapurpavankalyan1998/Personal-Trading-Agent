"""
Risk Management module.

Tracks daily trade count, consecutive losses, and session time windows.
State is stored in Streamlit session_state so it persists across fragment
re-runs within a session but resets when the browser tab is closed / refreshed.

Usage
-----
from strategy.risk_manager import RiskManager

rm = RiskManager()
allowed, reason = rm.is_trading_allowed()
if allowed:
    ... emit signal / place trade ...
    rm.record_signal("BUY")          # call when a signal is acted on
    rm.record_outcome("WIN" | "LOSS")  # call when outcome is known (optional)
"""

from __future__ import annotations

import datetime
from typing import Tuple

import streamlit as st

from config import settings


# ── Helpers ──────────────────────────────────────────────────────────────────

def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _today_utc() -> datetime.date:
    return _utc_now().date()


def _session_windows() -> dict[str, tuple[int, int]]:
    """Return session hour ranges (start_utc_hour, end_utc_hour) inclusive."""
    return {
        "LONDON":   (8,  17),
        "NEW_YORK": (13, 22),
        "ASIAN":    (0,   9),
    }


# ── RiskManager ──────────────────────────────────────────────────────────────

class RiskManager:
    """
    Stateful risk guard using Streamlit session_state as a backing store.
    All state keys are namespaced under ``rm_`` to avoid collisions.
    """

    def __init__(self) -> None:
        self._init_state()

    # ── State bootstrap ──────────────────────────────────────────────────────

    def _init_state(self) -> None:
        today_str = str(_today_utc())
        if "rm_trade_date" not in st.session_state:
            st.session_state["rm_trade_date"]   = today_str
            st.session_state["rm_trade_count"]  = 0
            st.session_state["rm_loss_streak"]  = 0

        # Reset counts if day has rolled over
        if st.session_state["rm_trade_date"] != today_str:
            st.session_state["rm_trade_date"]  = today_str
            st.session_state["rm_trade_count"] = 0
            # Note: loss streak intentionally carries over across days

    # ── Public API ───────────────────────────────────────────────────────────

    @property
    def trade_count(self) -> int:
        return st.session_state.get("rm_trade_count", 0)

    @property
    def loss_streak(self) -> int:
        return st.session_state.get("rm_loss_streak", 0)

    def is_trading_allowed(self) -> Tuple[bool, str]:
        """
        Return (True, "") if trading is allowed, else (False, reason).

        Checks (in order):
        1. Daily trade cap
        2. Consecutive loss circuit-breaker
        3. Session time filter
        """
        self._init_state()  # re-check day rollover on every call

        # 1. Daily cap
        if self.trade_count >= settings.MAX_TRADES_PER_DAY:
            return False, (
                f"Daily trade limit reached "
                f"({self.trade_count}/{settings.MAX_TRADES_PER_DAY})"
            )

        # 2. Loss streak
        if self.loss_streak >= settings.MAX_CONSECUTIVE_LOSSES:
            return False, (
                f"Loss streak circuit-breaker active "
                f"({self.loss_streak} consecutive losses)"
            )

        # 3. Session filter
        session = settings.SESSION_FILTER.upper()
        if session != "ALL":
            hour = _utc_now().hour
            windows = _session_windows()
            if session in windows:
                start, end = windows[session]
                if not (start <= hour < end):
                    return False, (
                        f"Outside {session} session "
                        f"(UTC {start:02d}:00–{end:02d}:00, now {hour:02d}:xx)"
                    )

        return True, ""

    def record_signal(self) -> None:
        """Increment the daily trade counter. Call when a signal is acted on."""
        self._init_state()
        st.session_state["rm_trade_count"] = self.trade_count + 1

    def record_outcome(self, outcome: str) -> None:
        """
        Update the consecutive loss streak.
        ``outcome`` must be ``"WIN"`` or ``"LOSS"`` (case-insensitive).
        """
        if outcome.upper() == "LOSS":
            st.session_state["rm_loss_streak"] = self.loss_streak + 1
        else:
            st.session_state["rm_loss_streak"] = 0

    def reset_loss_streak(self) -> None:
        st.session_state["rm_loss_streak"] = 0

    def reset_trade_count(self) -> None:
        """Reset today's trade counter to 0 (manual override)."""
        st.session_state["rm_trade_count"] = 0

    def status_dict(self) -> dict:
        """Return a dict summarising current risk state (for display)."""
        allowed, reason = self.is_trading_allowed()
        session = settings.SESSION_FILTER.upper()
        hour    = _utc_now().hour
        windows = _session_windows()
        in_session = True
        if session in windows:
            s, e = windows[session]
            in_session = s <= hour < e

        return {
            "trade_count":      self.trade_count,
            "max_trades":       settings.MAX_TRADES_PER_DAY,
            "loss_streak":      self.loss_streak,
            "max_losses":       settings.MAX_CONSECUTIVE_LOSSES,
            "session_filter":   session,
            "in_session":       in_session,
            "trading_allowed":  allowed,
            "block_reason":     reason,
        }
