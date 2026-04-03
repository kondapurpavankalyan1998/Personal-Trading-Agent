"""
Alert / notification module.
Supports desktop toast, sound, and optional Telegram message.
"""

from __future__ import annotations

import logging
import datetime as dt

from config import settings
from strategy.signal_logic import Signal

logger = logging.getLogger(__name__)


# ── File logger for signal history ──────────────────────────────
def log_signal(symbol: str, signal: Signal) -> None:
    """Append one line to the signal log file."""
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts}  {symbol:<10}  {signal.direction:<5}  conf={signal.confidence:.0f}%  {signal.reason}\n"
    try:
        with open(settings.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError as exc:
        logger.warning("Could not write to log file: %s", exc)


# ── Desktop notification ────────────────────────────────────────
def desktop_notify(symbol: str, signal: Signal) -> None:
    if not settings.ENABLE_DESKTOP_ALERT:
        return
    try:
        from plyer import notification  # lightweight cross-platform toasts

        notification.notify(
            title=f"Signal: {signal.direction} {symbol}",
            message=f"Confidence {signal.confidence:.0f}% — {signal.reason}",
            timeout=5,
        )
    except Exception as exc:
        logger.debug("Desktop notification unavailable: %s", exc)


# ── Sound alert ─────────────────────────────────────────────────
def sound_alert() -> None:
    if not settings.ENABLE_SOUND_ALERT:
        return
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception:
        # Non-Windows: fall back to terminal bell
        print("\a", end="", flush=True)


# ── Telegram alert ──────────────────────────────────────────────
def telegram_notify(symbol: str, signal: Signal) -> None:
    if not settings.ENABLE_TELEGRAM_ALERT:
        return
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        logger.warning("Telegram credentials not configured.")
        return
    try:
        import requests

        text = (
            f"*{signal.direction}* {symbol}\n"
            f"Confidence: {signal.confidence:.0f}%\n"
            f"Expiry: {signal.expiry_minutes} min\n"
            f"Reason: {signal.reason}"
        )
        url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(
            url,
            json={
                "chat_id": settings.TELEGRAM_CHAT_ID,
                "text": text,
                "parse_mode": "Markdown",
            },
            timeout=10,
        )
    except Exception as exc:
        logger.warning("Telegram alert failed: %s", exc)


# ── ntfy.sh push alert (Phase 6) ────────────────────────────────
def ntfy_notify(symbol: str, signal: Signal) -> None:
    """
    Free mobile push via ntfy.sh — no account required.
    Set NTFY_TOPIC in settings.py (any unique string) and install the
    free ntfy app on iOS / Android, subscribed to the same topic.
    """
    if not settings.ENABLE_NTFY_ALERT:
        return
    if not settings.NTFY_TOPIC:
        logger.warning("ntfy topic not configured (NTFY_TOPIC is empty).")
        return
    try:
        import requests

        icon = "⬆️" if signal.direction == "BUY" else "⬇️"
        body = (
            f"Confidence: {signal.confidence:.0f}%  |  "
            f"Expiry: {signal.expiry_minutes} min\n"
            f"{signal.reason}"
        )
        requests.post(
            f"{settings.NTFY_SERVER}/{settings.NTFY_TOPIC}",
            data=body.encode("utf-8"),
            headers={
                "Title":    f"{icon} {signal.direction} {symbol}",
                "Priority": "high" if signal.confidence >= 70 else "default",
                "Tags":     signal.direction.lower(),
            },
            timeout=10,
        )
    except Exception as exc:
        logger.warning("ntfy alert failed: %s", exc)


# ── Pushover mobile push (Phase 6) ──────────────────────────────
def pushover_notify(symbol: str, signal: Signal) -> None:
    """
    Mobile push via Pushover (https://pushover.net — free 30-day trial, then one-time $5).
    Requires PUSHOVER_USER_KEY and PUSHOVER_API_TOKEN set in settings.py.
    """
    if not settings.ENABLE_PUSHOVER_ALERT:
        return
    if not settings.PUSHOVER_USER_KEY or not settings.PUSHOVER_API_TOKEN:
        logger.warning("Pushover credentials not configured.")
        return
    try:
        import requests

        priority = 1 if signal.confidence >= 70 else 0
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token":    settings.PUSHOVER_API_TOKEN,
                "user":     settings.PUSHOVER_USER_KEY,
                "title":    f"{signal.direction} {symbol}",
                "message":  (
                    f"Confidence: {signal.confidence:.0f}%  |  "
                    f"Expiry: {signal.expiry_minutes} min\n"
                    f"{signal.reason}"
                ),
                "priority": priority,
                "sound":    "cashregister" if signal.direction == "BUY" else "siren",
            },
            timeout=10,
        )
    except Exception as exc:
        logger.warning("Pushover alert failed: %s", exc)


# ── Unified dispatch ────────────────────────────────────────────
def send_alerts(symbol: str, signal: Signal) -> None:
    """Fire every enabled alert channel and log the signal."""
    if signal.direction == "HOLD":
        return  # only alert on actionable signals

    log_signal(symbol, signal)
    desktop_notify(symbol, signal)
    sound_alert()
    telegram_notify(symbol, signal)
    ntfy_notify(symbol, signal)
    pushover_notify(symbol, signal)
