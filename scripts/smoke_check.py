"""Basic project smoke checks.

Runs fast local checks that do not depend on network APIs.
Exit code 0 on success, non-zero on failure.
"""

from __future__ import annotations

import importlib
import py_compile
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep this list small and critical for quick feedback.
COMPILE_TARGETS = [
    "main.py",
    "config/settings.py",
    "ui/dashboard.py",
    "strategy/signal_logic.py",
    "strategy/mtf_confluence.py",
    "data/order_book.py",
    "data/nse_oi.py",
    "indicators/indicators.py",
]

IMPORT_TARGETS = [
    "config.settings",
    "indicators.indicators",
    "strategy.signal_logic",
    "strategy.mtf_confluence",
    "data.order_book",
    "data.nse_oi",
    "ui.dashboard",
]


def _compile_check() -> list[str]:
    errors: list[str] = []
    for rel in COMPILE_TARGETS:
        path = ROOT / rel
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:
            errors.append(f"Compile failed: {rel} -> {exc}")
    return errors


def _import_check() -> list[str]:
    errors: list[str] = []
    for mod in IMPORT_TARGETS:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            errors.append(f"Import failed: {mod} -> {exc}")
    return errors


def _core_logic_check() -> list[str]:
    errors: list[str] = []
    try:
        from indicators.indicators import compute_all
        from strategy.signal_logic import evaluate

        n = 260
        ts = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
        close = pd.Series(range(n), dtype=float) + 100.0
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "open": close - 0.2,
                "high": close + 0.4,
                "low": close - 0.5,
                "close": close,
                "volume": 1000.0,
            }
        )
        df = compute_all(df)
        sig = evaluate(df, expiry=15)
        if sig.direction not in {"BUY", "SELL", "HOLD"}:
            errors.append(f"Unexpected signal direction: {sig.direction}")
    except Exception as exc:
        errors.append(f"Core logic check failed: {exc}")
    return errors


def main() -> int:
    all_errors: list[str] = []
    all_errors.extend(_compile_check())
    all_errors.extend(_import_check())
    all_errors.extend(_core_logic_check())

    if all_errors:
        print("SMOKE_CHECK: FAIL")
        for err in all_errors:
            print(f"- {err}")
        return 1

    print("SMOKE_CHECK: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
