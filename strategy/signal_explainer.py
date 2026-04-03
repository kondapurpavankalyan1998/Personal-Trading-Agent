"""AI / LLM Signal Explanation Engine.

Generates a structured, human-readable Markdown narrative explaining why the
current signal is a BUY / SELL / HOLD.

The explanation is rule-based and requires no external API keys.
If ``openai_key`` is provided and the ``openai`` package is installed, the
rule-based draft is enhanced by GPT-4o-mini for a more conversational tone.
"""

from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from strategy.signal_logic import Signal


# ── Small helpers ─────────────────────────────────────────────────────────────

def _safe(val, default: float = float("nan")) -> float:
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    return val


def _fmt(val, decimals: int = 5) -> str:
    try:
        f = float(val)
        if math.isnan(f):
            return "N/A"
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


# ── Candle-pattern sentiment sets ─────────────────────────────────────────────
_BULLISH_PATS = {"Hammer", "Bullish Engulfing", "Morning Star"}
_BEARISH_PATS = {"Shooting Star", "Bearish Engulfing", "Evening Star"}


# ── Main function ─────────────────────────────────────────────────────────────

def explain_signal(
    signal: Signal,
    df: pd.DataFrame,
    symbol: str,
    openai_key: str = "",
) -> str:
    """
    Return a structured Markdown explanation for *signal*.

    Parameters
    ----------
    signal      : Signal object from ``strategy.signal_logic.evaluate``
    df          : DataFrame with indicator columns (at least the last row needed)
    symbol      : Display name, e.g. "EUR/USD"
    openai_key  : Optional OpenAI API key.  Blank = rule-based only.
    """
    if df.empty:
        return "_Insufficient data to generate an explanation._"

    last = df.iloc[-1]
    direction  = signal.direction
    confidence = signal.confidence
    regime     = signal.regime
    reason     = signal.reason

    # Extract indicator values
    rsi       = _safe(last.get("rsi"),           float("nan"))
    macd_hist = _safe(last.get("macd_hist"),      0.0)
    ema_fast  = _safe(last.get("ema_fast"),       float("nan"))
    ema_slow  = _safe(last.get("ema_slow"),       float("nan"))
    adx       = _safe(last.get("adx"),            float("nan"))
    atr       = _safe(last.get("atr"),            float("nan"))
    close_p   = float(last["close"])
    pattern   = str(last.get("pattern",        "") or "")
    chart_pat = str(last.get("chart_pattern",  "") or "")
    vwap      = _safe(last.get("vwap"),           float("nan"))
    stoch_k   = _safe(last.get("stoch_rsi_k"),    float("nan"))

    try:
        st_dir = int(_safe(last.get("supertrend_dir"), 0))
    except (TypeError, ValueError):
        st_dir = 0

    lines: list[str] = []

    # ── Headline ─────────────────────────────────────────────────────────────
    dir_emoji  = "🟢" if direction == "BUY" else ("🔴" if direction == "SELL" else "⚪")
    conf_label = (
        "High Conviction"     if confidence >= 70
        else "Moderate Conviction" if confidence >= 50
        else "Low Conviction"
    )
    lines.append(f"## {dir_emoji}  Why is **{symbol}** a **{direction}**?")
    lines.append(f"**Confidence:** {confidence:.0f}% — *{conf_label}*\n")

    # ── 1. Market Context ────────────────────────────────────────────────────
    lines.append("### 🌐 Market Context")
    regime_descs = {
        "TRENDING":  "The market is in a **trending** regime — momentum strategies perform best.",
        "RANGING":   "The market is **ranging** — mean-reversion and S/R strategies are preferred.",
        "VOLATILE":  "Volatility is **elevated** (ATR spike) — confidence threshold is raised.",
        "CHOPPY":    "Price action is **choppy** — signal conviction is inherently reduced.",
    }
    lines.append(regime_descs.get(regime, f"Market regime: **{regime}**."))

    if not math.isnan(float(adx)):
        adx_f    = float(adx)
        adx_desc = "strong trend" if adx_f > 25 else "weak / ranging market"
        lines.append(f"- **ADX {adx_f:.1f}** confirms a {adx_desc}.")

    # ── 2. Price vs Key Levels ───────────────────────────────────────────────
    lines.append("\n### 📍 Price vs Key Levels")

    ef, es = float(ema_fast), float(ema_slow)
    if not math.isnan(ef) and not math.isnan(es):
        align = "**above** (bullish)" if ef > es else "**below** (bearish)"
        lines.append(f"- EMA Fast ({_fmt(ef)}) is {align} EMA Slow ({_fmt(es)}).")

    vwap_f = float(vwap)
    if not math.isnan(vwap_f) and vwap_f > 0:
        side = "above" if close_p > vwap_f else "below"
        bias = "bullish" if side == "above" else "bearish"
        lines.append(f"- Price is **{side} VWAP** ({_fmt(vwap_f)}) — intraday bias is {bias}.")

    if signal.stop_loss and signal.stop_loss > 0:
        risk   = abs(close_p - signal.stop_loss)
        reward = abs(signal.take_profit - close_p)
        rr     = reward / risk if risk > 0 else 0.0
        lines.append(
            f"- **Stop Loss:** {_fmt(signal.stop_loss)} | "
            f"**Take Profit:** {_fmt(signal.take_profit)} | "
            f"**R:R = 1:{rr:.1f}**"
        )

    # ── 3. Momentum Signals ──────────────────────────────────────────────────
    lines.append("\n### 📊 Momentum Signals")

    if not math.isnan(float(rsi)):
        rv = float(rsi)
        if rv < 35:
            rsi_desc = f"RSI **{rv:.1f}** — *oversold*; potential bounce supports a {direction}."
        elif rv > 65:
            rsi_desc = f"RSI **{rv:.1f}** — *overbought*; potential reversal supports a {direction}."
        else:
            rsi_desc = f"RSI **{rv:.1f}** — neutral zone, no strong directional RSI bias."
        lines.append(f"- {rsi_desc}")

    mh = float(macd_hist)
    macd_desc = (
        "MACD histogram **positive** — upside momentum building."
        if mh > 0
        else "MACD histogram **negative** — downside momentum building."
    )
    lines.append(f"- {macd_desc}")

    if not math.isnan(float(stoch_k)):
        sk = float(stoch_k) * 100
        if sk < 20:
            sk_desc = f"StochRSI K **{sk:.0f}** — oversold, supports a bullish bounce."
        elif sk > 80:
            sk_desc = f"StochRSI K **{sk:.0f}** — overbought, supports a bearish reversal."
        else:
            sk_desc = f"StochRSI K **{sk:.0f}** — neutral."
        lines.append(f"- {sk_desc}")

    if st_dir == 1:
        lines.append("- **Supertrend** 🟢 — price is above the band (bullish filter).")
    elif st_dir == -1:
        lines.append("- **Supertrend** 🔴 — price is below the band (bearish filter).")

    # ── 4. Pattern Recognition ───────────────────────────────────────────────
    pat_section_added = False
    if pattern:
        lines.append("\n### 🕯️ Candlestick Pattern")
        pat_section_added = True
        if pattern in _BULLISH_PATS:
            lines.append(f"- **{pattern}** — a traditionally bullish reversal formation.")
        elif pattern in _BEARISH_PATS:
            lines.append(f"- **{pattern}** — a traditionally bearish reversal formation.")
        else:
            lines.append(f"- **{pattern}** detected (neutral / indecision).")

    if chart_pat:
        if not pat_section_added:
            lines.append("\n### 🕯️ Chart Pattern")
        lines.append(f"- Multi-bar pattern: **{chart_pat}**")

    # ── 5. Risk Assessment ───────────────────────────────────────────────────
    lines.append("\n### ⚠️ Risk Assessment")

    atr_f = float(atr)
    if not math.isnan(atr_f) and atr_f > 0:
        atr_pct = atr_f / close_p * 100
        vol_lvl = "elevated" if atr_pct > 0.3 else ("normal" if atr_pct > 0.1 else "low")
        lines.append(
            f"- ATR {_fmt(atr_f)} ({atr_pct:.3f}% of price) — volatility is *{vol_lvl}*."
        )

    if confidence >= 70:
        lines.append("- Confidence is **high** — standard position sizing applies.")
    elif confidence >= 50:
        lines.append("- Confidence is **moderate** — consider half-size position.")
    else:
        lines.append("- Confidence is **low** — smaller stake or sit out advised.")

    # ── 6. Scoring Engine Summary ────────────────────────────────────────────
    lines.append("\n### 🧮 Scoring Engine Summary")
    lines.append(f"> {reason}")

    lines.append("\n---")
    lines.append(
        "_Auto-generated by a rule-based AI engine. "
        "For educational purposes only — not financial advice._"
    )

    narrative = "\n".join(lines)

    # ── LLM enhancement chain: Groq → Gemini → OpenAI → rule-based ──────────
    _prompt = (
        f"You are a professional trading analyst. "
        f"Given this structured signal analysis for {symbol} ({direction}), "
        f"rewrite it as a concise, confident 3-paragraph analyst note. "
        f"Preserve all key numbers. Do not invent price targets.\n\n"
        f"{narrative}"
    )

    # 1. Try Groq (free, fastest)
    _groq_key = ""
    try:
        from config import settings as _s
        _groq_key = _s.GROQ_API_KEY or ""
    except Exception:
        pass
    if _groq_key:
        try:
            import requests as _req
            _resp = _req.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {_groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": _prompt}],
                    "max_tokens": 450,
                    "temperature": 0.35,
                },
                timeout=15,
            )
            if _resp.status_code == 200:
                _text = _resp.json()["choices"][0]["message"]["content"].strip()
                return f"{narrative}\n\n---\n### 🤖 Groq AI Analyst Note (LLaMA 3.3 70B)\n{_text}"
        except Exception:
            pass

    # 2. Try Google Gemini 1.5 Flash (free)
    _gemini_key = ""
    try:
        from config import settings as _s
        _gemini_key = _s.GEMINI_API_KEY or ""
    except Exception:
        pass
    if _gemini_key:
        try:
            import requests as _req
            _resp = _req.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={_gemini_key}",
                headers={"Content-Type": "application/json"},
                json={"contents": [{"parts": [{"text": _prompt}]}]},
                timeout=15,
            )
            if _resp.status_code == 200:
                _text = _resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                return f"{narrative}\n\n---\n### 🤖 Gemini AI Analyst Note (1.5 Flash)\n{_text}"
        except Exception:
            pass

    # 3. Try OpenAI GPT-4o-mini (if key provided via UI)
    if openai_key:
        try:
            import openai  # type: ignore
            client = openai.OpenAI(api_key=openai_key)
            prompt = _prompt
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=450,
                temperature=0.35,
            )
            gpt_text = resp.choices[0].message.content.strip()
            return f"{narrative}\n\n---\n### 🤖 GPT-Enhanced Analyst Note\n{gpt_text}"
        except Exception:
            pass

    return narrative
