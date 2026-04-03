"""
Streamlit dashboard for the Trading Signal Agent.
Run with:  streamlit run main.py
"""

from __future__ import annotations

import datetime as dt
import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from config import settings
from data.data_fetcher import fetch_candles
from data.mtf_fetcher import get_htf_df
from data.currency_strength import get_currency_strength
from data.order_book import get_order_book
from data.nse_oi import get_nse_oi
from indicators.indicators import compute_all, find_sr_levels, compute_volume_profile
from strategy.signal_logic import evaluate, Signal
from strategy.mtf_confluence import get_mtf_confluence
from strategy.regime_selector import detect_regime, suggest_strategy
from strategy.risk_manager import RiskManager
from strategy.backtest import run_backtest
from strategy.ema_pullback import run_ema_pullback_backtest, EMA_FAST, EMA_MID, EMA_SLOW
from strategy.sr_retest import run_sr_retest_backtest
from strategy.vwap_ema import run_vwap_ema_backtest
from strategy.orb import run_orb_backtest
from strategy.scenario import analyze_scenario
from alerts.notifier import send_alerts, log_signal
from plotly.subplots import make_subplots
from data.economic_calendar import get_calendar
from data.trade_journal import (
    log_trade as jnl_log,
    load_journal,
    update_outcome as jnl_update,
    clear_journal,
    auto_resolve_open_trades,
)
from strategy.signal_explainer import explain_signal
from data.sentiment import get_sentiment, get_enriched_sentiment
from data.options_flow import get_options_flow
from data.macro import (
    get_fear_greed,
    fear_greed_color,
    get_fred_macro,
    get_alpha_vantage_fundamentals,
    get_nse_fii_dii,
)


# ── Page config ─────────────────────────────────────────────────
st.set_page_config(page_title="Trading Signal Agent", layout="wide")


def _color(signal: Signal) -> str:
    if signal.direction == "BUY":
        return "green"
    elif signal.direction == "SELL":
        return "red"
    return "gray"


def _price_fmt(price: float) -> str:
    """Format price label — more decimals for forex, fewer for crypto."""
    if price > 1000:
        return f"{price:,.2f}"
    if price > 10:
        return f"{price:.4f}"
    return f"{price:.5f}"


def build_chart(
    df,
    symbol: str,
    signal: Signal | None = None,
    sr_levels: list | None = None,
    show_ichimoku: bool = True,
    show_fibonacci: bool = True,
    show_supertrend: bool = True,
    show_vwap: bool = True,
    show_pivots: bool = True,
    show_sessions: bool = True,
    show_smc: bool = True,
    show_volume_profile: bool = True,
) -> go.Figure:
    """Build candlestick + Bollinger Bands + EMA + optional overlay chart."""
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
        )
    )

    if "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["bb_upper"],
                                 line=dict(width=1, dash="dot", color="rgba(100,100,255,0.4)"),
                                 name="BB Upper"))
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["bb_lower"],
                                 line=dict(width=1, dash="dot", color="rgba(100,100,255,0.4)"),
                                 fill="tonexty", fillcolor="rgba(100,100,255,0.07)",
                                 name="BB Lower"))

    if "ema_fast" in df.columns:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema_fast"],
                                 line=dict(width=1, color="orange"), name=f"EMA {settings.EMA_FAST}"))
    if "ema_slow" in df.columns:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema_slow"],
                                 line=dict(width=1, color="purple"), name=f"EMA {settings.EMA_SLOW}"))

    # ── Ichimoku Cloud ───────────────────────────────────────────
    if show_ichimoku and "ichi_senkou_a" in df.columns:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ichi_tenkan"],
                                 line=dict(width=1, color="rgba(0,191,255,0.7)"), name="Tenkan"))
        fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ichi_kijun"],
                                 line=dict(width=1, color="rgba(255,105,180,0.7)"), name="Kijun"))
        # Cloud: shaded region between Senkou A and B
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["ichi_senkou_a"],
            line=dict(width=0), showlegend=False, name="Senkou A"))
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["ichi_senkou_b"],
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(100,200,100,0.10)",
            name="Ichimoku Cloud"))

    # ── Fibonacci Retracement Levels ─────────────────────────────
    if show_fibonacci and "fib_618" in df.columns:
        fib_cols  = {"fib_236": "23.6%", "fib_382": "38.2%",
                     "fib_500": "50.0%", "fib_618": "61.8%", "fib_786": "78.6%"}
        fib_color = "rgba(255,215,0,0.55)"
        last_ts   = df["timestamp"].iloc[-1]
        first_ts  = df["timestamp"].iloc[0]
        for col, label in fib_cols.items():
            level = float(df[col].iloc[-1])
            if level <= 0:
                continue
            fig.add_shape(type="line",
                          x0=first_ts, x1=last_ts,
                          y0=level, y1=level,
                          xref="x", yref="y",
                          line=dict(color=fib_color, width=0.8, dash="dot"))
            fig.add_annotation(
                x=0.99, xref="paper",
                y=level, yref="y",
                text=f" Fib {label} ",
                showarrow=False,
                xanchor="right",
                font=dict(color="rgba(255,215,0,0.85)", size=8),
                bgcolor="rgba(15,15,15,0.50)",
                borderpad=1,
            )

    # ── Support / Resistance levels (15 m swing pivots) ─────────
    if sr_levels:
        for sr_price, sr_kind, sr_touches in sr_levels:
            sr_clr = "rgba(38,166,154,0.90)" if sr_kind == "support" else "rgba(239,83,80,0.90)"
            sr_lbl = "S" if sr_kind == "support" else "R"
            fig.add_hline(
                y=sr_price,
                line_dash="dot",
                line_color=sr_clr,
                line_width=1.1,
            )
            fig.add_annotation(
                x=0.01, xref="paper",
                y=sr_price, yref="y",
                text=f" {sr_lbl} · {_price_fmt(sr_price)} ({sr_touches}✓) ",
                showarrow=False,
                xanchor="left",
                font=dict(color=sr_clr, size=9),
                bgcolor="rgba(15,15,15,0.68)",
                borderpad=2,
            )

    # ── Supertrend line ──────────────────────────────────────────
    if show_supertrend and "supertrend" in df.columns and "supertrend_dir" in df.columns:
        bull_mask = df["supertrend_dir"] == 1
        bear_mask = df["supertrend_dir"] == -1
        if bull_mask.any():
            fig.add_trace(go.Scatter(
                x=df.loc[bull_mask, "timestamp"],
                y=df.loc[bull_mask, "supertrend"],
                mode="markers",
                marker=dict(symbol="circle", size=3, color="#26a69a"),
                name="Supertrend ▲",
            ))
        if bear_mask.any():
            fig.add_trace(go.Scatter(
                x=df.loc[bear_mask, "timestamp"],
                y=df.loc[bear_mask, "supertrend"],
                mode="markers",
                marker=dict(symbol="circle", size=3, color="#ef5350"),
                name="Supertrend ▼",
            ))

    # ── VWAP ─────────────────────────────────────────────────────
    if show_vwap and "vwap" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["vwap"],
            line=dict(width=1.5, color="cyan", dash="dash"),
            name="VWAP",
        ))

    # ── Pivot Points ─────────────────────────────────────────────
    if show_pivots and "pivot_pp" in df.columns:
        last_ts   = df["timestamp"].iloc[-1]
        first_ts  = df["timestamp"].iloc[0]
        _pp_lines = [
            ("pivot_pp", "PP",  "rgba(255,167,38,0.90)"),
            ("pivot_r1", "R1",  "rgba(239,83,80,0.85)"),
            ("pivot_r2", "R2",  "rgba(239,83,80,0.60)"),
            ("pivot_s1", "S1",  "rgba(38,166,154,0.85)"),
            ("pivot_s2", "S2",  "rgba(38,166,154,0.60)"),
        ]
        for col, lbl, clr in _pp_lines:
            if col not in df.columns:
                continue
            val = df[col].dropna()
            if val.empty:
                continue
            level = float(val.iloc[-1])
            fig.add_shape(
                type="line",
                x0=first_ts, x1=last_ts,
                y0=level, y1=level,
                xref="x", yref="y",
                line=dict(color=clr, width=1, dash="dashdot"),
            )
            fig.add_annotation(
                x=0.5, xref="paper",
                y=level, yref="y",
                text=f" {lbl} {_price_fmt(level)} ",
                showarrow=False,
                font=dict(color=clr, size=8),
                bgcolor="rgba(15,15,15,0.55)",
                borderpad=1,
            )

    # ── Session Highlighting ─────────────────────────────────────
    if show_sessions and "timestamp" in df.columns:
        _sessions = [
            ("Asia",   0,  9,  "rgba(80,80,200,0.06)"),
            ("London", 8,  17, "rgba(255,200,0,0.06)"),
            ("NY",     13, 22, "rgba(200,80,80,0.06)"),
        ]
        times = pd.to_datetime(df["timestamp"])
        dates = times.dt.date.unique()
        for session_date in dates:
            for sess_name, h_start, h_end, fill_clr in _sessions:
                x0 = pd.Timestamp(session_date, tz="UTC") + pd.Timedelta(hours=h_start)
                x1 = pd.Timestamp(session_date, tz="UTC") + pd.Timedelta(hours=h_end)
                fig.add_vrect(
                    x0=x0, x1=x1,
                    fillcolor=fill_clr,
                    line_width=0,
                    annotation_text=sess_name,
                    annotation_position="top left",
                    annotation_font_size=7,
                    annotation_font_color="rgba(200,200,200,0.5)",
                )

    # ── SMC Order Blocks & FVG ───────────────────────────────────
    if show_smc and len(df) > 0:
        last_row = df.iloc[-1]
        last_ts  = df["timestamp"].iloc[-1]
        first_ts = df["timestamp"].iloc[0]

        for prefix, fill in [("smc_ob_bull", "rgba(38,166,154,0.15)"),
                              ("smc_ob_bear", "rgba(239,83,80,0.15)")]:
            hi_col, lo_col = f"{prefix}_hi", f"{prefix}_lo"
            if hi_col in df.columns:
                ob_hi = last_row.get(hi_col, float("nan"))
                ob_lo = last_row.get(lo_col, float("nan"))
                try:
                    import math as _m
                    if not (_m.isnan(ob_hi) or _m.isnan(ob_lo)):
                        fig.add_shape(
                            type="rect",
                            x0=first_ts, x1=last_ts,
                            y0=ob_lo, y1=ob_hi,
                            xref="x", yref="y",
                            fillcolor=fill,
                            line=dict(width=0.5,
                                      color=fill.replace("0.15", "0.7")),
                        )
                except Exception:
                    pass

        for prefix, fill in [("smc_fvg_bull", "rgba(38,166,154,0.20)"),
                              ("smc_fvg_bear", "rgba(239,83,80,0.20)")]:
            hi_col, lo_col = f"{prefix}_hi", f"{prefix}_lo"
            if hi_col in df.columns:
                fvg_hi = last_row.get(hi_col, float("nan"))
                fvg_lo = last_row.get(lo_col, float("nan"))
                try:
                    import math as _m
                    if not (_m.isnan(fvg_hi) or _m.isnan(fvg_lo)):
                        fig.add_shape(
                            type="rect",
                            x0=first_ts, x1=last_ts,
                            y0=fvg_lo, y1=fvg_hi,
                            xref="x", yref="y",
                            fillcolor=fill,
                            line=dict(width=0),
                        )
                except Exception:
                    pass

    # ── Volume Profile (VPVR) ────────────────────────────────────
    if show_volume_profile:
        try:
            vp = compute_volume_profile(df, bins=24)
            if vp:
                max_v = vp["max_vol"]
                poc   = vp["poc"]
                price_range = float(df["high"].max()) - float(df["low"].min())
                if price_range > 0 and max_v > 0:
                    x_end_f  = df["timestamp"].iloc[-1]
                    x_start_f = df["timestamp"].iloc[-1] - (
                        df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]
                    ) * 0.0  # anchored to right side
                    for center, vol in zip(vp["centers"], vp["volumes"]):
                        if vol <= 0:
                            continue
                        bar_width = (
                            (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()
                            / max(len(df), 1) * (vol / max_v) * 8
                        )
                        clr = "rgba(255,167,38,0.55)" if abs(center - poc) / price_range < 0.02 else "rgba(150,150,150,0.25)"
                        fig.add_shape(
                            type="rect",
                            x0=x_end_f,
                            x1=x_end_f + pd.Timedelta(seconds=bar_width),
                            y0=center - price_range / 48,
                            y1=center + price_range / 48,
                            xref="x", yref="y",
                            fillcolor=clr,
                            line=dict(width=0),
                        )
                # ── VAH / VAL / POC lines ────────────────────────
                first_ts = df["timestamp"].iloc[0]
                last_ts  = df["timestamp"].iloc[-1]
                for level, lbl, clr in [
                    (vp.get("vah"), "VAH", "rgba(38,166,154,0.90)"),
                    (vp.get("poc"), "POC", "rgba(255,167,38,0.90)"),
                    (vp.get("val"), "VAL", "rgba(239,83,80,0.90)"),
                ]:
                    if level and not _isnan(level):
                        fig.add_shape(
                            type="line",
                            x0=first_ts, x1=last_ts,
                            y0=level, y1=level,
                            xref="x", yref="y",
                            line=dict(color=clr, width=1, dash="dot"),
                        )
                        fig.add_annotation(
                            x=0.99, xref="paper",
                            y=level, yref="y",
                            text=f" {lbl} {_price_fmt(level)} ",
                            showarrow=False,
                            xanchor="right",
                            font=dict(color=clr, size=8),
                            bgcolor="rgba(15,15,15,0.55)",
                            borderpad=1,
                        )
        except Exception:
            pass

    # ── Current price line (TradingView style) ───────────────────
    current_price = float(df["close"].iloc[-1])
    prev_price    = float(df["close"].iloc[-2]) if len(df) > 1 else current_price
    price_color   = "#26a69a" if current_price >= prev_price else "#ef5350"

    x_start = df["timestamp"].iloc[0]
    x_end   = df["timestamp"].iloc[-1]

    fig.add_shape(
        type="line",
        x0=x_start, x1=x_end,
        y0=current_price, y1=current_price,
        xref="x", yref="y",
        line=dict(color=price_color, width=1, dash="dash"),
    )

    fig.add_annotation(
        x=1, xref="paper",
        y=current_price, yref="y",
        text=f"  {_price_fmt(current_price)}  ",
        showarrow=False,
        xanchor="left",
        font=dict(color="white", size=11),
        bgcolor=price_color,
        bordercolor=price_color,
        borderwidth=1,
        borderpad=3,
    )

    fig.update_layout(
        title=f"{symbol} — Candlestick",
        xaxis_rangeslider_visible=False,
        height=820,
        uirevision="constant",
        margin=dict(l=0, r=80, t=40, b=0),
    )
    return fig


def _isnan(v) -> bool:
    try:
        import math
        return v is None or math.isnan(v)
    except (TypeError, ValueError):
        return True


def _apply_quality_gate(signal: Signal, mtf_result: dict | None = None) -> Signal:
    """Downgrade weak signals to HOLD using configurable quality constraints."""
    if not getattr(settings, "ENABLE_QUALITY_GATE", True):
        return signal
    if signal.direction == "HOLD":
        return signal

    regime = (signal.regime or "").upper()
    direction = signal.direction.upper()
    conf = float(signal.confidence)

    if getattr(settings, "QUALITY_BLOCK_RANGING", False) and regime == "RANGING":
        return Signal(
            "HOLD",
            signal.expiry_minutes,
            signal.confidence,
            f"[QUALITY] Blocked in RANGING regime | {signal.reason}",
            signal.regime,
            signal.pattern,
            signal.stop_loss,
            signal.take_profit,
            signal.atr,
        )

    if (
        getattr(settings, "QUALITY_BLOCK_BUY_IN_RANGING", False)
        and regime == "RANGING"
        and direction == "BUY"
    ):
        return Signal(
            "HOLD",
            signal.expiry_minutes,
            signal.confidence,
            f"[QUALITY] BUY blocked in RANGING | {signal.reason}",
            signal.regime,
            signal.pattern,
            signal.stop_loss,
            signal.take_profit,
            signal.atr,
        )

    min_by_regime = getattr(settings, "QUALITY_MIN_CONFIDENCE_BY_REGIME", {}) or {}
    min_base_buy = float(getattr(settings, "QUALITY_MIN_CONFIDENCE_BUY", 85))
    min_base_sell = float(getattr(settings, "QUALITY_MIN_CONFIDENCE_SELL", 75))
    base_floor = min_base_buy if direction == "BUY" else min_base_sell
    regime_floor = float(min_by_regime.get(regime, base_floor))
    floor = max(base_floor, regime_floor)

    if conf < floor:
        return Signal(
            "HOLD",
            signal.expiry_minutes,
            signal.confidence,
            f"[QUALITY] Confidence {conf:.0f}% < {floor:.0f}% | {signal.reason}",
            signal.regime,
            signal.pattern,
            signal.stop_loss,
            signal.take_profit,
            signal.atr,
        )

    min_mtf = int(getattr(settings, "QUALITY_REQUIRE_MTF_AGREEMENT", 0) or 0)
    if min_mtf > 0:
        agreement = int((mtf_result or {}).get("agreement", 0) or 0)
        if agreement < min_mtf:
            return Signal(
                "HOLD",
                signal.expiry_minutes,
                signal.confidence,
                f"[QUALITY] MTF agreement {agreement}/{min_mtf} too low | {signal.reason}",
                signal.regime,
                signal.pattern,
                signal.stop_loss,
                signal.take_profit,
                signal.atr,
            )

    return signal


def render() -> None:
    """Main dashboard render function."""

    st.title("Trading Signal Agent v1.0")

    def _fmt_expiry(m: int) -> str:
        """Human-readable label for an expiry/horizon value in minutes."""
        if m < 60:
            return f"{m} min"
        if m < 1440:
            h = m // 60
            return f"{h} hour" if h == 1 else f"{h} hours"
        d = m // 1440
        return f"{d} day" if d == 1 else f"{d} days"

    # Keep primary UI timeframe choices focused and explicit.
    ui_timeframes = [tf for tf in ["1m", "3m", "5m", "15m", "30m", "1h", "1d"] if tf in settings.TIMEFRAMES]
    if not ui_timeframes:
        ui_timeframes = settings.TIMEFRAMES
    ui_default_tf = settings.DEFAULT_TIMEFRAME if settings.DEFAULT_TIMEFRAME in ui_timeframes else ui_timeframes[0]

    # ── Sidebar controls ────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")
        market = st.selectbox("Market", list(settings.MARKET_GROUPS.keys()), key="market")
        market_symbols = settings.MARKET_GROUPS[market]
        symbol = st.selectbox("Symbol", market_symbols, index=0, key="symbol")
        timeframe = st.selectbox("Timeframe", ui_timeframes,
                                 index=ui_timeframes.index(ui_default_tf))
        expiry = st.selectbox("Horizon", settings.EXPIRY_OPTIONS,
                              index=settings.EXPIRY_OPTIONS.index(settings.DEFAULT_EXPIRY),
                              format_func=_fmt_expiry)
        st.caption("🔄 Live tab refreshes every 1 s automatically")

        # ── Risk Controls display ────────────────────────────
        st.divider()
        st.markdown("#### ⚠️ Risk Controls")
        _rm = RiskManager()
        _rs = _rm.status_dict()
        _allowed, _block = _rs["trading_allowed"], _rs["block_reason"]

        _trade_pct = int(_rs["trade_count"] / max(_rs["max_trades"], 1) * 100)
        st.markdown(
            f"**Trades today:** {_rs['trade_count']} / {_rs['max_trades']}"
        )
        st.progress(_trade_pct)

        _loss_color = "red" if _rs["loss_streak"] >= _rs["max_losses"] else "orange" if _rs["loss_streak"] >= 2 else "green"
        st.markdown(
            f"**Loss streak:** <span style='color:{_loss_color}'>{_rs['loss_streak']} / {_rs['max_losses']}</span>",
            unsafe_allow_html=True,
        )

        _sess = _rs["session_filter"]
        if _sess != "ALL":
            _sess_icon = "🟢" if _rs["in_session"] else "🔴"
            st.markdown(f"**Session:** {_sess_icon} {_sess}")

        if not _allowed:
            st.warning(f"🚫 {_block}", icon=None)

        _btn_col1, _btn_col2 = st.columns(2)
        with _btn_col1:
            if st.button("Reset loss streak", use_container_width=True, key="rm_rst_loss"):
                _rm.reset_loss_streak()
                st.rerun()
        with _btn_col2:
            if st.button("Reset daily count", use_container_width=True, key="rm_rst_cnt",
                         help="Resets today's trade counter back to 0"):
                _rm.reset_trade_count()
                st.rerun()

        # ── Chart Layers ─────────────────────────────────────
        st.divider()
        st.markdown("#### 📊 Chart Layers")
        show_supertrend = st.checkbox("Supertrend",       value=True,  key="layer_st")
        show_vwap       = st.checkbox("VWAP",             value=True,  key="layer_vwap")
        show_pivots     = st.checkbox("Pivot Points",     value=True,  key="layer_piv")
        show_sessions   = st.checkbox("Session Zones",    value=False, key="layer_sess")
        show_smc        = st.checkbox("SMC (OB / FVG)",   value=True,  key="layer_smc")
        show_vp         = st.checkbox("Volume Profile",   value=False, key="layer_vp")
        show_ichimoku   = st.checkbox("Ichimoku Cloud",   value=True,  key="layer_ichi")
        show_fibonacci  = st.checkbox("Fibonacci Levels", value=True,  key="layer_fib")

    tab_live, tab_backtest, tab_scenario, tab_scanner, tab_strength, tab_journal, tab_intel, tab_patterns, tab_about = st.tabs(
        ["📈 Live Signals", "🧪 Backtesting", "🔮 Next Day Scenario", "🔍 Scanner", "💱 Strength", "📓 Journal", "🧠 Intelligence", "🕯 Patterns", "ℹ️ About"]
    )

    # ════════════════════════════════════════════════════════════
    # TAB 1 — LIVE SIGNALS
    #   _chart_frag  → re-renders every 30 s  (stable, no jumping)
    #   _signal_frag → re-renders every  1 s  (live price + signal)
    # ════════════════════════════════════════════════════════════
    with tab_live:

        # ── Auto-resolve expired open trades ──────────────────
        auto_resolve_open_trades()

        # ── Win / Loss performance bar ────────────────────────
        _jdf_live = load_journal()
        if not _jdf_live.empty:
            _lj_closed = _jdf_live[~_jdf_live["outcome"].isin(["OPEN", "EXPIRED"])]
            _lj_wins   = (_lj_closed["outcome"] == "WIN").sum()
            _lj_losses = (_lj_closed["outcome"] == "LOSS").sum()
            _lj_open   = (_jdf_live["outcome"] == "OPEN").sum()
            _lj_total  = _lj_wins + _lj_losses
            _lj_wr     = _lj_wins / max(_lj_total, 1) * 100
            _lj_c1, _lj_c2, _lj_c3, _lj_c4, _lj_c5 = st.columns(5)
            _lj_c1.metric("📋 Logged",   int(len(_jdf_live)))
            _lj_c2.metric("✅ Wins",      int(_lj_wins))
            _lj_c3.metric("❌ Losses",    int(_lj_losses))
            _lj_c4.metric("🔄 Open",      int(_lj_open))
            _lj_c5.metric("🎯 Win Rate",  f"{_lj_wr:.0f}%",
                          delta="▲ Good" if _lj_wr >= 50 else "▼ Low",
                          delta_color="normal" if _lj_wr >= 50 else "inverse")
            st.divider()

        @st.fragment(run_every=1)
        def _live_frag(symbol: str, timeframe: str, expiry: int) -> None:
            """Single fragment: refreshes every 1 s.
            Candle data is cached 5 s; S/R levels cached 2 min.
            uirevision="constant" on the chart prevents Plotly re-animation."""
            now = time.monotonic()
            data_key    = f"live_df_{symbol}_{timeframe}"
            data_ts_key = f"live_ts_{symbol}_{timeframe}"
            sr_key      = f"sr_levels_{symbol}"
            sr_ts_key   = f"sr_ts_{symbol}"

            # ── Candle limit per timeframe (cover ~1 week of data) ─────────
            _tf_limit   = {"1m": 10080, "3m": 3360, "5m": 2016, "15m": 672, "30m": 336, "1h": 168, "1w": 52, "1d": 7}
            live_limit  = _tf_limit.get(timeframe, 672)
            # 1d candles update once per day — cache 60 s; others cache 5 s
            _cache_ttl  = 60 if timeframe == "1d" else 5

            # ── Refresh candle data ───────────────────────────────
            if now - st.session_state.get(data_ts_key, 0) > _cache_ttl:
                try:
                    _df = fetch_candles(symbol, timeframe, live_limit)
                    # For intraday: keep yesterday + today only
                    # For 1d: keep all fetched candles (up to 1 year)
                    if timeframe != "1d":
                        _cutoff = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
                        _df = _df[_df["timestamp"] >= _cutoff].reset_index(drop=True)
                    _df = compute_all(_df)
                    st.session_state[data_key]    = _df
                    st.session_state[data_ts_key] = now
                except Exception as exc:
                    if st.session_state.get(data_key) is None:
                        st.error(f"Data fetch error: {exc}")

            # ── Refresh S/R every 2 min ───────────────────────────
            if now - st.session_state.get(sr_ts_key, 0) > 120:
                try:
                    df_15m = fetch_candles(symbol, "15m", 200)
                    st.session_state[sr_key] = find_sr_levels(df_15m)
                except Exception:
                    st.session_state.setdefault(sr_key, [])
                st.session_state[sr_ts_key] = now

            df = st.session_state.get(data_key)
            if df is None:
                st.info("⏳ Loading market data…")
                return

            sr_levels = st.session_state.get(sr_key, [])

            # ── Refresh HTF data every 60 s ───────────────────────
            htf_key    = f"htf_{symbol}_{timeframe}"
            htf_ts_key = f"htf_ts_{symbol}_{timeframe}"
            if now - st.session_state.get(htf_ts_key, 0) > 60:
                try:
                    _htf = get_htf_df(symbol, timeframe)
                    if _htf is not None:
                        st.session_state[htf_key] = _htf
                except Exception:
                    pass
                st.session_state[htf_ts_key] = now
            htf_df = st.session_state.get(htf_key)

            # ── MTF Confluence (cached 60 s) ───────────────────────
            mtf_key    = f"mtf_{symbol}_{timeframe}"
            mtf_ts_key = f"mtf_ts_{symbol}_{timeframe}"
            if now - st.session_state.get(mtf_ts_key, 0) > 60:
                try:
                    _mtf = get_mtf_confluence(symbol, timeframe, expiry)
                    st.session_state[mtf_key] = _mtf
                except Exception:
                    st.session_state.setdefault(mtf_key, {})
                st.session_state[mtf_ts_key] = now
            mtf_result = st.session_state.get(mtf_key, {})

            # ── Order Book DOM (cached 5 s, crypto only) ───────────
            ob_key    = f"ob_{symbol}"
            ob_ts_key = f"ob_ts_{symbol}"
            if now - st.session_state.get(ob_ts_key, 0) > 5:
                try:
                    st.session_state[ob_key] = get_order_book(symbol)
                except Exception:
                    st.session_state.setdefault(ob_key, {"available": False})
                st.session_state[ob_ts_key] = now
            ob_data = st.session_state.get(ob_key, {"available": False})

            # ── NSE Open Interest (cached 120 s, Indian indices only) ─
            nse_oi_key    = f"nse_oi_{symbol}"
            nse_oi_ts_key = f"nse_oi_ts_{symbol}"
            _nse_allowed  = getattr(settings, "NSE_OI_SYMBOLS", ["NIFTY50", "NIFTYBANK"])
            if symbol.upper() in [s.upper() for s in _nse_allowed]:
                if now - st.session_state.get(nse_oi_ts_key, 0) > 120:
                    try:
                        st.session_state[nse_oi_key] = get_nse_oi(symbol)
                    except Exception:
                        st.session_state.setdefault(nse_oi_key, {"available": False})
                    st.session_state[nse_oi_ts_key] = now
            nse_oi_data = st.session_state.get(nse_oi_key, {"available": False})

            # ── Economic Calendar (cached 30 min) ──────────────────
            _eco_ts_key = "eco_cal_ts"
            if now - st.session_state.get(_eco_ts_key, 0) > 1800:
                try:
                    st.session_state["eco_cal"] = get_calendar(days_ahead=3)
                except Exception:
                    st.session_state.setdefault("eco_cal", pd.DataFrame(
                        columns=["time", "country", "event", "impact", "forecast", "previous"]))
                st.session_state[_eco_ts_key] = now
            cal_events = st.session_state.get(
                "eco_cal",
                pd.DataFrame(columns=["time", "country", "event", "impact", "forecast", "previous"]),
            )

            signal    = evaluate(df, expiry, htf_df=htf_df)

            # ── Apply MTF confluence bonus ─────────────────────────
            if (
                mtf_result.get("confluence_met")
                and mtf_result.get("direction") == signal.direction
                and signal.direction != "HOLD"
            ):
                _bonus = float(mtf_result.get("bonus_score", 0.0))
                signal = Signal(
                    direction=signal.direction,
                    expiry_minutes=signal.expiry_minutes,
                    confidence=min(signal.confidence + _bonus, 100.0),
                    reason=signal.reason + f" | MTF {mtf_result.get('agreement', 0)}/{mtf_result.get('total_tfs', 3)} confluence",
                    regime=signal.regime,
                    pattern=signal.pattern,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    atr=signal.atr,
                )

            # Apply strict quality filter to improve precision/hit-rate.
            signal = _apply_quality_gate(signal, mtf_result=mtf_result)
            # Intelligence tab always shows the real computed signal
            st.session_state["live_signal_raw"] = signal
            st.session_state["live_signal_df"]  = df
            st.session_state["live_signal_sym"] = symbol

            # ── Risk gate: only alert / log for actionable signals ─
            _risk_mgr = RiskManager()
            _trading_ok, _block_msg = _risk_mgr.is_trading_allowed()
            if signal.direction != "HOLD" and _trading_ok:
                send_alerts(symbol, signal)
                _risk_mgr.record_signal()
            elif signal.direction != "HOLD" and not _trading_ok:
                # Downgrade to HOLD so we still display it but don't alert
                signal = Signal("HOLD", expiry, signal.confidence,
                                f"[BLOCKED] {_block_msg}",
                                signal.regime, signal.pattern)
            if signal.direction == "HOLD":
                log_signal(symbol, signal)

            # ── Auto-log every new BUY/SELL (debounced per symbol+tf) ─
            # Only log when direction changes from the previously logged direction
            _auto_key = f"auto_logged_{symbol}_{timeframe}"
            _last_auto = st.session_state.get(_auto_key, {"dir": "HOLD", "expiry": 0})
            if signal.direction != "HOLD" and signal.direction != _last_auto["dir"]:
                _cp = float(df["close"].iloc[-1])
                jnl_log(
                    symbol=symbol, timeframe=timeframe,
                    direction=signal.direction,
                    confidence=float(signal.confidence),
                    entry_price=_cp,
                    stop_loss=float(signal.stop_loss),
                    take_profit=float(signal.take_profit),
                    expiry_min=int(expiry),
                    regime=signal.regime,
                    reason=signal.reason,
                    notes="auto",
                )
                st.session_state[_auto_key] = {"dir": signal.direction, "expiry": expiry}
            elif signal.direction == "HOLD":
                # Reset tracker so the next BUY/SELL gets logged fresh
                st.session_state[_auto_key] = {"dir": "HOLD", "expiry": 0}

            # ── Also persist the (possibly blocked) display signal ───
            st.session_state["live_signal_obj"] = signal

            current_price = float(df["close"].iloc[-1])
            prev_price    = float(df["close"].iloc[-2]) if len(df) > 1 else current_price
            change        = current_price - prev_price
            change_pct    = (change / prev_price * 100) if prev_price else 0
            price_color   = "green" if change >= 0 else "red"

            # ── Full-width chart ──────────────────────────────────
            fig = build_chart(
                df, symbol, sr_levels=sr_levels,
                show_ichimoku=st.session_state.get("layer_ichi", True),
                show_fibonacci=st.session_state.get("layer_fib", True),
                show_supertrend=st.session_state.get("layer_st", True),
                show_vwap=st.session_state.get("layer_vwap", True),
                show_pivots=st.session_state.get("layer_piv", True),
                show_sessions=st.session_state.get("layer_sess", False),
                show_smc=st.session_state.get("layer_smc", True),
                show_volume_profile=st.session_state.get("layer_vp", False),
            )
            # ── Calendar event markers ────────────────────────
            if not cal_events.empty:
                _ct0 = df["timestamp"].iloc[0]
                _ct1 = df["timestamp"].iloc[-1]
                for _, _cev in cal_events.iterrows():
                    try:
                        _et = pd.Timestamp(_cev["time"])
                        if _ct0 <= _et <= _ct1:
                            _ev_clr = "#ef5350" if "High" in str(_cev.get("impact", "")) else "#ffa726"
                            fig.add_vline(
                                x=_et.isoformat(),
                                line_dash="dot", line_color=_ev_clr, line_width=1.5,
                                annotation_text=f"{_cev.get('country','')} {str(_cev.get('event',''))[:15]}",
                                annotation_position="top",
                                annotation_textangle=-90,
                                annotation_font_size=8,
                            )
                    except Exception:
                        pass
            st.plotly_chart(fig, use_container_width=True)
            if sr_levels:
                n_s = sum(1 for _, k, _ in sr_levels if k == "support")
                n_r = sum(1 for _, k, _ in sr_levels if k == "resistance")
                st.caption(
                    f"🟢 {n_s} Support · 🔴 {n_r} Resistance — 15 m swing pivots · "
                    "brackets = touch count · refreshes every 2 min"
                )

            # ════════════════════════════════════════════════
            # HORIZONTAL SIGNAL + INDICATOR BAR (below chart)
            # ════════════════════════════════════════════════
            last    = df.iloc[-1]
            sig_color = _color(signal)
            _card   = (
                "padding:10px 6px; border-radius:8px; text-align:center; "
                "border:1px solid {bc}; background:{bc}1a; "
                "min-height:72px; height:72px; "
                "display:flex; flex-direction:column; align-items:center; justify-content:center; "
                "box-sizing:border-box; overflow:hidden;"
            )
            _grey_card = _card.format(bc="#888")

            # ── Row A · Signal summary (7 cards in one line) ─
            _rA = st.columns(7)

            # Card 0 · Price
            _rA[0].markdown(
                f"<div style='{_card.format(bc=price_color)}'>"
                f"<div style='font-size:0.68em;color:gray'>💰 Price</div>"
                f"<div style='font-weight:bold;color:{price_color};font-size:1.05em'>"
                f"{_price_fmt(current_price)}</div>"
                f"<div style='font-size:0.7em;color:{price_color}'>"
                f"{'▲' if change >= 0 else '▼'} {change_pct:+.3f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            # Card 1 · Direction
            _rA[1].markdown(
                f"<div style='{_card.format(bc=sig_color)}'>"
                f"<div style='font-size:0.68em;color:gray'>📊 Signal</div>"
                f"<div style='font-weight:bold;color:{sig_color};font-size:1.4em'>"
                f"{signal.direction}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            # Card 2 · Confidence
            _conf_clr = "#26a69a" if signal.confidence >= 60 else "#ffa726" if signal.confidence >= 40 else "#ef5350"
            _rA[2].markdown(
                f"<div style='{_card.format(bc=_conf_clr)}'>"
                f"<div style='font-size:0.68em;color:gray'>🎯 Confidence</div>"
                f"<div style='font-weight:bold;color:{_conf_clr};font-size:1.3em'>"
                f"{signal.confidence:.0f}%</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            # Card 3 · Expiry
            _rA[3].markdown(
                f"<div style='{_grey_card}'>"
                f"<div style='font-size:0.68em;color:gray'>⏱ Horizon</div>"
                f"<div style='font-weight:bold;font-size:1.2em'>{_fmt_expiry(signal.expiry_minutes)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            # Card 4 · Regime
            if signal.regime not in ("", "UNKNOWN"):
                _strat, _ = suggest_strategy(signal.regime)
                _reg_color = "#4CAF50" if signal.regime == "TRENDING" else "#FF9800" if signal.regime == "VOLATILE" else "#2196F3"
                _rA[4].markdown(
                    f"<div style='{_card.format(bc=_reg_color)}'>"
                    f"<div style='font-size:0.68em;color:gray'>🔄 Regime</div>"
                    f"<div style='font-weight:bold;color:{_reg_color}'>{signal.regime}</div>"
                    f"<div style='font-size:0.68em;color:{_reg_color}'>{_strat}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                _rA[4].markdown(
                    f"<div style='{_grey_card}'>"
                    f"<div style='font-size:0.68em;color:gray'>🔄 Regime</div>"
                    f"<div>—</div></div>",
                    unsafe_allow_html=True,
                )
            # Card 5 · Stop-Loss
            if signal.stop_loss and signal.stop_loss > 0:
                _sl_c = "#ef5350" if signal.direction == "BUY" else "#26a69a"
                _rA[5].markdown(
                    f"<div style='{_card.format(bc=_sl_c)}'>"
                    f"<div style='font-size:0.68em;color:gray'>🛑 Stop Loss</div>"
                    f"<div style='font-weight:bold;color:{_sl_c}'>{_price_fmt(signal.stop_loss)}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                _rA[5].markdown(
                    f"<div style='{_grey_card}'>"
                    f"<div style='font-size:0.68em;color:gray'>🛑 Stop Loss</div>"
                    f"<div>—</div></div>",
                    unsafe_allow_html=True,
                )
            # Card 6 · Take-Profit
            if signal.take_profit and signal.take_profit > 0:
                _tp_c = "#26a69a" if signal.direction == "BUY" else "#ef5350"
                _rA[6].markdown(
                    f"<div style='{_card.format(bc=_tp_c)}'>"
                    f"<div style='font-size:0.68em;color:gray'>🎯 Take Profit</div>"
                    f"<div style='font-weight:bold;color:{_tp_c}'>{_price_fmt(signal.take_profit)}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                _rA[6].markdown(
                    f"<div style='{_grey_card}'>"
                    f"<div style='font-size:0.68em;color:gray'>🎯 Take Profit</div>"
                    f"<div>—</div></div>",
                    unsafe_allow_html=True,
                )

            st.caption(f"📌 {signal.reason}")
            st.markdown("<div style='margin-top:6px'></div>", unsafe_allow_html=True)

            # ── Row B · Indicators (7 chips in one line) ─────
            rsi_v     = last.get("rsi")
            trend     = "Uptrend" if last.get("ema_fast", 0) > last.get("ema_slow", 0) else "Downtrend"
            trend_clr = "#26a69a" if trend == "Uptrend" else "#ef5350"
            macd      = last.get("macd_hist", 0)
            adx_v     = last.get("adx")
            vol_r     = last.get("volume_ratio")
            st_dir_val = last.get("supertrend_dir", 0)
            vwap_v    = last.get("vwap", float("nan"))
            cur_p     = float(df["close"].iloc[-1])
            srsi_k    = last.get("stoch_rsi_k")
            pat       = str(last.get("pattern", "") or "")
            chart_pat_v = str(last.get("chart_pattern", "") or "")

            _rB = st.columns(7)

            # B0 · RSI
            if not _isnan(rsi_v):
                _rv = float(rsi_v)
                _rc = "#ef5350" if _rv > 70 else "#26a69a" if _rv < 30 else "#aaa"
                _rB[0].markdown(
                    f"<div style='{_card.format(bc=_rc)}'>"
                    f"<div style='font-size:0.68em;color:gray'>RSI</div>"
                    f"<div style='font-weight:bold;color:{_rc}'>{_rv:.1f}</div>"
                    f"</div>", unsafe_allow_html=True)

            # B1 · Trend
            _rB[1].markdown(
                f"<div style='{_card.format(bc=trend_clr)}'>"
                f"<div style='font-size:0.68em;color:gray'>Trend</div>"
                f"<div style='font-weight:bold;color:{trend_clr}'>{trend}</div>"
                f"</div>", unsafe_allow_html=True)

            # B2 · MACD hist
            _mh = float(macd)
            _mc = "#26a69a" if _mh > 0 else "#ef5350"
            _rB[2].markdown(
                f"<div style='{_card.format(bc=_mc)}'>"
                f"<div style='font-size:0.68em;color:gray'>MACD hist</div>"
                f"<div style='font-weight:bold;color:{_mc};font-size:0.85em'>{_mh:.5f}</div>"
                f"</div>", unsafe_allow_html=True)

            # B3 · ADX
            if not _isnan(adx_v):
                _av = float(adx_v)
                _ac = "#26a69a" if _av > 25 else "#aaa"
                _rB[3].markdown(
                    f"<div style='{_card.format(bc=_ac)}'>"
                    f"<div style='font-size:0.68em;color:gray'>ADX</div>"
                    f"<div style='font-weight:bold;color:{_ac}'>{_av:.1f}</div>"
                    f"</div>", unsafe_allow_html=True)

            # B4 · StochRSI
            if not _isnan(srsi_k):
                _sk = float(srsi_k) * 100
                _sc2 = "#ef5350" if _sk > 80 else "#26a69a" if _sk < 20 else "#aaa"
                _rB[4].markdown(
                    f"<div style='{_card.format(bc=_sc2)}'>"
                    f"<div style='font-size:0.68em;color:gray'>StochRSI K</div>"
                    f"<div style='font-weight:bold;color:{_sc2}'>{_sk:.0f}</div>"
                    f"</div>", unsafe_allow_html=True)

            # B5 · Supertrend
            if not _isnan(st_dir_val):
                _std = int(st_dir_val)
                _stxt = "Bullish ▲" if _std == 1 else "Bearish ▼"
                _stc  = "#26a69a" if _std == 1 else "#ef5350"
                _rB[5].markdown(
                    f"<div style='{_card.format(bc=_stc)}'>"
                    f"<div style='font-size:0.68em;color:gray'>Supertrend</div>"
                    f"<div style='font-weight:bold;color:{_stc}'>{_stxt}</div>"
                    f"</div>", unsafe_allow_html=True)

            # B6 · Ichimoku
            ichi_above = last.get("ichi_above_cloud")
            ichi_below = last.get("ichi_below_cloud")
            if not _isnan(ichi_above):
                if ichi_above:
                    _itxt, _ic = "Ichi Above ☁️", "#26a69a"
                elif ichi_below:
                    _itxt, _ic = "Ichi Below ☁️", "#ef5350"
                else:
                    _itxt, _ic = "Ichi Inside ☁️", "#aaa"
                _rB[6].markdown(
                    f"<div style='{_card.format(bc=_ic)}'>"
                    f"<div style='font-size:0.68em;color:gray'>Ichimoku</div>"
                    f"<div style='font-weight:bold;color:{_ic};font-size:0.85em'>{_itxt}</div>"
                    f"</div>", unsafe_allow_html=True)

            # ── Row C · Patterns + SMC + HTF + VWAP + Pivot ──
            _rc_items: list[tuple[str, str, str]] = []  # (label, value, color)

            if pat:
                _p_color = "#26a69a" if pat in ("Hammer", "Bullish Engulfing", "Morning Star") \
                           else "#ef5350" if pat in ("Shooting Star", "Bearish Engulfing", "Evening Star") \
                           else "gray"
                _rc_items.append(("🕯 Candle", pat, _p_color))

            if chart_pat_v:
                _bull_pats = {"Inv Head & Shoulders", "Double Bottom", "Ascending Triangle"}
                _cp_c = "#26a69a" if chart_pat_v in _bull_pats else "#ef5350"
                _rc_items.append(("📐 Pattern", chart_pat_v, _cp_c))

            if htf_df is not None and len(htf_df) > 0:
                _hl = htf_df.iloc[-1]
                _hf, _hs = _hl.get("ema_fast", 0), _hl.get("ema_slow", 0)
                if not (_isnan(_hf) or _isnan(_hs)):
                    _hdir = "Uptrend" if _hf > _hs else "Downtrend"
                    _hc   = "#26a69a" if _hdir == "Uptrend" else "#ef5350"
                    _rc_items.append(("📡 HTF", _hdir, _hc))

            if not _isnan(vwap_v) and float(vwap_v) > 0:
                _diff = (cur_p - float(vwap_v)) / float(vwap_v) * 100
                _vs = "above" if _diff >= 0 else "below"
                _vc2 = "#26a69a" if _diff >= 0 else "#ef5350"
                _rc_items.append(("💧 VWAP", f"{_vs} ({_diff:+.2f}%)", _vc2))

            _pp_v = last.get("pivot_pp", float("nan"))
            _s1_v = last.get("pivot_s1", float("nan"))
            _r1_v = last.get("pivot_r1", float("nan"))
            if not _isnan(_pp_v) and not _isnan(_s1_v) and not _isnan(_r1_v):
                _dists = [("PP", float(_pp_v)), ("S1", float(_s1_v)), ("R1", float(_r1_v))]
                _nl, _nv = min(_dists, key=lambda x: abs(x[1] - cur_p))
                _dp = (cur_p - _nv) / _nv * 100
                _npiv_c = "#26a69a" if _nl == "S1" else "#ef5350" if _nl == "R1" else "#aaa"
                _rc_items.append(("📍 Pivot", f"{_nl} {_price_fmt(_nv)} ({_dp:+.2f}%)", _npiv_c))

            # SMC
            _smc_parts: list[str] = []
            if int(last.get("smc_bos_bull", 0)) == 1: _smc_parts.append("BOS▲")
            if int(last.get("smc_bos_bear", 0)) == 1: _smc_parts.append("BOS▼")
            if not _isnan(last.get("smc_fvg_bull_hi", float("nan"))): _smc_parts.append("FVG▲")
            if not _isnan(last.get("smc_fvg_bear_hi", float("nan"))): _smc_parts.append("FVG▼")
            if _smc_parts:
                _rc_items.append(("⛓ SMC", " · ".join(_smc_parts), "#a0c4ff"))

            # Divergence
            _div_active = [
                lbl for col, lbl in [
                    ("rsi_bull_div",  "RSI Bull Div"),
                    ("rsi_bear_div",  "RSI Bear Div"),
                    ("macd_bull_div", "MACD Bull Div"),
                    ("macd_bear_div", "MACD Bear Div"),
                ] if last.get(col)
            ]
            if _div_active:
                _rc_items.append(("⚡ Div", " / ".join(_div_active), "#ffa726"))

            if _rc_items:
                # Always use 7 columns for consistent alignment with rows A and B
                _rC = st.columns(7)
                for _ci, (_lbl, _val, _clr) in enumerate(_rc_items[:7]):
                    _rC[_ci].markdown(
                        f"<div style='{_card.format(bc=_clr)}'>"
                        f"<div style='font-size:0.68em;color:gray'>{_lbl}</div>"
                        f"<div style='font-weight:bold;color:{_clr};font-size:0.85em'>{_val}</div>"
                        f"</div>", unsafe_allow_html=True)

            # ── Row D · MTF Confluence + Order Book + NSE OI ─────
            _rD_items: list[tuple[str, str, str]] = []

            # MTF Confluence card
            if mtf_result and mtf_result.get("total_tfs", 0) > 0:
                _mtf_dir = mtf_result.get("direction", "HOLD")
                _mtf_agree = mtf_result.get("agreement", 0)
                _mtf_total = mtf_result.get("total_tfs", 3)
                _mtf_met   = mtf_result.get("confluence_met", False)
                _mtf_clr   = "#26a69a" if (_mtf_met and _mtf_dir == "BUY") else \
                             "#ef5350" if (_mtf_met and _mtf_dir == "SELL") else "#888"
                _mtf_lbl   = mtf_result.get("label", f"MTF {_mtf_agree}/{_mtf_total}")
                _rD_items.append(("🔀 MTF", _mtf_lbl, _mtf_clr))

            # Order Book DOM cards (crypto only)
            if ob_data.get("available"):
                _ob_ratio = ob_data.get("bid_ask_ratio", 1.0)
                _ob_imb   = ob_data.get("imbalance_pct", 0.0)
                _ob_clr   = "#26a69a" if _ob_imb > 5 else "#ef5350" if _ob_imb < -5 else "#aaa"
                _ob_wall_b = ob_data.get("top_bid_wall", (0, 0))
                _ob_wall_a = ob_data.get("top_ask_wall", (0, 0))
                _rD_items.append(("📖 DOM", f"B/A {_ob_ratio:.2f} · Imb {_ob_imb:+.1f}%", _ob_clr))
                _rD_items.append(("🏦 Walls", f"Bid {_price_fmt(float(_ob_wall_b[0]))} · Ask {_price_fmt(float(_ob_wall_a[0]))}", _ob_clr))

            # NSE OI cards (Indian indices only)
            if nse_oi_data.get("available"):
                _pcr     = nse_oi_data.get("pcr", 0.0)
                _mp      = nse_oi_data.get("max_pain", 0.0)
                _cr      = nse_oi_data.get("call_resistance", 0.0)
                _ps      = nse_oi_data.get("put_support", 0.0)
                _pcr_clr = "#26a69a" if _pcr > 1.2 else "#ef5350" if _pcr < 0.8 else "#ffa726"
                _rD_items.append(("📊 PCR", f"{_pcr:.2f} {'Bullish' if _pcr > 1.2 else 'Bearish' if _pcr < 0.8 else 'Neutral'}", _pcr_clr))
                _rD_items.append(("🎯 Max Pain", _price_fmt(_mp), "#aaa"))
                _rD_items.append(("🔴 Call Res", _price_fmt(_cr), "#ef5350"))
                _rD_items.append(("🟢 Put Sup", _price_fmt(_ps), "#26a69a"))

            if _rD_items:
                st.markdown("<div style='margin-top:4px'></div>", unsafe_allow_html=True)
                _rD = st.columns(min(7, len(_rD_items)))
                for _di, (_lbl, _val, _clr) in enumerate(_rD_items[:7]):
                    _rD[_di % len(_rD)].markdown(
                        f"<div style='{_card.format(bc=_clr)}'>"
                        f"<div style='font-size:0.68em;color:gray'>{_lbl}</div>"
                        f"<div style='font-weight:bold;color:{_clr};font-size:0.80em'>{_val}</div>"
                        f"</div>", unsafe_allow_html=True)

            # ── Bottom row: Signal Log (full width) ───────────────
            st.divider()
            with st.expander("📋 Signal Log", expanded=False):
                try:
                    with open(settings.LOG_FILE, "r", encoding="utf-8") as f:
                        lines = f.readlines()[-20:]
                    st.code("".join(lines), language="text")
                except FileNotFoundError:
                    st.info("No signals logged yet.")

            # ── Economic Calendar expander ─────────────────────
            if not cal_events.empty:
                with st.expander(
                    f"📅 Economic Calendar — {len(cal_events)} upcoming events", expanded=False
                ):
                    _disp_cal = cal_events[["time", "country", "event", "impact", "forecast", "previous"]].copy()
                    _disp_cal["time"] = _disp_cal["time"].astype(str)
                    st.dataframe(_disp_cal, use_container_width=True, hide_index=True)

            # ── Log signal to journal ──────────────────────────
            if signal.direction != "HOLD":
                _jlc1, _jlc2 = st.columns([5, 1])
                with _jlc2:
                    if st.button("📝 Log to Journal", key="log_sig_btn",
                                 use_container_width=True):
                        jnl_log(
                            symbol=symbol, timeframe=timeframe,
                            direction=signal.direction,
                            confidence=float(signal.confidence),
                            entry_price=current_price,
                            stop_loss=float(signal.stop_loss),
                            take_profit=float(signal.take_profit),
                            expiry_min=int(expiry),
                            regime=signal.regime,
                            reason=signal.reason,
                        )
                        st.toast("✅ Logged to Journal!", icon="📝")

        _live_frag(symbol, timeframe, expiry)

    # ════════════════════════════════════════════════════════════
    # TAB 2 — BACKTESTING
    # ════════════════════════════════════════════════════════════
    with tab_backtest:
        st.header("📊 Backtesting")

        bt_col1, bt_col2, bt_col3, bt_col4, bt_col5 = st.columns(5)
        with bt_col1:
            bt_market = st.selectbox(
                "Market",
                list(settings.MARKET_GROUPS.keys()),
                key="bt_market",
            )
            bt_market_symbols = settings.MARKET_GROUPS[bt_market]
        with bt_col2:
            bt_symbol = st.selectbox("Symbol", bt_market_symbols, key="bt_symbol")
        with bt_col3:
            bt_tf = st.selectbox("Timeframe", settings.TIMEFRAMES, key="bt_tf")
        with bt_col4:
            bt_candles = st.slider("Candles to fetch", 300, 10000, 1000, step=500,
                                   key="bt_candles")
        with bt_col5:
            bt_strategy = st.selectbox(
                "Strategy",
                [
                    "200 MA Crossover",
                    "EMA Pullback (9/21/50)",
                    "S/R Retest",
                    "VWAP + EMA Confluence",
                    "Opening Range Breakout",
                    "⚖️ Compare All",
                ],
                key="bt_strategy",
            )

        run_btn = st.button("▶ Run Backtest", type="primary")

        # ── Shared helpers ────────────────────────────────────────────────
        def _equity_chart(tdf):
            closed = tdf[tdf["Outcome"] != "OPEN"].copy()
            if closed.empty:
                return
            closed["Cumulative R"] = closed["P&L (R)"].cumsum()
            closed["RunMax"]       = closed["Cumulative R"].cummax()
            closed["Drawdown"]     = -(closed["RunMax"] - closed["Cumulative R"])
            st.markdown(
                "**Equity Curve &amp; Drawdown** &nbsp;&nbsp;"
                "<span style='color:#26a69a'>●</span> Full Win &nbsp;"
                "<span style='color:#ffa726'>●</span> Partial Win &nbsp;"
                "<span style='color:#ef5350'>●</span> Loss",
                unsafe_allow_html=True,
            )
            eq_fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                row_heights=[0.68, 0.32],
                vertical_spacing=0.04,
                subplot_titles=("Cumulative R", "Drawdown (R)"),
            )
            # ── Row 1: equity curve ─────────────────────────────
            eq_fig.add_trace(go.Scatter(
                x=closed["Timestamp"],
                y=closed["Cumulative R"],
                mode="lines+markers",
                line=dict(color="#26a69a", width=2),
                marker=dict(
                    color=closed["Outcome"].map({
                        "FULL_WIN":    "#26a69a",
                        "PARTIAL_WIN": "#ffa726",
                        "LOSS":        "#ef5350",
                    }),
                    size=9,
                ),
                name="Equity (R)",
                fill="tozeroy",
                fillcolor="rgba(38,166,154,0.08)",
            ), row=1, col=1)
            eq_fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
            # ── Row 2: drawdown ─────────────────────────────────
            eq_fig.add_trace(go.Scatter(
                x=closed["Timestamp"],
                y=closed["Drawdown"],
                mode="lines",
                line=dict(color="#ef5350", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(239,83,80,0.18)",
                name="Drawdown",
            ), row=2, col=1)
            eq_fig.update_layout(
                height=440,
                margin=dict(l=40, r=40, t=40, b=30),
                showlegend=False,
            )
            eq_fig.update_yaxes(title_text="P&L (R)", row=1, col=1)
            eq_fig.update_yaxes(title_text="DD (R)",  row=2, col=1)
            st.plotly_chart(eq_fig, width="stretch")

        def _row_color(row):
            if row["Outcome"] == "FULL_WIN":
                bg = "background-color: #1b5e38; color: #ffffff"
            elif row["Outcome"] == "PARTIAL_WIN":
                bg = "background-color: #5e4a00; color: #ffffff"
            elif row["Outcome"] == "LOSS":
                bg = "background-color: #6b1f1f; color: #ffffff"
            else:
                bg = ""
            return [bg] * len(row)

        def _show_results(res, label: str, chart_df):
            """Render metrics, accuracy badge, equity curve, trade chart, trade log."""
            if res.total == 0:
                st.warning(f"**{label}** — No completed trades found. Try more candles or a different symbol.")
                return

            acc_color = "green" if res.win_rate >= 50 else "red"

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Total Trades", res.total)
            m2.metric("Full Wins 🎯", res.full_wins,
                      help="Both TP1 (1:2) and TP2 (1:5) hit → +2.9 R")
            m3.metric("Partial Wins ✅", res.partial_wins,
                      help="TP1 hit, runner stopped → +1.1 R")
            m4.metric("Losses ❌", res.losses,
                      help="SL hit before TP1 → −1.0 R")
            m5.metric("Win Rate", f"{res.win_rate:.1f}%",
                      delta=f"{'Above' if res.win_rate >= 50 else 'Below'} 50%")
            m6.metric("Net P&L (R)", f"{res.net_r:+.1f} R",
                      delta=f"Avg {res.avg_r_per_trade:+.2f} R/trade")

            # ── Advanced metrics row ─────────────────────
            try:
                sharpe = res.sharpe_ratio
                mdd    = res.max_drawdown_r
                pf_val = res.profit_factor
                a1, a2, a3 = st.columns(3)
                a1.metric("Sharpe Ratio",    f"{sharpe:.2f}",
                          delta="Good" if sharpe > 1 else "Low",
                          delta_color="normal" if sharpe > 1 else "inverse",
                          help="Annualised Sharpe using per-trade R as returns")
                a2.metric("Max Drawdown (R)", f"-{mdd:.2f} R",
                          delta="Low" if mdd < 3 else "High",
                          delta_color="normal" if mdd < 3 else "inverse",
                          help="Largest peak-to-trough decline in cumulative R")
                a3.metric("Profit Factor",   f"{pf_val:.2f}" if pf_val != float("inf") else "∞",
                          delta="Good" if pf_val > 1.5 else "Low",
                          delta_color="normal" if pf_val > 1.5 else "inverse",
                          help="Gross wins ÷ Gross losses in R")
            except AttributeError:
                pass

            st.markdown(
                f"<div style='text-align:center; padding:16px; border-radius:10px; "
                f"background:{acc_color}22; border:2px solid {acc_color}; margin:12px 0'>"
                f"<span style='font-size:0.9em; color:gray'>"
                f"Accuracy — 5 Lots · 70% @ 1:2 RR + 30% Runner @ 1:5 RR</span><br>"
                f"<span style='font-size:3em; font-weight:900; color:{acc_color}'>"
                f"{res.win_rate:.1f}%</span><br>"
                f"<span style='font-size:0.85em; color:gray'>"
                f"{res.full_wins} full wins &nbsp;·&nbsp; {res.partial_wins} partial wins "
                f"&nbsp;·&nbsp; {res.losses} losses &nbsp;·&nbsp; {res.total} total</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            tdf = res.trades_df()
            _equity_chart(tdf)

            # Trade entry chart
            if chart_df is not None and not chart_df.empty:
                buys  = tdf[tdf["Dir"] == "BUY"]
                sells = tdf[tdf["Dir"] == "SELL"]
                tr_fig = go.Figure()
                tr_fig.add_trace(go.Candlestick(
                    x=chart_df["timestamp"],
                    open=chart_df["open"], high=chart_df["high"],
                    low=chart_df["low"],   close=chart_df["close"],
                    name="Price",
                ))
                if not buys.empty:
                    tr_fig.add_trace(go.Scatter(
                        x=buys["Timestamp"], y=buys["Entry"], mode="markers",
                        marker=dict(symbol="triangle-up", size=10, color="#26a69a"),
                        name="BUY entry",
                    ))
                if not sells.empty:
                    tr_fig.add_trace(go.Scatter(
                        x=sells["Timestamp"], y=sells["Entry"], mode="markers",
                        marker=dict(symbol="triangle-down", size=10, color="#ef5350"),
                        name="SELL entry",
                    ))
                tr_fig.update_layout(
                    xaxis_rangeslider_visible=False,
                    height=460, margin=dict(l=40, r=40, t=40, b=30),
                )
                # Overlay strategy-specific indicators
                _overlay_indicator(tr_fig, chart_df, label)
                st.plotly_chart(tr_fig, width="stretch")

            st.divider()
            st.subheader("Trade Log")
            st.dataframe(
                tdf.style.apply(_row_color, axis=1),
                use_container_width=True,
                height=320,
            )

        def _overlay_indicator(fig, chart_df, label: str):
            """Add strategy-specific indicator lines to the trade chart."""
            from strategy.ema_pullback import _ema as ep_ema
            from strategy.vwap_ema import _compute_vwap

            if "200 MA" in label:
                cdf = chart_df.copy()
                cdf["ma200"] = cdf["close"].rolling(200).mean()
                fig.add_trace(go.Scatter(
                    x=cdf["timestamp"], y=cdf["ma200"],
                    line=dict(color="royalblue", width=2), name="200 MA",
                ))
                fig.update_layout(title=f"{bt_symbol} {bt_tf} — 200 MA Crossover Trades")

            elif "EMA Pullback" in label:
                cdf = chart_df.copy()
                cdf["ema9"]  = ep_ema(cdf["close"], EMA_FAST)
                cdf["ema21"] = ep_ema(cdf["close"], EMA_MID)
                cdf["ema50"] = ep_ema(cdf["close"], EMA_SLOW)
                for col, color, w, name in [
                    ("ema9",  "#ffa726", 1,   f"EMA {EMA_FAST}"),
                    ("ema21", "#26a69a", 1.5, f"EMA {EMA_MID}"),
                    ("ema50", "#ef5350", 2,   f"EMA {EMA_SLOW}"),
                ]:
                    fig.add_trace(go.Scatter(
                        x=cdf["timestamp"], y=cdf[col],
                        line=dict(color=color, width=w), name=name,
                    ))
                fig.update_layout(title=f"{bt_symbol} {bt_tf} — EMA Pullback Trades")

            elif "S/R" in label:
                fig.update_layout(title=f"{bt_symbol} {bt_tf} — S/R Retest Trades")

            elif "VWAP" in label:
                cdf = chart_df.copy()
                cdf["vwap"]  = _compute_vwap(cdf)
                cdf["ema9"]  = ep_ema(cdf["close"], 9)
                cdf["ema21"] = ep_ema(cdf["close"], 21)
                fig.add_trace(go.Scatter(
                    x=cdf["timestamp"], y=cdf["vwap"],
                    line=dict(color="#ba68c8", width=2, dash="dash"), name="VWAP",
                ))
                fig.add_trace(go.Scatter(
                    x=cdf["timestamp"], y=cdf["ema9"],
                    line=dict(color="#ffa726", width=1), name="EMA 9",
                ))
                fig.add_trace(go.Scatter(
                    x=cdf["timestamp"], y=cdf["ema21"],
                    line=dict(color="#26a69a", width=1.5), name="EMA 21",
                ))
                fig.update_layout(title=f"{bt_symbol} {bt_tf} — VWAP + EMA Confluence Trades")

            elif "ORB" in label or "Opening" in label:
                fig.update_layout(title=f"{bt_symbol} {bt_tf} — Opening Range Breakout Trades")

        # ── Run ───────────────────────────────────────────────────────────
        if run_btn:
            compare_all = bt_strategy == "⚖️ Compare All"
            run_ma   = bt_strategy in ("200 MA Crossover",)       or compare_all
            run_ep   = bt_strategy in ("EMA Pullback (9/21/50)",)  or compare_all
            run_sr   = bt_strategy in ("S/R Retest",)             or compare_all
            run_vwap = bt_strategy in ("VWAP + EMA Confluence",)  or compare_all
            run_orb  = bt_strategy in ("Opening Range Breakout",) or compare_all

            res_ma = res_ep = res_sr = res_vwap = res_orb = None
            chart_df = None

            with st.spinner("Running backtest…"):
                try:
                    chart_df = fetch_candles(bt_symbol, bt_tf, bt_candles)
                except Exception:
                    chart_df = None

                if run_ma:
                    try:
                        res_ma = run_backtest(
                            symbol=bt_symbol, timeframe=bt_tf,
                            ma_period=200, rr1=2.0, rr2=5.0,
                            tp1_pct=0.70, lots=5, candle_limit=bt_candles,
                        )
                    except Exception as exc:
                        st.error(f"200 MA Backtest error: {exc}")

                if run_ep:
                    try:
                        res_ep = run_ema_pullback_backtest(
                            symbol=bt_symbol, timeframe=bt_tf,
                            rr1=2.0, rr2=5.0, tp1_pct=0.70,
                            lots=5, candle_limit=bt_candles,
                        )
                    except Exception as exc:
                        st.error(f"EMA Pullback Backtest error: {exc}")

                if run_sr:
                    try:
                        res_sr = run_sr_retest_backtest(
                            symbol=bt_symbol, timeframe=bt_tf,
                            candle_limit=bt_candles,
                        )
                    except Exception as exc:
                        st.error(f"S/R Retest Backtest error: {exc}")

                if run_vwap:
                    try:
                        res_vwap = run_vwap_ema_backtest(
                            symbol=bt_symbol, timeframe=bt_tf,
                            candle_limit=bt_candles,
                        )
                    except Exception as exc:
                        st.error(f"VWAP + EMA Backtest error: {exc}")

                if run_orb:
                    try:
                        res_orb = run_orb_backtest(
                            symbol=bt_symbol, timeframe=bt_tf,
                            candle_limit=bt_candles,
                        )
                    except Exception as exc:
                        st.error(f"ORB Backtest error: {exc}")

            # persist so tab-switches don't lose results
            st.session_state["bt_results"] = {
                "res_ma": res_ma, "res_ep": res_ep, "res_sr": res_sr,
                "res_vwap": res_vwap, "res_orb": res_orb,
                "chart_df": chart_df, "compare_all": compare_all,
            }

        # ── Render from session_state (survives tab-switches) ──────────────
        _bt = st.session_state.get("bt_results")
        if _bt:
            res_ma      = _bt["res_ma"]
            res_ep      = _bt["res_ep"]
            res_sr      = _bt["res_sr"]
            res_vwap    = _bt["res_vwap"]
            res_orb     = _bt["res_orb"]
            chart_df    = _bt["chart_df"]
            compare_all = _bt["compare_all"]
        else:
            res_ma = res_ep = res_sr = res_vwap = res_orb = chart_df = None
            compare_all = False

        if not any([res_ma, res_ep, res_sr, res_vwap, res_orb]):
            st.info("⬆️ Select a strategy and click **▶ Run Backtest** to see results.")
        else:
            def _mini_card(col, res, label):
                if res is None or res.total == 0:
                    col.warning(f"**{label}** — no trades")
                    return
                wr    = res.win_rate
                color = "green" if wr >= 50 else "red"
                col.markdown(
                    f"<div style='text-align:center; padding:14px; border-radius:10px; "
                    f"background:{color}22; border:2px solid {color}; margin:4px 0'>"
                    f"<div style='font-size:0.85em; color:gray; margin-bottom:4px'>{label}</div>"
                    f"<div style='font-size:2.8em; font-weight:900; color:{color}'>{wr:.1f}%</div>"
                    f"<div style='font-size:0.8em; color:gray; margin-top:4px'>"
                    f"{res.full_wins} wins &nbsp;·&nbsp; {res.losses} losses"
                    f"<br>{res.total} trades &nbsp;·&nbsp; Net {res.net_r:+.1f} R</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # ── Compare-all: summary cards then full detail per strategy ─
            if compare_all:
                st.subheader("📊 Strategy Comparison")
                cols = st.columns(5)
                _mini_card(cols[0], res_ma,   "200 MA Crossover")
                _mini_card(cols[1], res_ep,   f"EMA Pullback {EMA_FAST}/{EMA_MID}/{EMA_SLOW}")
                _mini_card(cols[2], res_sr,   "S/R Retest")
                _mini_card(cols[3], res_vwap, "VWAP + EMA")
                _mini_card(cols[4], res_orb,  "Opening Range BO")

                # Equity curves row
                st.markdown("---")
                ec1, ec2, ec3 = st.columns(3)
                for col, res, lbl in [
                    (ec1, res_ma,   "200 MA"),
                    (ec2, res_ep,   "EMA Pullback"),
                    (ec3, res_sr,   "S/R Retest"),
                ]:
                    with col:
                        st.markdown(f"**{lbl}**")
                        if res and res.total > 0:
                            _equity_chart(res.trades_df())
                        else:
                            st.caption("No trades")

                ec4, ec5, _ = st.columns(3)
                for col, res, lbl in [
                    (ec4, res_vwap, "VWAP + EMA"),
                    (ec5, res_orb,  "ORB"),
                ]:
                    with col:
                        st.markdown(f"**{lbl}**")
                        if res and res.total > 0:
                            _equity_chart(res.trades_df())
                        else:
                            st.caption("No trades")

                # Full detail sections
                for res, lbl, desc in [
                    (res_ma,   "200 MA Crossover",
                     "Entry: candle closes above/below 200 MA · SL = MA distance · TP split-lot 1:2 + 1:5"),
                    (res_ep,   f"EMA Pullback ({EMA_FAST}/{EMA_MID}/{EMA_SLOW})",
                     f"EMAs aligned + pullback to {EMA_MID} EMA + rejection + RSI 40–65 · SL = {EMA_SLOW} EMA"),
                    (res_sr,   "S/R Retest",
                     "Break of key level (≥2 touches) → wait for retest → enter on bounce · SL beyond level · TP 1:2"),
                    (res_vwap, "VWAP + EMA Confluence",
                     "Price above/below VWAP + EMA9/21 aligned → pullback to VWAP → bounce/rejection · SL = 1 ATR"),
                    (res_orb,  "Opening Range Breakout",
                     "Mark first-15-min High/Low → enter on first clean close outside range · SL = opposite side · TP = 2× range"),
                ]:
                    if res is None:
                        continue
                    st.markdown("---")
                    st.subheader(f"📊 {lbl} — Full Detail")
                    st.info(desc)
                    _show_results(res, lbl, chart_df)

            else:
                # ── Single strategy view ────────────────────────────────
                descs = {
                    "200 MA Crossover":
                        "Entry: candle **closes above** 200 MA → BUY | **closes below** → SELL  \n"
                        "SL = distance from entry to 200 MA · TP1 = 2× · TP2 = 5×",
                    f"EMA Pullback ({EMA_FAST}/{EMA_MID}/{EMA_SLOW})":
                        f"EMAs aligned + pullback to **{EMA_MID} EMA** + rejection + RSI 40–65  \n"
                        f"SL = just beyond {EMA_SLOW} EMA · TP1 = 2× · TP2 = 5×",
                    "S/R Retest":
                        "Break of a key level (≥2 prior touches) → retest → bounce/rejection entry  \n"
                        "SL = 0.12 % beyond the level · TP = 1:2 RR",
                    "VWAP + EMA Confluence":
                        "Price above/below VWAP + EMA 9/21 aligned → pullback to VWAP → bounce confirmed  \n"
                        "SL = 1 ATR below/above VWAP · TP = 1:2 RR",
                    "Opening Range Breakout":
                        "First-15-min High/Low → first clean breakout candle → entry  \n"
                        "SL = opposite side of the range · TP = 2× range size · daily trend filter applied",
                }
                for res, lbl in [
                    (res_ma,   "200 MA Crossover"),
                    (res_ep,   f"EMA Pullback ({EMA_FAST}/{EMA_MID}/{EMA_SLOW})"),
                    (res_sr,   "S/R Retest"),
                    (res_vwap, "VWAP + EMA Confluence"),
                    (res_orb,  "Opening Range Breakout"),
                ]:
                    if res is None:
                        continue
                    st.info(f"**{lbl}** — {descs.get(lbl, '')}")
                    _show_results(res, lbl, chart_df)

    # ════════════════════════════════════════════════════════════
    # TAB 3 — NEXT DAY SCENARIO
    # ════════════════════════════════════════════════════════════
    with tab_scenario:
        st.header("🔮 Next Day Scenario Analysis")
        st.caption(
            "Analyses the last 2 completed daily candles — EMA alignment, RSI, MACD, "
            "candlestick patterns — and produces 3 weighted price scenarios for the next session.  \n"
            "⚠️ **Technical analysis only — NOT financial advice.**"
        )

        sc_col1, sc_col2 = st.columns([3, 1])
        with sc_col1:
            sc_symbol = st.selectbox("Symbol", settings.ALL_SYMBOLS, key="sc_symbol")
        with sc_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            sc_btn = st.button("🔍 Analyse", type="primary", key="sc_btn",
                               use_container_width=True)

        if sc_btn:
            with st.spinner(f"Fetching daily data for {sc_symbol}…"):
                try:
                    result = analyze_scenario(sc_symbol)
                except Exception as exc:
                    st.error(f"Analysis error: {exc}")
                    result = None

            if result is None:
                st.warning(
                    "Not enough daily history for this symbol. "
                    "Try a major forex pair (EUR/USD) or BTC/USDT."
                )
            else:
                # ── 1. Last 2 Days Behaviour ─────────────────────────────
                st.subheader(f"📅 Last 2 Days — {sc_symbol}")
                d1col, d2col = st.columns(2)
                for col, day, label in [
                    (d1col, result.day1, "Day −2"),
                    (d2col, result.day2, "Day −1  (most recent)"),
                ]:
                    clr = "#26a69a" if day["direction"] == "Bullish" else "#ef5350"
                    arr = "▲" if day["pct_change"] >= 0 else "▼"
                    col.markdown(
                        f"<div style='padding:16px; border-radius:10px; "
                        f"background:{clr}18; border:2px solid {clr}'>"
                        f"<div style='font-size:0.8em; color:gray'>{label} — {day['date']}</div>"
                        f"<div style='font-size:1.1em; font-weight:700; color:{clr}; margin:4px 0'>"
                        f"{day['direction']} · {day['candle_type']}</div>"
                        f"<div style='font-size:0.88em; margin:6px 0'>"
                        f"O: {_price_fmt(day['open'])} &nbsp;"
                        f"H: {_price_fmt(day['high'])} &nbsp;"
                        f"L: {_price_fmt(day['low'])} &nbsp;"
                        f"C: {_price_fmt(day['close'])}</div>"
                        f"<div style='font-size:0.85em; color:{clr}'>"
                        f"{arr} {abs(day['pct_change']):.3f}% &nbsp;·&nbsp; "
                        f"Range {_price_fmt(day['range_pts'])} &nbsp;·&nbsp; "
                        f"Body {day['body_pct']*100:.0f}% of range</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                if result.pattern:
                    st.success(f"🕯️ Pattern detected: **{result.pattern}**")

                # ── Daily candle chart with key levels ───────────────────
                if not result.candles.empty:
                    cdf = result.candles
                    cf = go.Figure()
                    cf.add_trace(go.Candlestick(
                        x=cdf["timestamp"],
                        open=cdf["open"], high=cdf["high"],
                        low=cdf["low"],   close=cdf["close"],
                        name="Daily Price",
                    ))
                    # Pivot level lines
                    levels = [
                        (result.r2,    "R2", "rgba(239,83,80,0.6)"),
                        (result.r1,    "R1", "rgba(239,83,80,0.9)"),
                        (result.pivot, "PP", "rgba(255,167,38,0.9)"),
                        (result.s1,    "S1", "rgba(38,166,154,0.9)"),
                        (result.s2,    "S2", "rgba(38,166,154,0.6)"),
                    ]
                    for price, label_txt, color in levels:
                        cf.add_hline(
                            y=price, line_dash="dot", line_color=color, line_width=1.5,
                            annotation_text=f"  {label_txt} {_price_fmt(price)}",
                            annotation_position="right",
                            annotation_font_color=color,
                        )
                    cf.update_layout(
                        title=f"{sc_symbol} — Daily (last 15 sessions) with Pivot Levels",
                        xaxis_rangeslider_visible=False,
                        height=420,
                        margin=dict(l=40, r=120, t=40, b=30),
                    )
                    st.plotly_chart(cf, width="stretch")

                # ── 2. Technical Context ─────────────────────────────────
                st.divider()
                st.subheader("📊 Technical Context")
                tc1, tc2, tc3, tc4, tc5 = st.columns(5)
                tc1.metric("Trend", result.trend)
                tc2.metric("RSI", f"{result.rsi:.1f}", delta=result.rsi_zone,
                           delta_color="off")
                tc3.metric("Momentum", result.momentum)
                tc4.metric("Volatility", result.volatility)
                tc5.metric("ATR (daily)", _price_fmt(result.atr))

                # EMA table
                em1, em2, em3 = st.columns(3)
                em1.metric(f"EMA 9",  _price_fmt(result.ema9))
                em2.metric(f"EMA 21", _price_fmt(result.ema21))
                em3.metric(f"EMA 50", _price_fmt(result.ema50))

                # ── 3. Key Levels (Pivot Points) ─────────────────────────
                st.divider()
                st.subheader("🎯 Key Levels — Floor Pivot Points")
                lv1, lv2, lv3, lv4, lv5 = st.columns(5)
                lv1.metric("R2 (Resistance 2)", _price_fmt(result.r2),
                           help="pivot + (H − L)")
                lv2.metric("R1 (Resistance 1)", _price_fmt(result.r1),
                           help="2 × pivot − L")
                lv3.metric("Pivot Point", _price_fmt(result.pivot),
                           help="(H + L + C) ÷ 3 from yesterday")
                lv4.metric("S1 (Support 1)", _price_fmt(result.s1),
                           help="2 × pivot − H")
                lv5.metric("S2 (Support 2)", _price_fmt(result.s2),
                           help="pivot − (H − L)")

                # ── 4. Next Day Scenarios ────────────────────────────────
                st.divider()
                st.subheader("🔮 Next Day Scenarios")

                scenario_colors = {
                    "Bull": "#26a69a",
                    "Base": "#ffa726",
                    "Bear": "#ef5350",
                }
                scen_cols = st.columns(3)
                for col, sc, key in zip(
                    scen_cols,
                    [result.bull, result.base, result.bear],
                    ["Bull", "Base", "Bear"],
                ):
                    clr = scenario_colors[key]
                    col.markdown(
                        f"<div style='padding:16px; border-radius:12px; "
                        f"background:{clr}18; border:2px solid {clr}; height:100%'>"
                        f"<div style='font-size:1.05em; font-weight:700; color:{clr}'>{sc.label}</div>"
                        f"<div style='font-size:2.6em; font-weight:900; color:{clr}'>{sc.probability}%</div>"
                        f"<hr style='border-color:{clr}44; margin:8px 0'>"
                        f"<div style='font-size:0.8em; color:gray; margin-bottom:2px'>🎯 Target</div>"
                        f"<div style='font-size:0.95em; font-weight:600'>{_price_fmt(sc.target)}</div>"
                        f"<div style='font-size:0.8em; color:gray; margin-top:8px; margin-bottom:2px'>✅ Trigger</div>"
                        f"<div style='font-size:0.82em'>{sc.trigger}</div>"
                        f"<div style='font-size:0.8em; color:gray; margin-top:8px; margin-bottom:2px'>❌ Invalidation</div>"
                        f"<div style='font-size:0.82em'>{sc.invalidation}</div>"
                        f"<div style='font-size:0.8em; color:gray; margin-top:8px; margin-bottom:2px'>📝 Reasoning</div>"
                        f"<div style='font-size:0.8em; color:#ccc'>{sc.reasoning}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # ── 5. Overall Bias Banner ───────────────────────────────
                st.markdown("<br>", unsafe_allow_html=True)
                bias_color = (
                    "#26a69a" if result.bias == "Bullish"
                    else "#ef5350" if result.bias == "Bearish"
                    else "#9e9e9e"
                )
                st.markdown(
                    f"<div style='text-align:center; padding:22px; border-radius:12px; "
                    f"background:{bias_color}22; border:3px solid {bias_color}; margin:8px 0'>"
                    f"<div style='font-size:0.88em; color:gray; margin-bottom:6px'>"
                    f"Overall Technical Bias — based on {result.as_of}</div>"
                    f"<div style='font-size:2.8em; font-weight:900; color:{bias_color}'>"
                    f"{result.bias.upper()} — {result.strength.upper()}</div>"
                    f"<div style='color:#bbb; margin-top:10px; font-size:0.95em'>"
                    f"{result.summary}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    "⚠️ Scenarios are based on technical indicators only and do not account "
                    "for news events, economic releases, or market gaps. Always manage risk."
                )

    # ════════════════════════════════════════════════════════════
    # TAB 4 — SCANNER
    # ════════════════════════════════════════════════════════════
    with tab_scanner:
        st.header("🔍 Multi-Symbol Scanner")
        st.caption(
            "Scan all configured symbols for current signals. "
            "Click **Scan** to refresh — this may take ~30 s for many symbols."
        )

        sc_mkt_col, sc_tf_col, sc_exp_col, sc_btn_col = st.columns([2, 2, 2, 1])
        with sc_mkt_col:
            scan_market = st.selectbox("Market", list(settings.MARKET_GROUPS.keys()),
                                       key="scan_market")
        scan_symbols = settings.MARKET_GROUPS[scan_market]
        with sc_tf_col:
            scan_tf = st.selectbox("Timeframe", ui_timeframes,
                                   index=ui_timeframes.index(ui_default_tf),
                                   key="scan_tf")
        with sc_exp_col:
            scan_expiry = st.selectbox("Horizon", settings.EXPIRY_OPTIONS,
                                       index=settings.EXPIRY_OPTIONS.index(settings.DEFAULT_EXPIRY),
                                       format_func=_fmt_expiry,
                                       key="scan_expiry")
        with sc_btn_col:
            st.markdown("<br>", unsafe_allow_html=True)
            scan_btn = st.button("▶ Scan", type="primary", key="scan_btn",
                                 use_container_width=True)

        if scan_btn:
            rows = []
            progress_bar = st.progress(0, text="Scanning…")
            total_syms = len(scan_symbols)

            for i, sym in enumerate(scan_symbols):
                progress_bar.progress(int((i + 1) / total_syms * 100),
                                      text=f"Scanning {sym}…")
                try:
                    df_s     = fetch_candles(sym, scan_tf, settings.CANDLE_LIMIT)
                    df_s     = compute_all(df_s)
                    sig_s    = evaluate(df_s, scan_expiry)
                    mtf_s    = get_mtf_confluence(sym, scan_tf, scan_expiry)
                    sig_s    = _apply_quality_gate(sig_s, mtf_result=mtf_s)
                    last_s   = df_s.iloc[-1]
                    prev_s   = df_s.iloc[-2] if len(df_s) > 1 else df_s.iloc[-1]
                    chg_pct  = (last_s["close"] - prev_s["close"]) / max(prev_s["close"], 1e-9) * 100
                    st_dir_s = int(last_s.get("supertrend_dir", 0) or 0)
                    rows.append({
                        "Symbol":     sym,
                        "Signal":     sig_s.direction,
                        "Confidence": f"{sig_s.confidence}%",
                        "Regime":     sig_s.regime,
                        "Supertrend": "▲" if st_dir_s == 1 else ("▼" if st_dir_s == -1 else "—"),
                        "Change %":   f"{chg_pct:+.3f}%",
                        "Price":      _price_fmt(float(last_s["close"])),
                        "Reason":     sig_s.reason[:60] + "…" if len(sig_s.reason) > 60 else sig_s.reason,
                        # numeric values for heatmap — NOT shown in table
                        "conf_n":  float(sig_s.confidence),
                        "rsi_n":   float(last_s.get("rsi") or 50),
                        "st_n":    float(st_dir_s),
                        "chg_n":   chg_pct,
                    })
                except Exception as exc:
                    rows.append({
                        "Symbol": sym, "Signal": "ERROR",
                        "Confidence": "—", "Regime": "—", "Supertrend": "—",
                        "Change %": "—", "Price": "—", "Reason": str(exc)[:60],
                        "conf_n": 50.0, "rsi_n": 50.0, "st_n": 0.0, "chg_n": 0.0,
                    })

            progress_bar.empty()
            st.session_state["last_scan_df"] = pd.DataFrame(rows)
            st.session_state["last_scan_tf"] = scan_tf

        # ── Display last scan results (persists across reruns) ──
        _lsdf = st.session_state.get("last_scan_df")
        if _lsdf is not None and not _lsdf.empty:
            _ls_tf     = st.session_state.get("last_scan_tf", scan_tf)
            _disp_cols = ["Symbol", "Signal", "Confidence", "Regime",
                          "Supertrend", "Change %", "Price", "Reason"]
            _buy_n  = (_lsdf["Signal"] == "BUY").sum()
            _sell_n = (_lsdf["Signal"] == "SELL").sum()
            st.caption(
                f"Found **{_buy_n}** BUY · **{_sell_n}** SELL across {len(_lsdf)} symbols "
                f"| TF: {_ls_tf}"
            )

            scan_view = st.radio(
                "View", ["📋 Table", "🌡️ Heatmap"],
                horizontal=True, key="scan_view",
            )

            if scan_view == "📋 Table":
                def _scan_row_color(row):
                    if row["Signal"] == "BUY":
                        return ["background-color: #1b5e38; color: #ffffff"] * len(row)
                    if row["Signal"] == "SELL":
                        return ["background-color: #6b1f1f; color: #ffffff"] * len(row)
                    return [""] * len(row)

                st.dataframe(
                    _lsdf[_disp_cols].style.apply(_scan_row_color, axis=1),
                    use_container_width=True, hide_index=True,
                )
            else:
                _sig_map = {"BUY": 1, "HOLD": 0, "SELL": -1, "ERROR": 0}
                _heat_labels = ["Signal", "Confidence", "RSI", "Supertrend", "Change%"]
                _z, _y = [], []
                for _, _hr in _lsdf.iterrows():
                    _y.append(_hr["Symbol"])
                    _z.append([
                        float(_sig_map.get(_hr.get("Signal", ""), 0)),
                        (float(_hr.get("conf_n", 50)) - 50) / 50,
                        (float(_hr.get("rsi_n",  50)) - 50) / 50,
                        float(_hr.get("st_n",  0)),
                        max(-1.0, min(1.0, float(_hr.get("chg_n", 0)) * 20)),
                    ])
                heat_fig = go.Figure(go.Heatmap(
                    z=_z, x=_heat_labels, y=_y,
                    colorscale="RdYlGn", zmid=0, zmin=-1, zmax=1,
                    text=[[f"{v:.2f}" for v in _r] for _r in _z],
                    texttemplate="%{text}",
                    colorbar=dict(title="Score<br>(-1=Bear · +1=Bull)"),
                ))
                heat_fig.update_layout(
                    title=f"Signal Heatmap — {_ls_tf}",
                    height=max(320, len(_lsdf) * 46 + 120),
                    margin=dict(l=90, r=60, t=60, b=40),
                )
                st.plotly_chart(heat_fig, width="stretch")

        # ── 24h Win-Rate Heatmap ──────────────────────────────────
        st.divider()
        st.subheader("🏆 24h Signal Strength — Win-Rate per Symbol")
        st.caption(
            "Rolling win-rate from the trade journal over the last "
            f"{getattr(settings, 'WIN_RATE_LOOKBACK_HOURS', 24)} hours. "
            "Only closed (WIN/LOSS) trades count."
        )
        try:
            _wr_jdf = load_journal()
            if _wr_jdf.empty:
                st.info("No journal entries yet — signals logged from Live tab will appear here.")
            else:
                _lookback_h = getattr(settings, "WIN_RATE_LOOKBACK_HOURS", 24)
                _now_utc    = pd.Timestamp.utcnow()
                _cutoff     = _now_utc - pd.Timedelta(hours=_lookback_h)

                # Parse timestamps
                _wr_jdf["_ts"] = pd.to_datetime(_wr_jdf["timestamp"], errors="coerce")
                _wr_recent = _wr_jdf[
                    (_wr_jdf["_ts"] >= _cutoff)
                    & (_wr_jdf["outcome"].isin(["WIN", "LOSS"]))
                ].copy()

                if _wr_recent.empty:
                    st.info(f"No closed trades in the last {_lookback_h} h — nothing to display.")
                else:
                    _wr_grouped = (
                        _wr_recent.groupby("symbol")["outcome"]
                        .agg(
                            wins=lambda s: (s == "WIN").sum(),
                            total="count",
                        )
                        .reset_index()
                    )
                    _wr_grouped["win_rate"] = (
                        _wr_grouped["wins"] / _wr_grouped["total"] * 100
                    ).round(1)
                    _wr_grouped = _wr_grouped.sort_values("win_rate", ascending=False)

                    # Card grid: up to 6 per row
                    _wr_cols_per_row = 6
                    _wr_symbols = _wr_grouped.to_dict("records")
                    for _ri in range(0, len(_wr_symbols), _wr_cols_per_row):
                        _row_syms = _wr_symbols[_ri : _ri + _wr_cols_per_row]
                        _wr_row   = st.columns(len(_row_syms))
                        for _wc, _ws in zip(_wr_row, _row_syms):
                            _wr   = float(_ws["win_rate"])
                            _wc_clr = "#26a69a" if _wr >= 60 else "#ef5350" if _wr < 40 else "#ffa726"
                            _arrow  = "▲" if _wr >= 50 else "▼"
                            _wc.markdown(
                                f"<div style='padding:10px 6px; border-radius:8px; text-align:center; "
                                f"border:1px solid {_wc_clr}; background:{_wc_clr}1a; "
                                f"min-height:72px; display:flex; flex-direction:column; "
                                f"align-items:center; justify-content:center'>"
                                f"<div style='font-size:0.68em;color:gray'>{_ws['symbol']}</div>"
                                f"<div style='font-weight:bold;color:{_wc_clr};font-size:1.3em'>"
                                f"{_wr:.0f}%</div>"
                                f"<div style='font-size:0.68em;color:{_wc_clr}'>"
                                f"{_arrow} {int(_ws['wins'])}/{int(_ws['total'])}</div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
        except Exception as _wr_exc:
            st.warning(f"Win-rate heatmap error: {_wr_exc}")

    # ════════════════════════════════════════════════════════════
    # TAB 5 — CURRENCY STRENGTH
    # ════════════════════════════════════════════════════════════
    with tab_strength:
        st.header("💱 Currency Strength Meter")
        st.caption(
            "Relative strength of the 8 major currencies measured over the last 14 daily bars "
            "across cross-rates. Score 0 = weakest · 100 = strongest."
        )

        cs_lb_col, cs_btn_col = st.columns([3, 1])
        with cs_lb_col:
            cs_lookback = st.slider("Lookback (days)", 5, 50, 14, key="cs_lookback")
        with cs_btn_col:
            st.markdown("<br>", unsafe_allow_html=True)
            cs_btn = st.button("🔄 Refresh", type="primary", key="cs_btn",
                               use_container_width=True)

        if cs_btn or "cs_scores" not in st.session_state:
            with st.spinner("Fetching currency data…"):
                try:
                    scores = get_currency_strength(lookback=cs_lookback)
                    st.session_state["cs_scores"] = scores
                except Exception as exc:
                    st.error(f"Currency strength error: {exc}")
                    scores = {}
        else:
            scores = st.session_state.get("cs_scores", {})

        if scores:
            sorted_scores = sorted(scores.items(), key=lambda x: -x[1])

            # Bar chart
            currencies = [s[0] for s in sorted_scores]
            values     = [s[1] for s in sorted_scores]
            bar_colors = [
                "#26a69a" if v >= 60 else "#ef5350" if v <= 40 else "#ffa726"
                for v in values
            ]
            cs_fig = go.Figure(go.Bar(
                y=currencies,
                x=values,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
            ))
            cs_fig.update_layout(
                title="Currency Relative Strength (0 = weakest · 100 = strongest)",
                xaxis=dict(range=[0, 115], title="Strength Score"),
                yaxis=dict(autorange="reversed"),
                height=400,
                margin=dict(l=60, r=60, t=50, b=40),
            )
            st.plotly_chart(cs_fig, width="stretch")

            # Metric cards
            st.divider()
            st.subheader("Scores")
            cols_cs = st.columns(len(sorted_scores))
            for col_cs, (cur, score) in zip(cols_cs, sorted_scores):
                delta_txt = "Strong" if score >= 60 else "Weak" if score <= 40 else "Neutral"
                delta_clr = "normal" if score >= 60 else "inverse" if score <= 40 else "off"
                col_cs.metric(cur, f"{score:.1f}", delta=delta_txt, delta_color=delta_clr)

    # ════════════════════════════════════════════════════════════
    # TAB 6 — TRADE JOURNAL
    # ════════════════════════════════════════════════════════════
    with tab_journal:
        st.header("📓 Trade Journal & Signal Results")
        st.caption(
            "Every BUY/SELL signal is **auto-logged**. After the horizon expires the outcome "
            "(WIN / LOSS / EXPIRED) and exit price are filled in automatically."
        )

        jdf = load_journal()

        if jdf.empty:
            st.info("No signals logged yet — visit **📈 Live Signals** to generate your first signal.")
        else:
            # ── Stats row ──────────────────────────────────────
            _jclosed = jdf[~jdf["outcome"].isin(["OPEN", "EXPIRED"])]
            _jwins   = (_jclosed["outcome"] == "WIN").sum()
            _jlosses = (_jclosed["outcome"] == "LOSS").sum()
            _jopen   = (jdf["outcome"] == "OPEN").sum()
            _jwr     = _jwins / max(_jwins + _jlosses, 1) * 100

            jc1, jc2, jc3, jc4, jc5 = st.columns(5)
            jc1.metric("Total Signals", len(jdf))
            jc2.metric("Open / Pending", int(_jopen))
            jc3.metric("Wins ✅",  int(_jwins))
            jc4.metric("Losses ❌", int(_jlosses))
            jc5.metric("Win Rate", f"{_jwr:.0f}%",
                       delta="▲ Good" if _jwr >= 50 else "▼ Low",
                       delta_color="normal" if _jwr >= 50 else "inverse")

            # ── Signal Results table ───────────────────────────
            st.divider()
            st.subheader("📊 Signal Results")
            st.caption("Call given · time · timeframe · entry (before) · exit (after) · change %")

            # Build display dataframe
            _res = jdf[["timestamp", "symbol", "timeframe", "direction",
                         "confidence", "entry_price", "exit_price",
                         "expiry_min", "outcome"]].copy()

            # Add IST column (UTC + 5:30)
            _IST_OFFSET = pd.Timedelta(hours=5, minutes=30)
            def _to_ist(ts_str):
                try:
                    return (pd.to_datetime(ts_str, utc=False) + _IST_OFFSET).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    return ""
            _res["time_ist"] = _res["timestamp"].apply(_to_ist)

            # Compute price change %
            def _chg_pct(row):
                ep = float(row["entry_price"] or 0)
                xp = float(row["exit_price"]  or 0)
                if ep == 0 or xp == 0:
                    return None
                return round((xp - ep) / ep * 100, 3)

            _res["change_%"] = _res.apply(_chg_pct, axis=1)
            _res = _res.rename(columns={
                "timestamp":   "Time (UTC)",
                "time_ist":    "Time (IST)",
                "symbol":      "Symbol",
                "timeframe":   "TF",
                "direction":   "Call",
                "confidence":  "Conf %",
                "entry_price": "Entry (Before)",
                "exit_price":  "Exit (After)",
                "expiry_min":  "Horizon (min)",
                "outcome":     "Result",
            })
            # Reorder so IST sits right after UTC
            _res_cols = ["Time (UTC)", "Time (IST)", "Symbol", "TF", "Call",
                         "Conf %", "Entry (Before)", "Exit (After)", "Horizon (min)",
                         "change_%", "Result"]
            _res = _res[[c for c in _res_cols if c in _res.columns]]
            # Sort newest first
            _res = _res.sort_values("Time (UTC)", ascending=False).reset_index(drop=True)

            def _res_row_color(row):
                r = str(row["Result"])
                if r == "WIN":
                    return ["background-color: #1b5e38; color: #fff"] * len(row)
                if r == "LOSS":
                    return ["background-color: #6b1f1f; color: #fff"] * len(row)
                if r == "OPEN":
                    return ["background-color: #1a2d6b; color: #fff"] * len(row)
                if r == "EXPIRED":
                    return ["background-color: #3a3a3a; color: #aaa"] * len(row)
                return [""] * len(row)

            st.dataframe(
                _res.style.apply(_res_row_color, axis=1),
                use_container_width=True,
                hide_index=True,
                height=420,
            )

            # ── Full raw journal (collapsible) ─────────────────
            st.divider()
            with st.expander("📋 Full Raw Journal", expanded=False):
                st.dataframe(jdf, use_container_width=True, hide_index=False, height=300)

            # ── Update outcome ─────────────────────────────────
            st.divider()
            st.subheader("✏️ Manual Outcome Override")
            st.caption("Override auto-resolved outcomes or add notes.")
            uo1, uo2, uo3, uo4 = st.columns([2, 2, 3, 1])
            with uo1:
                uo_idx = st.number_input(
                    "Row #", min_value=0, max_value=max(0, len(jdf) - 1),
                    value=0, key="jnl_row_idx",
                )
            with uo2:
                uo_outcome = st.selectbox(
                    "Outcome", ["WIN", "LOSS", "PARTIAL", "OPEN"],
                    key="jnl_outcome",
                )
            with uo3:
                uo_notes = st.text_input("Notes (optional)", key="jnl_notes")
            with uo4:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Update", type="primary", key="jnl_update_btn",
                             use_container_width=True):
                    if jnl_update(int(uo_idx), uo_outcome, uo_notes):
                        st.success(f"Row {int(uo_idx)} → {uo_outcome}")
                        st.rerun()
                    else:
                        st.error("Update failed.")

            # ── Export / Clear ─────────────────────────────────
            st.divider()
            _ex_col, _cl_col = st.columns([4, 1])
            with _ex_col:
                st.download_button(
                    "⬇️ Export CSV",
                    data=jdf.to_csv(index=False).encode("utf-8"),
                    file_name="trade_journal.csv",
                    mime="text/csv",
                )
            with _cl_col:
                if st.button("🗑️ Clear All", type="secondary", key="jnl_clear"):
                    clear_journal()
                    st.rerun()

    # ════════════════════════════════════════════════════════════
    # TAB 7 — INTELLIGENCE LAYER
    # ════════════════════════════════════════════════════════════
    with tab_intel:
        import math as _math

        st.header("🧠 Intelligence Layer")
        st.caption(
            "AI signal explanation · News sentiment · Options flow · Market macro · Fundamentals  \n"
            "Click **🔄 Fetch Signal Now** to load a signal, or visit **📈 Live Signals** and return."
        )

        _intel_sym = st.session_state.get("symbol", settings.DEFAULT_SYMBOL)

        # ── API KEYS ──────────────────────────────────────────────────
        with st.expander("🔑 API Keys *(all optional — free tiers available)*", expanded=False):
            _key_c1, _key_c2, _key_c3 = st.columns(3)
            with _key_c1:
                st.markdown("**Free LLM providers**")
                _groq_key_ui = st.text_input(
                    "Groq API Key",
                    value=settings.GROQ_API_KEY or "",
                    type="password",
                    key="groq_key_input",
                    help="console.groq.com — free 14,400 req/day · LLaMA 3.3 70B",
                )
                _gemini_key_ui = st.text_input(
                    "Gemini API Key",
                    value=settings.GEMINI_API_KEY or "",
                    type="password",
                    key="gemini_key_input",
                    help="aistudio.google.com — free 1,500 req/day · Gemini 1.5 Flash",
                )
                _oai_key = st.text_input(
                    "OpenAI API Key",
                    value="",
                    type="password",
                    key="oai_key_input",
                    help="Paid — GPT-4o-mini fallback if Groq/Gemini both fail",
                )
            with _key_c2:
                st.markdown("**News APIs**")
                _newsapi_key_ui = st.text_input(
                    "NewsAPI Key",
                    value=settings.NEWSAPI_KEY or "",
                    type="password",
                    key="newsapi_key_input",
                    help="newsapi.org — free 100 req/day · enriched sentiment headlines",
                )
            with _key_c3:
                st.markdown("**Financial data APIs**")
                _av_key_ui = st.text_input(
                    "Alpha Vantage Key",
                    value=settings.ALPHA_VANTAGE_KEY or "",
                    type="password",
                    key="av_key_input",
                    help="alphavantage.co — free 25 req/day · stock fundamentals",
                )
                _fred_key_ui = st.text_input(
                    "FRED API Key",
                    value=settings.FRED_API_KEY or "",
                    type="password",
                    key="fred_key_input",
                    help="fred.stlouisfed.org — free unlimited · macro indicators",
                )
            st.caption(
                "Keys entered here are used only for this session and are not saved to disk.  \n"
                "To persist keys, add them to `config/settings.py`."
            )

        # ── SECTION 1 · AI SIGNAL EXPLANATION ────────────────────────
        st.subheader("🤖 AI Signal Explanation")

        # Prefer the raw (pre-block) signal so Intelligence always shows the real direction
        _sig_obj = (
            st.session_state.get("live_signal_raw")
            or st.session_state.get("live_signal_obj")
        )
        _sig_df  = st.session_state.get("live_signal_df")
        _sig_sym = st.session_state.get("live_signal_sym", _intel_sym)

        # If no session_state signal exists yet, offer a one-click fetch ─────
        if _sig_obj is None or _sig_df is None:
            st.info("No live signal in memory yet — click **🔄 Fetch Signal Now** below.")
            if st.button("🔄 Fetch Signal Now", type="primary", key="intel_fetch_btn"):
                with st.spinner("Fetching live data…"):
                    try:
                        _idf  = fetch_candles(_intel_sym, settings.DEFAULT_TIMEFRAME,
                                              limit=settings.CANDLE_LIMIT)
                        _idf  = compute_all(_idf)
                        _isig = evaluate(_idf, settings.DEFAULT_EXPIRY)
                        st.session_state["live_signal_raw"] = _isig
                        st.session_state["live_signal_df"]  = _idf
                        st.session_state["live_signal_sym"] = _intel_sym
                        st.rerun()
                    except Exception as _e:
                        st.error(f"Fetch failed: {_e}")
        else:
            _dir_color = (
                "green" if _sig_obj.direction == "BUY"
                else "red" if _sig_obj.direction == "SELL"
                else "gray"
            )
            st.markdown(
                f"<div style='padding:6px 14px; border-left:4px solid {_dir_color}; "
                f"background:{_dir_color}11; border-radius:4px; margin-bottom:10px;'>"
                f"<b>Signal:</b> "
                f"<span style='color:{_dir_color}'><b>{_sig_obj.direction}</b></span> · "
                f"{_sig_obj.confidence:.0f}% confidence on <b>{_sig_sym}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )

            _ibtn_c1, _ibtn_c2 = st.columns([3, 1])
            with _ibtn_c1:
                if st.button("🔍 Explain This Signal", type="primary", key="explain_btn",
                             use_container_width=True):
                    with st.spinner("Generating explanation..."):
                        _expl = explain_signal(
                            signal=_sig_obj,
                            df=_sig_df,
                            symbol=_sig_sym,
                            openai_key=_oai_key.strip(),
                        )
                    st.session_state["last_explanation"] = _expl
            with _ibtn_c2:
                if st.button("🔄 Refresh", key="intel_refresh_btn", use_container_width=True,
                             help="Fetch a fresh signal for this symbol"):
                    with st.spinner("Refreshing…"):
                        try:
                            _idf  = fetch_candles(_intel_sym, settings.DEFAULT_TIMEFRAME,
                                                  limit=settings.CANDLE_LIMIT)
                            _idf  = compute_all(_idf)
                            _isig = evaluate(_idf, settings.DEFAULT_EXPIRY)
                            st.session_state["live_signal_raw"] = _isig
                            st.session_state["live_signal_df"]  = _idf
                            st.session_state["live_signal_sym"] = _intel_sym
                            st.session_state.pop("last_explanation", None)
                            st.rerun()
                        except Exception as _e:
                            st.error(f"Refresh failed: {_e}")

            _saved_expl = st.session_state.get("last_explanation")
            if _saved_expl:
                st.markdown(_saved_expl)

        st.divider()

        # ── SECTIONS 2 & 3 · SENTIMENT + OPTIONS FLOW ────────────────
        _sent_key  = f"sentiment_{_intel_sym}"
        _sent_ts_k = f"sentiment_ts_{_intel_sym}"
        _opt_key   = f"options_{_intel_sym}"
        _opt_ts_k  = f"options_ts_{_intel_sym}"
        _now_mt    = time.monotonic()

        _intl_c1, _intl_c2 = st.columns(2)

        # ── Column A: News Sentiment ──────────────────────────────────
        with _intl_c1:
            st.markdown("#### 📰 News Sentiment")
            if st.button("🔄 Load Sentiment", key="load_sent_btn", use_container_width=True):
                with st.spinner("Fetching news headlines…"):
                    _napi_k = st.session_state.get("newsapi_key_input", "") or settings.NEWSAPI_KEY or ""
                    st.session_state[_sent_key]  = get_enriched_sentiment(_intel_sym, newsapi_key=_napi_k)
                    st.session_state[_sent_ts_k] = _now_mt

            _sent_data = st.session_state.get(_sent_key)

            if _sent_data is None:
                st.info("Click **🔄 Load Sentiment** to analyse recent news.")
            elif _sent_data.get("error") and not _sent_data.get("headlines"):
                st.warning(f"Could not fetch news: {_sent_data['error']}")
            else:
                _ss = _sent_data["score"]
                _sl = _sent_data["label"]
                _sc = (
                    "#26a69a" if _ss > 0.1
                    else "#ef5350" if _ss < -0.1
                    else "#ffa726"
                )
                _src_badge = _sent_data.get("source", "yfinance")
                st.markdown(
                    f"<div style='padding:14px; border-radius:8px; background:{_sc}22; "
                    f"border:2px solid {_sc}; text-align:center; margin-bottom:12px;'>"
                    f"<div style='font-size:2.2em; font-weight:bold; color:{_sc}'>{_ss:+.2f}</div>"
                    f"<div style='color:{_sc}; font-size:1.15em; font-weight:600;'>{_sl}</div>"
                    f"<div style='color:gray; font-size:0.8em;'>"
                    f"{_sent_data['article_count']} articles · <i>{_src_badge}</i></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                if _sent_data.get("error"):
                    st.caption(f"⚠️ {_sent_data['error']}")

                if _sent_data.get("headlines"):
                    with st.expander(
                        f"📋 Headlines ({len(_sent_data['headlines'])})", expanded=True
                    ):
                        for _h in _sent_data["headlines"]:
                            _hc = (
                                "#26a69a" if _h["score"] > 0.1
                                else "#ef5350" if _h["score"] < -0.1
                                else "gray"
                            )
                            st.markdown(
                                f"<div style='padding:5px 0; border-bottom:1px solid #333;'>"
                                f"<span style='color:{_hc}'>●</span> "
                                f"<span style='font-size:0.85em;'>{_h['title']}</span><br>"
                                f"<span style='color:gray; font-size:0.72em;'>"
                                f"{_h['publisher']} · "
                                f"<span style='color:{_hc};'>{_h['sentiment']}</span>"
                                f"</span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

        # ── Column B: Options Flow ────────────────────────────────────
        with _intl_c2:
            st.markdown("#### 📊 Options Flow")
            st.caption(
                "Forex & crypto do not have direct listed options. "
                "A liquid ETF proxy is used (e.g. **FXE** for EUR/USD, **IBIT** for BTC)."
            )
            if st.button("🔄 Load Options Flow", key="load_opt_btn", use_container_width=True):
                with st.spinner("Fetching options chain…"):
                    st.session_state[_opt_key]  = get_options_flow(_intel_sym)
                    st.session_state[_opt_ts_k] = _now_mt

            _opt_data = st.session_state.get(_opt_key)

            if _opt_data is None:
                st.info("Click **🔄 Load Options Flow** to analyse the proxy ETF chain.")
            elif not _opt_data.get("available", False):
                _proxy_n = _opt_data.get("proxy", "N/A")
                st.warning(
                    f"Options unavailable for **{_intel_sym}** (proxy: {_proxy_n}).  \n"
                    f"{_opt_data.get('error', '')}"
                )
            else:
                _pcr    = _opt_data["pcr"]
                _bias   = _opt_data["bias"]
                _osig   = _opt_data["signal"]
                _proxy  = _opt_data["proxy"]
                _expiry = _opt_data.get("expiry", "")
                _bc     = (
                    "#26a69a" if _osig == "BUY"
                    else "#ef5350" if _osig == "SELL"
                    else "#ffa726"
                )
                st.markdown(
                    f"<div style='padding:14px; border-radius:8px; background:{_bc}22; "
                    f"border:2px solid {_bc}; text-align:center; margin-bottom:12px;'>"
                    f"<div style='font-size:1.15em; font-weight:bold; color:{_bc}'>{_bias}</div>"
                    f"<div style='color:gray; font-size:0.78em;'>"
                    f"Proxy: {_proxy} · Expiry: {_expiry}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                _oc1, _oc2 = st.columns(2)
                _oc1.metric(
                    "Put / Call Ratio",
                    f"{_pcr:.3f}" if not _math.isnan(_pcr) else "N/A",
                    delta=("Bearish" if _pcr > 1.3 else ("Bullish" if _pcr < 0.7 else "Neutral"))
                    if not _math.isnan(_pcr) else None,
                    delta_color=(
                        "inverse" if _pcr > 1.3
                        else "normal" if _pcr < 0.7
                        else "off"
                    ) if not _math.isnan(_pcr) else "off",
                )
                _oc2.metric(
                    "Total Options Vol",
                    f"{_opt_data['call_vol'] + _opt_data['put_vol']:,}",
                )

                _oc3, _oc4 = st.columns(2)
                _oc3.metric("Call Vol", f"{_opt_data['call_vol']:,}")
                _oc4.metric("Put Vol",  f"{_opt_data['put_vol']:,}")

                if _opt_data.get("unusual"):
                    st.markdown("**🔥 Unusual Activity** *(Volume >> Open Interest)*")
                    _udf = pd.DataFrame(_opt_data["unusual"])
                    _udf.columns = [c.replace("_", " ").title() for c in _udf.columns]
                    st.dataframe(_udf, use_container_width=True, hide_index=True)
                else:
                    st.caption("No unusual activity in the nearest expiry chain.")

        st.divider()

        # ── SECTION 3 · MARKET MACRO ──────────────────────────────
        st.subheader("📊 Market Macro")
        _macro_c1, _macro_c2 = st.columns(2)

        # ── Fear & Greed ──────────────────────────────────────────
        with _macro_c1:
            st.markdown("#### 😱 Fear & Greed Index")
            _fg_key    = "fg_data"
            _fg_ts_key = "fg_ts"
            if st.button("🔄 Load Fear & Greed", key="fg_btn", use_container_width=True):
                with st.spinner("Fetching Fear & Greed…"):
                    st.session_state[_fg_key]    = get_fear_greed()
                    st.session_state[_fg_ts_key] = time.monotonic()

            _fg = st.session_state.get(_fg_key)
            if _fg is None:
                st.info("Click **🔄 Load Fear & Greed** to check market mood.")
            elif _fg.get("error") and _fg.get("value") is None:
                st.warning(f"Could not fetch Fear & Greed: {_fg['error']}")
            else:
                _fgv = _fg["value"]
                _fgl = _fg["label"]
                _fgc = fear_greed_color(_fgv)
                # Gauge-style display
                st.markdown(
                    f"<div style='padding:20px; border-radius:10px; background:{_fgc}22; "
                    f"border:3px solid {_fgc}; text-align:center; margin-bottom:12px;'>"
                    f"<div style='font-size:3em; font-weight:bold; color:{_fgc}'>{_fgv}</div>"
                    f"<div style='color:{_fgc}; font-size:1.3em; font-weight:600;'>{_fgl}</div>"
                    f"<div style='color:gray; font-size:0.78em; margin-top:4px;'>0 = Extreme Fear · 100 = Extreme Greed</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                # Simple progress bar
                st.progress(_fgv / 100)
                st.caption(f"Source: alternative.me · Date: {_fg.get('timestamp', 'N/A')}")

        # ── NSE FII / DII ─────────────────────────────────────────
        with _macro_c2:
            st.markdown("#### 🏦 NSE FII / DII Activity")
            _fiidii_key    = "fiidii_data"
            _fiidii_ts_key = "fiidii_ts"
            if st.button("🔄 Load FII/DII", key="fiidii_btn", use_container_width=True):
                with st.spinner("Fetching NSE FII/DII data…"):
                    st.session_state[_fiidii_key]    = get_nse_fii_dii()
                    st.session_state[_fiidii_ts_key] = time.monotonic()

            _fd = st.session_state.get(_fiidii_key)
            if _fd is None:
                st.info("Click **🔄 Load FII/DII** to see institutional activity.")
            elif _fd.get("error") and _fd.get("fii_net") is None:
                st.warning(f"FII/DII unavailable: {_fd['error']}")
            else:
                _fd_date = _fd.get("date", "")
                if _fd_date:
                    st.caption(f"Date: {_fd_date}")
                _fd_c1, _fd_c2 = st.columns(2)
                def _cr(val):
                    if val is None:
                        return "N/A"
                    return f"₹{val:,.1f} Cr"
                _fd_c1.metric(
                    "FII Net",
                    _cr(_fd.get("fii_net")),
                    delta=("Buying" if (_fd.get("fii_net") or 0) > 0 else "Selling"),
                    delta_color="normal" if (_fd.get("fii_net") or 0) > 0 else "inverse",
                )
                _fd_c2.metric(
                    "DII Net",
                    _cr(_fd.get("dii_net")),
                    delta=("Buying" if (_fd.get("dii_net") or 0) > 0 else "Selling"),
                    delta_color="normal" if (_fd.get("dii_net") or 0) > 0 else "inverse",
                )
                _fd2_c1, _fd2_c2 = st.columns(2)
                _fd2_c1.metric("FII Buy",  _cr(_fd.get("fii_buy")))
                _fd2_c1.metric("FII Sell", _cr(_fd.get("fii_sell")))
                _fd2_c2.metric("DII Buy",  _cr(_fd.get("dii_buy")))
                _fd2_c2.metric("DII Sell", _cr(_fd.get("dii_sell")))

        st.divider()

        # ── SECTION 4 · FRED MACRO INDICATORS ────────────────────
        st.subheader("🏦 FRED Macro Indicators")
        st.caption("US Federal Reserve macro data — rates, inflation, dollar index, volatility")
        _fred_key_val = "fred_macro_data"
        if st.button("🔄 Load FRED Macro", key="fred_btn", use_container_width=True):
            with st.spinner("Fetching FRED data…"):
                _fk = st.session_state.get("fred_key_input", "") or settings.FRED_API_KEY or ""
                st.session_state[_fred_key_val] = get_fred_macro(fred_key=_fk)

        _fred_data = st.session_state.get(_fred_key_val)
        if _fred_data is None:
            st.info("Click **🔄 Load FRED Macro** to fetch interest rates, inflation and more.")
        else:
            _fred_cols = st.columns(min(len(_fred_data), 5))
            for _fi, (_sid, _sdata) in enumerate(sorted(_fred_data.items())):
                _col = _fred_cols[_fi % len(_fred_cols)]
                if _sdata.get("error"):
                    _col.metric(_sdata["name"], "—", help=_sdata["error"])
                else:
                    _val = _sdata.get("value")
                    _col.metric(
                        _sdata["name"],
                        f"{_val:.2f}" if _val is not None else "N/A",
                        help=f"Series: {_sid} · Date: {_sdata.get('date', '')}",
                    )

        st.divider()

        # ── SECTION 5 · STOCK FUNDAMENTALS (ALPHA VANTAGE) ───────
        st.subheader("📈 Stock Fundamentals")
        st.caption("Alpha Vantage OVERVIEW — P/E, EPS, Market Cap (Indian equities)")
        _av_key_val = "av_fundamentals_data"
        if st.button("🔄 Load Fundamentals", key="av_btn", use_container_width=True):
            with st.spinner("Fetching fundamentals…"):
                _avk = st.session_state.get("av_key_input", "") or settings.ALPHA_VANTAGE_KEY or ""
                st.session_state[_av_key_val] = get_alpha_vantage_fundamentals(_intel_sym, av_key=_avk)

        _av_data = st.session_state.get(_av_key_val)
        if _av_data is None:
            st.info("Click **🔄 Load Fundamentals** to fetch P/E, EPS and more.")
        elif _av_data.get("error"):
            st.warning(f"Fundamentals: {_av_data['error']}")
        else:
            _av_c1, _av_c2, _av_c3, _av_c4 = st.columns(4)
            _av_c1.metric("P/E Ratio",      _av_data.get("PERatio",           "N/A"))
            _av_c2.metric("Forward P/E",    _av_data.get("ForwardPE",         "N/A"))
            _av_c3.metric("EPS",            _av_data.get("EPS",               "N/A"))
            _av_c4.metric("Dividend Yield", _av_data.get("DividendYield",     "N/A"))
            _av_c5, _av_c6, _av_c7, _av_c8 = st.columns(4)
            _av_c5.metric("52W High",       _av_data.get("52WeekHigh",        "N/A"))
            _av_c6.metric("52W Low",        _av_data.get("52WeekLow",         "N/A"))
            _av_c7.metric("Target Price",   _av_data.get("AnalystTargetPrice","N/A"))
            _av_c8.metric("P/B Ratio",      _av_data.get("PriceToBookRatio",  "N/A"))
            st.caption(
                f"**{_av_data.get('Name','N/A')}** · "
                f"{_av_data.get('Sector','N/A')} · "
                f"{_av_data.get('Industry','N/A')} · "
                f"Market Cap: {_av_data.get('MarketCapitalization','N/A')}"
            )

    # ════════════════════════════════════════════════════════════
    # TAB 8 — CHART & CANDLE PATTERNS
    # ════════════════════════════════════════════════════════════
    with tab_patterns:
        import math as _pmath

        st.header("🕯 Chart & Candle Patterns")
        st.caption(
            "Scan any symbol/timeframe for all supported Chart Patterns (multi-bar) "
            "and Candle Patterns (1–3 bars).  "
            "Recent occurrences are shown on an interactive chart with annotations."
        )

        # ── Controls ──────────────────────────────────────────────
        _pc1, _pc2, _pc3, _pc4 = st.columns(4)
        with _pc1:
            _pm = st.selectbox(
                "Market", list(settings.MARKET_GROUPS.keys()), key="pat_market"
            )
        with _pc2:
            _psym = st.selectbox(
                "Symbol", settings.MARKET_GROUPS[_pm], key="pat_symbol"
            )
        with _pc3:
            _ptf = st.selectbox(
                "Timeframe", settings.TIMEFRAMES,
                index=settings.TIMEFRAMES.index(settings.DEFAULT_TIMEFRAME),
                key="pat_tf",
            )
        with _pc4:
            _pcandles = st.slider(
                "Candles to analyse", 100, 1000, 300, step=50, key="pat_candles"
            )

        _scan_btn = st.button("🔍 Scan Patterns", type="primary", key="pat_scan_btn")

        # ── Pattern definitions (for the reference gallery) ──────
        _CANDLE_PATTERNS = [
            {
                "name": "Hammer",
                "bias": "Bullish",
                "bars": 1,
                "description": (
                    "Small body near the top of the candle range with a long lower wick "
                    "(≥ 2× body). Appears after a downtrend — signals potential reversal up."
                ),
            },
            {
                "name": "Shooting Star",
                "bias": "Bearish",
                "bars": 1,
                "description": (
                    "Small body near the bottom with a long upper wick (≥ 2× body). "
                    "Appears after an uptrend — signals potential reversal down."
                ),
            },
            {
                "name": "Doji",
                "bias": "Neutral",
                "bars": 1,
                "description": (
                    "Open ≈ Close (body < 10% of range). Signals indecision — "
                    "watch for confirmation from next candle."
                ),
            },
            {
                "name": "Bullish Engulfing",
                "bias": "Bullish",
                "bars": 2,
                "description": (
                    "A green candle that fully engulfs the prior red candle's body. "
                    "Strong reversal signal after a downtrend."
                ),
            },
            {
                "name": "Bearish Engulfing",
                "bias": "Bearish",
                "bars": 2,
                "description": (
                    "A red candle that fully engulfs the prior green candle's body. "
                    "Strong reversal signal after an uptrend."
                ),
            },
            {
                "name": "Morning Star",
                "bias": "Bullish",
                "bars": 3,
                "description": (
                    "3-bar pattern: bearish candle → small-body star → "
                    "bullish candle closing above the midpoint of the first bar. "
                    "Bullish reversal at the bottom of a downtrend."
                ),
            },
            {
                "name": "Evening Star",
                "bias": "Bearish",
                "bars": 3,
                "description": (
                    "3-bar pattern: bullish candle → small-body star → "
                    "bearish candle closing below the midpoint of the first bar. "
                    "Bearish reversal at the top of an uptrend."
                ),
            },
        ]

        _CHART_PATTERNS = [
            {
                "name": "Head & Shoulders",
                "bias": "Bearish",
                "description": (
                    "Three peaks where the middle peak (head) is higher than the two "
                    "shoulders. Neckline break confirms a bearish reversal."
                ),
            },
            {
                "name": "Inv Head & Shoulders",
                "bias": "Bullish",
                "description": (
                    "Three troughs where the middle trough (head) is lower than the two "
                    "shoulders. Neckline break confirms a bullish reversal."
                ),
            },
            {
                "name": "Double Top",
                "bias": "Bearish",
                "description": (
                    "Two peaks at approximately the same price level. "
                    "Break below the trough between them confirms a bearish reversal."
                ),
            },
            {
                "name": "Double Bottom",
                "bias": "Bullish",
                "description": (
                    "Two troughs at approximately the same price level. "
                    "Break above the peak between them confirms a bullish reversal."
                ),
            },
            {
                "name": "Ascending Triangle",
                "bias": "Bullish",
                "description": (
                    "Flat resistance line with rising lows forming a squeeze. "
                    "Breakout above the flat top is typically bullish."
                ),
            },
            {
                "name": "Descending Triangle",
                "bias": "Bearish",
                "description": (
                    "Flat support line with falling highs forming a squeeze. "
                    "Breakdown below the flat bottom is typically bearish."
                ),
            },
            {
                "name": "Triple Top",
                "bias": "Bearish",
                "description": (
                    "Three peaks at roughly the same price level. Stronger than Double Top — "
                    "break below the neckline (trough level) confirms a bearish reversal."
                ),
            },
            {
                "name": "Triple Bottom",
                "bias": "Bullish",
                "description": (
                    "Three troughs at roughly the same price level. Stronger than Double Bottom — "
                    "break above the neckline (peak level) confirms a bullish reversal."
                ),
            },
            {
                "name": "Symmetrical Triangle",
                "bias": "Neutral",
                "description": (
                    "Falling highs and rising lows converge toward an apex. "
                    "A breakout in either direction continues the prior trend."
                ),
            },
            {
                "name": "Rising Wedge",
                "bias": "Bearish",
                "description": (
                    "Both highs and lows rise, but the lows rise faster, narrowing the channel. "
                    "Despite the upward drift, a bearish breakdown is typical."
                ),
            },
            {
                "name": "Falling Wedge",
                "bias": "Bullish",
                "description": (
                    "Both highs and lows fall, but the highs fall faster, narrowing the channel. "
                    "Despite the downward drift, a bullish breakout is typical."
                ),
            },
        ]

        # ── SVG mini-diagrams for gallery ──────────────────────────
        _candle_svgs = {
            "Hammer": (
                '<svg viewBox="0 0 80 70" width="100%" height="58" style="display:block">'
                '<line x1="40" y1="5" x2="40" y2="14" stroke="#26a69a" stroke-width="2.5"/>'
                '<rect x="27" y="14" width="26" height="14" fill="#26a69a" rx="2"/>'
                '<line x1="40" y1="28" x2="40" y2="65" stroke="#26a69a" stroke-width="2.5"/>'
                '</svg>'
            ),
            "Shooting Star": (
                '<svg viewBox="0 0 80 70" width="100%" height="58" style="display:block">'
                '<line x1="40" y1="5" x2="40" y2="48" stroke="#ef5350" stroke-width="2.5"/>'
                '<rect x="27" y="48" width="26" height="14" fill="#ef5350" rx="2"/>'
                '<line x1="40" y1="62" x2="40" y2="66" stroke="#ef5350" stroke-width="2.5"/>'
                '</svg>'
            ),
            "Doji": (
                '<svg viewBox="0 0 80 70" width="100%" height="58" style="display:block">'
                '<line x1="40" y1="5" x2="40" y2="33" stroke="#ffa726" stroke-width="2.5"/>'
                '<rect x="20" y="33" width="40" height="4" fill="#ffa726" rx="1"/>'
                '<line x1="40" y1="37" x2="40" y2="65" stroke="#ffa726" stroke-width="2.5"/>'
                '</svg>'
            ),
            "Bullish Engulfing": (
                '<svg viewBox="0 0 80 70" width="100%" height="58" style="display:block">'
                '<line x1="20" y1="14" x2="20" y2="20" stroke="#ef5350" stroke-width="2"/>'
                '<rect x="12" y="20" width="16" height="20" fill="#ef5350" rx="1"/>'
                '<line x1="20" y1="40" x2="20" y2="46" stroke="#ef5350" stroke-width="2"/>'
                '<line x1="60" y1="6" x2="60" y2="14" stroke="#26a69a" stroke-width="2"/>'
                '<rect x="52" y="14" width="16" height="44" fill="#26a69a" rx="1"/>'
                '<line x1="60" y1="58" x2="60" y2="64" stroke="#26a69a" stroke-width="2"/>'
                '</svg>'
            ),
            "Bearish Engulfing": (
                '<svg viewBox="0 0 80 70" width="100%" height="58" style="display:block">'
                '<line x1="20" y1="14" x2="20" y2="20" stroke="#26a69a" stroke-width="2"/>'
                '<rect x="12" y="20" width="16" height="20" fill="#26a69a" rx="1"/>'
                '<line x1="20" y1="40" x2="20" y2="46" stroke="#26a69a" stroke-width="2"/>'
                '<line x1="60" y1="6" x2="60" y2="14" stroke="#ef5350" stroke-width="2"/>'
                '<rect x="52" y="14" width="16" height="44" fill="#ef5350" rx="1"/>'
                '<line x1="60" y1="58" x2="60" y2="64" stroke="#ef5350" stroke-width="2"/>'
                '</svg>'
            ),
            "Morning Star": (
                '<svg viewBox="0 0 90 70" width="100%" height="58" style="display:block">'
                '<line x1="15" y1="4" x2="15" y2="10" stroke="#ef5350" stroke-width="2"/>'
                '<rect x="8" y="10" width="14" height="32" fill="#ef5350" rx="1"/>'
                '<line x1="15" y1="42" x2="15" y2="50" stroke="#ef5350" stroke-width="2"/>'
                '<line x1="45" y1="38" x2="45" y2="43" stroke="#ffa726" stroke-width="2"/>'
                '<rect x="38" y="43" width="14" height="9" fill="#ffa726" rx="1"/>'
                '<line x1="45" y1="52" x2="45" y2="57" stroke="#ffa726" stroke-width="2"/>'
                '<line x1="75" y1="8" x2="75" y2="14" stroke="#26a69a" stroke-width="2"/>'
                '<rect x="68" y="14" width="14" height="30" fill="#26a69a" rx="1"/>'
                '<line x1="75" y1="44" x2="75" y2="52" stroke="#26a69a" stroke-width="2"/>'
                '</svg>'
            ),
            "Evening Star": (
                '<svg viewBox="0 0 90 70" width="100%" height="58" style="display:block">'
                '<line x1="15" y1="14" x2="15" y2="20" stroke="#26a69a" stroke-width="2"/>'
                '<rect x="8" y="20" width="14" height="32" fill="#26a69a" rx="1"/>'
                '<line x1="15" y1="52" x2="15" y2="58" stroke="#26a69a" stroke-width="2"/>'
                '<line x1="45" y1="10" x2="45" y2="15" stroke="#ffa726" stroke-width="2"/>'
                '<rect x="38" y="15" width="14" height="9" fill="#ffa726" rx="1"/>'
                '<line x1="45" y1="24" x2="45" y2="29" stroke="#ffa726" stroke-width="2"/>'
                '<line x1="75" y1="12" x2="75" y2="18" stroke="#ef5350" stroke-width="2"/>'
                '<rect x="68" y="18" width="14" height="32" fill="#ef5350" rx="1"/>'
                '<line x1="75" y1="50" x2="75" y2="56" stroke="#ef5350" stroke-width="2"/>'
                '</svg>'
            ),
        }
        _chart_svgs = {
            "Head & Shoulders": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,52 18,22 30,36 50,8 70,36 82,22 98,52" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="30" y1="36" x2="70" y2="36" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="18" y="19" font-size="8" fill="#999" text-anchor="middle">LS</text>'
                '<text x="50" y="6" font-size="8" fill="#999" text-anchor="middle">H</text>'
                '<text x="82" y="19" font-size="8" fill="#999" text-anchor="middle">RS</text>'
                '<text x="50" y="57" font-size="7" fill="#ef5350" text-anchor="middle">neckline ▼</text>'
                '</svg>'
            ),
            "Inv Head & Shoulders": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,8 18,38 30,24 50,52 70,24 82,38 98,8" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="30" y1="24" x2="70" y2="24" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="18" y="52" font-size="8" fill="#999" text-anchor="middle">LS</text>'
                '<text x="50" y="58" font-size="8" fill="#999" text-anchor="middle">H</text>'
                '<text x="82" y="52" font-size="8" fill="#999" text-anchor="middle">RS</text>'
                '<text x="50" y="21" font-size="7" fill="#26a69a" text-anchor="middle">neckline ▲</text>'
                '</svg>'
            ),
            "Double Top": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,52 30,10 50,36 70,10 98,52" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="2" y1="36" x2="98" y2="36" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="30" y="7" font-size="8" fill="#999" text-anchor="middle">T1</text>'
                '<text x="70" y="7" font-size="8" fill="#999" text-anchor="middle">T2</text>'
                '<text x="50" y="57" font-size="7" fill="#ef5350" text-anchor="middle">neckline ▼</text>'
                '</svg>'
            ),
            "Double Bottom": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,8 30,50 50,24 70,50 98,8" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="2" y1="24" x2="98" y2="24" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="30" y="57" font-size="8" fill="#999" text-anchor="middle">B1</text>'
                '<text x="70" y="57" font-size="8" fill="#999" text-anchor="middle">B2</text>'
                '<text x="50" y="21" font-size="7" fill="#26a69a" text-anchor="middle">neckline ▲</text>'
                '</svg>'
            ),
            "Ascending Triangle": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<line x1="2" y1="12" x2="98" y2="12" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<polyline points="2,52 26,12 30,38 54,12 58,28 78,12 82,18 98,12" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<polyline points="2,52 98,26" fill="none" stroke="#888" stroke-width="1" stroke-dasharray="3,2"/>'
                '<text x="50" y="9" font-size="7" fill="#26a69a" text-anchor="middle">resistance ▲</text>'
                '</svg>'
            ),
            "Descending Triangle": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<line x1="2" y1="50" x2="98" y2="50" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<polyline points="2,12 26,50 30,34 54,50 58,24 78,50 80,38 98,50" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<polyline points="2,12 98,36" fill="none" stroke="#888" stroke-width="1" stroke-dasharray="3,2"/>'
                '<text x="50" y="58" font-size="7" fill="#ef5350" text-anchor="middle">support ▼</text>'
                '</svg>'
            ),
            "Triple Top": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,52 18,10 32,36 50,10 68,36 82,10 98,52" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="2" y1="36" x2="98" y2="36" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="18" y="8" font-size="8" fill="#999" text-anchor="middle">T1</text>'
                '<text x="50" y="8" font-size="8" fill="#999" text-anchor="middle">T2</text>'
                '<text x="82" y="8" font-size="8" fill="#999" text-anchor="middle">T3</text>'
                '<text x="50" y="57" font-size="7" fill="#ef5350" text-anchor="middle">neckline ▼</text>'
                '</svg>'
            ),
            "Triple Bottom": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<polyline points="2,8 18,50 32,24 50,50 68,24 82,50 98,8" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<line x1="2" y1="24" x2="98" y2="24" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<text x="18" y="57" font-size="8" fill="#999" text-anchor="middle">B1</text>'
                '<text x="50" y="57" font-size="8" fill="#999" text-anchor="middle">B2</text>'
                '<text x="82" y="57" font-size="8" fill="#999" text-anchor="middle">B3</text>'
                '<text x="50" y="21" font-size="7" fill="#26a69a" text-anchor="middle">neckline ▲</text>'
                '</svg>'
            ),
            "Symmetrical Triangle": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<line x1="5" y1="10" x2="95" y2="30" stroke="#888" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<line x1="5" y1="52" x2="95" y2="32" stroke="#888" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<polyline points="5,10 25,52 50,28 70,44 85,31 95,31" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<text x="50" y="7" font-size="7" fill="#888" text-anchor="middle">falling highs</text>'
                '<text x="50" y="58" font-size="7" fill="#ffa726" text-anchor="middle">breakout either way</text>'
                '</svg>'
            ),
            "Rising Wedge": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<line x1="5" y1="44" x2="95" y2="16" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<line x1="5" y1="55" x2="95" y2="30" stroke="#ef5350" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<polyline points="5,55 22,44 34,52 52,34 64,42 80,26 90,32" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<text x="50" y="58" font-size="7" fill="#ef5350" text-anchor="middle">bearish breakout ▼</text>'
                '</svg>'
            ),
            "Falling Wedge": (
                '<svg viewBox="0 0 100 60" width="100%" height="55" style="display:block">'
                '<line x1="5" y1="10" x2="95" y2="36" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<line x1="5" y1="20" x2="95" y2="50" stroke="#26a69a" stroke-width="1.5" stroke-dasharray="4,2"/>'
                '<polyline points="5,20 22,46 34,30 52,42 64,28 80,40 90,33" fill="none" stroke="#aaa" stroke-width="2"/>'
                '<text x="50" y="58" font-size="7" fill="#26a69a" text-anchor="middle">bullish breakout ▲</text>'
                '</svg>'
            ),
        }
        # ── Pattern Reference Gallery ─────────────────────────────
        # Shared card CSS — fixed height, flex column so rows align uniformly
        _CARD_H  = "270px"   # candle cards (shorter description)
        _CARD_H2 = "280px"   # chart cards  (slightly longer description)
        def _pat_card(bc: str, title: str, subtitle: str, svg: str, desc: str, h: str) -> str:
            return (
                f"<div style='"
                f"border:1px solid {bc}; border-radius:8px; padding:10px 12px; "
                f"background:{bc}18; margin-bottom:10px; "
                f"height:{h}; box-sizing:border-box; "
                f"display:flex; flex-direction:column; overflow:hidden;'>"
                # title
                f"<div style='font-weight:700; color:{bc}; font-size:0.92em; "
                f"white-space:nowrap; overflow:hidden; text-overflow:ellipsis;'>{title}</div>"
                # subtitle badge
                f"<div style='font-size:0.68em; color:gray; margin:3px 0 0;'>{subtitle}</div>"
                # SVG — fixed-height block, centred
                f"<div style='height:68px; flex-shrink:0; display:flex; "
                f"align-items:center; justify-content:center; margin:4px 0;'>{svg}</div>"
                # description — fills remaining space, clips at 4 lines
                f"<div style='font-size:0.74em; color:#ccc; flex:1; overflow:hidden; "
                f"display:-webkit-box; -webkit-line-clamp:4; -webkit-box-orient:vertical;'>{desc}</div>"
                f"</div>"
            )

        with st.expander("📖 Pattern Reference Gallery", expanded=True):
            _bias_color = {"Bullish": "#26a69a", "Bearish": "#ef5350", "Neutral": "#ffa726"}

            # ── Candle Patterns — 4 equal columns ─────────────────
            st.markdown("##### 🕯 Candle Patterns (1–3 bars)")
            _gal_cols = st.columns(4)
            for _gi, _cp in enumerate(_CANDLE_PATTERNS):
                _bc  = _bias_color.get(_cp["bias"], "#aaa")
                _gal_cols[_gi % 4].markdown(
                    _pat_card(
                        bc=_bc,
                        title=_cp["name"],
                        subtitle=f"{_cp['bias']} · {_cp['bars']}-bar",
                        svg=_candle_svgs.get(_cp["name"], ""),
                        desc=_cp["description"],
                        h=_CARD_H,
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("##### 📐 Chart Patterns (multi-bar)")
            # ── Chart Patterns — 4 equal columns ──────────────────
            _gal_cols2 = st.columns(4)
            for _gi2, _cp2 in enumerate(_CHART_PATTERNS):
                _bc2 = _bias_color.get(_cp2["bias"], "#aaa")
                _gal_cols2[_gi2 % 4].markdown(
                    _pat_card(
                        bc=_bc2,
                        title=_cp2["name"],
                        subtitle=_cp2["bias"],
                        svg=_chart_svgs.get(_cp2["name"], ""),
                        desc=_cp2["description"],
                        h=_CARD_H2,
                    ),
                    unsafe_allow_html=True,
                )

        # ── Live Scan ─────────────────────────────────────────────
        if _scan_btn:
            with st.spinner(f"Fetching {_pcandles} candles for {_psym} ({_ptf})…"):
                try:
                    _pdf = fetch_candles(_psym, _ptf, limit=_pcandles)
                    _pdf = compute_all(_pdf)
                except Exception as _pe:
                    st.error(f"Data fetch failed: {_pe}")
                    _pdf = None

            if _pdf is not None and not _pdf.empty:
                # ── Summary counts ────────────────────────────────
                _all_candle_pats = _pdf["pattern"].replace("", None).dropna()
                _all_chart_pats  = _pdf["chart_pattern"].replace("", None).dropna()

                _sum_c1, _sum_c2, _sum_c3, _sum_c4 = st.columns(4)
                _sum_c1.metric("Total Candles", f"{len(_pdf):,}")
                _sum_c2.metric("Candle Patterns Found", f"{len(_all_candle_pats):,}")
                _sum_c3.metric("Unique Candle Patterns", f"{_all_candle_pats.nunique()}")
                _chart_pat_last = _pdf["chart_pattern"].iloc[-1]
                _sum_c4.metric(
                    "Chart Pattern (latest)",
                    _chart_pat_last if _chart_pat_last else "None detected",
                )

                st.divider()

                # ── Annotated candlestick chart ───────────────────
                st.markdown("#### 📊 Pattern Annotations on Price Chart")
                _pfig = go.Figure()

                # Candlestick
                _pfig.add_trace(go.Candlestick(
                    x=_pdf.index,
                    open=_pdf["open"],
                    high=_pdf["high"],
                    low=_pdf["low"],
                    close=_pdf["close"],
                    name="Price",
                    increasing_line_color="#26a69a",
                    decreasing_line_color="#ef5350",
                ))

                # Candle pattern markers
                _bul_pats = {"Hammer", "Bullish Engulfing", "Morning Star"}
                _ber_pats = {"Shooting Star", "Bearish Engulfing", "Evening Star"}
                _neu_pats = {"Doji"}

                for _pset, _sym_shape, _pcolor, _pos in [
                    (_bul_pats, "triangle-up",   "#26a69a", "below"),
                    (_ber_pats, "triangle-down",  "#ef5350", "above"),
                    (_neu_pats, "circle",          "#ffa726", "below"),
                ]:
                    _mask = _pdf["pattern"].isin(_pset)
                    if _mask.any():
                        _sub = _pdf[_mask]
                        _y_pos = _sub["low"] * 0.9995 if _pos == "below" else _sub["high"] * 1.0005
                        _pfig.add_trace(go.Scatter(
                            x=_sub.index,
                            y=_y_pos,
                            mode="markers+text",
                            marker=dict(symbol=_sym_shape, size=10, color=_pcolor),
                            text=_sub["pattern"],
                            textposition="bottom center" if _pos == "below" else "top center",
                            textfont=dict(size=8, color=_pcolor),
                            name=f"{'Bullish' if _pcolor == '#26a69a' else 'Bearish' if _pcolor == '#ef5350' else 'Neutral'} Candle Pat.",
                            showlegend=True,
                        ))

                # Chart pattern annotation (last bar only)
                if _chart_pat_last:
                    _cpat_bias = next(
                        (p["bias"] for p in _CHART_PATTERNS if p["name"] == _chart_pat_last),
                        "Neutral",
                    )
                    _cpat_color = _bias_color.get(_cpat_bias, "#aaa")
                    _pfig.add_annotation(
                        x=_pdf.index[-1],
                        y=_pdf["high"].iloc[-1],
                        text=f"◆ {_chart_pat_last}",
                        showarrow=True,
                        arrowhead=2,
                        arrowcolor=_cpat_color,
                        font=dict(color=_cpat_color, size=11),
                        bgcolor="#111",
                        bordercolor=_cpat_color,
                        borderwidth=1,
                        ax=0,
                        ay=-40,
                    )

                _pfig.update_layout(
                    template="plotly_dark",
                    height=520,
                    xaxis_rangeslider_visible=False,
                    margin=dict(l=0, r=0, t=30, b=0),
                    legend=dict(orientation="h", y=1.05, x=0),
                )
                st.plotly_chart(_pfig, use_container_width=True)

                st.divider()

                # ── Candle pattern frequency table ────────────────
                st.markdown("#### 📋 Candle Pattern Frequency")
                if _all_candle_pats.empty:
                    st.info("No candle patterns detected in this window.")
                else:
                    _freq = (
                        _all_candle_pats
                        .value_counts()
                        .reset_index()
                    )
                    _freq.columns = ["Pattern", "Count"]
                    _freq["Bias"] = _freq["Pattern"].map(
                        {p["name"]: p["bias"] for p in _CANDLE_PATTERNS}
                    ).fillna("Neutral")
                    _freq["Bias Color"] = _freq["Bias"].map(_bias_color).fillna("#aaa")

                    for _, _frow in _freq.iterrows():
                        _fc = _frow["Bias Color"]
                        st.markdown(
                            f"<div style='display:flex; align-items:center; gap:12px; "
                            f"padding:6px 10px; border-radius:6px; background:{_fc}18; "
                            f"border-left:3px solid {_fc}; margin-bottom:5px;'>"
                            f"<span style='font-weight:bold; color:{_fc}; min-width:180px;'>"
                            f"{_frow['Pattern']}</span>"
                            f"<span style='color:gray; font-size:0.85em; min-width:80px;'>"
                            f"{_frow['Bias']}</span>"
                            f"<span style='font-weight:bold;'>× {int(_frow['Count'])}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                st.divider()

                # ── Recent pattern occurrences table ──────────────
                st.markdown("#### 🕰 Recent Pattern Occurrences")
                _recent = _pdf[_pdf["pattern"].ne("")][["open","high","low","close","pattern"]].tail(20).copy()
                _recent.index.name = "Time"
                _recent = _recent.reset_index()
                _recent.columns = ["Time", "Open", "High", "Low", "Close", "Pattern"]
                _recent["Bias"] = _recent["Pattern"].map(
                    {p["name"]: p["bias"] for p in _CANDLE_PATTERNS}
                ).fillna("Neutral")
                _recent["Time"] = _recent["Time"].astype(str).str[:19]
                _recent = _recent.sort_values("Time", ascending=False)

                if _recent.empty:
                    st.info("No recent candle patterns.")
                else:
                    for _, _rrow in _recent.iterrows():
                        _rbc = _bias_color.get(_rrow["Bias"], "#aaa")
                        st.markdown(
                            f"<div style='display:flex; gap:14px; align-items:center; "
                            f"padding:5px 10px; border-radius:5px; background:{_rbc}14; "
                            f"border-left:3px solid {_rbc}; margin-bottom:4px; font-size:0.85em;'>"
                            f"<span style='color:gray; min-width:150px;'>{_rrow['Time']}</span>"
                            f"<span style='font-weight:bold; color:{_rbc}; min-width:160px;'>"
                            f"{_rrow['Pattern']}</span>"
                            f"<span style='color:gray; min-width:70px;'>{_rrow['Bias']}</span>"
                            f"<span>C: <b>{_rrow['Close']:.5g}</b></span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        elif not _scan_btn:
            st.info("Select a symbol and click **🔍 Scan Patterns** to see live pattern detection results.")

    # ════════════════════════════════════════════════════════════
    # TAB 9 — ABOUT
    # ════════════════════════════════════════════════════════════
    with tab_about:
        st.markdown("""
<h1 style='text-align:center; margin-bottom:4px;'>🤖 Trading Signal Agent</h1>
<p style='text-align:center; color:gray; font-size:14px; margin-top:0;'>AI-powered multi-strategy trading assistant · v2.1</p>
<hr style='margin:16px 0;'>
""", unsafe_allow_html=True)

        # ── Overview ──────────────────────────────────────────────
        st.markdown("""
### What is this?
A **full-stack trading intelligence platform** built in Python that delivers real-time signals,
backtest analytics, and market context — all in a single browser tab.  
Supports **Forex, Crypto, and Indian NSE markets** (indices + stocks).  
Designed for retail traders who want institutional-grade tooling without a Bloomberg terminal.
""")

        st.divider()
        # ── Feature cards in 3 columns ─────────────────────────────
        st.subheader("🔑 Core Features")

        feat_cols = st.columns(3)
        _features = [
            ("📈 Live Signals",
             "Real-time BUY / SELL signals with confidence score (0–100) and reason breakdown.  "
             "Auto-refreshes every **1 second** via Streamlit fragments.  "
             "Chart displays **~1 week** of historical data."),
            ("🧪 Multi-Strategy Backtesting",
             "Five battle-tested strategies: **EMA Pullback**, **S/R Retest**, **VWAP+EMA**, **ORB**, **MA Crossover**.  "
             "Up to **10,000 candles** across all timeframes including 3m and 1d."),
            ("🔮 Next-Day Scenario",
             "Monte Carlo / scenario tree projection based on regime, ATR envelope, and macro bias.  "
             "Shows Bull / Base / Bear paths with probability bands."),
            ("🔍 Multi-Symbol Scanner",
             "Filter by **market** (Forex / Crypto / Indian Indices / Indian Stocks), scan in one click.  "
             "Colour-coded table: Signal · Confidence · Regime · Supertrend · Δ% · Price."),
            ("🕐 Intraday Horizons",
             "Predict over **8 time windows**: 1 min → 5 min → 15 min → 30 min → 1 hour → 4 hours → 8 hours → **1 day**.  "
             "ATR-based stop-loss and take-profit scale with the selected horizon."),
            ("🇮🇳 Indian Markets",
             "Full NSE coverage: **NIFTY50**, NIFTYBANK, NIFTYIT, NIFTYMIDCAP + **20 Nifty 50 stocks** "
             "(RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, SBIN, WIPRO and more)."),
            ("🕯 Chart & Candle Patterns",
             "**Pattern Reference Gallery** with **inline SVG diagrams** for all 18 patterns.  "
             "**7 candle patterns** (1–3 bar) + **11 chart patterns** (multi-bar) with live scan, "
             "annotated chart, frequency table and recent occurrences."),
        ]
        for i, (title, desc) in enumerate(_features):
            feat_cols[i % 3].markdown(
                f"<div style='border:1px solid #444; border-radius:8px; padding:14px; "
                f"margin-bottom:12px; min-height:120px;'>"
                f"<b>{title}</b><br><small style='color:#ccc;'>{desc}</small></div>",
                unsafe_allow_html=True,
            )

        st.divider()
        # ── Indicators ────────────────────────────────────────────
        st.subheader("📐 Indicators & Overlays")
        ind_col1, ind_col2 = st.columns(2)
        with ind_col1:
            st.markdown("""
| Indicator | Purpose |
|---|---|
| **EMA 9 / 21 / 50 / 200** | Trend & crossover signals |
| **RSI 14** | Momentum + divergence |
| **MACD** | Trend momentum histogram |
| **ATR 14** | Volatility sizing |
| **ADX 14** | Trend strength filter |
| **Stochastic RSI** | Overbought / oversold |
| **Ichimoku Cloud** | Full cloud system (5 lines) |
""")
        with ind_col2:
            st.markdown("""
| Indicator | Purpose |
|---|---|
| **Supertrend** | Direction filter + scoring |
| **VWAP (session)** | Intraday fair value anchor |
| **Pivot Points** | Daily S/R levels (PP·S1-S3·R1-R3) |
| **Fibonacci Retracements** | Swing H/L levels |
| **Chart Patterns** | H&S · Inv H&S · Double/Triple Top·Bottom · Triangles · Wedges (11 total) |
| **SMC (OB / FVG / BOS)** | Order Blocks, Fair Value Gaps |
| **Volume Profile (VPVR)** | Price-at-volume distribution |
""")

        st.divider()
        # ── Smart Signal Scoring ────────────────────────────────
        st.subheader("🧠 Smart Signal Scoring Engine")
        st.markdown("""
Every BUY / SELL signal is built from a **weighted multi-factor score**:

| Factor | Max Score | Notes |
|---|---|---|
| RSI momentum | ±10 | Oversold ↑ / overbought ↓ |
| EMA alignment (9/21) | ±12 | Bullish / bearish stack |
| EMA 50 / 200 trend | ±8 | Macro trend bias |
| HTF Regime (weekly) | ±15 | Bull / Bear / Neutral regime |
| ADX strength | +5 | Strong trend bonus |
| Stochastic RSI | ±8 | Confirmed reversal zones |
| Divergence (RSI/MACD) | ±12 | Hidden & regular divergence |
| **Supertrend direction** | ±14 | Strong direction filter |
| **VWAP proximity** | +10 | Price hugging VWAP from correct side |
| **Pivot S1 / R1** | +8 | Near key daily S/R |
| **Chart Pattern** | +15 | Confirmed reversal / continuation |
| **SMC Order Block** | +12 | Price inside institutional OB |
| **SMC FVG** | +8 | Unmitigated Fair Value Gap |
| **SMC BOS** | +10 | Break of Structure confirmation |

**Confidence** = raw score normalised to 0–100%.
""")

        st.divider()
        # ── Risk Management ────────────────────────────────────
        st.subheader("⚠️ Built-in Risk Management")
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("""
- 🔴 **Daily trade limit** — stops trading after N signals (default 5)
- 🔴 **Loss streak circuit-breaker** — halts after consecutive losses
- 🟡 **Session filter** — trade only in London / NY / Asia window
- 🟡 **ATR-based stop loss** — dynamic SL scaled to volatility
""")
        with r2:
            st.markdown("""
- 🟢 **Risk-Reward gating** — minimum R:R threshold per strategy
- 🟢 **Position sizing** — 1% account-risk default per trade
- 🟢 **Backtest profit factor gating** — only deploys strategies above PF 1.2
- 🟢 **Regime selector** — disables counter-trend strategies automatically
""")

        st.divider()
        # ── Tech stack ────────────────────────────────────────
        st.subheader("🛠️ Technology Stack")
        t1, t2, t3, t4 = st.columns(4)
        t1.markdown("**Data**\n\n`yfinance` · `pandas` · SSL-safe polled feed")
        t2.markdown("**Indicators**\n\n`ta` library + custom numpy implementations")
        t3.markdown("**UI**\n\n`Streamlit 1.55` · `Plotly 6` · 1-second fragment loop")
        t4.markdown("**Deploy**\n\n`Docker` · `python 3.12` · `.venv` managed")

        st.divider()
        # ── Changelog ───────────────────────────────────────
        st.subheader("📌 Changelog")
        st.markdown("""
| Version | Changes |
|---|---|
| **v2.1** | 🕯 Chart & Candle Patterns tab with 18-pattern SVG gallery + live scan · 11 chart patterns (added Triple Top/Bottom, Wedges, Symmetrical Triangle) · Backtesting market dropdown · Uniform 72 px signal cards · Default timeframe → 5 m |
| **v2.0** | 🤖 AI integration (Groq, Gemini) · NewsAPI + GNews RSS · Fear & Greed index · FRED macro data · Alpha Vantage earnings · NSE FII/DII flow · Multi-timeframe 5 m/15 m/30 m · Win/Loss auto-resolution in journal · Signal Results UTC+IST table |
| **v1.x** | Core signal engine · 5 backtesting strategies · Multi-symbol scanner · Ichimoku/Fibonacci/SMC overlays · Risk manager · ntfy/Pushover alerts |
""")

        st.divider()
        # ── Footer ────────────────────────────────────────────
        st.markdown(
            "<p style='text-align:center; color:gray; font-size:12px;'>"
            "Trading Signal Agent v2.1 &nbsp;·&nbsp; Built with Python + Streamlit &nbsp;·&nbsp; "
            "<i>For educational purposes only. Not financial advice.</i></p>",
            unsafe_allow_html=True,
        )

    # Auto-refresh is now handled by st.fragment(run_every=1) on the live tab.
