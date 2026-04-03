"""
News-based sentiment scoring for trading symbols.

Sources (in priority / availability order):
  1. NewsAPI.org      — requires free API key (100 req/day)
  2. GNews RSS feeds  — no key required, Indian & global financial news
  3. yfinance news    — no key required, fallback

Applies a keyword-based financial lexicon (no heavy NLP dependencies).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any


# ── Symbol → yfinance ticker mapping ─────────────────────────────────────────
_TICKER_MAP: dict[str, str] = {
    "EUR/USD":  "EURUSD=X",
    "GBP/USD":  "GBPUSD=X",
    "USD/JPY":  "USDJPY=X",
    "AUD/USD":  "AUDUSD=X",
    "USD/CAD":  "USDCAD=X",
    "BTC/USDT": "BTC-USD",
    "ETH/USDT": "ETH-USD",
}

# ── Financial sentiment keyword lexicon ──────────────────────────────────────
_BULL_WORDS: frozenset[str] = frozenset({
    "bullish", "bull", "rise", "rises", "rising", "rally", "rallies", "rallying",
    "gain", "gains", "surge", "surges", "surging", "breakout", "upside",
    "outperform", "buy", "strong", "strength", "recovery", "recovers", "positive",
    "optimistic", "optimism", "high", "highs", "grow", "growth", "hawkish",
    "tighten", "tightening", "jump", "jumped", "soar", "soared", "advance",
    "uptrend", "upward", "boost", "boosted", "accelerate",
})

_BEAR_WORDS: frozenset[str] = frozenset({
    "bearish", "bear", "fall", "falls", "falling", "drop", "drops", "decline",
    "declines", "declining", "crash", "crashes", "plunge", "plunges", "downside",
    "underperform", "sell", "weak", "weakness", "recession", "negative",
    "pessimistic", "pessimism", "low", "lows", "dovish", "cut", "cuts",
    "ease", "easing", "dump", "tumble", "sink", "sank", "downtrend", "downward",
    "contract", "contraction", "slowdown", "plummet",
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def _score_text(text: str) -> float:
    """Score a text string.  +1 per bull word, -1 per bear word, normalised to [-1, 1]."""
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    bull = sum(1 for w in words if w in _BULL_WORDS)
    bear = sum(1 for w in words if w in _BEAR_WORDS)
    total = bull + bear
    if total == 0:
        return 0.0
    return (bull - bear) / total


def _label(score: float) -> str:
    if score >= 0.4:
        return "Very Bullish"
    if score >= 0.1:
        return "Bullish"
    if score <= -0.4:
        return "Very Bearish"
    if score <= -0.1:
        return "Bearish"
    return "Neutral"


def _extract_article(article: Any) -> tuple[str, str, str]:
    """Extract ``(title, publisher, summary)`` from a yfinance news item.

    yfinance versions differ in how they structure the news dict, so we
    handle both the nested ``content`` form and the flat legacy form.
    """
    content = article.get("content", {})
    if isinstance(content, dict) and content:
        title   = str(content.get("title", ""))
        summary = str(content.get("summary", "") or content.get("description", ""))
        prov    = content.get("provider", {})
        publisher = str(prov.get("displayName", "")) if isinstance(prov, dict) else ""
    else:
        title     = str(article.get("title",     ""))
        publisher = str(article.get("publisher", ""))
        summary   = str(article.get("summary",   "") or article.get("description", ""))
    return title, publisher, summary


# ── Public API ────────────────────────────────────────────────────────────────

def get_sentiment(symbol: str, max_articles: int = 15) -> dict:
    """
    Fetch recent news and compute an aggregate sentiment score for *symbol*.

    Returns
    -------
    dict with keys:
        score         : float  – aggregate score in [-1, +1]
        label         : str    – "Very Bullish" … "Very Bearish"
        headlines     : list[dict] – {title, publisher, score, sentiment}
        article_count : int
        error         : str | None
    """
    _empty: dict = {
        "score": 0.0, "label": "Neutral",
        "headlines": [], "article_count": 0, "error": None,
    }

    ticker_sym = _TICKER_MAP.get(symbol, symbol.replace("/", "") + "=X")

    try:
        import yfinance as yf          # lazy import — not in every environment

        tk   = yf.Ticker(ticker_sym)
        news = tk.news or []
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty

    if not news:
        _empty["error"] = f"No news found for {ticker_sym}"
        return _empty

    items:  list[dict]  = []
    scores: list[float] = []

    for article in news[:max_articles]:
        title, publisher, summary = _extract_article(article)
        s = _score_text(f"{title} {summary}")
        scores.append(s)
        items.append({
            "title":     (title[:120] if title else "(no title)"),
            "publisher": publisher,
            "score":     round(s, 2),
            "sentiment": _label(s),
        })

    avg = sum(scores) / len(scores) if scores else 0.0

    return {
        "score":         round(avg, 3),
        "label":         _label(avg),
        "headlines":     items,
        "article_count": len(items),
        "error":         None,
    }


# ── NewsAPI.org source ────────────────────────────────────────────────────────

def _newsapi_sentiment(symbol: str, api_key: str, max_articles: int = 15) -> dict:
    """Fetch headlines from NewsAPI.org and score them."""
    _empty = {"score": 0.0, "label": "Neutral", "headlines": [], "article_count": 0, "error": None, "source": "newsapi"}
    if not api_key:
        _empty["error"] = "No NewsAPI key"
        return _empty
    # Build a plain-language query from the symbol
    query_map = {
        "EUR/USD": "EUR USD forex", "GBP/USD": "GBP USD forex",
        "USD/JPY": "USD JPY forex", "AUD/USD": "AUD USD forex",
        "USD/CAD": "USD CAD forex", "BTC/USDT": "Bitcoin BTC",
        "ETH/USDT": "Ethereum ETH", "NIFTY50": "Nifty 50 India",
        "NIFTYBANK": "Nifty Bank India", "RELIANCE": "Reliance Industries",
        "TCS": "TCS Tata Consultancy", "INFY": "Infosys India",
        "HDFCBANK": "HDFC Bank India", "ICICIBANK": "ICICI Bank",
    }
    query = query_map.get(symbol, symbol.replace("/", " "))
    try:
        import requests
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query, "language": "en", "sortBy": "publishedAt",
                "pageSize": max_articles, "apiKey": api_key,
            },
            timeout=8,
        )
        if resp.status_code != 200:
            _empty["error"] = f"NewsAPI HTTP {resp.status_code}"
            return _empty
        articles = resp.json().get("articles", [])
        items, scores = [], []
        for a in articles:
            title   = str(a.get("title",       "") or "")
            desc    = str(a.get("description", "") or "")
            pub     = str(a.get("source", {}).get("name", "") or "")
            s = _score_text(f"{title} {desc}")
            scores.append(s)
            items.append({"title": title[:120], "publisher": pub, "score": round(s, 2), "sentiment": _label(s)})
        avg = sum(scores) / len(scores) if scores else 0.0
        return {"score": round(avg, 3), "label": _label(avg), "headlines": items,
                "article_count": len(items), "error": None, "source": "newsapi"}
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty


# ── GNews RSS source (no key required) ───────────────────────────────────────

_GNEWS_RSS_MAP: dict[str, str] = {
    "NIFTY50":    "https://news.google.com/rss/search?q=Nifty+50+India&hl=en-IN&gl=IN&ceid=IN:en",
    "NIFTYBANK":  "https://news.google.com/rss/search?q=Nifty+Bank+India&hl=en-IN&gl=IN&ceid=IN:en",
    "NIFTYMIDCAP":"https://news.google.com/rss/search?q=Nifty+Midcap+India&hl=en-IN&gl=IN&ceid=IN:en",
    "NIFTYIT":    "https://news.google.com/rss/search?q=Nifty+IT+India&hl=en-IN&gl=IN&ceid=IN:en",
    "RELIANCE":   "https://news.google.com/rss/search?q=Reliance+Industries+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "TCS":        "https://news.google.com/rss/search?q=TCS+Tata+Consultancy&hl=en-IN&gl=IN&ceid=IN:en",
    "INFY":       "https://news.google.com/rss/search?q=Infosys+NSE&hl=en-IN&gl=IN&ceid=IN:en",
    "HDFCBANK":   "https://news.google.com/rss/search?q=HDFC+Bank&hl=en-IN&gl=IN&ceid=IN:en",
    "ICICIBANK":  "https://news.google.com/rss/search?q=ICICI+Bank&hl=en-IN&gl=IN&ceid=IN:en",
    "SBIN":       "https://news.google.com/rss/search?q=SBI+State+Bank+India&hl=en-IN&gl=IN&ceid=IN:en",
    "BTC/USDT":   "https://news.google.com/rss/search?q=Bitcoin+BTC+price&hl=en&gl=US&ceid=US:en",
    "ETH/USDT":   "https://news.google.com/rss/search?q=Ethereum+ETH+price&hl=en&gl=US&ceid=US:en",
    "EUR/USD":    "https://news.google.com/rss/search?q=EUR+USD+forex&hl=en&gl=US&ceid=US:en",
    "GBP/USD":    "https://news.google.com/rss/search?q=GBP+USD+forex&hl=en&gl=US&ceid=US:en",
}
_GNEWS_DEFAULT = "https://news.google.com/rss/search?q={q}&hl=en&gl=US&ceid=US:en"


def _gnews_rss_sentiment(symbol: str, max_articles: int = 15) -> dict:
    """Fetch Google News RSS for the symbol and score headlines. No key needed."""
    _empty = {"score": 0.0, "label": "Neutral", "headlines": [], "article_count": 0, "error": None, "source": "gnews_rss"}
    url = _GNEWS_RSS_MAP.get(symbol)
    if not url:
        q = symbol.replace("/", "+").replace(" ", "+")
        url = _GNEWS_DEFAULT.format(q=q)
    try:
        import requests
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            _empty["error"] = f"GNews RSS HTTP {resp.status_code}"
            return _empty
        root = ET.fromstring(resp.content)
        items_xml = root.findall(".//item")[:max_articles]
        items, scores = [], []
        for item in items_xml:
            title = (item.findtext("title") or "").strip()
            source_el = item.find("source")
            pub = source_el.text if source_el is not None else ""
            s = _score_text(title)
            scores.append(s)
            items.append({"title": title[:120], "publisher": pub or "Google News",
                          "score": round(s, 2), "sentiment": _label(s)})
        avg = sum(scores) / len(scores) if scores else 0.0
        return {"score": round(avg, 3), "label": _label(avg), "headlines": items,
                "article_count": len(items), "error": None, "source": "gnews_rss"}
    except Exception as exc:
        _empty["error"] = str(exc)
        return _empty


# ── Unified enriched sentiment ────────────────────────────────────────────────

def get_enriched_sentiment(symbol: str, newsapi_key: str = "", max_articles: int = 15) -> dict:
    """
    Multi-source sentiment. Priority: NewsAPI → GNews RSS → yfinance.

    Returns the same structure as ``get_sentiment`` but with an extra
    ``source`` key indicating which data provider was used, and a
    ``all_sources`` list with results from every provider that returned data.
    """
    all_sources = []
    primary = None

    # 1. NewsAPI (if key provided)
    if newsapi_key:
        r = _newsapi_sentiment(symbol, newsapi_key, max_articles)
        if r["article_count"] > 0:
            all_sources.append(r)
            if primary is None:
                primary = r

    # 2. GNews RSS (always free)
    r2 = _gnews_rss_sentiment(symbol, max_articles)
    if r2["article_count"] > 0:
        all_sources.append(r2)
        if primary is None:
            primary = r2

    # 3. yfinance fallback
    r3 = get_sentiment(symbol, max_articles)
    if r3["article_count"] > 0:
        all_sources.append(r3)
        if primary is None:
            primary = r3

    if primary is None:
        return {"score": 0.0, "label": "Neutral", "headlines": [],
                "article_count": 0, "error": "No news sources returned data",
                "source": "none", "all_sources": []}

    # Weighted average across all sources that returned data
    total_articles = sum(s["article_count"] for s in all_sources)
    if total_articles > 0:
        weighted_score = sum(s["score"] * s["article_count"] for s in all_sources) / total_articles
    else:
        weighted_score = primary["score"]

    # Merge all headlines, deduplicate by title prefix
    seen, merged_headlines = set(), []
    for src in all_sources:
        for h in src.get("headlines", []):
            key = h["title"][:60].lower()
            if key not in seen:
                seen.add(key)
                h["source"] = src.get("source", "")
                merged_headlines.append(h)

    return {
        "score":         round(weighted_score, 3),
        "label":         _label(weighted_score),
        "headlines":     merged_headlines[:max_articles * 2],
        "article_count": len(merged_headlines),
        "error":         None,
        "source":        " + ".join(s.get("source", "") for s in all_sources),
        "all_sources":   all_sources,
    }

