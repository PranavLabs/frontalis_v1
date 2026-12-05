"""Zero-VRAM Tier-1 Fast Search & Tier-2 Multi-Article Deep Research on CPU."""

from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urlparse

import numpy as np
import requests
import wikipedia
import yfinance as yf
from ddgs import DDGS
from fastembed import TextEmbedding

from config import CACHE_ROOT

HTTP_TIMEOUT = 7
MAX_RERANKED_CHARS = 3400
ROUTER_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
USER_AGENT = "CartridgeLLM/1.0 (https://localhost)"

wikipedia.set_user_agent(USER_AGENT)

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
WEATHER_RE = re.compile(
    r"\b(weather|temperature|forecast|rain|raining|humidity|wind|climate)\b",
    re.IGNORECASE,
)
NEWS_RE = re.compile(
    r"\b(news|recent|latest|today|yesterday|headline|headlines|breaking|blast|incident|layoffs|investment|update|current\s+events)\b",
    re.IGNORECASE,
)
FORCE_DEEP_RE = re.compile(
    r"\b(full\s+details|latest\s+news|with\s+sources|sources|read\s+https?://)\b",
    re.IGNORECASE,
)
FINANCE_RE = re.compile(
    r"(\$\b[A-Z]{1,6}\b|\b(stock|share\s+price|shares|ticker|market\s+cap|crypto|bitcoin|btc|eth|ethereum|solana|sol|dogecoin|doge|spot\s+price)\b)",
    re.IGNORECASE,
)
FOLLOWUP_URL_RE = re.compile(
    r"\b(those\s+links?|these\s+links?|above\s+links?|the\s+links?|those\s+urls?|these\s+urls?|"
    r"those\s+articles?|these\s+articles?|that\s+article|this\s+article|"
    r"(?:first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:link|article|source|url))\b",
    re.IGNORECASE,
)
PRONOUN_REF_RE = re.compile(
    r"\b(it|its|they|them|their|those|these|that|both|the\s+two|two\s+cities|try\s+again|more\s+details|what\s+about|how\s+about)\b",
    re.IGNORECASE,
)

CRYPTO_TICKERS: Dict[str, str] = {
    "bitcoin": "BTC-USD",
    "btc": "BTC-USD",
    "ethereum": "ETH-USD",
    "eth": "ETH-USD",
    "solana": "SOL-USD",
    "sol": "SOL-USD",
    "dogecoin": "DOGE-USD",
    "doge": "DOGE-USD",
    "xrp": "XRP-USD",
    "ripple": "XRP-USD",
    "cardano": "ADA-USD",
    "ada": "ADA-USD",
    "bnb": "BNB-USD",
}

STOCK_TICKERS: Dict[str, str] = {
    "apple": "AAPL",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "amd": "AMD",
}

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "in", "on", "at",
    "to", "for", "of", "with", "by", "from", "about", "as", "into", "through", "between",
    "and", "or", "but", "if", "what", "whats", "what's", "which", "who", "whom", "where",
    "when", "why", "how", "tell", "me", "give", "find", "check", "recent", "latest", "current",
    "today", "now", "please", "can", "you", "do", "does", "did", "real", "facts", "full", "details",
}

_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER: Optional[TextEmbedding] = None


@dataclass(frozen=True)
class SourceCandidate:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class FetchedArticle:
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class Tier1Result:
    context: str
    candidates: List[SourceCandidate]
    is_live_news: bool
    force_deep: bool
    direct_sufficient: bool
    articles_count: int
    raw_chars: int
    fetch_ms: float


@dataclass(frozen=True)
class Tier2Result:
    context: str
    articles_read: int
    raw_chars: int
    used_chars: int
    fetch_ms: float


def _get_embedder() -> TextEmbedding:
    """Lazy-load all-MiniLM-L6-v2 on CPU once (~25 MB RAM, 0 MB VRAM)."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    with _EMBEDDER_LOCK:
        if _EMBEDDER is None:
            cache_dir = CACHE_ROOT / "fastembed"
            cache_dir.mkdir(parents=True, exist_ok=True)
            emb = TextEmbedding(
                model_name=ROUTER_EMBED_MODEL,
                cache_dir=str(cache_dir),
                providers=["CPUExecutionProvider"],
                cuda=False,
            )
            _ = list(emb.embed(["warmup"]))
            _EMBEDDER = emb
    return _EMBEDDER


def extract_urls_from_text(text: str) -> List[str]:
    urls: List[str] = []
    seen = set()
    for match in URL_RE.findall(text or ""):
        clean = match.rstrip(".,;:!?\"'<>)]}")
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)
    return urls


def extract_urls_from_last_assistant(history: List[Dict[str, str]]) -> List[str]:
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            urls = extract_urls_from_text(msg.get("content", ""))
            if urls:
                return urls
            break
    return []


def is_followup_url_request(prompt: str) -> bool:
    return bool(FOLLOWUP_URL_RE.search(prompt or ""))


def select_followup_urls(prompt: str, urls: List[str]) -> List[str]:
    if not urls:
        return []
    low = prompt.lower()
    ordinal_map = [
        (("first", "1st"), 0),
        (("second", "2nd"), 1),
        (("third", "3rd"), 2),
        (("fourth", "4th"), 3),
    ]
    for keys, idx in ordinal_map:
        if any(re.search(rf"\b{k}\b", low) for k in keys) and idx < len(urls):
            return [urls[idx]]
    return urls[:4]


def needs_query_rewrite(prompt: str, history: List[Dict[str, str]]) -> bool:
    if not history:
        return False
    if extract_urls_from_text(prompt):
        return False
    if PRONOUN_REF_RE.search(prompt):
        return True
    words = prompt.strip().split()
    return len(words) <= 3


def should_skip_search(
    prompt: str,
    routed_domain: str,
    history: List[Dict[str, str]],
) -> bool:
    """Skip retrieval ONLY for 100% self-contained math, code, translation/re-explanation, or /raw."""
    if extract_urls_from_text(prompt) or is_followup_url_request(prompt):
        return False
    if WEATHER_RE.search(prompt) or FINANCE_RE.search(prompt) or NEWS_RE.search(prompt):
        return False
    if routed_domain in ("raw", "math", "code", "reasoning"):
        return True
    if routed_domain == "hinglish" and history:
        if re.search(
            r"\b(is|isko|this|that|above|samjha|translate|explain|logic|meaning)\b",
            prompt,
            re.IGNORECASE,
        ):
            return True
    return False


def _extract_locations(query: str) -> List[str]:
    """Extract one or more location strings from weather/comparison queries."""
    cleaned = re.sub(
        r"\b(what|whats|what's|is|the|current|live|today|now|right\s+now|weather|temperature|forecast|"
        r"compare|its|humidity|wind|in|for|at|with|versus|vs)\b",
        "|",
        query,
        flags=re.IGNORECASE,
    )
    parts = [
        p.strip(" ,.?!-|")
        for p in re.split(r"\||\band\b", cleaned, flags=re.IGNORECASE)
        if len(p.strip(" ,.?!-|")) >= 3
    ]
    deduped: List[str] = []
    seen = set()
    for p in parts:
        k = p.lower()
        if k not in seen:
            seen.add(k)
            deduped.append(p)
    return deduped[:3] if deduped else ["Berlin"]


def _fetch_single_weather(location: str) -> Optional[FetchedArticle]:
    candidates = [location]
    if "," in location:
        candidates.append(location.split(",")[0].strip())

    place = None
    for cand in candidates:
        try:
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": cand, "count": 5, "language": "en", "format": "json"},
                timeout=HTTP_TIMEOUT,
            ).json()
            results = geo.get("results") or []
            if results:
                results.sort(key=lambda r: r.get("population") or 0, reverse=True)
                place = results[0]
                break
        except Exception:
            continue

    if not place:
        return None

    lat = place["latitude"]
    lon = place["longitude"]
    city = place.get("name", location)
    admin1 = place.get("admin1", "")
    country = place.get("country", "")
    label = ", ".join(part for part in (city, admin1, country) if part)

    try:
        wx = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": 1,
            },
            timeout=HTTP_TIMEOUT,
        ).json()
        cur = wx.get("current", {})
        daily = wx.get("daily", {})
        wcode = cur.get("weather_code")
        condition = WMO_CODES.get(wcode, f"WMO code {wcode}")
        t_max = (daily.get("temperature_2m_max") or ["?"])[0]
        t_min = (daily.get("temperature_2m_min") or ["?"])[0]
        body = (
            f"Location: {label} ({lat:.2f}°N, {lon:.2f}°E, pop {place.get('population', 'N/A')})\n"
            f"Observed at: {cur.get('time', 'now')} ({wx.get('timezone', 'local')})\n"
            f"Condition: {condition}\n"
            f"Current Temperature: {cur.get('temperature_2m')} °C (feels like {cur.get('apparent_temperature')} °C)\n"
            f"Today Range: {t_min} °C to {t_max} °C\n"
            f"Humidity: {cur.get('relative_humidity_2m')}%\n"
            f"Wind Speed: {cur.get('wind_speed_10m')} km/h"
        )
        return FetchedArticle(
            title=f"Open-Meteo Live Weather — {label}",
            url="https://open-meteo.com/",
            text=body,
        )
    except Exception:
        return None


def _detect_ticker(query: str) -> Optional[str]:
    low = query.lower()
    for word, sym in CRYPTO_TICKERS.items():
        if re.search(rf"\b{re.escape(word)}\b", low):
            return sym

    dollar = re.search(r"\$([A-Za-z]{1,6}(?:-[A-Za-z]{2,4})?)\b", query)
    if dollar:
        cand = dollar.group(1).upper()
        return CRYPTO_TICKERS.get(cand.lower(), cand)

    explicit = re.search(r"\b([A-Z]{2,5}(?:-[A-Z]{2,4}|\.[A-Z]{2})?)\b", query)
    if explicit:
        tok = explicit.group(1)
        if tok.lower() in CRYPTO_TICKERS:
            return CRYPTO_TICKERS[tok.lower()]
        if tok not in {"USD", "EUR", "INR", "AI", "API", "GDP", "IPO", "CEO", "ETF", "TU"}:
            return tok

    for word, sym in STOCK_TICKERS.items():
        if re.search(rf"\b{re.escape(word)}\b", low):
            return sym
    return None


def _fetch_finance(query: str) -> Optional[FetchedArticle]:
    sym = _detect_ticker(query)
    if not sym:
        return None
    try:
        ticker = yf.Ticker(sym)
        hist = ticker.history(period="5d")
        if hist.empty:
            return None
        last_close = float(hist["Close"].iloc[-1])
        prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else last_close
        pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0
        currency = "USD"
        try:
            currency = ticker.fast_info.get("currency", "USD") or "USD"
        except Exception:
            pass
        body = (
            f"Ticker: {sym}\n"
            f"Latest Spot/Close Price: {last_close:,.2f} {currency} ({pct:+.2f}% vs previous close {prev_close:,.2f})\n"
            f"Timestamp: {str(hist.index[-1])[:19]}"
        )
        return FetchedArticle(
            title=f"Yahoo Finance Live Quote — {sym}",
            url=f"https://finance.yahoo.com/quote/{sym}",
            text=body,
        )
    except Exception:
        return None


def _clean_discovery_query(query: str) -> str:
    q = query.strip()
    q = re.sub(
        r"^(?:what(?:'s|s|\s+is|\s+are)?|tell\s+me|check|find|search(?:\s+for)?|give\s+me)\s+"
        r"(?:the\s+)?(?:(?:real\s+)?facts\s+about|(?:recent|latest|current)\s+news\s+(?:about|on)|about|for)?\s*",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"^(?:a|an|the)\s+", "", q, flags=re.IGNORECASE)
    return q.strip(" ?!.") or query.strip()


def _resolve_redirect_url(url: str) -> str:
    if "news.google.com/rss" not in url:
        return url
    try:
        resp = requests.head(url, allow_redirects=True, timeout=3, headers={"User-Agent": USER_AGENT})
        if resp.url and "news.google.com" not in resp.url:
            return resp.url
    except Exception:
        pass
    return url


def discover_sources(query: str, max_sources: int = 6) -> List[SourceCandidate]:
    """Tier-1 multi-source discovery via DDGS().text + DDGS().news (+ RSS fallback)."""
    search_q = _clean_discovery_query(query)
    is_news = bool(NEWS_RE.search(query))
    candidates: List[SourceCandidate] = []
    seen_urls = set()

    def _add(title: str, url: str, snippet: str) -> None:
        if not url or not url.startswith("http"):
            return
        norm = url.split("#")[0].rstrip("/")
        if norm in seen_urls:
            return
        seen_urls.add(norm)
        candidates.append(
            SourceCandidate(
                title=(title or url).strip(),
                url=url.strip(),
                snippet=(snippet or "").strip(),
            )
        )

    ddgs = DDGS()
    if is_news:
        try:
            for item in ddgs.news(search_q, timelimit="w", max_results=4):
                _add(
                    item.get("title", ""),
                    item.get("url", item.get("href", "")),
                    item.get("body", ""),
                )
        except Exception:
            pass

    try:
        for item in ddgs.text(search_q, max_results=5):
            _add(
                item.get("title", ""),
                item.get("href", item.get("url", "")),
                item.get("body", ""),
            )
    except Exception:
        pass

    if is_news and len(candidates) < 2:
        try:
            rss_url = f"https://news.google.com/rss/search?q={quote_plus(search_q)}&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(rss_url, headers={"User-Agent": USER_AGENT}, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            for item in root.findall("./channel/item")[:4]:
                link = _resolve_redirect_url((item.findtext("link") or "").strip())
                _add(
                    (item.findtext("title") or "").strip(),
                    link,
                    (item.findtext("pubDate") or "").strip(),
                )
        except Exception:
            pass

    direct = [c for c in candidates if "news.google.com/rss" not in c.url]
    pool = direct if direct else candidates
    return pool[:max_sources]


def run_tier1_search(
    query: str,
    explicit_urls: Optional[List[str]] = None,
) -> Tier1Result:
    """Execute Tier-1 Fast Search (~0.5-1.5 s on CPU) and collect snippets + URLs."""
    t0 = time.perf_counter()
    urls = list(explicit_urls or []) or extract_urls_from_text(query)
    if urls:
        cands = [SourceCandidate(title=u, url=u) for u in urls[:4]]
        return Tier1Result(
            context="",
            candidates=cands,
            is_live_news=False,
            force_deep=True,
            direct_sufficient=False,
            articles_count=0,
            raw_chars=0,
            fetch_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if WEATHER_RE.search(query):
        locs = _extract_locations(query)
        wx_articles = [art for loc in locs if (art := _fetch_single_weather(loc)) is not None]
        if wx_articles:
            blocks = [
                f"[Source {i}: {a.title} | {a.url}]\n{a.text}"
                for i, a in enumerate(wx_articles, 1)
            ]
            ctx = "\n\n".join(blocks)
            raw_len = sum(len(a.text) for a in wx_articles)
            return Tier1Result(
                context=ctx,
                candidates=[],
                is_live_news=False,
                force_deep=False,
                direct_sufficient=True,
                articles_count=len(wx_articles),
                raw_chars=raw_len,
                fetch_ms=(time.perf_counter() - t0) * 1000.0,
            )

    if FINANCE_RE.search(query):
        fin = _fetch_finance(query)
        if fin is not None:
            ctx = f"[Source 1: {fin.title} | {fin.url}]\n{fin.text}"
            return Tier1Result(
                context=ctx,
                candidates=[],
                is_live_news=False,
                force_deep=False,
                direct_sufficient=True,
                articles_count=1,
                raw_chars=len(fin.text),
                fetch_ms=(time.perf_counter() - t0) * 1000.0,
            )

    is_live_news = bool(NEWS_RE.search(query))
    candidates = discover_sources(query, max_sources=6)
    snippet_blocks: List[str] = []
    raw_chars = 0
    for idx, c in enumerate(candidates, 1):
        line = f"[Source {idx}: {c.title} | {c.url}]\n{c.snippet or c.title}"
        snippet_blocks.append(line)
        raw_chars += len(c.snippet or c.title)

    ctx = "\n\n".join(snippet_blocks)[:MAX_RERANKED_CHARS]
    force_deep = bool(FORCE_DEEP_RE.search(query))
    return Tier1Result(
        context=ctx,
        candidates=candidates,
        is_live_news=is_live_news,
        force_deep=force_deep,
        direct_sufficient=False,
        articles_count=len(candidates),
        raw_chars=raw_chars,
        fetch_ms=(time.perf_counter() - t0) * 1000.0,
    )


def fetch_url_markdown(url: str, no_cache: bool = False) -> str:
    """Primary article extractor using r.jina.ai with boilerplate-removal headers."""
    headers = {
        "User-Agent": USER_AGENT,
        "X-Respond-With": "markdown",
        "X-Remove-Selector": "nav, footer, header, aside, .sidebar, .ads, .cookie-banner, script, style",
        "X-Retain-Images": "none",
        "X-Timeout": "6",
    }
    if no_cache:
        headers["X-No-Cache"] = "true"

    resp = requests.get(f"https://r.jina.ai/{url}", headers=headers, timeout=HTTP_TIMEOUT + 2)
    resp.raise_for_status()
    text = resp.text.strip()
    if "Markdown Content:" in text[:600]:
        text = text.split("Markdown Content:", 1)[1].strip()
    return text


def _fetch_single_source(cand: SourceCandidate, is_live_news: bool) -> Optional[FetchedArticle]:
    """Fetch one URL via Jina Reader, falling back to Wikipedia or DDGS().extract()."""
    text = ""
    try:
        text = fetch_url_markdown(cand.url, no_cache=is_live_news)
    except Exception:
        text = ""

    if len(text) < 200:
        if "wikipedia.org/wiki/" in cand.url:
            try:
                page_title = urlparse(cand.url).path.split("/wiki/", 1)[1].replace("_", " ")
                page = wikipedia.page(page_title, auto_suggest=False, preload=False)
                text = page.content[:8000] or page.summary
            except Exception:
                pass
        if len(text) < 200:
            try:
                ex = DDGS().extract(cand.url)
                extracted = (ex.get("content") or "") if isinstance(ex, dict) else ""
                if isinstance(extracted, bytes):
                    extracted = extracted.decode("utf-8", errors="replace")
                if len(extracted.strip()) > len(text):
                    text = extracted.strip()
            except Exception:
                pass

    if len(text) < 100 and cand.snippet:
        text = cand.snippet

    if not text.strip():
        return None
    return FetchedArticle(title=cand.title, url=cand.url, text=text)


def fetch_articles_parallel(
    sources: List[SourceCandidate],
    is_live_news: bool = False,
    max_articles: int = 4,
) -> List[FetchedArticle]:
    """Fetch up to max_articles URLs concurrently on CPU."""
    targets = sources[:max_articles]
    if not targets:
        return []

    articles: List[FetchedArticle] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_fetch_single_source, cand, is_live_news): idx
            for idx, cand in enumerate(targets)
        }
        ordered: Dict[int, FetchedArticle] = {}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                art = fut.result()
                if art is not None:
                    ordered[idx] = art
            except Exception:
                continue
        for idx in sorted(ordered):
            articles.append(ordered[idx])
    return articles


def _clean_article_chunks(article: FetchedArticle) -> List[str]:
    raw = re.sub(r"\r\n?", "\n", article.text)
    raw = re.sub(r"!\[[^\]]*\]\([^\)]*\)", "", raw)
    blocks = re.split(r"\n{2,}", raw)

    clean_blocks: List[str] = []
    boilerplate_re = re.compile(
        r"(cookie|privacy policy|terms of service|subscribe|sign in|log in|advertisement|all rights reserved|accept all|skip to content)",
        re.IGNORECASE,
    )

    for blk in blocks:
        line = " ".join(blk.split()).strip()
        if len(line) < 60:
            continue
        link_chars = sum(len(m.group(0)) for m in re.finditer(r"\[[^\]]*\]\([^\)]*\)", line))
        if link_chars > 0.55 * len(line):
            continue
        if boilerplate_re.search(line) and len(line) < 220:
            continue

        if len(line) <= 460:
            clean_blocks.append(line)
        else:
            start = 0
            while start < len(line):
                end = min(len(line), start + 420)
                if end < len(line):
                    dot = line.rfind(". ", start + 220, end)
                    if dot != -1:
                        end = dot + 1
                    else:
                        sp = line.rfind(" ", start + 250, end)
                        if sp != -1:
                            end = sp
                piece = line[start:end].strip()
                if len(piece) >= 60:
                    clean_blocks.append(piece)
                if end <= start:
                    break
                start = end
    return clean_blocks


def _keyword_overlap_score(query: str, chunk: str) -> float:
    q_tokens = [re.sub(r"[^\w.-]+", "", tok) for tok in query.split()]
    q_terms = [t for t in q_tokens if t and t.lower() not in STOPWORDS and len(t) >= 2]
    if not q_terms:
        return 0.0

    chunk_low = chunk.lower()
    matched_weight = 0.0
    total_weight = 0.0
    for term in q_terms:
        is_special = bool(re.search(r"\d", term) or (term[0].isupper() and len(term) > 2))
        w = 1.5 if is_special else 1.0
        total_weight += w
        if term.lower() in chunk_low:
            matched_weight += w

    ratio = matched_weight / total_weight if total_weight > 0 else 0.0
    if re.search(r"(\b\d{4}\b|\d+%|\$\d+|₹\d+|\b\d+(?:\.\d+)?\s*(?:km|miles|m|hours?|hrs?|min|°C)\b)", chunk):
        ratio = min(1.0, ratio + 0.12)
    return ratio


def rerank_passages(
    query: str,
    articles: List[FetchedArticle],
    max_chars: int = MAX_RERANKED_CHARS,
) -> str:
    """Hybrid CPU semantic + keyword reranking across multi-article chunks."""
    chunks_meta: List[Tuple[int, FetchedArticle, str]] = []
    for art_idx, art in enumerate(articles):
        for chunk in _clean_article_chunks(art):
            chunks_meta.append((art_idx, art, chunk))

    if not chunks_meta:
        fallback_parts = []
        for idx, art in enumerate(articles, 1):
            snippet = " ".join(art.text.split())[:700]
            fallback_parts.append(f"[Source {idx}: {art.title} | {art.url}]\n{snippet}")
        return "\n\n".join(fallback_parts)[:max_chars]

    embedder = _get_embedder()
    texts_to_embed = [query] + [item[2] for item in chunks_meta]
    vecs = np.asarray(list(embedder.embed(texts_to_embed)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    vecs = vecs / norms

    q_vec = vecs[0]
    chunk_vecs = vecs[1:]
    cos_sims = chunk_vecs @ q_vec

    scored: List[Tuple[float, int, FetchedArticle, str]] = []
    for i, (art_idx, art, chunk) in enumerate(chunks_meta):
        kw = _keyword_overlap_score(query, chunk)
        hybrid = 0.7 * float(cos_sims[i]) + 0.3 * kw
        scored.append((hybrid, art_idx, art, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: List[Tuple[float, int, FetchedArticle, str]] = []
    used_indices = set()
    seen_articles = set()

    for idx_s, item in enumerate(scored):
        if item[1] not in seen_articles:
            selected.append(item)
            used_indices.add(idx_s)
            seen_articles.add(item[1])
            if len(seen_articles) >= 4:
                break

    for idx_s, item in enumerate(scored):
        if idx_s in used_indices:
            continue
        if len(selected) >= 8:
            break
        selected.append(item)
        used_indices.add(idx_s)

    grouped: Dict[int, List[str]] = {}
    art_map: Dict[int, FetchedArticle] = {}
    char_count = 0

    for _, art_idx, art, chunk in selected:
        header = f"[Source {len(grouped) + 1}: {art.title} | {art.url}]\n" if art_idx not in grouped else ""
        addition = len(header) + len(chunk) + 2
        if char_count + addition > max_chars:
            if char_count == 0:
                grouped.setdefault(art_idx, []).append(chunk[: max_chars - len(header) - 4])
                art_map[art_idx] = art
            break
        grouped.setdefault(art_idx, []).append(chunk)
        art_map[art_idx] = art
        char_count += addition

    formatted_sections: List[str] = []
    for source_num, art_idx in enumerate(grouped, 1):
        art = art_map[art_idx]
        body = "\n".join(grouped[art_idx])
        formatted_sections.append(f"[Source {source_num}: {art.title} | {art.url}]\n{body}")

    return "\n\n".join(formatted_sections)


def run_tier2_deep_research(
    query: str,
    candidates: List[SourceCandidate],
    is_live_news: bool = False,
) -> Tier2Result:
    """Tier-2: parallel multi-article Jina/DDGS fetch + MiniLM hybrid passage reranking."""
    t0 = time.perf_counter()
    articles = fetch_articles_parallel(candidates, is_live_news=is_live_news, max_articles=4)
    if not articles:
        return Tier2Result(
            context="",
            articles_read=0,
            raw_chars=0,
            used_chars=0,
            fetch_ms=(time.perf_counter() - t0) * 1000.0,
        )

    raw_chars = sum(len(a.text) for a in articles)
    context = rerank_passages(query, articles, max_chars=MAX_RERANKED_CHARS)
    return Tier2Result(
        context=context,
        articles_read=len(articles),
        raw_chars=raw_chars,
        used_chars=len(context),
        fetch_ms=(time.perf_counter() - t0) * 1000.0,
    )
