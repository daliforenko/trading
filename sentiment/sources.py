"""Data sources. All are public and key-less.

- Yahoo Finance RSS + Google News RSS: per-ticker headlines
- CNBC / MarketWatch / Yahoo (S&P 500) RSS: market-wide headlines
- ApeWisdom: Reddit mention counts per ticker (WSB, r/stocks, r/investing, ...)
- Yahoo chart endpoint: last price (context only, never used in the signal)
"""

import asyncio
import html
import ipaddress
import socket
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote, urljoin, urlsplit

import httpx
import trafilatura
from defusedxml import ElementTree as ET

USER_AGENT = "sentiment-dashboard/0.1 (personal research tool)"

MARKET_FEEDS = {
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Yahoo Finance": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US",
}

# What the analyst reads: technology, infrastructure, security, policy and crypto.
TECH_FEEDS = {
    "Techmeme": "https://www.techmeme.com/feed.xml",
    "Ars Technica": "https://feeds.arstechnica.com/arstechnica/index",
    "The Register": "https://www.theregister.com/headlines.atom",
    "The Verge": "https://www.theverge.com/rss/index.xml",
    "TechCrunch": "https://techcrunch.com/feed/",
    "CNBC Tech": "https://www.cnbc.com/id/19854910/device/rss/rss.html",
    "The Next Platform": "https://www.nextplatform.com/feed/",
    "ServeTheHome": "https://www.servethehome.com/feed/",
    "DataCenterDynamics": "https://www.datacenterdynamics.com/en/rss/",
    "EE Times": "https://www.eetimes.com/feed/",
    "SemiAnalysis": "https://www.semianalysis.com/feed",
    "BleepingComputer": "https://www.bleepingcomputer.com/feed/",
    "Krebs on Security": "https://krebsonsecurity.com/feed/",
    "The Hacker News": "https://feeds.feedburner.com/TheHackersNews",
    "Schneier on Security": "https://www.schneier.com/feed/atom/",
    "CISA advisories": "https://www.cisa.gov/cybersecurity-advisories/all.xml",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
    "SEC": "https://www.sec.gov/news/pressreleases.rss",
}

_TAG = re.compile(r"<[^>]+>")
_ATOM = "{http://www.w3.org/2005/Atom}"


def _clean(text: str | None) -> str:
    return html.unescape(_TAG.sub(" ", text or "")).strip()


def _when(text: str | None) -> int:
    """RSS dates are RFC 822, Atom dates are ISO 8601."""
    text = (text or "").strip()
    try:
        return int(parsedate_to_datetime(text).timestamp())
    except (TypeError, ValueError):
        pass
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return int(time.time())


def _parse_rss(xml: bytes, default_source: str) -> list[dict]:
    """Parse an RSS 2.0 or Atom feed into article dicts."""
    root = ET.fromstring(xml)
    items = []
    for item in root.iter("item"):
        title = _clean(item.findtext("title"))
        if not title:
            continue
        source = _clean(item.findtext("source")) or default_source
        # Google News appends " - Publisher" to every title.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        link = (item.findtext("link") or "").strip()
        items.append(
            {
                "title": title,
                "summary": _clean(item.findtext("description"))[:400],
                "url": link if link.startswith(("http://", "https://")) else "",
                "source": source,
                "published": _when(item.findtext("pubDate")),
            }
        )
    for entry in root.iter(f"{_ATOM}entry"):
        title = _clean(entry.findtext(f"{_ATOM}title"))
        if not title:
            continue
        links = entry.findall(f"{_ATOM}link")
        link = next((l.get("href", "") for l in links if l.get("rel", "alternate") == "alternate"), "")
        items.append(
            {
                "title": title,
                "summary": _clean(entry.findtext(f"{_ATOM}summary") or entry.findtext(f"{_ATOM}content"))[:400],
                "url": link if link.startswith(("http://", "https://")) else "",
                "source": default_source,
                "published": _when(entry.findtext(f"{_ATOM}published") or entry.findtext(f"{_ATOM}updated")),
            }
        )
    return items


async def _rss(client: httpx.AsyncClient, url: str, source: str) -> list[dict]:
    r = await client.get(url)
    r.raise_for_status()
    return _parse_rss(r.content, source)


async def ticker_news(client: httpx.AsyncClient, ticker: str) -> list[dict]:
    sym = quote(ticker)
    yahoo = await _rss(
        client,
        f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US",
        "Yahoo Finance",
    )
    try:
        google = await _rss(
            client,
            f"https://news.google.com/rss/search?q=%22{sym}%22+stock+when:3d&hl=en-US&gl=US&ceid=US:en",
            "Google News",
        )
    except httpx.HTTPError:
        google = []  # Google rate-limits bursts (429); Yahoo alone is enough for this round
    for a in google:
        a["summary"] = ""  # Google's description is just the title wrapped in HTML
    return yahoo + google


async def market_news(client: httpx.AsyncClient) -> list[dict]:
    out, failures = [], []
    for name, url in MARKET_FEEDS.items():
        try:
            out += await _rss(client, url, name)
        except Exception as e:  # one dead feed shouldn't drop the others
            failures.append(f"{name}: {e!r}")
    if not out:
        raise RuntimeError("; ".join(failures))
    return out


async def _hacker_news(client: httpx.AsyncClient) -> list[dict]:
    r = await client.get("https://hn.algolia.com/api/v1/search", params={"tags": "front_page", "hitsPerPage": 40})
    r.raise_for_status()
    return [
        {
            "title": h["title"],
            "summary": "",
            "url": h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}",
            "source": "Hacker News",
            "published": int(h.get("created_at_i") or time.time()),
        }
        for h in r.json().get("hits", [])
        if h.get("title")
    ]


async def tech_news(client: httpx.AsyncClient, max_age_days: int = 7, per_feed: int = 40) -> tuple[list[dict], list[str]]:
    """All tech feeds, newest `per_feed` items each. Returns (articles, names of feeds that failed)."""
    names = [*TECH_FEEDS, "Hacker News"]
    results = await asyncio.gather(
        *[_rss(client, url, name) for name, url in TECH_FEEDS.items()], _hacker_news(client), return_exceptions=True
    )
    cutoff = time.time() - max_age_days * 86400
    out, failed = [], []
    for name, res in zip(names, results):
        if isinstance(res, Exception):
            failed.append(name)
            continue
        fresh = sorted((a for a in res if a["published"] >= cutoff), key=lambda a: -a["published"])
        out += fresh[:per_feed]
    return out, failed


async def reddit_trending(client: httpx.AsyncClient, pages: int = 2) -> dict[str, dict]:
    """Ticker -> Reddit mention stats for the last 24h, via ApeWisdom."""
    out = {}
    for page in range(1, pages + 1):
        r = await client.get(f"https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}")
        r.raise_for_status()
        for row in r.json().get("results", []):
            out[row["ticker"]] = {
                "ticker": row["ticker"],
                "name": html.unescape(row.get("name") or ""),
                "rank": int(row.get("rank") or 0),
                "mentions": int(row.get("mentions") or 0),
                "upvotes": int(row.get("upvotes") or 0),
                "mentions_24h_ago": int(row.get("mentions_24h_ago") or 0),
                "rank_24h_ago": int(row.get("rank_24h_ago") or 0),
            }
    return out


async def quote_price(client: httpx.AsyncClient, ticker: str) -> dict:
    r = await client.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}",
        params={"range": "5d", "interval": "1d"},
    )
    r.raise_for_status()
    result = r.json()["chart"]["result"][0]
    meta = result["meta"]
    price = meta.get("regularMarketPrice")
    closes = [c for c in result["indicators"]["quote"][0].get("close") or [] if c is not None]
    prev = closes[-2] if len(closes) >= 2 else meta.get("chartPreviousClose")
    return {
        "price": price,
        "change_pct": (price / prev - 1) * 100 if price and prev else None,
        "name": meta.get("shortName") or meta.get("longName") or "",
        "currency": meta.get("currency") or "",
    }


def benchmark_for(instrument: str) -> str | None:
    """What a call on this instrument is measured against: QQQ for equities and ETFs, nothing for crypto and FX."""
    return None if instrument.endswith("-USD") or "=" in instrument or instrument.startswith("^") else "QQQ"


async def daily_closes(client: httpx.AsyncClient, symbol: str) -> dict[str, float]:
    """Daily closing prices for the last six months, keyed by UTC date."""
    r = await client.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}", params={"range": "6mo", "interval": "1d"}
    )
    r.raise_for_status()
    result = r.json()["chart"]["result"][0]
    closes = result["indicators"]["quote"][0].get("close") or []
    return {
        datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d"): c
        for ts, c in zip(result.get("timestamp") or [], closes)
        if c is not None
    }


# Link pages rather than articles: their feed summary is already the content.
_NO_BODY = ("techmeme.com", "news.ycombinator.com", "news.google.com")
_MAX_PAGE = 3_000_000


async def _is_public(url: str) -> bool:
    """True if the URL is http(s) and its host resolves only to public addresses.

    Feed links are untrusted (Hacker News links are user-submitted) and this service runs inside
    a private network, so a link must not be able to make it read an internal address.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parts.hostname, None)
    except OSError:
        return False
    return bool(infos) and all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


def _extract(page: str, title: str) -> str:
    """Main text of a page. Falls back to the whole page's text when the extractor picked the wrong
    block (a related-links box instead of the story), judged by how few headline words it contains."""
    text = trafilatura.extract(page, include_comments=False) or ""
    words = {w for w in re.findall(r"[a-z0-9\-]{5,}", title.lower())}
    if words and sum(w in text.lower() for w in words) < len(words) / 2:
        text = trafilatura.html2txt(page) or text
    return text


async def article_text(client: httpx.AsyncClient, url: str, title: str = "", max_chars: int = 12000) -> str:
    """Main text of an article page, or "" when it can't be had (blocked, paywalled, not HTML)."""
    if any(urlsplit(url).hostname and urlsplit(url).hostname.endswith(d) for d in _NO_BODY):
        return ""
    for _ in range(5):  # follow redirects by hand so every hop is checked
        if not await _is_public(url):
            return ""
        r = await client.get(url, follow_redirects=False)
        if r.is_redirect and r.headers.get("location"):
            url = urljoin(url, r.headers["location"])
            continue
        break
    else:
        return ""
    if r.status_code != 200 or "html" not in r.headers.get("content-type", "") or len(r.content) > _MAX_PAGE:
        return ""
    return (await asyncio.to_thread(_extract, r.text, title))[:max_chars]
