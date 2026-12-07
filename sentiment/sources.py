"""Data sources. All are public and key-less.

- Yahoo Finance RSS + Google News RSS: per-ticker headlines
- CNBC / MarketWatch / Yahoo (S&P 500) RSS: market-wide headlines
- ApeWisdom: Reddit mention counts per ticker (WSB, r/stocks, r/investing, ...)
- Yahoo chart endpoint: last price (context only, never used in the signal)
"""

import html
import re
import time
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx
from defusedxml import ElementTree as ET

USER_AGENT = "sentiment-dashboard/0.1 (personal research tool)"

MARKET_FEEDS = {
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Yahoo Finance": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US",
}

_TAG = re.compile(r"<[^>]+>")


def _clean(text: str | None) -> str:
    return html.unescape(_TAG.sub(" ", text or "")).strip()


def _parse_rss(xml: bytes, default_source: str) -> list[dict]:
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
        try:
            published = int(parsedate_to_datetime(item.findtext("pubDate")).timestamp())
        except (TypeError, ValueError):
            published = int(time.time())
        link = (item.findtext("link") or "").strip()
        items.append(
            {
                "title": title,
                "summary": _clean(item.findtext("description"))[:400],
                "url": link if link.startswith(("http://", "https://")) else "",
                "source": source,
                "published": published,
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
