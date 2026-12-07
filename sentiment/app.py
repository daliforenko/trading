"""FastAPI app: periodic refresh of all sources + JSON API + static dashboard."""

import asyncio
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import scoring, signals, sources, store

REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", "900"))
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,6}$")
STATIC = Path(__file__).parent / "static"

_state: dict = {"updated": None, "refreshing": False}
_lock = asyncio.Lock()
_limit = asyncio.Semaphore(6)


async def _safe(label: str, coro, default, errors: list[str]):
    async with _limit:
        try:
            return await coro
        except Exception as e:
            errors.append(f"{label}: {type(e).__name__}: {str(e)[:120]}")
            return default


def _score_articles(items: list[dict], ticker: str = "", name: str = "") -> list[dict]:
    # A headline "names" the company if the ticker or the first word of its name appears.
    words = [w for w in (ticker.lower(), name.split(" ")[0].lower().strip(",.")) if len(w) >= 2]
    for a in items:
        text = f"{a['title']}. {a['summary']}"
        a["score"] = scoring.score(text)
        a["relevance"] = 1.0 if not words or any(re.search(rf"\b{re.escape(w)}\b", text.lower()) for w in words) else 0.25
    return items


def _public(a: dict) -> dict:
    return {k: a[k] for k in ("title", "url", "source", "published", "score")}


async def refresh() -> None:
    if _lock.locked():
        return
    async with _lock:
        _state["refreshing"] = True
        try:
            await _refresh()
        finally:
            _state["refreshing"] = False


async def _refresh() -> None:
    errors: list[str] = []
    tickers = store.watchlist()
    now = int(time.time())
    week_ago = now - 7 * 86400

    async with httpx.AsyncClient(
        timeout=20, follow_redirects=True, headers={"User-Agent": sources.USER_AGENT}
    ) as client:
        reddit, market_items, vix, *per_ticker = await asyncio.gather(
            _safe("Reddit (ApeWisdom)", sources.reddit_trending(client), {}, errors),
            _safe("Market news", sources.market_news(client), [], errors),
            _safe("VIX", sources.quote_price(client, "^VIX"), {}, errors),
            *[
                asyncio.gather(
                    _safe(f"{t} news", sources.ticker_news(client, t), [], errors),
                    _safe(f"{t} price", sources.quote_price(client, t), {}, errors),
                )
                for t in tickers
            ],
        )

    store.save_articles(store.MARKET, _score_articles(market_items))
    market_articles = store.articles(store.MARKET, week_ago)
    market = signals.compute(market_articles, now=now)

    rows = []
    for ticker, (news, quote) in zip(tickers, per_ticker):
        name = quote.get("name") or reddit.get(ticker, {}).get("name", "")
        store.save_articles(ticker, _score_articles(news, ticker, name))
        arts = store.articles(ticker, week_ago)
        sig = signals.compute(arts, reddit.get(ticker), now=now)
        logged = store.record_call(ticker, sig["call"], sig["score"], quote.get("price"))
        since_pct = None
        if logged["price"] and quote.get("price"):
            since_pct = (quote["price"] / logged["price"] - 1) * 100
        rows.append(
            {
                "ticker": ticker,
                "name": name,
                "price": quote.get("price"),
                "currency": quote.get("currency", ""),
                "change_pct": quote.get("change_pct"),
                "reddit": reddit.get(ticker),
                **sig,
                "call_since": logged["ts"],
                "call_price": logged["price"],
                "since_call_pct": since_pct,
                "headlines": [_public(a) for a in arts[:12]],
            }
        )

    store.prune()
    trending = sorted(reddit.values(), key=lambda r: r["rank"])[:15]
    _state.update(
        {
            "updated": now,
            "refresh_seconds": REFRESH_SECONDS,
            "market": {
                "score": market["score"],
                "label": signals.mood_label(market["score"]),
                "articles": market["articles"],
                "positive": market["positive"],
                "negative": market["negative"],
                "neutral": market["neutral"],
                "trend": market["trend"],
                "vix": vix.get("price"),
                "vix_change_pct": vix.get("change_pct"),
                "headlines": [_public(a) for a in market_articles[:25]],
            },
            "tickers": rows,
            "trending": trending,
            "calls": store.call_history(),
            "errors": errors,
        }
    )


async def _loop() -> None:
    while True:
        try:
            await refresh()
        except Exception as e:  # keep the loop alive; surface the failure in the UI
            _state["errors"] = [f"refresh failed: {e!r}"]
        await asyncio.sleep(REFRESH_SECONDS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.db()
    task = asyncio.create_task(_loop())
    yield
    task.cancel()


app = FastAPI(title="Sentiment dashboard", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def state():
    return {**_state, "watchlist": store.watchlist()}


@app.post("/api/refresh")
async def trigger_refresh():
    asyncio.create_task(refresh())
    return {"ok": True}


@app.post("/api/watchlist/{ticker}")
async def add(ticker: str):
    ticker = ticker.upper().strip()
    if not TICKER_RE.match(ticker):
        raise HTTPException(400, "Invalid ticker symbol")
    store.add_ticker(ticker)
    asyncio.create_task(refresh())
    return {"ok": True}


@app.delete("/api/watchlist/{ticker}")
async def remove(ticker: str):
    store.remove_ticker(ticker.upper())
    _state["tickers"] = [r for r in _state.get("tickers", []) if r["ticker"] != ticker.upper()]
    return {"ok": True}
