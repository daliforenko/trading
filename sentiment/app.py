"""FastAPI app: source refresh loop, analyst loop, JSON API and the static dashboard."""

import asyncio
import hmac
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import analyst, llm, notify, scoring, signals, sources, store

REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", "900"))
ANALYST_INTERVAL_HOURS = float(os.environ.get("ANALYST_INTERVAL_HOURS", "24"))
API_TOKEN = os.environ.get("API_TOKEN", "")
EXPIRY_NOTICE_DAYS = 3
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,8}$")
STATIC = Path(__file__).parent / "static"

_state: dict = {"updated": None, "refreshing": False, "analysing": False}
_lock = asyncio.Lock()
_analyst_lock = asyncio.Lock()
_limit = asyncio.Semaphore(6)


def require_token(request: Request) -> None:
    """Writes need the bearer token whenever API_TOKEN is set (always set it when not on localhost)."""
    if not API_TOKEN:
        return
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given, API_TOKEN):
        raise HTTPException(401, "Missing or wrong API token")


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


def _with_return(call: dict, path: list[dict] | None = None) -> dict:
    """Add performance figures: return since entry in the call's direction (a short gains when the
    price falls), and from the daily path the excess over the benchmark, the peak and the worst point."""
    sign = 1 if call["direction"] == "long" else -1
    entry, bench_entry = call["entry_price"], call.get("benchmark_entry")
    price = call["close_price"] if call["status"] != "open" else call["last_price"]
    call["return_pct"] = sign * (price / entry - 1) * 100 if price and entry else None

    points = []
    for row in path or []:
        if not entry:
            break
        ret = sign * (row["price"] / entry - 1) * 100
        excess = ret - sign * (row["benchmark"] / bench_entry - 1) * 100 if row["benchmark"] and bench_entry else None
        points.append({"day": row["day"], "return_pct": ret, "excess_pct": excess})
    call["path"] = points
    call["excess_pct"] = points[-1]["excess_pct"] if points else None
    call["peak_pct"] = max((p["return_pct"] for p in points), default=None)
    call["worst_pct"] = min((p["return_pct"] for p in points), default=None)
    return call


def _group_stats(calls: list[dict], key: str, values: list) -> list[dict]:
    out = []
    for value in values:
        group = [c for c in calls if c[key] == value]
        rets = [c["return_pct"] for c in group if c["return_pct"] is not None]
        excess = [c["excess_pct"] for c in group if c["excess_pct"] is not None]
        out.append(
            {
                key: value,
                "calls": len(group),
                "closed": sum(1 for c in group if c["status"] != "open"),
                "measured": len(rets),
                "avg_return_pct": sum(rets) / len(rets) if rets else None,
                "winners": sum(1 for r in rets if r > 0),
                "benchmarked": len(excess),
                "avg_excess_pct": sum(excess) / len(excess) if excess else None,
                "beat_benchmark": sum(1 for e in excess if e > 0),
            }
        )
    return out


def _scorecard(calls: list[dict]) -> dict:
    """Performance by review outcome (is the manual filter adding value?) and by conviction (is it calibrated?)."""
    return {
        "by_review": _group_stats(calls, "review_status", ["unreviewed", "confirmed", "adjusted", "rejected"]),
        "by_conviction": _group_stats(calls, "conviction", [5, 4, 3, 2, 1]),
    }


def _all_calls(status: str | None = None, review: str | None = None) -> list[dict]:
    paths = store.paths()
    return [_with_return(c, paths.get(c["id"])) for c in store.list_calls(status, review)]


async def _update_paths(open_calls: list[dict], prices: dict[str, float | None], now: int) -> None:
    """Write today's price for every open call. The first write of a day also (re)loads the earlier
    days from daily closes, which fills gaps left while the service was down."""
    today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
    rows: list[tuple[int, str, float, float | None]] = []
    stale = [c for c in open_calls if not store.has_price(c["id"], today)]
    if stale:
        symbols = sorted({s for c in stale for s in (c["instrument"], c.get("benchmark")) if s})
        async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": sources.USER_AGENT}) as client:
            fetched = await asyncio.gather(*[sources.daily_closes(client, s) for s in symbols], return_exceptions=True)
        closes = {s: (f if isinstance(f, dict) else {}) for s, f in zip(symbols, fetched)}
        for c in stale:
            first = datetime.fromtimestamp(c["created"], timezone.utc).strftime("%Y-%m-%d")
            bench = closes.get(c.get("benchmark") or "", {})
            for day, close in closes[c["instrument"]].items():
                if first <= day < today:
                    rows.append((c["id"], day, close, bench.get(day)))
    for c in open_calls:
        price = prices.get(c["instrument"])
        if price:
            rows.append((c["id"], today, price, prices.get(c.get("benchmark") or "")))
    store.save_prices(rows)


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
    open_calls = store.list_calls(status="open")
    # Prices are fetched for each call's instrument and for its benchmark.
    instruments = sorted({s for c in open_calls for s in (c["instrument"], c.get("benchmark")) if s})
    now = int(time.time())
    week_ago = now - 7 * 86400

    async with httpx.AsyncClient(
        timeout=20, follow_redirects=True, headers={"User-Agent": sources.USER_AGENT}
    ) as client:
        reddit, market_items, vix, call_quotes, *per_ticker = await asyncio.gather(
            _safe("Reddit (ApeWisdom)", sources.reddit_trending(client), {}, errors),
            _safe("Market news", sources.market_news(client), [], errors),
            _safe("VIX", sources.quote_price(client, "^VIX"), {}, errors),
            asyncio.gather(*[_safe(f"{i} price", sources.quote_price(client, i), {}, errors) for i in instruments]),
            *[
                asyncio.gather(
                    _safe(f"{t} news", sources.ticker_news(client, t), [], errors),
                    _safe(f"{t} price", sources.quote_price(client, t), {}, errors),
                )
                for t in tickers
            ],
        )

    # Mark open calls to market; a call past its horizon expires at the current price.
    prices = {i: q.get("price") for i, q in zip(instruments, call_quotes)}
    try:
        await _update_paths(open_calls, prices, now)
    except Exception as e:
        errors.append(f"price paths: {type(e).__name__}: {str(e)[:120]}")
    for c in open_calls:
        price = prices.get(c["instrument"])
        if price:
            store.update_call(c["id"], last_price=price, last_price_ts=now)
        if now >= c["expires"]:
            store.close_call(c["id"], "expired", f"Reached its {c['horizon_days']}-day horizon", price or c["last_price"], "engine")
            await notify.call_expired(c, _with_return(store.get_call(c["id"]))["return_pct"])
        elif c["expires"] - now <= EXPIRY_NOTICE_DAYS * 86400 and not store.has_event(c["id"], "expiry_notice"):
            # Once per call, while there is still time to act on it.
            store.add_event(c["id"], "engine", "expiry_notice", {})
            await notify.expiring(c, max(1, round((c["expires"] - now) / 86400)))

    store.save_articles(store.MARKET, _score_articles(market_items))
    market_articles = store.articles(store.MARKET, week_ago)
    market = signals.compute(market_articles, now=now)

    rows = []
    for ticker, (news, quote) in zip(tickers, per_ticker):
        name = quote.get("name") or reddit.get(ticker, {}).get("name", "")
        store.save_articles(ticker, _score_articles(news, ticker, name))
        arts = store.articles(ticker, week_ago)
        sig = signals.compute(arts, reddit.get(ticker), now=now)
        rows.append(
            {
                "ticker": ticker,
                "name": name,
                "price": quote.get("price"),
                "change_pct": quote.get("change_pct"),
                "reddit": reddit.get(ticker),
                **sig,
                "headlines": [_public(a) for a in arts[:12]],
            }
        )

    store.prune()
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
                "vix": vix.get("price"),
                "vix_change_pct": vix.get("change_pct"),
                "headlines": [_public(a) for a in market_articles[:25]],
            },
            "tickers": rows,
            "trending": sorted(reddit.values(), key=lambda r: r["rank"])[:15],
            "errors": errors,
        }
    )


async def analyse() -> None:
    if _analyst_lock.locked():
        return
    async with _analyst_lock:
        _state["analysing"] = True
        try:
            await analyst.run()
        finally:
            _state["analysing"] = False


async def _refresh_loop() -> None:
    while True:
        try:
            await refresh()
        except Exception as e:  # keep the loop alive; surface the failure in the UI
            _state["errors"] = [f"refresh failed: {e!r}"]
        await asyncio.sleep(REFRESH_SECONDS)


async def _analyst_loop() -> None:
    """Run the analyst when the last run is older than the interval; survives restarts via the DB."""
    while True:
        last = store.last_run()
        if llm.enabled() and (not last or time.time() - last["ts"] >= ANALYST_INTERVAL_HOURS * 3600):
            try:
                await analyse()
            except Exception:
                pass  # analyst.run records its own failures
        await asyncio.sleep(300)


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.db()
    tasks = [asyncio.create_task(_refresh_loop()), asyncio.create_task(_analyst_loop())]
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="Trading calls", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/state")
def state():
    calls = _all_calls()
    suggestions = store.close_suggestions()
    for c in calls:
        c["close_suggested"] = suggestions.get(c["id"]) if c["status"] == "open" else None
    return {
        **_state,
        "watchlist": store.watchlist(),
        "calls": calls,
        "scorecard": _scorecard(calls),
        "analyst": {
            "enabled": llm.enabled(),
            "model": llm.MODEL,
            "interval_hours": ANALYST_INTERVAL_HOURS,
            "last_run": store.last_run(),
        },
        "notifications": notify.enabled(),
    }


@app.post("/api/refresh", dependencies=[Depends(require_token)])
async def trigger_refresh():
    asyncio.create_task(refresh())
    return {"ok": True}


@app.post("/api/watchlist/{ticker}", dependencies=[Depends(require_token)])
async def add(ticker: str):
    ticker = ticker.upper().strip()
    if not TICKER_RE.match(ticker):
        raise HTTPException(400, "Invalid ticker symbol")
    store.add_ticker(ticker)
    asyncio.create_task(refresh())
    return {"ok": True}


@app.delete("/api/watchlist/{ticker}", dependencies=[Depends(require_token)])
async def remove(ticker: str):
    store.remove_ticker(ticker.upper())
    _state["tickers"] = [r for r in _state.get("tickers", []) if r["ticker"] != ticker.upper()]
    return {"ok": True}


# --- calls ---------------------------------------------------------------------------------


class Review(BaseModel):
    verdict: str = Field(pattern="^(confirmed|rejected|adjusted)$")
    notes: str = Field(min_length=1, max_length=4000)
    reviewer: str = Field(default="claude-code", max_length=60)
    # Only with verdict "adjusted":
    direction: str | None = Field(default=None, pattern="^(long|short)$")
    horizon_days: int | None = Field(default=None, ge=7, le=365)
    conviction: int | None = Field(default=None, ge=1, le=5)


class Close(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)
    actor: str = Field(default="review", pattern="^(review|engine)$")


def _call_or_404(call_id: int) -> dict:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(404, "No such call")
    return call


def _one(call_id: int) -> dict:
    return _with_return(_call_or_404(call_id), store.paths().get(call_id))


@app.get("/api/calls")
def calls(status: str | None = None, review: str | None = None):
    return _all_calls(status, review)


@app.get("/api/calls/{call_id}")
def call(call_id: int):
    return _one(call_id)


@app.post("/api/calls/{call_id}/review", dependencies=[Depends(require_token)])
def review(call_id: int, body: Review):
    _call_or_404(call_id)
    changes = {k: v for k in ("direction", "horizon_days", "conviction") if (v := getattr(body, k)) is not None}
    if changes and body.verdict != "adjusted":
        raise HTTPException(400, "Field changes are only allowed with verdict 'adjusted'")
    if body.verdict == "adjusted" and not changes:
        raise HTTPException(400, "Verdict 'adjusted' needs at least one changed field")
    store.review_call(call_id, body.verdict, body.notes, body.reviewer, changes)
    return _one(call_id)


@app.post("/api/calls/{call_id}/close", dependencies=[Depends(require_token)])
def close(call_id: int, body: Close):
    c = _call_or_404(call_id)
    if c["status"] != "open":
        raise HTTPException(400, "Call is not open")
    store.close_call(call_id, "closed", body.reason, c["last_price"], body.actor)
    return _one(call_id)


@app.post("/api/analyse", dependencies=[Depends(require_token)])
async def trigger_analyse():
    if not llm.enabled():
        raise HTTPException(400, "LLM is not configured (LLM_BASE_URL, LLM_API_KEY)")
    asyncio.create_task(analyse())
    return {"ok": True}
