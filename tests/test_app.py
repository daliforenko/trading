import time
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from sentiment import app as appmod
from sentiment import sources, store

from .conftest import run


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setattr(appmod, "API_TOKEN", "s3cret")
    # No `with`: the lifespan (and its network loops) must not start in tests.
    return TestClient(appmod.app)


AUTH = {"Authorization": "Bearer s3cret"}


def make_call(**kw):
    return store.create_call({"instrument": "MU", "direction": "long", "horizon_days": 30, "conviction": 3, "title": "t", "thesis": "th", "entry_price": 100.0, **kw})


# --- the token gate -------------------------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer "}, {"Authorization": "s3cre"}])
def test_writes_are_refused_without_the_token(client, headers):
    cid = make_call()
    assert client.post(f"/api/calls/{cid}/review", json={"verdict": "confirmed", "notes": "n"}, headers=headers).status_code == 401
    assert client.post(f"/api/calls/{cid}/close", json={"reason": "r"}, headers=headers).status_code == 401
    assert client.post("/api/analyse", headers=headers).status_code == 401
    assert client.post("/api/watchlist/NVDA", headers=headers).status_code == 401
    assert client.delete("/api/watchlist/NVDA", headers=headers).status_code == 401
    assert store.get_call(cid)["review_status"] == "unreviewed"


def test_reads_need_no_token(client):
    make_call()
    assert client.get("/api/calls").status_code == 200 and client.get("/healthz").json() == {"ok": True}


def test_without_a_configured_token_writes_are_open(client, monkeypatch):
    monkeypatch.setattr(appmod, "API_TOKEN", "")
    assert client.post(f"/api/calls/{make_call()}/review", json={"verdict": "confirmed", "notes": "n"}).status_code == 200


# --- review and close -----------------------------------------------------------------------


def test_review_records_the_verdict(client):
    cid = make_call()
    r = client.post(f"/api/calls/{cid}/review", json={"verdict": "rejected", "notes": "priced in"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["review_status"] == "rejected" and r.json()["reviewer"] == "claude-code"
    assert r.json()["status"] == "open"  # a rejected call stays tracked


def test_adjusted_applies_the_changes(client):
    cid = make_call()
    r = client.post(f"/api/calls/{cid}/review", json={"verdict": "adjusted", "notes": "n", "direction": "short", "horizon_days": 14}, headers=AUTH)
    assert (r.json()["direction"], r.json()["horizon_days"], r.json()["review_status"]) == ("short", 14, "adjusted")


@pytest.mark.parametrize(
    "body, status",
    [
        ({"verdict": "adjusted", "notes": "n"}, 400),  # nothing changed
        ({"verdict": "confirmed", "notes": "n", "conviction": 5}, 400),  # changes need "adjusted"
        ({"verdict": "approved", "notes": "n"}, 422),
        ({"verdict": "confirmed"}, 422),  # notes are required
        ({"verdict": "confirmed", "notes": ""}, 422),
        ({"verdict": "adjusted", "notes": "n", "horizon_days": 3}, 422),  # below the 7-day minimum
        ({"verdict": "adjusted", "notes": "n", "direction": "flat"}, 422),
    ],
)
def test_invalid_reviews_change_nothing(client, body, status):
    cid = make_call()
    assert client.post(f"/api/calls/{cid}/review", json=body, headers=AUTH).status_code == status
    assert store.get_call(cid)["review_status"] == "unreviewed"


def test_unknown_call_is_404(client):
    assert client.get("/api/calls/99").status_code == 404
    assert client.post("/api/calls/99/review", json={"verdict": "confirmed", "notes": "n"}, headers=AUTH).status_code == 404


def test_close_only_works_on_an_open_call(client):
    cid = make_call()
    r = client.post(f"/api/calls/{cid}/close", json={"reason": "thesis done"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "closed" and r.json()["close_price"] == 100.0
    assert client.post(f"/api/calls/{cid}/close", json={"reason": "again"}, headers=AUTH).status_code == 400


def test_watchlist_rejects_things_that_are_not_tickers(client):
    assert client.post("/api/watchlist/DROP%20TABLE", headers=AUTH).status_code == 400


# --- performance figures --------------------------------------------------------------------


def call(direction="long", **kw):
    return {"direction": direction, "entry_price": 100.0, "last_price": 110.0, "close_price": None, "status": "open", "benchmark_entry": 500.0, **kw}


def test_a_short_gains_when_the_price_falls():
    assert appmod._with_return(call("long"))["return_pct"] == pytest.approx(10)
    assert appmod._with_return(call("short"))["return_pct"] == pytest.approx(-10)
    assert appmod._with_return(call("short", last_price=80.0))["return_pct"] == pytest.approx(20)


def test_a_closed_call_is_measured_at_its_close_price():
    assert appmod._with_return(call(status="closed", close_price=95.0))["return_pct"] == pytest.approx(-5)


def test_missing_prices_give_no_return():
    assert appmod._with_return(call(entry_price=None))["return_pct"] is None
    assert appmod._with_return(call(last_price=None))["return_pct"] is None


def test_excess_peak_and_worst_come_from_the_path():
    path = [{"day": "d1", "price": 90.0, "benchmark": 500.0}, {"day": "d2", "price": 120.0, "benchmark": 525.0}, {"day": "d3", "price": 110.0, "benchmark": 550.0}]
    long = appmod._with_return(call("long"), path)
    assert (long["peak_pct"], long["worst_pct"]) == (pytest.approx(20), pytest.approx(-10))
    assert long["excess_pct"] == pytest.approx(10 - 10)  # +10% against QQQ +10%
    short = appmod._with_return(call("short"), path)
    assert short["excess_pct"] == pytest.approx(-10 + 10)  # a short is ahead when it falls more than the benchmark
    assert (short["peak_pct"], short["worst_pct"]) == (pytest.approx(10), pytest.approx(-20))


def test_no_benchmark_means_no_excess():
    out = appmod._with_return(call(benchmark_entry=None), [{"day": "d1", "price": 110.0, "benchmark": None}])
    assert out["excess_pct"] is None and out["peak_pct"] == pytest.approx(10)


def test_scorecard_groups_by_review_outcome_and_conviction():
    calls = [
        {"review_status": "confirmed", "conviction": 3, "status": "open", "return_pct": 10.0, "excess_pct": 4.0},
        {"review_status": "confirmed", "conviction": 4, "status": "closed", "return_pct": -2.0, "excess_pct": None},
        {"review_status": "rejected", "conviction": 3, "status": "open", "return_pct": None, "excess_pct": None},
    ]
    card = appmod._scorecard(calls)
    confirmed = next(r for r in card["by_review"] if r["review_status"] == "confirmed")
    assert (confirmed["calls"], confirmed["closed"], confirmed["measured"], confirmed["winners"]) == (2, 1, 2, 1)
    assert confirmed["avg_return_pct"] == pytest.approx(4) and confirmed["avg_excess_pct"] == pytest.approx(4)
    assert (confirmed["benchmarked"], confirmed["beat_benchmark"]) == (1, 1)
    rejected = next(r for r in card["by_review"] if r["review_status"] == "rejected")
    assert rejected["calls"] == 1 and rejected["avg_return_pct"] is None
    assert next(r for r in card["by_conviction"] if r["conviction"] == 3)["calls"] == 2


# --- daily price paths ----------------------------------------------------------------------


def test_paths_backfill_once_a_day_then_only_update_today(db, monkeypatch):
    now = int(time.time())
    day = lambda offset: datetime.fromtimestamp(now + offset * 86400, timezone.utc).strftime("%Y-%m-%d")
    cid = make_call(benchmark="QQQ", benchmark_entry=500.0)
    store.update_call(cid, created=now - 3 * 86400)
    fetches = []

    async def daily_closes(client, symbol):
        fetches.append(symbol)
        base = 100.0 if symbol == "MU" else 500.0
        # includes a day before the call opened and today's (still moving) bar: both must be ignored
        return {day(-5): base - 5, day(-3): base, day(-2): base + 1, day(-1): base + 2, day(0): base + 99}

    monkeypatch.setattr(sources, "daily_closes", daily_closes)
    calls = store.list_calls(status="open")
    run(appmod._update_paths(calls, {"MU": 104.0, "QQQ": 510.0}, now))
    path = store.paths()[cid]
    assert [p["day"] for p in path] == [day(-3), day(-2), day(-1), day(0)]
    assert path[-1] == {"day": day(0), "price": 104.0, "benchmark": 510.0}
    assert path[1] == {"day": day(-2), "price": 101.0, "benchmark": 501.0}

    run(appmod._update_paths(calls, {"MU": 106.0, "QQQ": 512.0}, now))
    assert sorted(fetches) == ["MU", "QQQ"]  # no second backfill on the same day
    assert store.paths()[cid][-1]["price"] == 106.0


def test_a_failed_backfill_still_writes_today(db, monkeypatch):
    async def daily_closes(client, symbol):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(sources, "daily_closes", daily_closes)
    cid = make_call()
    run(appmod._update_paths(store.list_calls(status="open"), {"MU": 101.0}, int(time.time())))
    assert len(store.paths()[cid]) == 1
