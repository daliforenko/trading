import sqlite3
import time

from sentiment import store


def make_call(**kw):
    return store.create_call({"instrument": "MU", "direction": "long", "horizon_days": 30, "conviction": 3, "title": "t", "thesis": "th", "entry_price": 100.0, **kw})


def test_a_new_call_is_open_unreviewed_and_has_an_opened_event(db):
    call = store.get_call(make_call())
    assert (call["status"], call["review_status"], call["reviewer"]) == ("open", "unreviewed", None)
    assert call["expires"] == call["created"] + 30 * 86400
    assert [(e["actor"], e["kind"]) for e in call["events"]] == [("engine", "opened")]


def test_review_is_recorded_with_reviewer_notes_and_history(db):
    cid = make_call()
    store.review_call(cid, "confirmed", "read the advisory", "claude-code", {})
    call = store.get_call(cid)
    assert (call["review_status"], call["review_notes"], call["reviewer"]) == ("confirmed", "read the advisory", "claude-code")
    assert call["reviewed_at"] >= call["created"]
    assert call["events"][-1]["actor"] == "review" and call["events"][-1]["detail"]["notes"] == "read the advisory"


def test_adjusting_keeps_the_old_values_in_history_and_moves_the_expiry(db):
    cid = make_call()
    store.review_call(cid, "adjusted", "longer", "claude-code", {"horizon_days": 60, "conviction": 2})
    call = store.get_call(cid)
    assert (call["horizon_days"], call["conviction"]) == (60, 2)
    assert call["expires"] == call["created"] + 60 * 86400
    detail = call["events"][-1]["detail"]
    assert detail["before"] == {"horizon_days": 30, "conviction": 3} and detail["after"] == {"horizon_days": 60, "conviction": 2}


def test_list_calls_filters_by_status_and_review(db):
    a, b, c = make_call(instrument="A"), make_call(instrument="B"), make_call(instrument="C")
    store.review_call(b, "rejected", "n", "r", {})
    store.close_call(c, "closed", "done", 90.0, "engine")
    ids = lambda **kw: sorted(x["id"] for x in store.list_calls(**kw))
    assert ids(status="open") == [a, b] and ids(status="closed") == [c]
    assert ids(review="unreviewed") == [a, c] and ids(review="reviewed") == [b] and ids(review="rejected") == [b]
    assert ids() == [a, b, c]


def test_the_same_headline_is_stored_once_per_ticker(db):
    item = {"title": "Chips  rally!", "summary": "", "url": "", "source": "A", "published": int(time.time()), "score": 0.1}
    store.save_articles(store.TECH, [item, {**item, "title": "chips rally", "source": "B"}])
    store.save_articles(store.MARKET, [item])
    assert len(store.articles(store.TECH, 0)) == 1 and len(store.articles(store.MARKET, 0)) == 1


def test_untriaged_then_material_then_unread(db):
    now = int(time.time())
    store.save_articles(store.TECH, [{"title": f"t{i}", "summary": "", "url": "https://e.com" if i else "", "source": "s", "published": now, "score": 0} for i in range(3)])
    rows = store.untriaged(0, 10)
    store.set_triage([(3, "fact", "w", rows[0]["n"]), (1, "noise", "w", rows[1]["n"])])
    assert len(store.untriaged(0, 10)) == 1
    assert [a["materiality"] for a in store.material_articles(0, 2, 10)] == [3]
    unread = store.unread(0, 0, 10)
    assert all(a["url"] for a in unread)  # articles without a link are never fetched
    store.set_digest(unread[0]["n"], "")
    assert len(store.unread(0, 0, 10)) == len(unread) - 1  # a failed attempt is not retried


def test_price_rows_for_the_same_day_are_replaced(db):
    cid = make_call()
    store.save_prices([(cid, "2027-01-02", 100.0, 500.0), (cid, "2027-01-01", 99.0, None)])
    store.save_prices([(cid, "2027-01-02", 105.0, 510.0)])
    assert store.paths()[cid] == [
        {"day": "2027-01-01", "price": 99.0, "benchmark": None},
        {"day": "2027-01-02", "price": 105.0, "benchmark": 510.0},
    ]
    assert store.has_price(cid, "2027-01-02") and not store.has_price(cid, "2027-01-03")


def test_a_database_from_the_first_release_is_upgraded_in_place(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE articles (n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, ticker TEXT NOT NULL,
            title TEXT NOT NULL, summary TEXT, url TEXT, source TEXT, published INTEGER NOT NULL, score REAL NOT NULL,
            relevance REAL NOT NULL DEFAULT 1.0, materiality INTEGER, kind TEXT, why TEXT);
        CREATE TABLE calls (id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER NOT NULL, instrument TEXT NOT NULL,
            direction TEXT NOT NULL, horizon_days INTEGER NOT NULL, expires INTEGER NOT NULL, conviction INTEGER NOT NULL,
            title TEXT NOT NULL, thesis TEXT NOT NULL, reasoning TEXT, risks TEXT, invalidation TEXT, priced_in TEXT,
            critique TEXT, evidence TEXT, entry_price REAL, last_price REAL, last_price_ts INTEGER,
            status TEXT NOT NULL DEFAULT 'open', closed_ts INTEGER, close_reason TEXT, close_price REAL, model TEXT,
            review_status TEXT NOT NULL DEFAULT 'unreviewed', review_notes TEXT, reviewed_at INTEGER, reviewer TEXT);
        INSERT INTO calls (created, instrument, direction, horizon_days, expires, conviction, title, thesis)
            VALUES (1, 'MU', 'long', 30, 2, 3, 't', 'th');
        """
    )
    old.commit()
    old.close()
    monkeypatch.setattr(store, "DB_PATH", path)
    monkeypatch.setattr(store, "_db", None)
    store.db()
    call = store.list_calls()[0]
    assert call["instrument"] == "MU" and call["benchmark"] is None
    assert store.unread(0, 0, 10) == []  # the new article columns exist
    store._db.close()
