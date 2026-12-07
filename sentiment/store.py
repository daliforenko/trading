"""SQLite persistence: watchlist, articles, calls with their review state, analyst runs."""

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(os.environ.get("TRADING_DB", Path(__file__).parent.parent / "data" / "trading.db"))
DEFAULT_WATCHLIST = ["NVDA", "AMD", "TSM", "AVGO", "MSFT", "GOOGL", "AMZN", "META", "BTC-USD"]
MARKET = "_MARKET"  # market-wide finance headlines
TECH = "_TECH"  # technology, security and policy feeds the analyst reads

REVIEW_VERDICTS = ("confirmed", "rejected", "adjusted")
_JSON_COLS = ("reasoning", "risks", "critique", "evidence", "detail", "log")

_db: sqlite3.Connection | None = None


def db() -> sqlite3.Connection:
    global _db
    if _db is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _db = sqlite3.connect(DB_PATH, check_same_thread=False)
        _db.row_factory = sqlite3.Row
        _db.executescript(
            """
            CREATE TABLE IF NOT EXISTS watchlist (ticker TEXT PRIMARY KEY, added INTEGER NOT NULL);

            -- AUTOINCREMENT: `n` is how the analyst cites an article, so it must never be reused.
            CREATE TABLE IF NOT EXISTS articles (
                n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, ticker TEXT NOT NULL,
                title TEXT NOT NULL, summary TEXT, url TEXT, source TEXT, published INTEGER NOT NULL,
                score REAL NOT NULL, relevance REAL NOT NULL DEFAULT 1.0,
                materiality INTEGER, kind TEXT, why TEXT  -- filled by the analyst's triage
            );
            CREATE INDEX IF NOT EXISTS articles_ticker_pub ON articles (ticker, published);

            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created INTEGER NOT NULL,
                instrument TEXT NOT NULL, direction TEXT NOT NULL,          -- long | short
                horizon_days INTEGER NOT NULL, expires INTEGER NOT NULL, conviction INTEGER NOT NULL,
                title TEXT NOT NULL, thesis TEXT NOT NULL, reasoning TEXT, risks TEXT,
                invalidation TEXT, priced_in TEXT, critique TEXT, evidence TEXT,
                entry_price REAL, last_price REAL, last_price_ts INTEGER,
                status TEXT NOT NULL DEFAULT 'open',                        -- open | closed | expired
                closed_ts INTEGER, close_reason TEXT, close_price REAL, model TEXT,
                review_status TEXT NOT NULL DEFAULT 'unreviewed',           -- unreviewed | confirmed | rejected | adjusted
                review_notes TEXT, reviewed_at INTEGER, reviewer TEXT
            );

            -- Append-only history: who did what to a call (actor: engine | review).
            CREATE TABLE IF NOT EXISTS call_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, call_id INTEGER NOT NULL, ts INTEGER NOT NULL,
                actor TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT
            );
            CREATE INDEX IF NOT EXISTS call_events_call ON call_events (call_id, ts);

            -- One price per call per day (UTC), with the benchmark's price on the same day.
            CREATE TABLE IF NOT EXISTS call_prices (
                call_id INTEGER NOT NULL, day TEXT NOT NULL, price REAL NOT NULL, benchmark REAL,
                PRIMARY KEY (call_id, day)
            );

            CREATE TABLE IF NOT EXISTS analyst_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, triaged INTEGER, material INTEGER,
                candidates INTEGER, accepted INTEGER, log TEXT, error TEXT
            );
            """
        )
        # Columns added after the first release; existing databases get them here.
        for table, column, ddl in (
            ("articles", "body_tried", "INTEGER NOT NULL DEFAULT 0"),  # full text fetched, or the attempt failed
            ("articles", "digest", "TEXT"),  # LLM condensation of the full text, used instead of the feed summary
            ("calls", "benchmark", "TEXT"),  # symbol the call is measured against; NULL for crypto
            ("calls", "benchmark_entry", "REAL"),
        ):
            if column not in {r["name"] for r in _db.execute(f"PRAGMA table_info({table})")}:
                _db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        if not _db.execute("SELECT 1 FROM watchlist LIMIT 1").fetchone():
            now = int(time.time())
            _db.executemany(
                "INSERT INTO watchlist VALUES (?, ?)",
                [(t, now + i) for i, t in enumerate(DEFAULT_WATCHLIST)],
            )
        _db.commit()
    return _db


def _row(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in _JSON_COLS:
        if d.get(k):
            d[k] = json.loads(d[k])
    return d


# --- watchlist -----------------------------------------------------------------------------


def watchlist() -> list[str]:
    return [r["ticker"] for r in db().execute("SELECT ticker FROM watchlist ORDER BY added")]


def add_ticker(ticker: str) -> None:
    db().execute("INSERT OR IGNORE INTO watchlist VALUES (?, ?)", (ticker, int(time.time())))
    db().commit()


def remove_ticker(ticker: str) -> None:
    db().execute("DELETE FROM watchlist WHERE ticker = ?", (ticker,))
    db().commit()


# --- articles ------------------------------------------------------------------------------


def _article_id(ticker: str, title: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:90]
    return hashlib.sha1(f"{ticker}|{norm}".encode()).hexdigest()


def save_articles(ticker: str, articles: list[dict]) -> None:
    """Insert new articles; the same headline from two feeds is stored once."""
    db().executemany(
        "INSERT OR IGNORE INTO articles (id, ticker, title, summary, url, source, published, score, relevance)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                _article_id(ticker, a["title"]), ticker, a["title"], a["summary"], a["url"],
                a["source"], a["published"], a["score"], a.get("relevance", 1.0),
            )
            for a in articles
        ],
    )
    db().commit()


def articles(ticker: str, since: int) -> list[dict]:
    rows = db().execute(
        "SELECT * FROM articles WHERE ticker = ? AND published >= ? ORDER BY published DESC",
        (ticker, since),
    )
    return [dict(r) for r in rows]


def untriaged(since: int, limit: int) -> list[dict]:
    rows = db().execute(
        "SELECT * FROM articles WHERE ticker IN (?, ?) AND materiality IS NULL AND published >= ?"
        " ORDER BY published DESC LIMIT ?",
        (TECH, MARKET, since, limit),
    )
    return [dict(r) for r in rows]


def set_triage(rows: list[tuple[int, str, str, int]]) -> None:
    """rows: (materiality, kind, why, n)"""
    db().executemany("UPDATE articles SET materiality = ?, kind = ?, why = ? WHERE n = ?", rows)
    db().commit()


def material_articles(since: int, min_materiality: int, limit: int) -> list[dict]:
    rows = db().execute(
        "SELECT * FROM articles WHERE ticker IN (?, ?) AND materiality >= ? AND published >= ?"
        " ORDER BY materiality DESC, published DESC LIMIT ?",
        (TECH, MARKET, min_materiality, since, limit),
    )
    return [dict(r) for r in rows]


def unread(since: int, min_materiality: int, limit: int) -> list[dict]:
    """Material articles whose full text has not been attempted yet, most important first."""
    rows = db().execute(
        "SELECT * FROM articles WHERE ticker IN (?, ?) AND materiality >= ? AND published >= ? AND body_tried = 0"
        " AND url != '' ORDER BY materiality DESC, published DESC LIMIT ?",
        (TECH, MARKET, min_materiality, since, limit),
    )
    return [dict(r) for r in rows]


def set_digest(n: int, digest: str | None) -> None:
    db().execute("UPDATE articles SET body_tried = 1, digest = ? WHERE n = ?", (digest or None, n))
    db().commit()


def articles_by_n(ns: list[int]) -> list[dict]:
    if not ns:
        return []
    marks = ",".join("?" * len(ns))
    return [dict(r) for r in db().execute(f"SELECT * FROM articles WHERE n IN ({marks})", ns)]


def prune(older_than_days: int = 30) -> None:
    db().execute("DELETE FROM articles WHERE published < ?", (int(time.time()) - older_than_days * 86400,))
    db().commit()


# --- calls ---------------------------------------------------------------------------------


def add_event(call_id: int, actor: str, kind: str, detail: dict | None = None) -> None:
    db().execute(
        "INSERT INTO call_events (call_id, ts, actor, kind, detail) VALUES (?, ?, ?, ?, ?)",
        (call_id, int(time.time()), actor, kind, json.dumps(detail or {})),
    )
    db().commit()


def create_call(c: dict) -> int:
    now = int(time.time())
    cur = db().execute(
        "INSERT INTO calls (created, instrument, direction, horizon_days, expires, conviction, title, thesis,"
        " reasoning, risks, invalidation, priced_in, critique, evidence, entry_price, last_price, last_price_ts, model,"
        " benchmark, benchmark_entry)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now, c["instrument"], c["direction"], c["horizon_days"], now + c["horizon_days"] * 86400,
            c["conviction"], c["title"], c["thesis"], json.dumps(c.get("reasoning") or []),
            json.dumps(c.get("risks") or []), c.get("invalidation"), c.get("priced_in"),
            json.dumps(c.get("critique") or {}), json.dumps(c.get("evidence") or []),
            c.get("entry_price"), c.get("entry_price"), now, c.get("model"),
            c.get("benchmark"), c.get("benchmark_entry"),
        ),
    )
    db().commit()
    add_event(cur.lastrowid, "engine", "opened", {"conviction": c["conviction"], "entry_price": c.get("entry_price")})
    return cur.lastrowid


def update_call(call_id: int, **fields) -> None:
    sets = ", ".join(f"{k} = ?" for k in fields)
    db().execute(f"UPDATE calls SET {sets} WHERE id = ?", (*fields.values(), call_id))
    db().commit()


def get_call(call_id: int) -> dict | None:
    call = _row(db().execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone())
    if call:
        call["events"] = [
            _row(r) for r in db().execute("SELECT ts, actor, kind, detail FROM call_events WHERE call_id = ? ORDER BY id", (call_id,))
        ]
    return call


def list_calls(status: str | None = None, review: str | None = None) -> list[dict]:
    sql, args = "SELECT * FROM calls WHERE 1=1", []
    if status == "open":
        sql += " AND status = 'open'"
    elif status == "closed":
        sql += " AND status != 'open'"
    if review == "reviewed":
        sql += " AND review_status != 'unreviewed'"
    elif review:
        sql += " AND review_status = ?"
        args.append(review)
    return [_row(r) for r in db().execute(sql + " ORDER BY created DESC, id DESC", args)]


def has_event(call_id: int, kind: str) -> bool:
    return bool(db().execute("SELECT 1 FROM call_events WHERE call_id = ? AND kind = ? LIMIT 1", (call_id, kind)).fetchone())


def close_suggestions() -> dict[int, str]:
    """Latest "the engine would close this" note per call (raised only on calls the user has reviewed)."""
    rows = db().execute("SELECT call_id, detail FROM call_events WHERE kind = 'close_suggested' ORDER BY id")
    return {r["call_id"]: json.loads(r["detail"]).get("reason", "") for r in rows}


def close_call(call_id: int, status: str, reason: str, price: float | None, actor: str) -> None:
    update_call(call_id, status=status, closed_ts=int(time.time()), close_reason=reason, close_price=price)
    add_event(call_id, actor, status, {"reason": reason, "price": price})


def review_call(call_id: int, verdict: str, notes: str, reviewer: str, changes: dict) -> None:
    """Record a human review. `changes` (adjusted only) overwrites call fields; the old values go in the event."""
    call = get_call(call_id)
    before = {k: call[k] for k in changes}
    fields = dict(changes)
    if "horizon_days" in changes:
        fields["expires"] = call["created"] + changes["horizon_days"] * 86400
    update_call(
        call_id, review_status=verdict, review_notes=notes, reviewed_at=int(time.time()), reviewer=reviewer, **fields
    )
    add_event(call_id, "review", verdict, {"reviewer": reviewer, "notes": notes, "before": before, "after": changes})


# --- price paths ---------------------------------------------------------------------------


def has_price(call_id: int, day: str) -> bool:
    return bool(db().execute("SELECT 1 FROM call_prices WHERE call_id = ? AND day = ?", (call_id, day)).fetchone())


def save_prices(rows: list[tuple[int, str, float, float | None]]) -> None:
    """rows: (call_id, day, price, benchmark). A later price for the same day replaces the earlier one."""
    db().executemany("INSERT OR REPLACE INTO call_prices (call_id, day, price, benchmark) VALUES (?, ?, ?, ?)", rows)
    db().commit()


def paths() -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in db().execute("SELECT call_id, day, price, benchmark FROM call_prices ORDER BY call_id, day"):
        out.setdefault(r["call_id"], []).append({"day": r["day"], "price": r["price"], "benchmark": r["benchmark"]})
    return out


# --- analyst runs --------------------------------------------------------------------------


def record_run(triaged: int, material: int, candidates: int, accepted: int, log: list[str], error: str | None) -> None:
    db().execute(
        "INSERT INTO analyst_runs (ts, triaged, material, candidates, accepted, log, error) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (int(time.time()), triaged, material, candidates, accepted, json.dumps(log), error),
    )
    db().commit()


def last_run() -> dict | None:
    return _row(db().execute("SELECT * FROM analyst_runs ORDER BY id DESC LIMIT 1").fetchone())
