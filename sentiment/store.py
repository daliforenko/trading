"""SQLite persistence: watchlist, scored articles, and the log of calls."""

import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(os.environ.get("SENTIMENT_DB", Path(__file__).parent.parent / "data" / "sentiment.db"))
DEFAULT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "AMD"]
MARKET = "_MARKET"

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
            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY, ticker TEXT NOT NULL, title TEXT NOT NULL, summary TEXT,
                url TEXT, source TEXT, published INTEGER NOT NULL, score REAL NOT NULL,
                relevance REAL NOT NULL DEFAULT 1.0
            );
            CREATE INDEX IF NOT EXISTS articles_ticker_pub ON articles (ticker, published);
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, call TEXT NOT NULL,
                score REAL NOT NULL, price REAL, ts INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS calls_ticker_ts ON calls (ticker, ts);
            """
        )
        if not _db.execute("SELECT 1 FROM watchlist LIMIT 1").fetchone():
            now = int(time.time())
            _db.executemany(
                "INSERT INTO watchlist VALUES (?, ?)",
                [(t, now + i) for i, t in enumerate(DEFAULT_WATCHLIST)],
            )
        _db.commit()
    return _db


def watchlist() -> list[str]:
    return [r["ticker"] for r in db().execute("SELECT ticker FROM watchlist ORDER BY added")]


def add_ticker(ticker: str) -> None:
    db().execute("INSERT OR IGNORE INTO watchlist VALUES (?, ?)", (ticker, int(time.time())))
    db().commit()


def remove_ticker(ticker: str) -> None:
    db().execute("DELETE FROM watchlist WHERE ticker = ?", (ticker,))
    db().commit()


def _article_id(ticker: str, title: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:90]
    return hashlib.sha1(f"{ticker}|{norm}".encode()).hexdigest()


def save_articles(ticker: str, articles: list[dict]) -> None:
    """Insert new articles; the same headline from two feeds is stored once."""
    db().executemany(
        "INSERT OR IGNORE INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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


def prune(older_than_days: int = 30) -> None:
    db().execute("DELETE FROM articles WHERE published < ?", (int(time.time()) - older_than_days * 86400,))
    db().commit()


def last_call(ticker: str) -> dict | None:
    row = db().execute("SELECT * FROM calls WHERE ticker = ? ORDER BY ts DESC, id DESC LIMIT 1", (ticker,)).fetchone()
    return dict(row) if row else None


def record_call(ticker: str, call: str, score: float, price: float | None) -> dict:
    """Append to the call log only when the call actually changes."""
    prev = last_call(ticker)
    if prev and prev["call"] == call:
        return prev
    db().execute(
        "INSERT INTO calls (ticker, call, score, price, ts) VALUES (?, ?, ?, ?, ?)",
        (ticker, call, score, price, int(time.time())),
    )
    db().commit()
    return last_call(ticker)


def call_history(limit: int = 30) -> list[dict]:
    return [dict(r) for r in db().execute("SELECT * FROM calls ORDER BY ts DESC, id DESC LIMIT ?", (limit,))]
