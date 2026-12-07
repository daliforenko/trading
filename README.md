# Sentiment dashboard

Tracks market mood, recent news and Reddit buzz for a watchlist and turns it into
BUY / HOLD / SELL calls. Sentiment only: no price or technical input reaches the signal.

## Run

    uv run python -m sentiment      # http://127.0.0.1:8787

Env: `PORT`, `HOST`, `REFRESH_SECONDS` (default 900), `SENTIMENT_DB` (default `data/sentiment.db`).

## How it works

| File | Role |
|---|---|
| `sentiment/sources.py` | Key-less feeds: Yahoo Finance + Google News RSS per ticker, CNBC / MarketWatch for the market, ApeWisdom for Reddit mention counts, Yahoo quotes for price context |
| `sentiment/scoring.py` | VADER + a finance lexicon; scores each headline in [-1, 1] |
| `sentiment/signals.py` | Score and call rules (documented at the top of the file) |
| `sentiment/store.py` | SQLite: watchlist, scored articles (30 days), call log |
| `sentiment/app.py` | FastAPI app, refresh loop, JSON API |
| `sentiment/static/index.html` | The dashboard |

Every call change is logged with the price at that moment, so the "since call"
column and the call log show how the calls would have played out.

## Known limits

- Reddit input is mention *volume* only (no post text), so it amplifies the news
  direction rather than having one of its own. Reddit and X/Twitter post text need API credentials.
- Lexicon scoring misreads some headlines. Swapping `scoring.score` for an LLM is the biggest quality upgrade.
- Not financial advice.
