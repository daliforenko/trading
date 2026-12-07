# Trading calls

Reads technology, security, infrastructure and market news, connects it into developments, and has
an LLM derive a **few longer-term trade calls** (a week or more) from their real-world implications.
Every call is stored with its causal chain and evidence, and carries a review state so calls you
have validated yourself are kept apart from ones you have not.

## How a call is made

Once a day (`ANALYST_INTERVAL_HOURS`) the analyst in `sentiment/analyst.py` runs three LLM stages:

1. **Triage**: every new article is graded 0-3 for materiality and tagged fact / rumor / analysis / opinion.
2. **Synthesis**: the material articles of the last 10 days are read together with the open calls.
   The model groups them into developments and proposes calls: instrument, direction, horizon,
   conviction, causal chain, what is priced in, risks, what would prove it wrong, and the articles it relies on.
3. **Critique**: a sceptical second pass attacks each candidate; rejected ones are dropped.

Code enforces the limits: horizon of at least 7 days, conviction of at least 3 after critique, at most
2 new calls per run and 8 open, one open call per instrument, and a symbol that has a live price.
Most runs are expected to produce no call. The run log on the dashboard shows what was dropped and why.

## Reviewing calls

Calls start as `unreviewed`. Open a Claude Code session in this repo and ask it to review the calls
(the `review-calls` skill), or use the CLI directly:

    export TRADING_URL=https://trading.danils.org TRADING_TOKEN=...
    uv run python -m sentiment.cli list --review unreviewed
    uv run python -m sentiment.cli show 3
    uv run python -m sentiment.cli review 3 confirmed --notes "Read the advisory; chain holds."
    uv run python -m sentiment.cli stats

Verdicts are `confirmed`, `rejected` or `adjusted` (change conviction, horizon or direction). Each is
stored with reviewer, date and notes, and appended to the call's history. A rejected call stays
tracked to its horizon, so the stats can compare returns of confirmed, rejected and unreviewed calls.
The engine never closes a reviewed call; it only notes that it would.

## Run

    uv run python -m sentiment      # http://127.0.0.1:8787

| Env | Meaning |
|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY` | OpenAI-compatible endpoint (LiteLLM). Without them the analyst is off. |
| `LLM_MODEL` | Default `qwen4-35b-a3b` |
| `LLM_PROXY` | HTTP proxy for LLM requests only |
| `API_TOKEN` | Bearer token required for every write. Set it whenever the service is not on localhost. |
| `ANALYST_INTERVAL_HOURS` | Default 24 |
| `ANALYST_MIN_CONVICTION`, `ANALYST_MAX_NEW_CALLS`, `ANALYST_MAX_OPEN_CALLS` | Defaults 3, 2, 8 |
| `ANALYST_PROFILE` | Who the analyst works for; shapes what it looks for |
| `TRADING_DB` | SQLite path, default `data/trading.db` |
| `HOST`, `PORT`, `REFRESH_SECONDS` | Server and price/news refresh settings |

## Layout

| File | Role |
|---|---|
| `sentiment/analyst.py` | Triage, synthesis, critique, and the rules that gate a call |
| `sentiment/llm.py` | OpenAI-compatible JSON chat client |
| `sentiment/sources.py` | Feeds: tech/security/policy (analyst), per-ticker and market news, Reddit mention counts, prices |
| `sentiment/store.py` | SQLite: articles, calls, call history, analyst runs, watchlist |
| `sentiment/app.py` | FastAPI app, refresh and analyst loops, JSON API |
| `sentiment/cli.py` | Review CLI |
| `sentiment/scoring.py`, `signals.py` | Lexicon sentiment for the watchlist context panel (not used for calls) |
| `sentiment/static/index.html` | Dashboard |

## Limits

- The analyst sees headlines and feed summaries, not full articles. Review is where the full text gets read.
- Returns are hypothetical, measured from the price when the call was recorded.
- Not financial advice.
