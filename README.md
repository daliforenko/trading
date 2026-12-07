# Trading calls

Reads technology, security, infrastructure and market news, connects it into developments, and has
an LLM derive a **few longer-term trade calls** (a week or more) from their real-world implications.
Every call is stored with its causal chain and evidence, and carries a review state so calls you
have validated yourself are kept apart from ones you have not.

## How a call is made

Once a day (`ANALYST_INTERVAL_HOURS`) the analyst in `sentiment/analyst.py` runs these LLM stages:

1. **Triage**: every new article is graded 0-3 for materiality and tagged fact / rumor / analysis / opinion.
   Material articles (grade 2-3) are then **read in full** and condensed to a digest of their facts;
   pages that are blocked or paywalled stay on their feed summary.
2. **Synthesis**: the material articles of the last 10 days are read together with the open calls.
   The model groups them into developments and proposes calls: instrument, direction, horizon,
   conviction, causal chain, what is priced in, risks, what would prove it wrong, and the articles it relies on.
3. **Critique**: a second pass strikes the weak arguments, restates what survives, names a specific
   fatal flaw or none, and says how much is priced in. Code turns those answers into accept or reject.
   A call the critic doubts but cannot fault is kept at the critic's lower conviction, and the critic
   sets the horizon rather than rejecting a thesis for being slow.

Code enforces the limits: horizon of at least 7 days, proposer conviction of at least 3, at most
2 new calls per run and 8 open, one open call per instrument, and a symbol that has a live price.
Most runs are expected to produce no call. The run log on the dashboard shows what was dropped and why.

## Golden cases

`evals/cases/*.json` are dated news bundles with the right answer: open a call (a set of acceptable
instruments and directions), make no call, close an open call, or avoid a forbidden one. Some also
hand the critic a deliberately flawed call it must stop. They run through the production stages:

    uv run --env-file .env python -m sentiment.evals [case ...] [--runs N]

Run it before and after any change to the prompts, the gating rules or the model, with `--runs 3`
or more: the model is not deterministic and a single run is noise. Results are saved to
`evals/results/`. The scenarios are synthetic and the expected answers are judgment, so the score
compares versions; it does not measure profitability.

## Tests

    uv run pytest

Unit tests cover the gating rules, the critic's verdict logic, review and close transitions, the
token check, feed parsing, the public-address guard and the performance maths. They use a fake model
and no network, and run in CI on every push; a tag only becomes an image if they pass. They check
that the rules are enforced, not that the model's calls are good: that is what the golden cases are for.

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

## Measuring calls

Every open call gets one price per day, with QQQ's price alongside for equities (crypto has no
benchmark). From that path each call shows its return, its excess over the benchmark, its peak and
its worst point. The scorecard on the dashboard (`python -m sentiment.cli stats`) averages these by
review outcome, to show whether your review adds value over the raw engine, and by conviction, to
show whether conviction means anything.

## Notifications

With a Telegram bot configured, the service posts when a call is opened, when the analyst closes a
call or would close one you reviewed, three days before a call reaches its horizon, and when it
expires. Each links to the call on the dashboard. `python -m sentiment.notify chats` lists the chats
that have messaged the bot (to find the chat id); `python -m sentiment.notify test` sends a test.

## Run

    uv run python -m sentiment      # http://127.0.0.1:8787

| Env | Meaning |
|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY` | OpenAI-compatible endpoint (LiteLLM). Without them the analyst is off. |
| `LLM_MODEL` | Default `qwen4-35b-a3b` |
| `LLM_PROXY` | HTTP proxy for LLM requests only |
| `API_TOKEN` | Bearer token required for every write. Set it whenever the service is not on localhost. |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram notifications; off when unset |
| `PUBLIC_URL` | Dashboard URL used for links in notifications |
| `ANALYST_INTERVAL_HOURS` | Default 24 |
| `ANALYST_MIN_CONVICTION`, `ANALYST_MAX_NEW_CALLS`, `ANALYST_MAX_OPEN_CALLS` | Defaults 3, 2, 8 |
| `ANALYST_MIN_CRITIC_CONVICTION` | Default 2: the lowest critic conviction a call survives with |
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
| `sentiment/notify.py` | Telegram notifications |
| `sentiment/evals.py`, `evals/cases/` | Golden cases and their runner |
| `sentiment/scoring.py`, `signals.py` | Lexicon sentiment for the watchlist context panel (not used for calls) |
| `sentiment/static/index.html` | Dashboard |

## Limits

- The analyst reads the full text of material articles where the site allows it (about three in four);
  the rest are judged on headline and feed summary. Article links are fetched only if they resolve to
  public addresses.
- Returns are hypothetical, measured from the price when the call was recorded.
- Not financial advice.
