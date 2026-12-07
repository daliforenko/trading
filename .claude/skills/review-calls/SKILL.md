---
name: review-calls
description: Go through the trade calls the analyst has proposed, validate each one independently, and record the user's verdict. Use when asked to review, validate, go over or check the calls.
---

# Reviewing calls

The service proposes a few longer-term calls from technology news. A call counts as reviewed only
after the user has looked at it with you and decided. Your job is to do the checking they would
otherwise do by hand, argue both sides honestly, and record their decision.

## Setup

The CLI talks to the running service:

    export TRADING_URL=https://trading.danils.org   # or http://127.0.0.1:8787 for a local run
    export TRADING_TOKEN=...                         # the service's API_TOKEN; ask the user if unset

    uv run python -m sentiment.cli list --status open --review unreviewed
    uv run python -m sentiment.cli show ID
    uv run python -m sentiment.cli stats

## For each unreviewed call

1. Read it in full with `show ID`: thesis, causal chain, evidence, the engine's own critique.
2. Check the evidence. Open the cited articles. Are they saying what the call claims? Fact or rumor?
   Is the source primary (advisory, filing, paper) or a report about a report?
3. Look for what the engine did not see. Search for independent confirmation, for rebuttals, and for
   anything published after the call was opened. The engine only reads headlines and summaries from
   its feed list; you can read the full text and the primary source.
4. Test the chain link by link. Which step is the weakest? Is the instrument the right way to express
   the idea? Is the horizon plausible for the mechanism?
5. Check whether it is already priced in: how has the instrument moved since the news broke?
6. Tell the user what you found: what holds, what does not, and your recommendation. Ask where their
   domain knowledge says otherwise. The decision is theirs.

## Recording the verdict

Only after the user has decided. Write notes that will make sense in three months: what was checked
and why the verdict follows.

    uv run python -m sentiment.cli review ID confirmed --notes "..."
    uv run python -m sentiment.cli review ID rejected  --notes "..."
    uv run python -m sentiment.cli review ID adjusted  --notes "..." [--conviction N] [--horizon DAYS] [--direction long|short]
    uv run python -m sentiment.cli close ID --reason "..."

- `rejected` does not delete the call. It stays tracked to its horizon so the stats can show whether
  rejecting it was right, and the analyst is told not to propose it again.
- The engine never closes a reviewed call by itself; it leaves a "would now close" note. Raise those
  with the user when you see them in `show`.
- Never record a verdict the user has not given, and never bulk-confirm.
