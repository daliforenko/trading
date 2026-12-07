# trading

A service that reads technology news, has an LLM (Qwen through LiteLLM) derive a few longer-term
trade calls with an explicit causal chain, and stores them for review. Deployed in the homelab
(`~/homelab/kubernetes-homelab`, `apps/tools/trading`). See README.md for the layout.

- Run locally: `uv run python -m sentiment` (port 8787). Without `LLM_BASE_URL` / `LLM_API_KEY` the
  analyst is off and only the sentiment context works.
- Reviewing calls with the user: use the `review-calls` skill. A call's `review_status` and its
  `call_events` history are the record of what the user validated; never write to them except to
  record a verdict the user gave.
- The intent is few calls with a horizon of a week or more. Limits live in `sentiment/analyst.py`
  and are enforced in code, not left to the model.
- Before changing prompts, gating rules or the model, run the golden cases
  (`uv run --env-file .env python -m sentiment.evals --runs 3`) and compare with the last file in
  `evals/results/`. Asking the critic for a verdict outright makes it reject nearly everything; keep
  the verdict in code.
- `uv run pytest` must pass before committing; add a test with any change to a gating rule.
- Release: push a `v*` tag; the workflow publishes `ghcr.io/daliforenko/trading:<version>`; bump the
  image tag in the homelab repo.
