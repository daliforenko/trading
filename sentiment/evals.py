"""Golden cases: run the analyst on dated news bundles with a known right answer.

    uv run --env-file .env python -m sentiment.evals [case ...] [--runs N]

Each case in evals/cases/*.json is a small bundle of articles as of a given day and what a good
analyst should do with it: open a call (any of a set of acceptable instruments and directions),
make no call, close an open call, or just avoid a forbidden one. Some cases also hand the critic a deliberately flawed call it
must stop, so loosening the critic shows up as a failure. A case goes through the production stages unchanged
(triage -> synthesis -> gating rules and critic); only the database and the price lookup are left out.

The scenarios are synthetic and the expected answers are judgment, so treat the score as a way to
compare prompt and model versions, not as a measure of profitability. Results are written to
evals/results/ so runs can be compared.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import analyst, llm

ROOT = Path(__file__).parent.parent / "evals"
PARALLEL = 3


def _ts(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) + 12 * 3600


def _matches(call: dict, rules: list[dict]) -> bool:
    return any(call["instrument"] in r["instruments"] and call["direction"] == r["direction"] for r in rules or [])


def _tag(c: dict) -> str:
    return f"{c['direction']} {c['instrument']}"


async def run_case(case: dict) -> dict:
    now = _ts(case["today"])
    articles = [
        {"n": i, "published": _ts(a["date"]), "source": a["source"], "title": a["title"],
         "summary": a.get("summary", ""), "key": a.get("key", False), "url": "", "kind": None, "materiality": 0}
        for i, a in enumerate(case["articles"], 1)
    ]
    by_n = {a["n"]: a for a in articles}
    for materiality, kind, _why, n in await analyst.grade(articles):
        by_n[n]["materiality"], by_n[n]["kind"] = materiality, kind
    material = sorted((a for a in articles if a["materiality"] >= 2), key=lambda a: (-a["materiality"], -a["published"]))
    keys = [a for a in articles if a["key"]]

    open_calls = [
        {**c, "created": _ts(c["opened"]), "review_status": "unreviewed", "review_notes": None}
        for c in case.get("open_calls", [])
    ]
    log: list[str] = []
    out, accepted = {}, []
    if material:
        out = await analyst.synthesise(material, open_calls, now)
        taken = {c["instrument"] for c in open_calls}
        slots = min(analyst.MAX_NEW_PER_RUN, analyst.MAX_OPEN - len(open_calls))
        accepted = await analyst.screen(out.get("calls"), {a["n"]: a for a in material}, taken, slots, log)
    closes = [
        analyst._num(u.get("call_id")) for u in out.get("open_call_updates") or [] if str(u.get("action")).lower() == "close"
    ]

    # Critic-only fixtures: flawed calls handed straight to the critic, which must stop them.
    critic_misses = []
    for raw in case.get("critic_must_reject", []):
        candidate = analyst._clean_candidate(raw, by_n)
        verdict = await analyst._critique(candidate)
        log.append(f"critic fixture {_tag(candidate)}: {verdict['verdict']} ({verdict['reject_reason'] or 'no flaw'}; priced in {verdict['priced_in']}, conviction {verdict['conviction']})")
        if verdict["verdict"] == "accept":
            critic_misses.append(_tag(candidate))

    forbidden = [_tag(c) for c in accepted if _matches(c, case.get("forbid"))]
    if case["expect"] == "call":
        ok = any(_matches(c, case["accept"]) for c in accepted)
    elif case["expect"] == "no_call":
        ok = not accepted
    elif case["expect"] == "any":  # only the forbid list and the critic fixtures decide
        ok = True
    else:  # close
        ok = case["close_call"] in closes
    return {
        "case": case["name"],
        "expect": case["expect"],
        "passed": ok and not forbidden and not critic_misses,
        "critic_let_through": critic_misses,
        "accepted": [{"call": _tag(c), "conviction": c["conviction"], "horizon_days": c["horizon_days"], "title": c["title"],
                      "critic_conviction": c["critique"]["conviction"], "priced_in": c["critique"]["priced_in"]} for c in accepted],
        "proposed": [f"{str(c.get('direction')).lower()} {str(c.get('instrument')).upper()} (conviction {c.get('conviction')})" for c in out.get("calls") or []],
        "closed": closes,
        "forbidden": forbidden,
        "key_articles_kept": f"{sum(1 for a in keys if a['materiality'] >= 2)}/{len(keys)}",
        "noise_kept": sum(1 for a in articles if not a["key"] and a["materiality"] >= 2),
        "no_call_reason": str(out.get("no_call_reason") or "")[:500],
        "log": log,
    }


async def main() -> None:
    p = argparse.ArgumentParser(prog="python -m sentiment.evals", description="Run the analyst on the golden cases")
    p.add_argument("cases", nargs="*", help="case names (default: all)")
    p.add_argument("--runs", type=int, default=1, help="repeat each case; the model is not deterministic")
    args = p.parse_args()
    if not llm.enabled():
        sys.exit("LLM is not configured (LLM_BASE_URL and LLM_API_KEY, or LITELLM_*)")

    cases = [json.loads(f.read_text()) for f in sorted((ROOT / "cases").glob("*.json"))]
    if args.cases:
        cases = [c for c in cases if c["name"] in args.cases]
    if not cases:
        sys.exit("No matching cases")

    gate = asyncio.Semaphore(PARALLEL)

    async def guarded(case: dict) -> dict:
        async with gate:
            try:
                return await run_case(case)
            except Exception as e:
                return {"case": case["name"], "expect": case["expect"], "passed": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    started = time.time()
    results = await asyncio.gather(*[guarded(c) for c in cases for _ in range(args.runs)])

    for r in results:
        got = r.get("error") or ", ".join(a["call"] for a in r["accepted"]) or "no call"
        if r.get("closed"):
            got += f"; closed call {r['closed']}"
        if r.get("critic_let_through"):
            got += f"; critic let through a flawed {', '.join(r['critic_let_through'])}"
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['case']:<34} expect {r['expect']:<8} got: {got}")
        if not r["passed"] and not r.get("error"):
            for line in [f"proposed: {', '.join(r['proposed']) or 'nothing'}", *r["log"], r["no_call_reason"] and f"no call: {r['no_call_reason']}"]:
                if line:
                    print(f"      {line[:300]}")
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} passed  model {llm.MODEL}  {time.time() - started:.0f}s")

    out = ROOT / "results" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{llm.MODEL}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": llm.MODEL, "passed": passed, "total": len(results), "results": results}, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
