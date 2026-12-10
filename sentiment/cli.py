"""Review calls from a terminal or a Claude Code session.

    python -m sentiment.cli list [--status open|closed] [--review unreviewed|reviewed|confirmed|rejected|adjusted]
    python -m sentiment.cli show ID
    python -m sentiment.cli review ID confirmed|rejected|adjusted --notes "..." [--conviction N] [--horizon DAYS] [--direction long|short]
    python -m sentiment.cli close ID --reason "..."
    python -m sentiment.cli analyse

Talks to the running service over HTTP: TRADING_URL (default http://127.0.0.1:8787) and
TRADING_TOKEN (the service's API_TOKEN, needed for anything that writes).
"""

import argparse
import json
import os
import sys
from datetime import datetime

import httpx

URL = os.environ.get("TRADING_URL", "http://127.0.0.1:8787").rstrip("/")
TOKEN = os.environ.get("TRADING_TOKEN", "")


def _request(method: str, path: str, **kw):
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    try:
        r = httpx.request(method, URL + path, headers=headers, timeout=30, **kw)
    except httpx.HTTPError as e:
        sys.exit(f"Cannot reach {URL}: {e}")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        sys.exit(f"{r.status_code}: {detail}")
    return r.json()


def _day(ts: int | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else "-"


def _ret(c: dict) -> str:
    return "n/a" if c["return_pct"] is None else f"{c['return_pct']:+.1f}%"


def _review_label(c: dict) -> str:
    if c["review_status"] == "unreviewed":
        return "UNREVIEWED"
    return f"{c['review_status'].upper()} by {c['reviewer']} on {_day(c['reviewed_at'])}"


def _summary(c: dict) -> str:
    return (
        f"#{c['id']:<3} {c['direction'].upper():<5} {c['instrument']:<8} conv {c['conviction']}/5  "
        f"{c['status']:<7} opened {_day(c['created'])}  until {_day(c['expires'])}  {_ret(c):>7}  "
        f"[{_review_label(c)}]\n     {c['title']}"
    )


def _detail(c: dict) -> str:
    lines = [
        _summary(c),
        "",
        f"Entry {c['entry_price']}  last {c['last_price']}  close {c['close_price'] or '-'}  model {c['model']}",
        "Path: " + ("no daily prices yet" if not c.get("path") else
                    f"{len(c['path'])} days, peak {c['peak_pct']:+.1f}%, worst {c['worst_pct']:+.1f}%"
                    + ("" if c["excess_pct"] is None else f", {c['excess_pct']:+.1f}% vs {c['benchmark']}")),
        "",
        "THESIS",
        c["thesis"],
        "",
        "REASONING",
        *[f"  {i}. {r}" for i, r in enumerate(c["reasoning"] or [], 1)],
        "",
        f"PRICED IN: {c['priced_in'] or '-'}",
        f"INVALIDATION: {c['invalidation'] or '-'}",
        "",
        "RISKS",
        *[f"  - {r}" for r in c["risks"] or []],
        "",
        "ENGINE'S OWN CRITIQUE",
        f"  core thesis after critique: {(c['critique'] or {}).get('core_thesis') or '-'}",
        *[f"  - {r}" for r in (c["critique"] or {}).get("issues", [])],
        f"  strongest counter: {(c['critique'] or {}).get('strongest_counter') or '-'}",
        "",
        "EVIDENCE",
        *[
            f"  - {_day(e['published'])} {e['source']} ({e.get('kind') or '?'}): {e['title']}\n    {e['url']}"
            + "".join(f"\n      also {o['source']}: {o['url']}" for o in e.get("also") or [])
            for e in c["evidence"] or []
        ],
        "",
        "HISTORY",
        *[f"  {_day(e['ts'])} {e['actor']:<6} {e['kind']} {json.dumps(e['detail']) if e['detail'] else ''}" for e in c.get("events", [])],
    ]
    if c["review_notes"]:
        lines += ["", f"REVIEW NOTES: {c['review_notes']}"]
    if c["close_reason"]:
        lines += ["", f"CLOSED: {c['close_reason']}"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m sentiment.cli", description="Review trade calls")
    p.add_argument("--json", action="store_true", help="raw JSON output")
    sub = p.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="list calls")
    ls.add_argument("--status", choices=["open", "closed"])
    ls.add_argument("--review", choices=["unreviewed", "reviewed", "confirmed", "rejected", "adjusted"])

    sub.add_parser("show", help="full detail of one call").add_argument("id", type=int)

    rv = sub.add_parser("review", help="record the outcome of a review")
    rv.add_argument("id", type=int)
    rv.add_argument("verdict", choices=["confirmed", "rejected", "adjusted"])
    rv.add_argument("--notes", required=True, help="why; kept in the call's history")
    rv.add_argument("--reviewer", default="claude-code")
    rv.add_argument("--conviction", type=int)
    rv.add_argument("--horizon", type=int, dest="horizon_days")
    rv.add_argument("--direction", choices=["long", "short"])

    cl = sub.add_parser("close", help="close an open call")
    cl.add_argument("id", type=int)
    cl.add_argument("--reason", required=True)

    sub.add_parser("analyse", help="start an analyst run now")
    sub.add_parser("stats", help="performance split by review outcome")

    a = p.parse_args()
    if a.cmd == "list":
        out = _request("GET", "/api/calls", params={k: v for k, v in (("status", a.status), ("review", a.review)) if v})
        text = "\n".join(_summary(c) for c in out) or "No calls."
    elif a.cmd == "show":
        out = _request("GET", f"/api/calls/{a.id}")
        text = _detail(out)
    elif a.cmd == "review":
        body = {"verdict": a.verdict, "notes": a.notes, "reviewer": a.reviewer}
        body |= {k: v for k in ("conviction", "horizon_days", "direction") if (v := getattr(a, k)) is not None}
        out = _request("POST", f"/api/calls/{a.id}/review", json=body)
        text = _summary(out)
    elif a.cmd == "close":
        out = _request("POST", f"/api/calls/{a.id}/close", json={"reason": a.reason})
        text = _summary(out)
    elif a.cmd == "analyse":
        out = _request("POST", "/api/analyse")
        text = "Analyst run started; check `list` in a few minutes."
    else:
        out = _request("GET", "/api/state")["scorecard"]

        def table(rows: list[dict], key: str) -> list[str]:
            lines = []
            for r in rows:
                if not r["calls"]:
                    continue
                ret = "no measured returns" if r["avg_return_pct"] is None else f"avg {r['avg_return_pct']:+.1f}%  {r['winners']}/{r['measured']} positive"
                exc = "" if r["avg_excess_pct"] is None else f"  vs benchmark {r['avg_excess_pct']:+.1f}%  {r['beat_benchmark']}/{r['benchmarked']} ahead"
                lines.append(f"  {str(r[key]):<11} {r['calls']:>3} calls ({r['closed']} closed)  {ret}{exc}")
            return lines or ["  no calls yet"]

        text = "\n".join(["BY REVIEW OUTCOME", *table(out["by_review"], "review_status"), "", "BY CONVICTION", *table(out["by_conviction"], "conviction")])
    print(json.dumps(out, indent=2) if a.json else text)


if __name__ == "__main__":
    main()
