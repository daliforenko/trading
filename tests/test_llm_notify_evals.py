import json

import httpx
import pytest

from sentiment import evals, llm, notify

from .conftest import run

# --- llm ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ['{"a": 1}', '<think>{"wrong": 0}</think>```json\n{"a": 1}\n```', 'Sure! {"a": 1} hope that helps'],
)
def test_json_is_found_inside_model_output(text):
    assert llm._parse(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", None, "no json here", "<think>{}</think>", "{broken"])
def test_output_without_json_is_an_error(text):
    with pytest.raises(ValueError):
        llm._parse(text)


def fake_endpoint(monkeypatch, responder):
    """Route llm.chat_json's HTTP client to `responder(payload) -> httpx.Response`; returns the payloads sent."""
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        seen.append(payload)
        assert request.headers["authorization"] == "Bearer key"
        return responder(payload)

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "BASE_URL", "http://llm.test/v1")
    monkeypatch.setattr(llm, "API_KEY", "key")
    return seen


def reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_an_empty_thinking_answer_is_retried_without_thinking(monkeypatch):
    seen = fake_endpoint(monkeypatch, lambda p: reply('{"ok": true}' if not p["chat_template_kwargs"]["enable_thinking"] else ""))
    assert run(llm.chat_json("s", "u", thinking=True)) == {"ok": True}
    assert [p["chat_template_kwargs"]["enable_thinking"] for p in seen] == [True, False]


def test_unparseable_output_gives_up_after_one_retry(monkeypatch):
    seen = fake_endpoint(monkeypatch, lambda p: reply("still not json"))
    with pytest.raises(RuntimeError, match="valid JSON"):
        run(llm.chat_json("s", "u"))
    assert len(seen) == 2


def test_a_backend_that_rejects_optional_fields_gets_them_dropped(monkeypatch):
    def responder(p):
        return httpx.Response(400) if "response_format" in p or "chat_template_kwargs" in p else reply('{"ok": 1}')

    seen = fake_endpoint(monkeypatch, responder)
    assert run(llm.chat_json("s", "u")) == {"ok": 1}
    assert len(seen) == 3 and "response_format" not in seen[-1]


def test_other_http_errors_are_raised(monkeypatch):
    fake_endpoint(monkeypatch, lambda p: httpx.Response(500))
    with pytest.raises(httpx.HTTPStatusError):
        run(llm.chat_json("s", "u"))


# --- notify ---------------------------------------------------------------------------------

CALL = {"id": 7, "direction": "short", "instrument": "BTC-USD", "title": "Weak <ECC> & slow", "thesis": "A <b>thesis</b>",
        "conviction": 3, "horizon_days": 30, "entry_price": 47000.0, "review_status": "unreviewed"}


def test_nothing_is_sent_without_a_bot(monkeypatch):
    monkeypatch.setattr(notify, "TOKEN", "")
    assert run(notify.send("hi")) is False


def test_messages_escape_html_and_link_to_the_call(sent, monkeypatch):
    monkeypatch.setattr(notify, "PUBLIC_URL", "https://trading.test")
    run(notify.call_opened(CALL))
    assert "Weak &lt;ECC&gt; &amp; slow" in sent[0] and "A &lt;b&gt;thesis&lt;/b&gt;" in sent[0]
    assert '<a href="https://trading.test/#call-7">' in sent[0] and "SHORT BTC-USD" in sent[0]


def test_a_failed_send_never_raises(monkeypatch):
    def boom(**kw):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(notify, "TOKEN", "t")
    monkeypatch.setattr(notify, "CHAT_ID", "1")
    monkeypatch.setattr(notify.httpx, "AsyncClient", boom)
    assert run(notify.send("hi")) is False


def test_expiry_messages_say_how_it_stands(sent):
    run(notify.expiring({**CALL, "review_status": "confirmed"}, 1))
    run(notify.call_expired(CALL, -4.25))
    assert "in 1 day (confirmed in review)" in sent[0]
    assert "expired at -4.2% (not reviewed)" in sent[1] or "expired at -4.3% (not reviewed)" in sent[1]


# --- golden cases ---------------------------------------------------------------------------

CASES = sorted((evals.ROOT / "cases").glob("*.json"))


def test_there_are_golden_cases():
    assert len(CASES) >= 8


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_golden_case_is_well_formed(path):
    case = json.loads(path.read_text())
    assert case["name"] == path.stem and case["expect"] in ("call", "no_call", "close", "any")
    assert case["articles"] and all({"date", "source", "title", "summary"} <= a.keys() for a in case["articles"])
    assert all(a["date"] <= case["today"] for a in case["articles"])
    if case["expect"] == "call":
        assert case["accept"]
    if case["expect"] == "close":
        assert case["close_call"] in [c["id"] for c in case["open_calls"]]
    for rule in case.get("accept", []) + case.get("forbid", []):
        assert rule["instruments"] and rule["direction"] in ("long", "short")
    for flawed in case.get("critic_must_reject", []):
        assert all(1 <= n <= len(case["articles"]) for n in flawed["article_ids"])


def test_matching_needs_both_instrument_and_direction():
    rules = [{"instruments": ["MU", "SNDK"], "direction": "long"}]
    assert evals._matches({"instrument": "MU", "direction": "long"}, rules)
    assert not evals._matches({"instrument": "MU", "direction": "short"}, rules)
    assert not evals._matches({"instrument": "NVDA", "direction": "long"}, rules)
    assert not evals._matches({"instrument": "MU", "direction": "long"}, None)
