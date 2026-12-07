import asyncio

import pytest

from sentiment import analyst, llm, notify, store


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A fresh SQLite database per test."""
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(store, "_db", None)
    yield store.db()
    store._db.close()


class FakeLLM:
    """Stands in for llm.chat_json: answers by stage, and records what it was asked."""

    def __init__(self):
        self.triage = None  # callable(user_text) -> dict, default: grade everything 2 / fact
        self.synthesis = {"developments": [], "calls": [], "open_call_updates": []}
        self.critic = {"weak_legs": [], "core_thesis": "core", "fatal": "none", "priced_in": "no", "conviction": 4}
        self.digest = {"is_article": True, "digest": "digest text"}
        self.calls: list[tuple[str, str, dict]] = []

    def count(self, stage: str) -> int:
        return sum(1 for s, _, _ in self.calls if s == stage)

    async def chat_json(self, system, user, max_tokens=4096, thinking=False):
        if system == analyst.TRIAGE_SYSTEM:
            stage = "triage"
            if self.triage:
                out = self.triage(user)
            else:
                import re
                out = {"items": [{"id": int(n), "materiality": 2, "kind": "fact", "why": "w"} for n in re.findall(r"^\[(\d+)\]", user, re.M)]}
        elif system == analyst.SYNTHESIS_SYSTEM:
            stage, out = "synthesis", self.synthesis
        elif system == analyst.CRITIC_SYSTEM:
            stage, out = "critic", self.critic(user) if callable(self.critic) else self.critic
        elif system == analyst.DIGEST_SYSTEM:
            stage, out = "digest", self.digest
        else:
            raise AssertionError("unexpected system prompt")
        self.calls.append((stage, user, {"thinking": thinking, "max_tokens": max_tokens}))
        return out


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "chat_json", fake.chat_json)
    monkeypatch.setattr(llm, "BASE_URL", "http://llm.test")
    monkeypatch.setattr(llm, "API_KEY", "key")
    return fake


@pytest.fixture
def sent(monkeypatch):
    """Capture notifications instead of sending them."""
    messages: list[str] = []

    async def send(text):
        messages.append(text)
        return True

    monkeypatch.setattr(notify, "send", send)
    return messages


def run(coro):
    return asyncio.run(coro)


def article(n, title="Fab fire halts DRAM output", **kw):
    return {"n": n, "published": 1_800_000_000, "source": "Reuters", "title": title, "summary": "s", "url": "https://example.com/a", "kind": "fact", **kw}


def proposal(**kw):
    return {
        "instrument": "MU", "direction": "long", "horizon_days": 45, "conviction": 4, "title": "DRAM shortage lifts Micron",
        "thesis": "Supply is offline and prices rise.", "reasoning": ["a", "b"], "risks": ["r"], "invalidation": "i",
        "priced_in": "partly", "article_ids": [1], **kw,
    }
