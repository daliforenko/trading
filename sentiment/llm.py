"""Minimal client for an OpenAI-compatible chat endpoint (LiteLLM in front of Qwen).

Configured by env:
  LLM_BASE_URL   e.g. https://litellm.example/v1
  LLM_API_KEY    LiteLLM virtual key
  LLM_MODEL      default qwen4-35b-a3b
  LLM_PROXY      optional HTTP proxy for LLM requests only (the tailscale sidecar in the cluster)
"""

import json
import os
import re

import httpx

# LITELLM_* are accepted as fallbacks, so a plain LiteLLM .env works unchanged.
BASE_URL = (os.environ.get("LLM_BASE_URL") or os.environ.get("LITELLM_BASE_URL") or "").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
MODEL = os.environ.get("LLM_MODEL", "qwen4-35b-a3b")
PROXY = os.environ.get("LLM_PROXY") or None

_THINK = re.compile(r"<think>.*?</think>", re.S)


def enabled() -> bool:
    return bool(BASE_URL and API_KEY)


def _parse(text: str) -> dict:
    text = _THINK.sub("", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])


async def chat_json(system: str, user: str, max_tokens: int = 4096, thinking: bool = False) -> dict:
    """One chat completion that must come back as a JSON object.

    `thinking` turns the model's reasoning phase on. Reasoning tokens count against max_tokens, so a
    thinking call needs a generous budget or the answer never arrives; if it still comes back empty
    or unparseable, the call is retried once without thinking.
    """
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    optional = ["chat_template_kwargs", "response_format"]  # dropped one by one if the backend rejects them
    last: Exception | None = None
    parse_failures = 0
    async with httpx.AsyncClient(proxy=PROXY, timeout=600) as client:
        while parse_failures < 2:
            r = await client.post(
                f"{BASE_URL}/chat/completions", json=payload, headers={"Authorization": f"Bearer {API_KEY}"}
            )
            if r.status_code == 400 and optional:
                payload.pop(optional.pop(), None)
                continue
            r.raise_for_status()
            try:
                return _parse(r.json()["choices"][0]["message"].get("content"))
            except (ValueError, KeyError, IndexError) as e:
                last = e
                parse_failures += 1
                if "chat_template_kwargs" in payload:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
    raise RuntimeError(f"model did not return valid JSON: {last}")
