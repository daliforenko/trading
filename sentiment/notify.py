"""Telegram notifications for the moments a call needs attention.

Configured by env; without a token and chat id every send is a no-op.
  TELEGRAM_BOT_TOKEN   from @BotFather
  TELEGRAM_CHAT_ID     the chat to post to
  PUBLIC_URL           base URL of the dashboard, used for links

    python -m sentiment.notify chats    # list chats that have messaged the bot (to find the chat id)
    python -m sentiment.notify test     # send a test message
"""

import asyncio
import html
import os
import sys

import httpx

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
API = os.environ.get("TELEGRAM_API", "https://api.telegram.org").rstrip("/")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")


def enabled() -> bool:
    return bool(TOKEN and CHAT_ID)


async def send(text: str) -> bool:
    """Post an HTML-formatted message. Never raises: a failed notification must not break a run."""
    if not enabled():
        return False
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{API}/bot{TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True},
            )
            return r.status_code == 200
    except httpx.HTTPError:
        return False


def _head(call: dict) -> str:
    arrow = "▲" if call["direction"] == "long" else "▼"
    return f"{arrow} <b>{call['direction'].upper()} {html.escape(call['instrument'])}</b> · #{call['id']}"


def _link(call: dict) -> str:
    return f'\n<a href="{html.escape(PUBLIC_URL)}/#call-{call["id"]}">Open the call</a>' if PUBLIC_URL else ""


def _review(call: dict) -> str:
    return "not reviewed" if call["review_status"] == "unreviewed" else f"{call['review_status']} in review"


async def call_opened(call: dict) -> bool:
    return await send(
        f"New call, awaiting review\n{_head(call)}\n<b>{html.escape(call['title'])}</b>\n"
        f"Conviction {call['conviction']}/5 · {call['horizon_days']}-day horizon · entry {call['entry_price']}\n\n"
        f"{html.escape(call['thesis'][:700])}{_link(call)}"
    )


async def close_suggested(call: dict, reason: str) -> bool:
    return await send(
        f"The analyst would now close a call you reviewed\n{_head(call)}\n{html.escape(call['title'])}\n\n"
        f"{html.escape(reason[:700])}{_link(call)}"
    )


async def call_closed(call: dict, reason: str) -> bool:
    return await send(
        f"Call closed by the analyst ({_review(call)})\n{_head(call)}\n{html.escape(call['title'])}\n\n"
        f"{html.escape(reason[:700])}{_link(call)}"
    )


async def expiring(call: dict, days_left: int) -> bool:
    return await send(
        f"Call reaches its horizon in {days_left} day{'s' if days_left != 1 else ''} ({_review(call)})\n"
        f"{_head(call)}\n{html.escape(call['title'])}{_link(call)}"
    )


async def call_expired(call: dict, return_pct: float | None) -> bool:
    result = "" if return_pct is None else f" at {return_pct:+.1f}%"
    return await send(
        f"Call expired{result} ({_review(call)})\n{_head(call)}\n{html.escape(call['title'])}{_link(call)}"
    )


async def _chats() -> None:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(f"{API}/bot{TOKEN}/getUpdates")
    r.raise_for_status()
    seen = {}
    for u in r.json().get("result", []):
        chat = (u.get("message") or u.get("channel_post") or {}).get("chat")
        if chat:
            seen[chat["id"]] = chat.get("title") or chat.get("username") or chat.get("first_name") or ""
    if not seen:
        print("No chats yet. Send the bot a message in Telegram, then run this again.")
    for chat_id, name in seen.items():
        print(f"{chat_id}\t{name}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if not TOKEN:
        sys.exit("TELEGRAM_BOT_TOKEN is not set")
    if cmd == "chats":
        asyncio.run(_chats())
    elif cmd == "test":
        if not CHAT_ID:
            sys.exit("TELEGRAM_CHAT_ID is not set")
        print("sent" if asyncio.run(send("Test message from the trading calls service.")) else "failed")
    else:
        sys.exit(__doc__)
