"""Thin wrapper around the Claude API. Set ANTHROPIC_API_KEY to enable LLM features."""
from __future__ import annotations

import os

MODEL = os.getenv("BCP_LLM_MODEL", "claude-sonnet-5-5")


def available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def complete(system: str, user: str, max_tokens: int = 1024) -> str:
    if not available():
        raise RuntimeError("ANTHROPIC_API_KEY is not set; LLM features are disabled.")
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()
