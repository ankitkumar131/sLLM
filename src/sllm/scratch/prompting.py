"""Prompt format shared by from-scratch SFT and inference."""

from __future__ import annotations

ROLE_TITLES = {"system": "System", "user": "User", "assistant": "Assistant"}


def format_turn(role: str, content: str) -> str:
    title = ROLE_TITLES.get(role, role.title())
    return f"### {title}\n{content.strip()}\n\n"


def build_inference_prompt(
    system: str, question: str, context: str | None = None
) -> str:
    parts = [format_turn("system", system)]
    if context:
        parts.append(format_turn("context", context))
    parts.append(format_turn("user", question))
    parts.append("### Assistant\n")
    return "".join(parts)
