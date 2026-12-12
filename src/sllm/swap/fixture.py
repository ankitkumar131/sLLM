"""A deliberately closed-world two-skill task. Nothing here applies or executes code."""

from __future__ import annotations

import hashlib
import json
import re
from uuid import uuid4

BUTTONS = {"Save": "commit", "Back": "prev"}
DOMAINS = ("frontend", "testing")


def plan(label: str) -> dict:
    if label not in BUTTONS:
        raise ValueError("Expected a Save or Back button fixture")
    return {
        "schema": "plan.v1",
        "runId": uuid4().hex,
        "goal": {"op": "fixture.button-test", "label": label},
        "steps": [
            {
                "id": "ui",
                "domain": "frontend",
                "needs": [],
                "path": "Button.html",
                "accept": "button label and stable id",
            },
            {
                "id": "test",
                "domain": "testing",
                "needs": ["ui"],
                "path": "Button.test.js",
                "accept": "selector matches generated id",
            },
        ],
    }


def examples(domain: str) -> list[tuple[str, str]]:
    if domain == "frontend":
        return [
            (f"<!-- {label} -->\n<button", f' id="{key}">{label}</button>')
            for label, key in BUTTONS.items()
        ]
    if domain == "testing":
        return [(f"// id={key}\n", f'assert.ok(ui("#{key}"));') for key in BUTTONS.values()]
    raise ValueError("Unknown fixture specialist")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _button_id(text: str, label: str) -> str:
    match = re.fullmatch(r'<button id="([a-z]+)">([A-Za-z]+)</button>', text)
    if not match or match[2] != label or match[1] != BUTTONS[label]:
        raise ValueError("Frontend output did not satisfy the button contract")
    return match[1]


def handoff(job: dict, index: int, text: str, previous: dict | None) -> dict:
    """Derive facts and status from verified output, not from model-authored JSON."""
    step = job["steps"][index]
    if index == 0:
        if previous is not None:
            raise ValueError("The first step cannot have a predecessor")
        key = _button_id(text, job["goal"]["label"])
    else:
        key = verify_handoff(job, 0, previous, None)
        if text != f'assert.ok(ui("#{key}"));':
            raise ValueError("Test output did not match the actual selector")
    return {
        "schema": "handoff.v1",
        "planHash": digest(canonical(job)),
        "previousHash": digest(canonical(previous)) if previous else None,
        "step": step["id"],
        "status": "verified_fixture",
        "artifacts": [{"path": step["path"], "op": "create", "text": text, "sha256": digest(text)}],
        "checks": [step["accept"]],
        "assumptions": ["fixture only; no code executed"],
        "openQuestions": [],
        "facts": {"buttonId": key},
        "next": "test" if index == 0 else None,
    }


def verify_handoff(job: dict, index: int, envelope: dict | None, previous: dict | None) -> str:
    """Validate the exact envelope, including its fact against the inline artifact."""
    if not isinstance(envelope, dict) or len(canonical(envelope)) > 4096:
        raise ValueError("Missing or oversized handoff")
    try:
        text = envelope["artifacts"][0]["text"]
        if not isinstance(text, str) or envelope != handoff(job, index, text, previous):
            raise ValueError("Inconsistent handoff")
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError("Malformed handoff") from exc
    return envelope["facts"]["buttonId"]


def prompt(job: dict, index: int, previous: dict | None) -> str:
    if index == 0:
        return f"<!-- {job['goal']['label']} -->\n<button"
    # The only cross-step value seen by the testing model is this verified ID.
    return f"// id={verify_handoff(job, 0, previous, None)}\n"
