"""Cheap paired screen for literal next spans, not a code execution benchmark."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

from sllm.scratch.tokenizer import ScratchTokenizer
from sllm.swap.fixture import canonical, digest


def score_prefixes(
    cases: Path,
    tok: ScratchTokenizer,
    context: int,
    stream: Callable[[list[int], int], Iterator[int]],
    limit: int,
) -> dict:
    """One fixed token limit for all rows; never condition generation on a gold answer."""
    if not 1 <= limit <= 64:
        raise ValueError("Expected a generation limit of 1–64 tokens")
    predictions = {}
    model_hits = baseline_hits = 0
    wins, losses = [], []
    with cases.open(encoding="utf-8-sig") as rows:
        for n, line in enumerate(rows, 1):
            if n > 500 or len(line) > 16384:
                raise ValueError(
                    "Split batches at 500 cases; use at most 16,384 characters per row"
                )
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or row.keys() != {"id", "prefix", "expected", "baseline"}
                or not all(isinstance(value, str) for value in row.values())
                or not row["id"]
                or row["id"] in predictions
                or not row["expected"]
            ):
                raise ValueError(f"Invalid or duplicate case on line {n}")
            prefix = row["prefix"]
            ids = tok.encode(prefix)
            if not 1 <= len(ids) <= min(192, context - limit) or tok.decode(ids) != prefix:
                raise ValueError(f"Invalid or oversized prompt on line {n}; no truncation")
            target = row["expected"]
            expected_ids = tok.encode(target)
            if len(expected_ids) > limit or tok.decode(expected_ids) != target:
                raise ValueError(f"Unrepresentable or oversized expected span on line {n}")

            output = []
            for token in stream(ids, limit):
                if token == tok.eot_id:
                    break
                output.append(token)
            key = row["id"]
            predictions[key] = output
            hit = tok.decode(output, skip_special=False).startswith(target)
            baseline_hit = row["baseline"].startswith(target)
            model_hits += hit
            baseline_hits += baseline_hit
            if hit != baseline_hit:
                (wins if hit else losses).append(key)
    count = len(predictions)
    if not count:
        raise ValueError("No evaluation cases")
    return {
        "metric": "greedy_next_span",
        "cases": count,
        "modelHits": model_hits,
        "baselineHits": baseline_hits,
        "gainPercentagePoints": round(100 * (model_hits - baseline_hits) / count, 2),
        "wins": wins,
        "losses": losses,
        "tokenHash": digest(canonical(predictions)),
    }
