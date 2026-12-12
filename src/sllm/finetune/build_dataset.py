"""Normalize instruction datasets into chat-format JSONL for SFT."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

DEFAULT_SYSTEM = (
    "You are sLLM, a concise senior software engineer. Give correct, runnable code "
    "and short explanations. Admit uncertainty instead of inventing APIs."
)


def _clean_messages(messages: Iterable[dict]) -> list[dict] | None:
    cleaned: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = str(message.get("role", "")).strip()
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            return None
        content = content.strip()
        if not content:
            continue
        cleaned.append({"role": role, "content": content})
    if len(cleaned) < 2 or cleaned[-1]["role"] != "assistant":
        return None
    if not any(message["role"] == "user" for message in cleaned):
        return None
    if cleaned[0]["role"] != "system":
        cleaned.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
    return cleaned


def normalize_record(record: dict) -> list[dict] | None:
    """Accept chat, Alpaca, prompt/completion, or Q&A records."""
    if not isinstance(record, dict):
        return None
    if isinstance(record.get("messages"), list):
        return _clean_messages(record["messages"])

    instruction = record.get("instruction") or record.get("prompt") or record.get("question")
    answer = record.get("output") or record.get("completion") or record.get("answer")
    extra_input = record.get("input") or record.get("context")
    if isinstance(instruction, str) and isinstance(answer, str):
        user = instruction.strip()
        if isinstance(extra_input, str) and extra_input.strip():
            user = f"{user}\n\n{extra_input.strip()}"
        system = record.get("system") if isinstance(record.get("system"), str) else DEFAULT_SYSTEM
        return _clean_messages(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ]
        )
    return None


def _read_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        raise ValueError(f"{path}: expected a JSON list of objects")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({exc})") from exc
            if isinstance(item, dict):
                records.append(item)
    return records


def build_dataset(
    inputs: list[str | Path],
    out_dir: str | Path,
    include_seed: bool = False,
    val_ratio: float = 0.05,
    min_chars: int = 20,
    max_chars: int = 16000,
    max_examples: int = 0,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    from sllm.config import project_root

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sources = [Path(p) for p in inputs]
    seed_path = project_root() / "data" / "datasets" / "seed_examples.jsonl"
    if include_seed and seed_path.exists():
        sources.append(seed_path)

    seen: set[str] = set()
    examples: list[list[dict]] = []
    dropped = 0
    for source in sources:
        for record in _read_records(source):
            messages = normalize_record(record)
            if not messages:
                dropped += 1
                continue
            text = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            if len(text) > max_chars or len(messages[-1]["content"]) < min_chars:
                dropped += 1
                continue
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if digest in seen:
                dropped += 1
                continue
            seen.add(digest)
            examples.append(messages)

    rng = random.Random(seed)
    rng.shuffle(examples)
    if max_examples and len(examples) > max_examples:
        examples = examples[:max_examples]

    val_size = max(1, int(round(len(examples) * val_ratio))) if len(examples) > 20 else 0
    val = examples[:val_size]
    train = examples[val_size:]

    def write_jsonl(path: Path, rows: list[list[dict]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"messages": row}, ensure_ascii=False) + "\n")

    write_jsonl(out_path / "train.jsonl", train)
    write_jsonl(out_path / "val.jsonl", val)
    stats = {
        "sources": [str(s) for s in sources],
        "kept": len(examples),
        "train": len(train),
        "val": len(val),
        "dropped": dropped,
        "train_file": str(out_path / "train.jsonl"),
        "val_file": str(out_path / "val.jsonl"),
    }
    (out_path / "stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    if verbose:
        print(
            f"Wrote {stats['train']} train / {stats['val']} val examples "
            f"({stats['dropped']} dropped) to {out_path}"
        )
    return stats
