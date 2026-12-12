"""Retrieval metrics (hit@k, MRR) and optional generation samples."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Iterable

from rich.console import Console
from rich.table import Table

from sllm.config import get, resolve_path
from sllm.rag.retriever import Retriever


def _matches(path: str, expected: str) -> bool:
    expected = expected.replace("\\", "/")
    return (
        path == expected
        or path.endswith("/" + expected)
        or path.split("/")[-1] == expected
    )


def load_qa(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            item = json.loads(line)
            if not item.get("question"):
                raise ValueError(f"{path}:{line_number}: missing 'question'")
            files = item.get("files") or item.get("file")
            if isinstance(files, str):
                files = [files]
            if not files:
                raise ValueError(f"{path}:{line_number}: missing 'files'")
            item["files"] = files
            rows.append(item)
    return rows


def eval_retrieval(
    cfg: dict,
    qa_file: str | Path,
    collection: str | None = None,
    k_values: Iterable[int] | None = None,
) -> dict:
    qa_path = Path(qa_file)
    if not qa_path.is_absolute():
        qa_path = resolve_path(cfg, qa_path)
    rows = load_qa(qa_path)
    k_values = sorted(set(int(k) for k in (k_values or get(cfg, "eval.k_values", [1, 3, 5]))))
    top_k = max(k_values)
    collection = collection or get(cfg, "rag.collection", "default")

    retriever = Retriever(cfg)
    hits_at: dict[int, int] = {k: 0 for k in k_values}
    reciprocal_ranks: list[float] = []
    misses: list[dict] = []

    try:
        for row in rows:
            hits = retriever.retrieve(
                row["question"], collection=collection, top_k=top_k, use_mmr=False
            )
            rank = None
            for index, hit in enumerate(hits, start=1):
                if any(_matches(hit.path, expected) for expected in row["files"]):
                    rank = index
                    break
            if rank is not None:
                for k in k_values:
                    if rank <= k:
                        hits_at[k] += 1
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
                misses.append(
                    {
                        "question": row["question"],
                        "expected": row["files"],
                        "retrieved": [hit.path for hit in hits],
                    }
                )
    finally:
        retriever.close()

    total = len(rows)
    metrics = {
        "questions": total,
        "collection": collection,
        **{f"hit@{k}": hits_at[k] / total for k in k_values},
        "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "misses": misses,
    }

    table = Table(title=f"Retrieval evaluation ({total} questions, '{collection}')")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k in k_values:
        table.add_row(f"hit@{k}", f"{metrics[f'hit@{k}']:.2%}")
    table.add_row("MRR", f"{metrics['mrr']:.3f}")
    Console().print(table)
    if misses:
        print(f"{len(misses)} question(s) retrieved none of the expected files:")
        for miss in misses[:5]:
            print(f"  - {miss['question']}")
            print(f"    expected: {miss['expected']}")
            print(f"    got:      {miss['retrieved']}")
    return metrics


def eval_generation(
    cfg: dict,
    qa_file: str | Path,
    collection: str | None = None,
    limit: int = 10,
    output_file: str | Path | None = None,
) -> Path:
    from sllm.chat.chat import ChatSession

    qa_path = Path(qa_file)
    if not qa_path.is_absolute():
        qa_path = resolve_path(cfg, qa_path)
    rows = load_qa(qa_path)[:limit]
    collection = collection or get(cfg, "rag.collection", "default")
    out_path = Path(output_file) if output_file else resolve_path(
        cfg, "data/eval/answers.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    session = ChatSession(cfg, collection=collection, use_rag=True)
    try:
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                print(f"\nQ: {row['question']}")
                answer = session.ask(row["question"])
                handle.write(
                    json.dumps(
                        {
                            "question": row["question"],
                            "expected_files": row["files"],
                            "answer": answer,
                            "sources": [hit.path for hit in session.last_hits],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        session.close()
    print(f"\nSaved answers to {out_path}")
    return out_path
