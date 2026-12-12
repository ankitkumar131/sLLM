"""Prepare two reviewed, pre-split local code trees, using disk for staging."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np

from sllm.scratch.data import DEFAULT_EXCLUDES
from sllm.scratch.tokenizer import ByteBPETokenizer, load_tokenizer

EXTENSIONS = {".html", ".htm", ".css", ".scss", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"}
CODE_EXTENSIONS = EXTENSIONS | {".py", ".pyi", ".sql"}
EXCLUDES = DEFAULT_EXCLUDES | {"vendor", "generated", "out", "storybook-static"}
FILE_LIMIT = 128 * 1024
FIT_LIMIT = 4 * 1024 * 1024


def _documents(root: Path, extensions: set[str]) -> Iterator[tuple[str, str]]:
    for parent, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in EXCLUDES)
        for name in sorted(files):
            path = Path(parent) / name
            if name.startswith(".") or path.suffix.lower() not in extensions:
                continue
            if any(tag in name.lower() for tag in (".min.", ".bundle.", ".generated.")):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as handle:
                raw = handle.read(FILE_LIMIT + 1)
            if len(raw) > FILE_LIMIT or b"\0" in raw:
                continue
            try:
                text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            except UnicodeDecodeError:
                continue
            if not text.strip() or any(len(line) > 2048 for line in text.splitlines()):
                continue
            yield path.relative_to(root).as_posix(), text


def _fit_sample(db: sqlite3.Connection) -> Iterator[str]:
    # The BPE trainer holds word/pair counts even with train_from_iterator.
    # Bound that input too. Digest order avoids simply taking the first repo.
    remaining = FIT_LIMIT
    for (text,) in db.execute("SELECT text FROM docs WHERE split='train' ORDER BY sha"):
        remaining -= len(text.encode("utf-8"))
        if remaining < 0:
            break
        yield text


def _write_split(
    db: sqlite3.Connection,
    split: str,
    stage: Path,
    tokenizer: ByteBPETokenizer,
    manifest: TextIO,
) -> tuple[int, int]:
    offset = total_bytes = 0
    rows = db.execute("SELECT sha, path, text FROM docs WHERE split=? ORDER BY sha", (split,))
    with (stage / f"{split}.bin").open("wb") as handle:
        for sha, name, text in rows:
            ids = tokenizer.encode(text, add_eot=True)
            handle.write(np.asarray(ids, dtype=np.uint16).tobytes())
            record = {
                "split": split,
                "path": name,
                "sha256": sha.hex(),
                "offset": offset,
                "tokens": len(ids),
            }
            manifest.write(json.dumps(record) + "\n")
            offset += len(ids)
            total_bytes += len(text.encode("utf-8"))
    return offset, total_bytes


def prepare_frontend(
    train_dir: str | Path,
    val_dir: str | Path,
    out_dir: str | Path,
    vocab_size: int = 4096,
) -> dict:
    """Keep the original frontend-only extension policy."""
    return prepare_code(train_dir, val_dir, out_dir, vocab_size, extensions=EXTENSIONS)


def prepare_code(
    train_dir: str | Path,
    val_dir: str | Path,
    out_dir: str | Path,
    vocab_size: int = 4096,
    *,
    tokenizer_path: str | Path | None = None,
    extensions: set[str] | None = None,
) -> dict:
    """Train byte BPE or reuse one frozen local vocabulary across domain slices."""
    if extensions is None:
        extensions = CODE_EXTENSIONS
    train, val, out = (Path(p).resolve() for p in (train_dir, val_dir, out_dir))
    if not train.is_dir() or not val.is_dir():
        raise ValueError("Train and validation directories must both exist")
    for a, b in ((train, val), (train, out), (val, out)):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("Train, validation and output must be disjoint directories")

    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": "sllm-scratch-corpus-v1",
        "tokenizer_file": "tokenizer.json",
        "duplicates_removed": 0,
    }
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with closing(sqlite3.connect(stage / "stage.sqlite")) as db:
            db.execute(
                "CREATE TABLE docs(sha BLOB PRIMARY KEY, split TEXT, path TEXT, text TEXT) "
                "WITHOUT ROWID"
            )
            for split, root in (("val", val), ("train", train)):
                count = 0
                for name, text in _documents(root, extensions):
                    digest = hashlib.sha256(text.encode("utf-8")).digest()
                    row = db.execute(
                        "INSERT OR IGNORE INTO docs VALUES (?, ?, ?, ?)",
                        (digest, split, name, text),
                    )
                    count += row.rowcount
                    meta["duplicates_removed"] += 1 - row.rowcount
                if not count:
                    raise ValueError(f"No {split} documents left after filtering and deduplication")
                meta[f"{split}_files"] = count
            db.commit()

            # tokenizers can consume its iterator on another thread. Only the
            # bounded sample crosses that boundary, not the SQLite cursor.
            if tokenizer_path is not None:
                tokenizer = load_tokenizer(tokenizer_path)
                if not isinstance(tokenizer, ByteBPETokenizer):
                    raise ValueError("Expected a scratch byte-BPE tokenizer")
            else:
                tokenizer = ByteBPETokenizer.train(list(_fit_sample(db)), vocab_size)
            meta["vocab_size"] = tokenizer.vocab_size
            (stage / "tokenizer.json").write_text(
                json.dumps(tokenizer.to_dict()), encoding="utf-8"
            )
            with (stage / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
                for split in ("train", "val"):
                    tokens, size = _write_split(db, split, stage, tokenizer, manifest)
                    meta[f"{split}_tokens"] = tokens
                    meta[f"{split}_bytes"] = size
        (stage / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for name in ("tokenizer.json", "manifest.jsonl", "train.bin", "val.bin", "meta.json"):
            (stage / name).replace(out / name)
    return meta
