"""Build a token stream for from-scratch pretraining."""

from __future__ import annotations

import array
import json
import time
from pathlib import Path

import numpy as np

from sllm.config import project_root
from sllm.scratch.tokenizer import CharTokenizer

CODE_EXTENSIONS = [
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".kt",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".scala",
    ".sh",
    ".ps1",
    ".sql",
    ".md",
    ".mdx",
    ".rst",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
]

DEFAULT_EXCLUDES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "dist",
    "build",
    "target",
    "coverage",
    ".next",
    ".nuxt",
    "models",
    "data/index",
    "data/scratch",
}


def _read_text(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None
    text = raw.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def collect_local_texts(
    paths: list[str | Path],
    extensions: list[str],
    max_file_kb: int,
    max_bytes: int,
    excludes: set[str] | None = None,
) -> list[tuple[str, str]]:
    excludes = excludes or DEFAULT_EXCLUDES
    allowed = {ext.lower() for ext in extensions}
    max_file_bytes = max_file_kb * 1024
    items: list[tuple[str, str]] = []
    total = 0

    for raw_path in paths:
        root = Path(raw_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Corpus path not found: {root}")
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if total >= max_bytes:
                return items
            if not path.is_file():
                continue
            relative = path.relative_to(root if root.is_dir() else root.parent)
            relative_parts = relative.parts
            if any(part in excludes for part in relative_parts):
                continue
            relative_posix = "/".join(relative_parts).lower()
            if any(
                "/" in exclude
                and (
                    relative_posix == exclude
                    or relative_posix.startswith(exclude + "/")
                )
                for exclude in excludes
            ):
                continue
            if path.suffix.lower() not in allowed:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size == 0 or size > max_file_bytes:
                continue
            text = _read_text(path)
            if not text:
                continue
            remaining = max_bytes - total
            if len(text.encode("utf-8", errors="replace")) > remaining:
                text = text.encode("utf-8", errors="replace")[:remaining].decode(
                    "utf-8", errors="ignore"
                )
                if not text:
                    break
            label = str(path if root.is_file() else path.relative_to(root))
            items.append((label, text))
            total += len(text.encode("utf-8", errors="replace"))
    return items


def collect_hf_texts(
    dataset: str,
    split: str,
    field: str,
    max_bytes: int,
    config: str | None = None,
) -> list[tuple[str, str]]:
    """Stream a Hugging Face dataset without downloading it in full."""
    from datasets import load_dataset

    kwargs: dict = {"split": split, "streaming": True}
    if config:
        kwargs["name"] = config
    stream = load_dataset(dataset, **kwargs)
    items: list[tuple[str, str]] = []
    total = 0
    fallback_fields = [field, "content", "text", "code", "body"]
    for index, row in enumerate(stream):
        text = None
        for key in fallback_fields:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                text = value
                break
        if not text:
            continue
        remaining = max_bytes - total
        if len(text.encode("utf-8", errors="replace")) > remaining:
            text = text.encode("utf-8", errors="replace")[:remaining].decode(
                "utf-8", errors="ignore"
            )
        if not text:
            break
        items.append((f"{dataset}#{index}", text))
        total += len(text.encode("utf-8", errors="replace"))
        if total >= max_bytes:
            break
    return items


def _split_items(
    items: list[tuple[str, str]], val_fraction: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    import random

    if len(items) < 5 or val_fraction <= 0:
        text = "\n".join(text for _, text in items)
        if len(text) < 50:
            raise RuntimeError("Corpus is too small to split.")
        cut = int(len(text) * (1.0 - val_fraction))
        cut = max(1, min(len(text) - 1, cut))
        return [(items[0][0] if items else "corpus", text[:cut])], [
            (items[0][0] if items else "corpus", text[cut:])
        ]

    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    total_bytes = sum(len(text.encode("utf-8", errors="replace")) for _, text in shuffled)
    target_val = max(1, int(total_bytes * val_fraction))
    val: list[tuple[str, str]] = []
    val_bytes = 0
    while shuffled and val_bytes < target_val and len(shuffled) > 1:
        item = shuffled.pop()
        val.append(item)
        val_bytes += len(item[1].encode("utf-8", errors="replace"))
    return shuffled, val


def prepare_corpus(
    paths: list[str | Path] | None = None,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str = "train",
    hf_field: str = "content",
    out_dir: str | Path | None = None,
    max_mb: float = 25.0,
    val_fraction: float = 0.05,
    extensions: list[str] | None = None,
    max_file_kb: int = 512,
    seed: int = 1337,
    verbose: bool = True,
) -> dict:
    out_path = Path(out_dir) if out_dir else project_root() / "data" / "scratch"
    out_path.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_mb * 1024 * 1024)
    extensions = extensions or CODE_EXTENSIONS

    items: list[tuple[str, str]] = []
    if paths:
        items.extend(
            collect_local_texts(
                paths,
                extensions,
                max_file_kb=max_file_kb,
                max_bytes=max_bytes,
            )
        )
    if hf_dataset:
        remaining = max_bytes - sum(
            len(text.encode("utf-8", errors="replace")) for _, text in items
        )
        if remaining > 0:
            items.extend(
                collect_hf_texts(
                    hf_dataset,
                    split=hf_split,
                    field=hf_field,
                    max_bytes=remaining,
                    config=hf_config,
                )
            )
    if not items:
        raise RuntimeError(
            "No corpus text found. Pass --path <repo/docs> or --hf-dataset <name>."
        )

    train_items, val_items = _split_items(items, val_fraction, seed)
    if not train_items or not val_items:
        raise RuntimeError("Corpus split produced an empty train or validation set.")

    chars: set[str] = set()
    for _, text in train_items:
        chars.update(text)
    tokenizer = CharTokenizer("".join(sorted(chars)))
    if tokenizer.vocab_size >= 65535:
        raise RuntimeError(
            f"Vocabulary is too large for uint16 storage: {tokenizer.vocab_size}"
        )
    if verbose:
        print(
            f"Tokenizer: {tokenizer.vocab_size} tokens "
            f"({len(tokenizer.chars)} chars + {len(tokenizer.specials)} specials)"
        )

    train_ids = array.array("H")
    for _, text in train_items:
        train_ids.extend(tokenizer.encode(text, add_eot=True))
    val_ids = array.array("H")
    for _, text in val_items:
        val_ids.extend(tokenizer.encode(text, add_eot=True))

    train_array = np.frombuffer(train_ids, dtype=np.uint16)
    val_array = np.frombuffer(val_ids, dtype=np.uint16)
    (out_path / "train.bin").write_bytes(train_array.tobytes())
    (out_path / "val.bin").write_bytes(val_array.tobytes())
    tokenizer.save(out_path / "tokenizer.json")

    meta = {
        "format": "sllm-scratch-corpus-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_tokens": int(len(train_array)),
        "val_tokens": int(len(val_array)),
        "train_files": len(train_items),
        "val_files": len(val_items),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_file": "tokenizer.json",
        "sources": [name for name, _ in items[:100]],
        "source_count": len(items),
        "max_mb": max_mb,
        "val_fraction": val_fraction,
        "seed": seed,
        "extensions": extensions,
        "hf_dataset": hf_dataset,
    }
    (out_path / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if verbose:
        print(
            f"Wrote {out_path / 'train.bin'} ({meta['train_tokens']:,} tokens) and "
            f"{out_path / 'val.bin'} ({meta['val_tokens']:,} tokens)"
        )
    return meta
