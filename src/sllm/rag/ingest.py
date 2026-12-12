"""Index files into the vector store."""

from __future__ import annotations

import fnmatch
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from sllm.config import get, resolve_path
from sllm.rag.chunker import chunk_text, is_supported
from sllm.rag.embeddings import get_embedder
from sllm.rag.store import VectorStore


@dataclass
class IngestStats:
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks_indexed: int = 0
    pruned: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        return (
            f"scanned {self.files_scanned} files | indexed {self.files_indexed} "
            f"({self.chunks_indexed} chunks) | skipped {self.files_skipped} unchanged | "
            f"failed {self.files_failed} | pruned {self.pruned} | "
            f"{self.seconds:.1f}s"
        )


def _glob_match(rel: str, pattern: str) -> bool:
    if fnmatch.fnmatch(rel, pattern):
        return True
    # "**/*.py" should also match a root-level "app.py".
    if pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:]):
        return True
    return False


def iter_source_files(
    root: Path,
    include: list[str],
    exclude_dirs: set[str],
    max_bytes: int,
) -> list[Path]:
    if root.is_file():
        return [root]

    files: list[Path] = []
    for dirpath, dirnames, filenames in os_walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in exclude_dirs and not d.startswith(".")
        ]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size == 0 or size > max_bytes:
                continue
            rel = path.relative_to(root).as_posix()
            if not is_supported(rel):
                continue
            if not any(_glob_match(rel, pattern) for pattern in include):
                continue
            files.append(path)
    files.sort()
    return files


def os_walk(root: Path):
    import os

    return os.walk(root)


def read_text_file(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def ingest_path(
    cfg: dict,
    path: str | Path,
    collection: str | None = None,
    force: bool = False,
    prune: bool = False,
    verbose: bool = True,
) -> IngestStats:
    started = time.time()
    root = Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    collection = collection or get(cfg, "rag.collection", "default")
    include = list(get(cfg, "rag.include", ["**/*"]))
    exclude_dirs = set(get(cfg, "rag.exclude_dirs", []))
    max_bytes = int(get(cfg, "rag.max_file_kb", 512)) * 1024
    max_chars = int(get(cfg, "rag.chunk.max_chars", 1400))
    overlap = int(get(cfg, "rag.chunk.overlap_lines", 8))
    batch_size = int(get(cfg, "rag.batch_size", 32))

    store = VectorStore(resolve_path(cfg, get(cfg, "rag.store_path")))
    embedder = get_embedder(
        get(cfg, "rag.embed_model"), batch_size=batch_size
    )

    stats = IngestStats()
    files = iter_source_files(root, include, exclude_dirs, max_bytes)
    stats.files_scanned = len(files)
    if verbose:
        print(f"Scanning {root} -> collection '{collection}' ({len(files)} files)")

    pending: list[tuple[Path, str, float, int, str, list]] = []
    seen_paths: set[str] = set()
    base = root.parent if root.is_file() else root

    iterator = files
    if verbose:
        iterator = tqdm(files, desc="chunking", unit="file", leave=False)
    for file_path in iterator:
        rel = file_path.name if root.is_file() else file_path.relative_to(base).as_posix()
        seen_paths.add(rel)
        try:
            stat = file_path.stat()
        except OSError:
            stats.files_failed += 1
            continue
        if not force and store.is_fresh(collection, rel, stat.st_mtime, stat.st_size):
            stats.files_skipped += 1
            continue
        text = read_text_file(file_path)
        if text is None:
            stats.files_failed += 1
            continue
        chunks = chunk_text(text, rel, max_chars=max_chars, overlap_lines=overlap)
        file_hash = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()
        if not chunks:
            store.delete_file(collection, rel)
            continue
        pending.append((file_path, rel, stat.st_mtime, stat.st_size, file_hash, chunks))

    if pending:
        texts = []
        for _, rel, _, _, _, chunks in pending:
            texts.extend(f"{rel}\n{c.text}" for c in chunks)
        vectors = embedder.encode(
            texts, batch_size=batch_size, progress=verbose
        )
        offset = 0
        for _, rel, mtime, size, file_hash, chunks in pending:
            count = len(chunks)
            store.upsert_file(
                collection,
                rel,
                mtime,
                size,
                file_hash,
                chunks,
                vectors[offset : offset + count],
            )
            offset += count
            stats.files_indexed += 1
            stats.chunks_indexed += count

    if prune:
        stats.pruned = store.prune_missing(collection, seen_paths)

    store.close()
    stats.seconds = time.time() - started
    if verbose:
        print(stats.summary())
    return stats
