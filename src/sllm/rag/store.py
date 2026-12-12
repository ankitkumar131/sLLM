"""SQLite-backed vector store (numpy cosine search, no external server)."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sllm.rag.chunker import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    collection TEXT NOT NULL,
    path TEXT NOT NULL,
    language TEXT,
    start_line INTEGER,
    end_line INTEGER,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection);
CREATE INDEX IF NOT EXISTS idx_chunks_collection_path ON chunks(collection, path);

CREATE TABLE IF NOT EXISTS files (
    collection TEXT NOT NULL,
    path TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    indexed_at REAL NOT NULL,
    PRIMARY KEY (collection, path)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass
class SearchHit:
    path: str
    start_line: int
    end_line: int
    text: str
    score: float
    vector: np.ndarray | None = field(default=None, repr=False)

    def citation(self) -> str:
        return f"{self.path} (lines {self.start_line}-{self.end_line})"


def _chunk_id(collection: str, chunk: Chunk) -> str:
    raw = f"{collection}\0{chunk.path}\0{chunk.start_line}\0{chunk.end_line}\0{chunk.text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


class VectorStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()
        self._cache: dict[str, tuple[int, list[dict], np.ndarray]] = {}

    # ------------------------------------------------------------------ meta
    def _revision(self, collection: str) -> int:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = ?", (f"rev:{collection}",)
        ).fetchone()
        return int(row[0]) if row else 0

    def _bump_revision(self, collection: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)",
            (f"rev:{collection}",),
        )

    def _invalidate(self, collection: str) -> None:
        self._cache.pop(collection, None)

    # ----------------------------------------------------------------- files
    def is_fresh(self, collection: str, path: str, mtime: float, size: int) -> bool:
        row = self.conn.execute(
            "SELECT mtime, size FROM files WHERE collection = ? AND path = ?",
            (collection, path),
        ).fetchone()
        if not row:
            return False
        return abs(float(row[0]) - mtime) < 1e-6 and int(row[1]) == size

    def upsert_file(
        self,
        collection: str,
        path: str,
        mtime: float,
        size: int,
        file_hash: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        with self.conn:
            self.conn.execute(
                "DELETE FROM chunks WHERE collection = ? AND path = ?", (collection, path)
            )
            for chunk, vector in zip(chunks, embeddings):
                vec = np.asarray(vector, dtype=np.float32)
                self.conn.execute(
                    "INSERT OR REPLACE INTO chunks"
                    "(id, collection, path, language, start_line, end_line, text, embedding, dim) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        _chunk_id(collection, chunk),
                        collection,
                        chunk.path,
                        chunk.language,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.text,
                        vec.tobytes(),
                        int(vec.shape[0]),
                    ),
                )
            self.conn.execute(
                "INSERT INTO files(collection, path, mtime, size, file_hash, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(collection, path) DO UPDATE SET "
                "mtime = excluded.mtime, size = excluded.size, "
                "file_hash = excluded.file_hash, indexed_at = excluded.indexed_at",
                (collection, path, mtime, size, file_hash, time.time()),
            )
            self._bump_revision(collection)
        self._invalidate(collection)
        return len(chunks)

    def delete_file(self, collection: str, path: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM chunks WHERE collection = ? AND path = ?", (collection, path)
            )
            self.conn.execute(
                "DELETE FROM files WHERE collection = ? AND path = ?", (collection, path)
            )
            self._bump_revision(collection)
        self._invalidate(collection)

    def prune_missing(self, collection: str, keep_paths: set[str]) -> int:
        rows = self.conn.execute(
            "SELECT path FROM files WHERE collection = ?", (collection,)
        ).fetchall()
        removed = 0
        with self.conn:
            for (path,) in rows:
                if path in keep_paths:
                    continue
                self.conn.execute(
                    "DELETE FROM chunks WHERE collection = ? AND path = ?",
                    (collection, path),
                )
                self.conn.execute(
                    "DELETE FROM files WHERE collection = ? AND path = ?",
                    (collection, path),
                )
                removed += 1
            if removed:
                self._bump_revision(collection)
        self._invalidate(collection)
        return removed

    # ---------------------------------------------------------------- search
    def _snapshot(self, collection: str) -> tuple[list[dict], np.ndarray]:
        revision = self._revision(collection)
        cached = self._cache.get(collection)
        if cached and cached[0] == revision:
            return cached[1], cached[2]

        rows = self.conn.execute(
            "SELECT path, start_line, end_line, text, embedding FROM chunks "
            "WHERE collection = ? ORDER BY path, start_line",
            (collection,),
        ).fetchall()
        records = [
            {
                "path": row[0],
                "start_line": int(row[1]),
                "end_line": int(row[2]),
                "text": row[3],
            }
            for row in rows
        ]
        if rows:
            matrix = np.stack(
                [np.frombuffer(row[4], dtype=np.float32) for row in rows]
            )
        else:
            matrix = np.empty((0, 0), dtype=np.float32)
        self._cache[collection] = (revision, records, matrix)
        return records, matrix

    def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        limit: int = 6,
        min_score: float = 0.0,
        pool: int | None = None,
    ) -> list[SearchHit]:
        records, matrix = self._snapshot(collection)
        if not records:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if matrix.shape[1] != query.shape[0]:
            raise ValueError(
                f"Embedding dimension mismatch: index has {matrix.shape[1]}, "
                f"query has {query.shape[0]}. Re-index with the current embed_model."
            )
        scores = matrix @ query
        pool = pool or max(limit * 5, limit)
        if len(scores) > pool:
            candidate_idx = np.argpartition(-scores, pool - 1)[:pool]
        else:
            candidate_idx = np.arange(len(scores))
        candidate_idx = candidate_idx[np.argsort(-scores[candidate_idx])]

        hits: list[SearchHit] = []
        for idx in candidate_idx:
            score = float(scores[idx])
            if score < min_score:
                continue
            record = records[int(idx)]
            hits.append(
                SearchHit(
                    path=record["path"],
                    start_line=record["start_line"],
                    end_line=record["end_line"],
                    text=record["text"],
                    score=score,
                    vector=matrix[int(idx)],
                )
            )
            if len(hits) >= limit:
                break
        return hits

    # ----------------------------------------------------------------- stats
    def collections(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT c.collection, COUNT(*) AS chunks, "
            "COUNT(DISTINCT c.path) AS paths "
            "FROM chunks c GROUP BY c.collection ORDER BY c.collection"
        ).fetchall()
        return [
            {"collection": r[0], "chunks": int(r[1]), "paths": int(r[2])} for r in rows
        ]

    def counts(self, collection: str | None = None) -> tuple[int, int]:
        if collection:
            chunks = self.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE collection = ?", (collection,)
            ).fetchone()[0]
            files = self.conn.execute(
                "SELECT COUNT(*) FROM files WHERE collection = ?", (collection,)
            ).fetchone()[0]
        else:
            chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            files = self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        return int(chunks), int(files)

    def close(self) -> None:
        self.conn.close()
