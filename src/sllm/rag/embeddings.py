"""Lazy, cached text embeddings (CPU friendly)."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter
from typing import Iterable

import numpy as np

_LOCK = threading.Lock()
_CACHE: dict[str, object] = {}

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
_IDENT_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


class Embedder:
    """Thin wrapper around SentenceTransformer with normalized output."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._dim: int | None = None

    def _load(self):
        if self._model is None:
            import logging

            from transformers.utils import logging as hf_logging

            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            dimension_getter = getattr(
                self._model, "get_embedding_dimension", None
            ) or getattr(self._model, "get_sentence_embedding_dimension")
            self._dim = int(dimension_getter())
        return self._model

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    def encode(
        self,
        texts: Iterable[str],
        batch_size: int | None = None,
        progress: bool = False,
    ) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=progress,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Dependency-free lexical embedder using signed feature hashing.

    This is not a neural embedding model. It hashes words, code identifiers,
    identifier parts, numbers, and punctuation into a fixed-size vector. It needs
    no training and no download, making the RAG pipeline fully self-contained.
    Quality is lower than bge-small for paraphrased questions but is a useful
    fallback and a genuinely from-scratch option.
    """

    def __init__(self, dim: int = 2048):
        if dim < 64:
            raise ValueError("Hashing dimension must be at least 64")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _tokens(text: str) -> Iterable[str]:
        for match in _WORD_RE.finditer(text):
            token = match.group()
            if token[0].isalnum() or token[0] == "_":
                lowered = token.lower()
                yield lowered
                if "_" in lowered:
                    yield from (part for part in lowered.split("_") if part)
                for part in _IDENT_PART_RE.findall(token):
                    part = part.lower()
                    if part != lowered:
                        yield part
            else:
                yield token

    def encode(
        self,
        texts: Iterable[str],
        batch_size: int | None = None,
        progress: bool = False,
    ) -> np.ndarray:
        texts = list(texts)
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(self._tokens(text))
            if not counts:
                continue
            for token, count in counts.items():
                digest = hashlib.blake2b(
                    token.encode("utf-8", errors="replace"), digest_size=8
                ).digest()
                raw = int.from_bytes(digest, "little")
                index = raw % self._dim
                sign = 1.0 if raw >> 63 else -1.0
                matrix[row, index] += sign * (1.0 + math.log(count))
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix


def get_embedder(
    model_name: str, device: str = "cpu", batch_size: int = 32
) -> Embedder | HashingEmbedder:
    key = f"{model_name}|{device}"
    with _LOCK:
        if key not in _CACHE:
            lowered = model_name.lower()
            if lowered == "hashing" or lowered.startswith("hashing:"):
                dim = int(model_name.split(":", 1)[1]) if ":" in model_name else 2048
                _CACHE[key] = HashingEmbedder(dim)
            else:
                _CACHE[key] = Embedder(model_name, device=device, batch_size=batch_size)
        return _CACHE[key]  # type: ignore[return-value]
