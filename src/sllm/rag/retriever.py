"""Query embedding, MMR re-ranking, prompt assembly."""

from __future__ import annotations

from typing import Iterable

from sllm.config import get, resolve_path
from sllm.rag.embeddings import HashingEmbedder, get_embedder
from sllm.rag.store import SearchHit, VectorStore

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = VectorStore(resolve_path(cfg, get(cfg, "rag.store_path")))
        self.embed_model = get(cfg, "rag.embed_model")
        self.embedder = get_embedder(
            self.embed_model, batch_size=int(get(cfg, "rag.batch_size", 32))
        )

    def _query_text(self, query: str) -> str:
        if "bge-" in self.embed_model.lower():
            return _BGE_QUERY_PREFIX + query
        return query

    def retrieve(
        self,
        query: str,
        collection: str | None = None,
        top_k: int | None = None,
        use_mmr: bool = True,
    ) -> list[SearchHit]:
        collection = collection or get(self.cfg, "rag.collection", "default")
        top_k = int(top_k or get(self.cfg, "rag.retrieve.top_k", 6))
        pool = max(int(get(self.cfg, "rag.retrieve.pool", 30)), top_k)
        min_score = float(get(self.cfg, "rag.retrieve.min_score", 0.25))
        if isinstance(self.embedder, HashingEmbedder) and min_score >= 0.2:
            min_score = 0.05
        mmr_lambda = float(get(self.cfg, "rag.retrieve.mmr_lambda", 0.7))

        query_vec = self.embedder.encode([self._query_text(query)])[0]
        candidates = self.store.search(
            collection,
            query_vec,
            limit=pool,
            min_score=min_score,
            pool=pool,
        )
        if not candidates or not use_mmr:
            return candidates[:top_k]

        selected: list[SearchHit] = []
        remaining = list(candidates)
        while remaining and len(selected) < top_k:
            best_index = 0
            best_value = float("-inf")
            for index, candidate in enumerate(remaining):
                redundancy = 0.0
                if selected:
                    vectors = [hit.vector for hit in selected if hit.vector is not None]
                    if vectors:
                        redundancy = max(
                            float(candidate.vector @ other)
                            for other in vectors
                            if candidate.vector is not None
                        )
                value = mmr_lambda * candidate.score - (1.0 - mmr_lambda) * redundancy
                if value > best_value:
                    best_value = value
                    best_index = index
            selected.append(remaining.pop(best_index))
        return selected

    def build_context(
        self, hits: Iterable[SearchHit], max_chars: int | None = None
    ) -> tuple[str, list[SearchHit]]:
        max_chars = int(
            max_chars or get(self.cfg, "rag.retrieve.max_context_chars", 6000)
        )
        blocks: list[str] = []
        used: list[SearchHit] = []
        total = 0
        for index, hit in enumerate(hits, start=1):
            fence = "" if hit.path.endswith((".md", ".txt", ".rst")) else "```"
            block = (
                f"[{index}] {hit.path} (lines {hit.start_line}-{hit.end_line})\n"
                f"{fence}\n{hit.text}\n{fence}"
            )
            if total + len(block) > max_chars:
                remaining = max_chars - total - 40
                if remaining > 200:
                    block = block[:remaining] + "\n... [truncated]"
                else:
                    break
            blocks.append(block)
            used.append(hit)
            total += len(block)
        return "\n\n".join(blocks), used

    def build_messages(
        self,
        question: str,
        hits: list[SearchHit],
        history: list[dict] | None = None,
    ) -> list[dict]:
        system_prompt = get(self.cfg, "rag.system_prompt")
        context, _ = self.build_context(hits)
        if context:
            user_content = (
                "Repository context:\n\n"
                f"{context}\n\n"
                f"Question: {question}"
            )
        else:
            user_content = question
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_content})
        return messages

    def close(self) -> None:
        self.store.close()
