"""Hybrid retrieval: vector search + BM25, merged with Reciprocal Rank Fusion.

RRF score(d) = sum over rankers r of 1 / (K + rank_r(d)),  K = 60

RRF only uses *ranks*, so we never have to calibrate cosine similarities
against BM25 scores (they live on totally different scales). A chunk ranked
highly by both methods rises to the top.
"""

from __future__ import annotations

from .bm25 import BM25
from .embeddings import Embedder
from .models import Chunk, SearchResult
from .vector_store import VectorStore

RRF_K = 60


class HybridRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore, candidates: int = 20):
        self.embedder = embedder
        self.store = store
        self.candidates = candidates
        self._chunks: list[Chunk] = []
        self._bm25: BM25 | None = None
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the keyword index after new documents are ingested."""
        self._chunks = self.store.all_chunks()
        self._bm25 = BM25([c.embedding_text() for c in self._chunks]) if self._chunks else None

    def vector_search(self, query: str, k: int, source: str | None = None) -> list[SearchResult]:
        hits = self.store.query(self.embedder.embed_query(query), k, source)
        return [SearchResult(c, s) for c, s in hits]

    def keyword_search(self, query: str, k: int, source: str | None = None) -> list[SearchResult]:
        if not self._bm25:
            return []
        scored = [
            (c, s) for c, s in zip(self._chunks, self._bm25.scores(query)) if s > 0 and (source is None or c.source == source)
        ]
        scored.sort(key=lambda x: -x[1])
        return [SearchResult(c, s) for c, s in scored[:k]]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", source: str | None = None) -> list[SearchResult]:
        if mode == "vector":
            return self.vector_search(query, k, source)
        if mode == "keyword":
            return self.keyword_search(query, k, source)

        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for results in (self.vector_search(query, self.candidates, source), self.keyword_search(query, self.candidates, source)):
            for rank, r in enumerate(results, start=1):
                fused[r.chunk.id] = fused.get(r.chunk.id, 0.0) + 1.0 / (RRF_K + rank)
                by_id[r.chunk.id] = r.chunk
        best = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [SearchResult(by_id[cid], score) for cid, score in best]
