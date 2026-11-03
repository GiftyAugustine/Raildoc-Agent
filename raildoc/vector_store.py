"""Vector stores: persist chunk vectors and find the nearest ones to a query.

`ChromaVectorStore` is the real, persistent store (ChromaDB with an HNSW index).
`InMemoryVectorStore` does exact search with NumPy; it is used by the tests and
is a nice way to see what a vector DB actually does under the hood.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import Chunk


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...
    def query(self, embedding: np.ndarray, k: int, source: str | None = None) -> list[tuple[Chunk, float]]: ...
    def delete_source(self, source: str) -> None: ...
    def all_chunks(self) -> list[Chunk]: ...
    def count(self) -> int: ...


class InMemoryVectorStore:
    def __init__(self):
        self._chunks: dict[str, Chunk] = {}
        self._vecs: dict[str, np.ndarray] = {}

    def upsert(self, chunks, embeddings):
        for c, v in zip(chunks, embeddings):
            self._chunks[c.id] = c
            self._vecs[c.id] = np.asarray(v, dtype=np.float32)

    def query(self, embedding, k, source=None):
        ids = [i for i, c in self._chunks.items() if source is None or c.source == source]
        if not ids:
            return []
        mat = np.stack([self._vecs[i] for i in ids])
        scores = mat @ np.asarray(embedding, dtype=np.float32)  # cosine (vectors are normalised)
        top = np.argsort(-scores)[:k]
        return [(self._chunks[ids[i]], float(scores[i])) for i in top]

    def delete_source(self, source):
        for cid in [i for i, c in self._chunks.items() if c.source == source]:
            del self._chunks[cid], self._vecs[cid]

    def all_chunks(self):
        return list(self._chunks.values())

    def count(self):
        return len(self._chunks)


class ChromaVectorStore:
    def __init__(self, path: str, collection: str = "raildoc"):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        # cosine distance matches our normalised embeddings
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def upsert(self, chunks, embeddings):
        if not chunks:
            return
        self.col.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(map(float, v)) for v in embeddings],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
        )

    def query(self, embedding, k, source=None):
        if self.count() == 0:
            return []
        res = self.col.query(
            query_embeddings=[list(map(float, embedding))],
            n_results=min(k, self.count()),
            where={"source": source} if source else None,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append((Chunk.from_metadata(cid, doc, meta), 1.0 - float(dist)))  # distance -> similarity
        return out

    def delete_source(self, source):
        self.col.delete(where={"source": source})

    def all_chunks(self):
        res = self.col.get(include=["documents", "metadatas"])
        return [Chunk.from_metadata(i, d, m) for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def count(self):
        return self.col.count()
