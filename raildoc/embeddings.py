"""Embedding models: text -> vector.

Two interchangeable implementations behind one tiny interface:

* `SentenceTransformerEmbedder` - a real semantic model from HuggingFace
  (default: BAAI/bge-small-en-v1.5, 384 dims, runs fine on CPU).
* `HashingEmbedder` - a bag-of-words hashing vectoriser from scikit-learn.
  No download, deterministic, so unit tests and CI stay fast and offline.

All vectors are L2-normalised, so cosine similarity == dot product.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    # BGE models are trained to expect this prefix on *queries* (not documents);
    # it noticeably improves retrieval quality.
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0]


class HashingEmbedder:
    def __init__(self, n_features: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = "hashing"
        self.vec = HashingVectorizer(
            n_features=n_features, ngram_range=(1, 2), alternate_sign=False, norm="l2", stop_words="english"
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def get_embedder(model_name: str) -> Embedder:
    if model_name.lower() == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
