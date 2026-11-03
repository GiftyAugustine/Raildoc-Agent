"""End-to-end ingestion: file -> sections -> chunks -> vectors + SQL parameters.

load -> chunk -> embed -> upsert into vector store
     \\-> extract parameters -> SQLite

Re-ingesting an unchanged file is skipped (SHA-256 check); a changed file
replaces its old chunks, so the index never holds stale versions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..embeddings import Embedder
from ..extraction import extract_parameters
from ..metadata_db import MetadataDB, file_sha256
from ..vector_store import VectorStore
from .chunker import chunk_sections
from .loaders import SUPPORTED, load_document

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    source: str
    status: str          # "ingested" | "skipped" | "error"
    sections: int = 0
    chunks: int = 0
    parameters: int = 0
    message: str = ""


class IngestionPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore, db: MetadataDB, max_chars: int = 1200, overlap: int = 150):
        self.embedder, self.store, self.db = embedder, store, db
        self.max_chars, self.overlap = max_chars, overlap

    def ingest_file(self, path: str | Path, parser: str = "auto", force: bool = False) -> IngestReport:
        path = Path(path)
        sha = file_sha256(path)
        if not force and self.db.get_sha(path.name) == sha:
            return IngestReport(path.name, "skipped", message="unchanged since last ingestion")
        try:
            sections = load_document(path, parser=parser)
            chunks = chunk_sections(sections, self.max_chars, self.overlap)
            if not chunks:
                return IngestReport(path.name, "error", message="no text found (scanned PDF? try OCR / docling)")
            vectors = self.embedder.embed_documents([c.embedding_text() for c in chunks])
            self.store.delete_source(path.name)       # drop the previous version
            self.store.upsert(chunks, vectors)
            params = extract_parameters(sections)
            self.db.replace_document(path.name, sha, len(sections), len(chunks), params)
            log.info("ingested %s: %d sections, %d chunks, %d params", path.name, len(sections), len(chunks), len(params))
            return IngestReport(path.name, "ingested", len(sections), len(chunks), len(params))
        except Exception as exc:  # report, don't crash a batch ingestion
            log.exception("failed to ingest %s", path)
            return IngestReport(path.name, "error", message=str(exc))

    def ingest_dir(self, folder: str | Path, **kw) -> list[IngestReport]:
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUPPORTED)
        return [self.ingest_file(p, **kw) for p in files]
