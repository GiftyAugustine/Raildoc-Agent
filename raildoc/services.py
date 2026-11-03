"""Wire all components together (a tiny "dependency injection" container).

The API, the Streamlit app and the scripts all call `build_services()`, so
they share exactly the same setup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .ingestion.pipeline import IngestionPipeline
from .metadata_db import MetadataDB
from .retriever import HybridRetriever
from .tools import RailToolbox
from .vector_store import ChromaVectorStore, InMemoryVectorStore, VectorStore


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    store: VectorStore
    db: MetadataDB
    retriever: HybridRetriever
    toolbox: RailToolbox
    pipeline: IngestionPipeline
    _agent: object = field(default=None, repr=False)

    def ingest(self, path, **kw):
        report = self.pipeline.ingest_file(path, **kw)
        if report.status == "ingested":
            self.retriever.refresh()  # make the new chunks keyword-searchable
        return report

    def agent(self):
        """Created lazily, so search/ingest work even when no LLM is configured."""
        if self._agent is None:
            from .agent import RailDocAgent
            from .llm import build_llm

            self._agent = RailDocAgent(self.toolbox, build_llm(self.settings), mode=self.settings.agent_mode)
        return self._agent


def build_services(settings: Settings | None = None) -> Services:
    s = settings or get_settings()
    embedder = get_embedder(s.embedding_model)
    store = InMemoryVectorStore() if s.vector_store == "memory" else ChromaVectorStore(s.chroma_dir)
    db = MetadataDB(s.sqlite_path)
    retriever = HybridRetriever(embedder, store)
    return Services(
        settings=s,
        embedder=embedder,
        store=store,
        db=db,
        retriever=retriever,
        toolbox=RailToolbox(retriever, db),
        pipeline=IngestionPipeline(embedder, store, db, s.chunk_max_chars, s.chunk_overlap_chars),
    )
