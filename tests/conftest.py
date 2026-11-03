"""Shared test fixtures.

Tests run fully offline: the HashingEmbedder replaces the HuggingFace model
and the in-memory vector store replaces Chroma, so no downloads or services
are needed (this is what runs in GitHub Actions).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from raildoc.config import get_settings  # noqa: E402
from raildoc.services import build_services  # noqa: E402


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    import make_sample_docs

    out = tmp_path_factory.mktemp("samples")
    make_sample_docs.main(str(out))
    return out


@pytest.fixture(scope="session")
def services(sample_dir, tmp_path_factory):
    settings = get_settings(
        embedding_model="hashing",
        vector_store="memory",
        data_dir=tmp_path_factory.mktemp("storage"),
    )
    svc = build_services(settings)
    svc.pipeline.ingest_dir(sample_dir, parser="pdfplumber")  # pure-Python parser works everywhere
    svc.retriever.refresh()
    return svc
