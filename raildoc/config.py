"""Central configuration.

All settings come from environment variables (or a `.env` file) so the same code
runs on a laptop, in Docker and in CI without edits. A frozen dataclass keeps
settings immutable once loaded, which avoids "who changed this?" bugs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional: if missing we just read real env vars
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:7b"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    openai_api_base: str = field(default_factory=lambda: _env("OPENAI_API_BASE", "https://api.openai.com/v1"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    agent_mode: str = field(default_factory=lambda: _env("AGENT_MODE", "function"))

    # Retrieval
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", "chroma"))
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "./storage")))
    chunk_max_chars: int = field(default_factory=lambda: int(_env("CHUNK_MAX_CHARS", "1200")))
    chunk_overlap_chars: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP_CHARS", "150")))

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "raildoc.sqlite3"


def get_settings(**overrides) -> Settings:
    """Load settings; keyword overrides are handy in tests and scripts."""
    s = Settings()
    if overrides:
        if "data_dir" in overrides:
            overrides["data_dir"] = Path(overrides["data_dir"])  # accept str or Path
        s = Settings(**{**s.__dict__, **overrides})
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
