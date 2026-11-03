"""Small data classes shared by every layer of the pipeline.

Keeping these framework-free (no LlamaIndex / Chroma types) means the parsing,
chunking and retrieval code can be unit-tested without heavy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Section:
    """A run of content under one heading, straight out of a loader."""

    text: str
    heading: str          # e.g. "2.3 Cant and cant deficiency"
    page: int | None      # 1-based page number, None for HTML / Markdown
    source: str           # file name the content came from
    kind: str = "text"    # "text" or "table" (tables are kept as Markdown)


@dataclass
class Chunk:
    """The unit we embed, index and retrieve."""

    id: str
    text: str
    source: str
    page: int | None
    section: str
    kind: str = "text"

    def metadata(self) -> dict:
        # Chroma metadata values must be str/int/float/bool (no None),
        # so a missing page is stored as -1.
        return {
            "source": self.source,
            "page": self.page if self.page is not None else -1,
            "section": self.section,
            "kind": self.kind,
        }

    @classmethod
    def from_metadata(cls, chunk_id: str, text: str, meta: dict) -> "Chunk":
        page = meta.get("page", -1)
        return cls(
            id=chunk_id,
            text=text,
            source=meta.get("source", "?"),
            page=None if page in (-1, None) else int(page),
            section=meta.get("section", ""),
            kind=meta.get("kind", "text"),
        )

    def embedding_text(self) -> str:
        """Text sent to the embedding model.

        Prepending the document and section title ("contextual chunk header")
        lets a chunk that only says "shall not exceed 160 mm" still match a
        query about *cant*, because the heading carries that word.
        """
        return f"{self.source} | {self.section}\n{self.text}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float

    def citation(self) -> str:
        page = f", p. {self.chunk.page}" if self.chunk.page else ""
        return f"[{self.chunk.source}{page}, § {self.chunk.section}]"
