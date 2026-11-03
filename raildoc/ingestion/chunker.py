"""Split sections into retrieval-sized chunks.

Why chunk at all? Embedding models have a token limit and a whole section mixes
several facts, which dilutes its vector. Why not fixed 500-character windows?
They cut sentences and tables in half. This chunker:

* never crosses a section boundary (each chunk keeps its heading + page),
* splits on sentence boundaries and adds a small overlap for context,
* keeps tables whole, or splits big tables by rows while repeating the header.
"""

from __future__ import annotations

import hashlib
import re

from ..models import Chunk, Section

SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'„-])")


def _chunk_id(source: str, page, section: str, index: int, text: str) -> str:
    """Deterministic ID: re-ingesting the same file produces the same IDs (idempotent upserts)."""
    key = f"{source}|{page}|{section}|{index}|{text[:64]}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = SENTENCE_SPLIT.split(text)
    chunks, current = [], ""
    for sent in sentences:
        # a single very long "sentence" (e.g. a list) is hard-split
        while len(sent) > max_chars:
            head, sent = sent[:max_chars], sent[max_chars - overlap :]
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(sent) + 1 > max_chars and current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = (tail + " " + sent).strip()
        else:
            current = (current + " " + sent).strip()
    if current:
        chunks.append(current)
    return chunks


def split_table(md: str, max_chars: int) -> list[str]:
    lines = md.splitlines()
    if len(md) <= max_chars or len(lines) <= 3:
        return [md]
    header, rows = lines[:2], lines[2:]
    parts, current = [], list(header)
    for row in rows:
        if len("\n".join(current + [row])) > max_chars and len(current) > 2:
            parts.append("\n".join(current))
            current = list(header)  # repeat the header so every part is self-describing
        current.append(row)
    parts.append("\n".join(current))
    return parts


def chunk_sections(sections: list[Section], max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        pieces = split_table(sec.text, max_chars) if sec.kind == "table" else split_text(sec.text, max_chars, overlap)
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=_chunk_id(sec.source, sec.page, sec.heading, len(chunks), piece),
                    text=piece,
                    source=sec.source,
                    page=sec.page,
                    section=sec.heading,
                    kind=sec.kind,
                )
            )
    return chunks
