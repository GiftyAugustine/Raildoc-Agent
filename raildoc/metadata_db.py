"""SQLite store for document metadata and extracted design parameters.

Why a relational DB next to the vector DB? Vectors answer "which text is
about X?"; SQL answers exact, structured questions: "all gradient limits below
15 per mille", "which documents were ingested and when". The agent gets a
*read-only* SQL tool, so an LLM-written query can never modify or delete data.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .extraction import Parameter

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    source      TEXT PRIMARY KEY,
    sha256      TEXT NOT NULL,
    n_sections  INTEGER,
    n_chunks    INTEGER,
    n_params    INTEGER,
    ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS parameters (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL REFERENCES documents(source),
    page       INTEGER,
    section    TEXT,
    name       TEXT NOT NULL,
    value      REAL,
    value_text TEXT,
    unit       TEXT,
    condition  TEXT
);
CREATE INDEX IF NOT EXISTS idx_param_name ON parameters(name);
"""

SCHEMA_FOR_LLM = (
    "documents(source TEXT, sha256 TEXT, n_sections INT, n_chunks INT, n_params INT, ingested_at TEXT)\n"
    "parameters(id INT, source TEXT, page INT, section TEXT, name TEXT, value REAL, value_text TEXT, unit TEXT, condition TEXT)"
)

READ_ONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


class MetadataDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._conn() as con:
            con.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    # ---------------------------------------------------------------- writes
    def replace_document(self, source: str, sha: str, n_sections: int, n_chunks: int, params: list[Parameter]) -> None:
        """Insert/replace a document and its parameters in one transaction."""
        with self._conn() as con:  # the `with` block commits, or rolls back on error
            con.execute("DELETE FROM parameters WHERE source = ?", (source,))
            con.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                (source, sha, n_sections, n_chunks, len(params), datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            con.executemany(
                "INSERT INTO parameters (source, page, section, name, value, value_text, unit, condition) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(p.source, p.page, p.section, p.name, p.value, p.value_text, p.unit, p.condition) for p in params],
            )

    def delete_document(self, source: str) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM parameters WHERE source = ?", (source,))
            con.execute("DELETE FROM documents WHERE source = ?", (source,))

    # ----------------------------------------------------------------- reads
    def get_sha(self, source: str) -> str | None:
        with self._conn() as con:
            row = con.execute("SELECT sha256 FROM documents WHERE source = ?", (source,)).fetchone()
        return row["sha256"] if row else None

    def list_documents(self) -> list[dict]:
        with self._conn() as con:
            return [dict(r) for r in con.execute("SELECT * FROM documents ORDER BY source")]

    def search_parameters(self, keyword: str, limit: int = 15) -> list[dict]:
        """Every word of the keyword must appear in the parameter name or condition."""
        words = [w for w in re.findall(r"\w+", keyword.lower()) if len(w) > 2] or [keyword.lower()]
        where = " AND ".join(["(lower(name) LIKE ? OR lower(condition) LIKE ?)"] * len(words))
        args = [a for w in words for a in (f"%{w}%", f"%{w}%")]
        with self._conn() as con:
            rows = con.execute(f"SELECT * FROM parameters WHERE {where} LIMIT ?", (*args, limit)).fetchall()
        return [dict(r) for r in rows]

    def run_readonly_sql(self, sql: str, max_rows: int = 50) -> list[dict]:
        """Execute an LLM-written query safely.

        Three layers of protection: only SELECT/WITH, a single statement, and
        the connection itself is opened in SQLite read-only mode.
        """
        sql = sql.strip().rstrip(";")
        if not READ_ONLY.match(sql) or ";" in sql:
            raise ValueError("Only a single SELECT (or WITH ... SELECT) statement is allowed.")
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(sql).fetchmany(max_rows)
            return [dict(r) for r in rows]
        finally:
            con.close()
