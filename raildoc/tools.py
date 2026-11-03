"""The agent's tools, as plain Python methods.

The docstrings matter: LlamaIndex sends each tool's name, signature and
docstring to the LLM, which uses them to decide *when* and *how* to call a tool.
Every tool returns a short string, because that is what goes back into the
LLM context.

Keeping tools framework-free means they can be tested without an LLM.
"""

from __future__ import annotations

import json

from . import calculators
from .metadata_db import SCHEMA_FOR_LLM, MetadataDB
from .retriever import HybridRetriever


class RailToolbox:
    def __init__(self, retriever: HybridRetriever, db: MetadataDB):
        self.retriever = retriever
        self.db = db

    # ------------------------------------------------------------ retrieval
    def search_documents(self, query: str, top_k: int = 5, source: str = "") -> str:
        """Search the railway engineering documents (hybrid semantic + keyword search).
        Use this for any question about requirements, design rules, definitions or procedures.
        Args:
            query: what to look for, e.g. "maximum cant deficiency for passenger trains".
            top_k: number of passages to return (1-10).
            source: optional file name to restrict the search to one document.
        Returns numbered passages, each with a citation [file, page, section]."""
        top_k = max(1, min(int(top_k), 10))
        results = self.retriever.search(query, k=top_k, source=source or None)
        if not results:
            return "No relevant passages found."
        return "\n\n".join(f"({i}) {r.citation()}\n{r.chunk.text}" for i, r in enumerate(results, 1))

    def lookup_parameter(self, keyword: str) -> str:
        """Look up exact numeric design parameters extracted from specification tables
        (e.g. "cant", "gradient", "sleeper spacing", "ballast"). Prefer this over search
        when the user asks for a specific limit or value."""
        rows = self.db.search_parameters(keyword)
        if not rows:
            return f"No parameters matching '{keyword}'. Try search_documents instead."
        lines = []
        for r in rows:
            cond = f" ({r['condition']})" if r["condition"] else ""
            page = f", p. {r['page']}" if r["page"] else ""
            lines.append(f"- {r['name']}: {r['value_text']} {r['unit']}{cond} [{r['source']}{page}, § {r['section']}]")
        return "\n".join(lines)

    def run_sql(self, sql: str) -> str:
        """Run a read-only SQLite SELECT query over the extracted metadata.
        Schema:
        documents(source TEXT, sha256 TEXT, n_sections INT, n_chunks INT, n_params INT, ingested_at TEXT)
        parameters(id INT, source TEXT, page INT, section TEXT, name TEXT, value REAL, value_text TEXT, unit TEXT, condition TEXT)
        Use for filtering/comparing many parameters, e.g.
        SELECT name, value, unit FROM parameters WHERE unit = 'mm' ORDER BY value DESC"""
        try:
            rows = self.db.run_readonly_sql(sql)
        except Exception as exc:
            return f"SQL error: {exc}. Schema:\n{SCHEMA_FOR_LLM}"
        return json.dumps(rows, ensure_ascii=False, default=str) if rows else "Query returned no rows."

    def list_documents(self) -> str:
        """List all ingested documents with their number of chunks and extracted parameters."""
        docs = self.db.list_documents()
        if not docs:
            return "No documents ingested yet."
        return "\n".join(f"- {d['source']}: {d['n_chunks']} chunks, {d['n_params']} parameters" for d in docs)

    # ---------------------------------------------------------- calculators
    def check_curve_design(
        self, speed_kmh: float, radius_m: float, applied_cant_mm: float, max_cant_mm: float, max_deficiency_mm: float
    ) -> str:
        """Check a horizontal curve (standard gauge) against cant limits.
        Look up max_cant_mm and max_deficiency_mm in the documents FIRST, then call this.
        Returns equilibrium cant, cant deficiency, pass/fail, max speed and min radius."""
        try:
            return json.dumps(
                calculators.check_curve(speed_kmh, radius_m, applied_cant_mm, max_cant_mm, max_deficiency_mm)
            )
        except ValueError as exc:
            return f"Invalid input: {exc}"

    def minimum_curve_radius(self, speed_kmh: float, max_cant_mm: float, max_deficiency_mm: float) -> str:
        """Minimum horizontal curve radius in metres for a design speed, given the cant and
        cant-deficiency limits from the documents."""
        try:
            return f"{calculators.min_curve_radius(speed_kmh, max_cant_mm, max_deficiency_mm):.1f} m"
        except ValueError as exc:
            return f"Invalid input: {exc}"

    def check_gradient(self, rise_m: float, length_m: float, max_gradient_permille: float) -> str:
        """Compute the gradient (per mille) of a track section from its rise and length and
        compare it with the maximum gradient from the documents."""
        try:
            return json.dumps(calculators.gradient_check(rise_m, length_m, max_gradient_permille))
        except ValueError as exc:
            return f"Invalid input: {exc}"

    def all_tools(self):
        """Bound methods in the order they are offered to the agent."""
        return [
            self.search_documents,
            self.lookup_parameter,
            self.run_sql,
            self.list_documents,
            self.check_curve_design,
            self.minimum_curve_radius,
            self.check_gradient,
        ]
