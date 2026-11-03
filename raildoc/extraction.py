"""Extract structured design parameters (name, value, unit) from documents.

Engineering specs put their hard limits in tables ("Maximum applied cant |
160 | mm"). Free-text search is unreliable for exact numbers, so we also store
these rows in SQL. The agent can then answer "what is the max gradient?" with
an exact lookup and cite the page, and run comparisons with SQL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Section

NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
TEXT_PARAM = re.compile(
    r"(?P<name>[A-Z][A-Za-z][\w \-/()]{2,60}?)\s*[:=]\s*"
    r"(?P<op>[≤≥<>]=?|max\.?|min\.?)?\s*(?P<value>[-+]?\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>mm|cm|km/h|m/s²|m/s|‰|%|kN|kg/m|t|m|s)(?![\w])"
)


@dataclass
class Parameter:
    name: str
    value: float | None
    value_text: str
    unit: str
    condition: str
    source: str
    page: int | None
    section: str


def _to_float(text: str) -> float | None:
    m = NUMBER.search(text or "")
    return float(m.group().replace(",", ".")) if m else None


def _parse_md_table(md: str) -> list[list[str]]:
    rows = []
    for line in md.splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue  # skip the |---|---| separator
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def _find_col(header: list[str], *names: str) -> int | None:
    for i, h in enumerate(header):
        if any(n in h.lower() for n in names):
            return i
    return None


def parameters_from_table(sec: Section) -> list[Parameter]:
    rows = _parse_md_table(sec.text)
    if len(rows) < 2:
        return []
    header = rows[0]
    c_name = _find_col(header, "parameter", "item", "property", "description")
    c_val = _find_col(header, "value", "limit")
    if c_name is None or c_val is None:
        return []
    c_unit = _find_col(header, "unit")
    c_cond = _find_col(header, "condition", "note", "remark", "applies")
    out = []
    for r in rows[1:]:
        if len(r) <= max(c_name, c_val):
            continue
        out.append(
            Parameter(
                name=r[c_name],
                value=_to_float(r[c_val]),
                value_text=r[c_val],
                unit=r[c_unit] if c_unit is not None and c_unit < len(r) else "",
                condition=r[c_cond] if c_cond is not None and c_cond < len(r) else "",
                source=sec.source,
                page=sec.page,
                section=sec.heading,
            )
        )
    return out


def parameters_from_text(sec: Section) -> list[Parameter]:
    out = []
    for m in TEXT_PARAM.finditer(sec.text):
        out.append(
            Parameter(
                name=m.group("name").strip(),
                value=_to_float(m.group("value")),
                value_text=((m.group("op") or "") + " " + m.group("value")).strip(),
                unit=m.group("unit"),
                condition="",
                source=sec.source,
                page=sec.page,
                section=sec.heading,
            )
        )
    return out


def extract_parameters(sections: list[Section]) -> list[Parameter]:
    params: list[Parameter] = []
    for sec in sections:
        params += parameters_from_table(sec) if sec.kind == "table" else parameters_from_text(sec)
    return params
