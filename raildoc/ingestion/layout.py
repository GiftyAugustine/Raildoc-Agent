"""Turn raw PDF lines (text + font info) into heading-delimited sections.

PDF files have no real "structure": a heading is just text that is bigger or
bolder than the rest. Every PDF backend (PyMuPDF, pdfplumber) is converted into
the same `Line` objects first, and this module decides which lines are headings.
Because it only sees plain data, it is easy to unit-test.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ..models import Section

# "2", "2.3", "2.3.1" followed by a capitalised word -> typical spec heading
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-ZÄÖÜ]")
PAGE_FOOTER = re.compile(r"^(page\s*)?\d+(\s*(/|of)\s*\d+)?$", re.IGNORECASE)


@dataclass
class Line:
    text: str
    size: float           # font size in points
    bold: bool
    page: int             # 1-based
    y: float = 0.0        # vertical position, used to keep reading order
    kind: str = "text"    # "text" or "table" (a whole Markdown table)


def body_font_size(lines: list[Line]) -> float:
    """Most common font size, weighted by characters = the body text size."""
    counts: Counter[float] = Counter()
    for ln in lines:
        if ln.kind == "text":
            counts[round(ln.size, 1)] += len(ln.text)
    return counts.most_common(1)[0][0] if counts else 10.0


def is_heading(line: Line, body_size: float) -> bool:
    text = line.text.strip()
    if line.kind != "text" or not text or len(text) > 90:
        return False
    if text.endswith((".", ",", ";", ":")) and not NUMBERED_HEADING.match(text):
        return False  # full sentences are body text, not headings
    bigger = line.size >= body_size * 1.15
    numbered_bold = line.bold and bool(NUMBERED_HEADING.match(text))
    short_bold = line.bold and len(text) <= 60 and not text[0].islower()
    return bigger or numbered_bold or short_bold


def lines_to_sections(lines: list[Line], source: str, default_heading: str = "Introduction") -> list[Section]:
    """Group lines into Sections. Tables become their own Section (kind="table")."""
    body = body_font_size(lines)
    sections: list[Section] = []
    heading = default_heading
    buf: list[str] = []
    buf_page: int | None = None

    def flush():
        nonlocal buf, buf_page
        text = _join_lines(buf)
        if text:
            sections.append(Section(text=text, heading=heading, page=buf_page, source=source))
        buf, buf_page = [], None

    for ln in lines:
        text = ln.text.strip()
        if not text or PAGE_FOOTER.match(text):
            continue
        if ln.kind == "table":
            flush()
            sections.append(Section(text=text, heading=heading, page=ln.page, source=source, kind="table"))
        elif is_heading(ln, body):
            flush()
            heading = text
        else:
            if buf_page is None:
                buf_page = ln.page
            elif ln.page != buf_page and len(" ".join(buf)) > 200:
                # new page inside a long section: start a new Section so the
                # page number in citations stays accurate
                flush()
                buf_page = ln.page
            buf.append(text)
    flush()
    return sections


def _join_lines(lines: list[str]) -> str:
    """Re-join PDF lines into paragraphs and repair hyphenation ("cur-\nvature")."""
    out = ""
    for t in lines:
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t
        elif out:
            out += " " + t
        else:
            out = t
    return re.sub(r"\s+", " ", out).strip()


def rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert a table (list of rows) into a Markdown table string."""
    clean = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r and any(c for c in r)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    header, *body = clean
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    md += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(md)
