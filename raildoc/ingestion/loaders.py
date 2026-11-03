"""Document loaders: PDF (PyMuPDF / pdfplumber / Docling), HTML and Markdown.

Each loader returns a list of `Section`s, so everything downstream (chunking,
embedding, parameter extraction) is independent of the file format.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Section
from .layout import Line, lines_to_sections, rows_to_markdown

SUPPORTED = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}


def load_document(path: str | Path, parser: str = "auto") -> list[Section]:
    """Load any supported file. `parser` picks the PDF backend:
    "auto" (PyMuPDF if installed, else pdfplumber), "pymupdf", "pdfplumber", "docling".
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, parser)
    if ext in {".html", ".htm"}:
        return load_html(path.read_text(encoding="utf-8", errors="ignore"), source=path.name)
    if ext in {".md", ".markdown", ".txt"}:
        return markdown_to_sections(path.read_text(encoding="utf-8", errors="ignore"), source=path.name)
    raise ValueError(f"Unsupported file type: {ext} (supported: {sorted(SUPPORTED)})")


# --------------------------------------------------------------------------- PDF
def load_pdf(path: Path, parser: str = "auto") -> list[Section]:
    if parser == "docling":
        return _load_pdf_docling(path)
    if parser in ("auto", "pymupdf"):
        try:
            return lines_to_sections(list(_lines_pymupdf(path)), source=path.name)
        except ImportError:
            if parser == "pymupdf":
                raise
    return lines_to_sections(list(_lines_pdfplumber(path)), source=path.name)


def _inside(bbox, rect) -> bool:
    """True if bbox (x0, y0, x1, y1) lies inside rect (with a small tolerance)."""
    x0, y0, x1, y1 = bbox
    rx0, ry0, rx1, ry1 = rect
    return x0 >= rx0 - 2 and y0 >= ry0 - 2 and x1 <= rx1 + 2 and y1 <= ry1 + 2


def _lines_pymupdf(path: Path):
    """PyMuPDF backend: fast, gives font size/bold flags and detects tables."""
    try:
        import pymupdf  # PyMuPDF >= 1.24
    except ImportError:
        import fitz as pymupdf  # older PyMuPDF releases

    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            items: list[Line] = []

            # 1) Tables -> one Markdown "line" each; remember their area
            table_rects = []
            try:
                for tab in page.find_tables().tables:
                    md = rows_to_markdown(tab.extract())
                    if md:
                        table_rects.append(tuple(tab.bbox))
                        items.append(Line(md, 0, False, page_no, y=tab.bbox[1], kind="table"))
            except Exception:  # table detection is best-effort
                pass

            # 2) Text lines with font information, skipping text inside tables
            for block in page.get_text("dict")["blocks"]:
                if block.get("type", 0) != 0:  # 0 = text, 1 = image
                    continue
                for line in block["lines"]:
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans or any(_inside(line["bbox"], r) for r in table_rects):
                        continue
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    size = max(s["size"] for s in spans)
                    # flags bit 4 (value 16) = bold; also trust the font name
                    bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                    items.append(Line(text, size, bold, page_no, y=line["bbox"][1]))

            yield from sorted(items, key=lambda ln: ln.y)


def _lines_pdfplumber(path: Path):
    """pdfplumber backend: pure Python fallback with the same output shape."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            items: list[Line] = []
            tables = page.find_tables()
            rects = [t.bbox for t in tables]  # (x0, top, x1, bottom)
            for t in tables:
                md = rows_to_markdown(t.extract())
                if md:
                    items.append(Line(md, 0, False, page_no, y=t.bbox[1], kind="table"))

            words = page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False, use_text_flow=True)
            rows: dict[int, list[dict]] = {}
            for w in words:
                if any(_inside((w["x0"], w["top"], w["x1"], w["bottom"]), r) for r in rects):
                    continue
                rows.setdefault(round(w["top"] / 3), []).append(w)  # group words on the same line
            for _, ws in sorted(rows.items()):
                ws.sort(key=lambda w: w["x0"])
                text = " ".join(w["text"] for w in ws)
                size = max(w["size"] for w in ws)
                bold = all("bold" in w["fontname"].lower() for w in ws)
                items.append(Line(text, size, bold, page_no, y=ws[0]["top"]))
            yield from sorted(items, key=lambda ln: ln.y)


def _load_pdf_docling(path: Path) -> list[Section]:
    """Docling backend: layout-aware conversion of the PDF into Markdown.

    Slower and heavier than PyMuPDF, but much better on multi-column layouts and
    complex tables. Page numbers are not kept in this simple path.
    """
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(str(path))
    return markdown_to_sections(result.document.export_to_markdown(), source=path.name)


# ------------------------------------------------------------------- Markdown
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def markdown_to_sections(md: str, source: str) -> list[Section]:
    sections: list[Section] = []
    heading, buf, table = "Introduction", [], []

    def flush_text():
        nonlocal buf
        text = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if text:
            sections.append(Section(text, heading, None, source))
        buf = []

    def flush_table():
        nonlocal table
        if table:
            sections.append(Section("\n".join(table), heading, None, source, kind="table"))
        table = []

    for raw in md.splitlines():
        line = raw.strip()
        if line.startswith("|"):
            flush_text()
            table.append(line)
            continue
        flush_table()
        m = MD_HEADING.match(line)
        if m:
            flush_text()
            heading = m.group(2).strip()
        elif line:
            buf.append(line)
    flush_table()
    flush_text()
    return sections


# ----------------------------------------------------------------------- HTML
def load_html(html: str, source: str) -> list[Section]:
    """Walk an HTML page in document order and keep headings, paragraphs, lists and tables."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()  # remove boilerplate that would pollute the index

    root = soup.find("main") or soup.find("article") or soup.body or soup
    sections: list[Section] = []
    heading = (soup.title.string.strip() if soup.title and soup.title.string else "Introduction")
    buf: list[str] = []

    def flush():
        nonlocal buf
        text = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if text:
            sections.append(Section(text, heading, None, source))
        buf = []

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre"]):
        if el.find_parent("table") is not None:
            continue  # cells are handled by the table itself
        if el.name == "li" and el.find_parent("li") is not None:
            continue  # nested list items are part of their parent
        if el.name in {"h1", "h2", "h3", "h4"}:
            flush()
            heading = el.get_text(" ", strip=True)
        elif el.name == "table":
            flush()
            rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])] for tr in el.find_all("tr")]
            md = rows_to_markdown(rows)
            if md:
                sections.append(Section(md, heading, None, source, kind="table"))
        else:
            text = el.get_text(" ", strip=True)
            if text:
                buf.append(("- " if el.name == "li" else "") + text)
    flush()
    return sections
