from raildoc.extraction import extract_parameters
from raildoc.ingestion.chunker import chunk_sections, split_table, split_text
from raildoc.ingestion.layout import Line, is_heading, lines_to_sections
from raildoc.ingestion.loaders import load_document, load_html, markdown_to_sections


def test_heading_detection_rules():
    body = 10.0
    assert is_heading(Line("2.2 Cant and Cant Deficiency", 12, True, 1), body)
    assert is_heading(Line("Scope", 14, False, 1), body)             # bigger font
    assert not is_heading(Line("The cant shall be limited.", 10, False, 1), body)
    assert not is_heading(Line("This is a full sentence in bold.", 10, True, 1), body)


def test_lines_to_sections_repairs_hyphenation_and_skips_page_numbers():
    lines = [
        Line("1 Scope", 14, True, 1),
        Line("The design of the hori-", 10, False, 1),
        Line("zontal alignment.", 10, False, 1),
        Line("3", 10, False, 1),  # page number
    ]
    secs = lines_to_sections(lines, "x.pdf")
    assert len(secs) == 1
    assert secs[0].heading == "1 Scope"
    assert secs[0].text == "The design of the horizontal alignment."


def test_pdf_loader_finds_headings_pages_and_tables(sample_dir):
    secs = load_document(sample_dir / "RTDG-01_Track_Alignment.pdf", parser="pdfplumber")
    headings = {s.heading for s in secs}
    assert {"2.2 Cant and Cant Deficiency", "3.1 Gradients"} <= headings
    tables = [s for s in secs if s.kind == "table"]
    assert len(tables) == 3
    assert any(s.page == 2 for s in secs)
    assert "| Maximum applied cant | 160 | mm |" in tables[0].text


def test_html_loader_drops_boilerplate_and_keeps_tables(sample_dir):
    secs = load_document(sample_dir / "RTDG-03_Drainage.html")
    text = " ".join(s.text for s in secs)
    assert "console.log" not in text and "Home | Guidelines" not in text
    assert any(s.kind == "table" and "Minimum drainage pipe diameter" in s.text for s in secs)
    assert any(s.heading == "3 Earthworks" and s.text.startswith("- ") for s in secs)


def test_html_nested_lists_not_duplicated():
    secs = load_html("<h2>A</h2><ul><li>outer<ul><li>inner</li></ul></li></ul>", "t.html")
    assert secs[0].text.count("inner") == 1


def test_markdown_sections():
    md = "# Title\nIntro text\n## Limits\n| Parameter | Value |\n|---|---|\n| Cant | 160 |\nAfter table"
    secs = markdown_to_sections(md, "a.md")
    assert [(s.heading, s.kind) for s in secs] == [("Title", "text"), ("Limits", "table"), ("Limits", "text")]


def test_split_text_respects_max_size_and_overlaps():
    text = " ".join(f"Sentence number {i} is about track geometry." for i in range(60))
    parts = split_text(text, max_chars=300, overlap=60)
    assert len(parts) > 1
    assert all(len(p) <= 300 for p in parts)
    # overlap: end of one chunk re-appears at the start of the next
    assert parts[0].split()[-1] in parts[1]


def test_split_table_repeats_header():
    md = "| Parameter | Value |\n|---|---|\n" + "\n".join(f"| p{i} | {i} |" for i in range(100))
    parts = split_table(md, max_chars=200)
    assert len(parts) > 1
    assert all(p.startswith("| Parameter | Value |") for p in parts)


def test_chunk_ids_are_deterministic(sample_dir):
    secs = load_document(sample_dir / "RTDG-02_Track_Components.pdf", parser="pdfplumber")
    assert [c.id for c in chunk_sections(secs)] == [c.id for c in chunk_sections(secs)]


def test_parameter_extraction_from_tables(sample_dir):
    params = extract_parameters(load_document(sample_dir / "RTDG-01_Track_Alignment.pdf", parser="pdfplumber"))
    cant = [p for p in params if p.name == "Maximum applied cant"]
    assert {(p.value, p.condition) for p in cant} == {(160.0, "ballasted track"), (170.0, "slab track")}
    assert all(p.unit == "mm" and p.page == 1 for p in cant)
