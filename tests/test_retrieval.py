import pytest

from raildoc.bm25 import BM25, tokenize


def test_tokenizer_keeps_technical_tokens():
    assert tokenize("Rail 60E1, EW 60-500-1:12 and R350HT") == ["rail", "60e1", "ew", "60-500-1", "12", "r350ht"]


def test_bm25_prefers_documents_with_rare_query_terms():
    bm = BM25(["ballast depth sleeper", "cant deficiency curve", "cant curve radius curve"])
    scores = bm.scores("cant deficiency")
    assert scores.index(max(scores)) == 1
    assert scores[0] == 0


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_search_returns_correct_section(services, mode):
    res = services.retriever.search("sleeper spacing on secondary lines", k=3, mode=mode)
    assert res, "no results"
    assert any(r.chunk.section == "3 Sleepers and Ballast" for r in res)


def test_search_can_filter_by_source(services):
    res = services.retriever.search("minimum diameter", k=5, source="RTDG-03_Drainage.html")
    assert res and all(r.chunk.source == "RTDG-03_Drainage.html" for r in res)


def test_hybrid_matches_exact_turnout_code(services):
    res = services.retriever.search("EW 60-1200-1:18.5", k=1)
    assert res[0].chunk.section == "4 Turnouts"


def test_reingest_unchanged_file_is_skipped(services, sample_dir):
    before = services.store.count()
    report = services.pipeline.ingest_file(sample_dir / "RTDG-01_Track_Alignment.pdf", parser="pdfplumber")
    assert report.status == "skipped"
    assert services.store.count() == before


def test_forced_reingest_does_not_duplicate_chunks(services, sample_dir):
    before = services.store.count()
    report = services.pipeline.ingest_file(sample_dir / "RTDG-02_Track_Components.pdf", parser="pdfplumber", force=True)
    assert report.status == "ingested"
    assert services.store.count() == before


def test_evaluation_script_runs(services):
    import json
    from pathlib import Path

    import evaluate

    qs = json.loads((Path(__file__).resolve().parents[1] / "eval" / "questions.json").read_text())
    summary = evaluate.summarize(evaluate.evaluate(services, qs, k=3), k=3)
    assert summary.loc["hybrid", "hit@3"] >= 0.8
