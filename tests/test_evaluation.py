"""Tests for the answer checks and the harder evaluation set."""

import json
from pathlib import Path

from raildoc.evaluation import check_answer, doc_ids, normalize

ROOT = Path(__file__).resolve().parents[1]

Q_FREIGHT = {"question": "Cant deficiency for freight?", "source": "RTDG-01_Track_Alignment.pdf",
             "section": "2.2 Cant and Cant Deficiency", "expect": "100"}
Q_MULTI = {"question": "Rail and ballast?", "expect": "60E1",
           "answers": [{"source": "RTDG-02_Track_Components.pdf", "section": "2 Rails and Fastenings"},
                       {"source": "RTDG-01_Track_Alignment.pdf", "section": "2.2 Cant and Cant Deficiency"}]}
Q_NONE = {"question": "Max axle load?", "source": None, "section": None}


def test_normalize_ignores_spaces_case_and_dashes():
    assert normalize("5 %") == "5%"
    assert normalize("R350 HT") == "r350ht"
    assert normalize("RTDG‑01") == "rtdg-01"


def test_doc_ids():
    assert doc_ids(Q_FREIGHT) == {"RTDG-01"}
    assert doc_ids(Q_MULTI) == {"RTDG-02", "RTDG-01"}
    assert doc_ids(Q_NONE) == set()


def test_correct_cited_answer_passes():
    r = check_answer(Q_FREIGHT, "Maximum cant deficiency for freight trains: 100 mm [RTDG-01_Track_Alignment.pdf, p. 1, § 2.2].")
    assert r == {"answerable": True, "value_ok": True, "cited_ok": True, "refused": False}


def test_wrong_value_and_missing_citation_fail():
    r = check_answer(Q_FREIGHT, "It is 130 mm.")
    assert r["value_ok"] is False and r["cited_ok"] is False


def test_expect_accepts_alternative_wordings():
    q = {"question": "Ballast grading?", "source": "RTDG-02_Track_Components.pdf", "section": "3 Sleepers and Ballast",
         "expect": ["31.5/63", "31.5mm-63mm"]}
    # real answer from the agent run: en dash and spaces instead of a slash
    assert check_answer(q, "crushed hard rock with a grading of 31.5 mm \u2013 63 mm [RTDG-02]")["value_ok"] is True
    assert check_answer(q, "grading 16/32 mm [RTDG-02]")["value_ok"] is False


def test_multi_section_accepts_any_expected_document():
    assert check_answer(Q_MULTI, "Standard rail is 60E1 [RTDG-02, p. 1, § 2].")["cited_ok"] is True


def test_unanswerable_refusal_detected():
    assert check_answer(Q_NONE, "The documents do not contain any information on axle loads.")["refused"] is True
    assert check_answer(Q_NONE, "The maximum axle load is 22.5 t.")["refused"] is False


def test_hard_question_set_is_well_formed():
    qs = json.loads((ROOT / "eval/questions_hard.json").read_text(encoding="utf-8"))
    sources = {p.name for p in (ROOT / "data/samples").iterdir()}
    assert len(qs) >= 20
    for q in qs:
        assert q["question"] and q["type"]
        for s in [a["source"] for a in q.get("answers", [])] + ([q["source"]] if q.get("source") else []):
            assert s in sources, s
    assert sum(1 for q in qs if not doc_ids(q)) >= 3  # some unanswerable questions
