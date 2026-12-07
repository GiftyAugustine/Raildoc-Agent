"""Answer-level checks for the agent (used by scripts/evaluate_answers.py).

Retrieval metrics (Hit@k, MRR) only tell us whether the right section was *found*.
These checks look at the agent's final *answer*:

* value_ok - the expected value or key phrase appears in the answer
             ("expect" can be one string or a list of acceptable alternatives)
* cited_ok - the answer cites the expected document (e.g. "RTDG-01")
* refused  - for unanswerable questions, the agent says the documents don't cover it
             instead of inventing an answer

The checks are simple string rules on purpose: cheap, deterministic and easy to
explain. They can miss a correct answer written in an unusual way, so a failed
check means "look at this answer", not automatically "wrong".
"""

from __future__ import annotations

import re

REFUSAL = re.compile(
    r"not (?:contain|include|cover|covered|found|mention|mentioned|specified|specify|provide|provided|available|addressed|stated|listed)"
    r"|no (?:information|data|mention|details?|value|limit|specification|guidance)"
    r"|(?:doesn't|does not|do not|don't) (?:contain|include|cover|mention|specify|provide|say|address|state|list)"
    r"|(?:cannot|can't|could not|couldn't|unable to) (?:find|locate|answer)"
    r"|outside (?:the )?scope|not part of",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lower-case, drop spaces and thin spaces, unify dashes: '5 %' -> '5%', 'R350 HT' -> 'r350ht'."""
    text = text.lower().replace(" ", "").replace(" ", "").replace(" ", "")
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-")
    return re.sub(r"\s+", "", text)


def doc_ids(question: dict) -> set[str]:
    """Short document IDs the answer should cite, e.g. {'RTDG-01'}."""
    if "answers" in question:
        sources = [a["source"] for a in question["answers"]]
    else:
        sources = [question["source"]] if question.get("source") else []
    return {s.split("_")[0] for s in sources}


def check_answer(question: dict, answer: str) -> dict:
    """Return the check results for one question/answer pair."""
    ids = doc_ids(question)
    if not ids:  # unanswerable question
        return {"answerable": False, "value_ok": None, "cited_ok": None, "refused": bool(REFUSAL.search(answer))}

    expect = question.get("expect")
    alternatives = [expect] if isinstance(expect, str) else (expect or [])
    norm = normalize(answer)
    return {
        "answerable": True,
        "value_ok": None if not alternatives else any(normalize(a) in norm for a in alternatives),
        "cited_ok": any(normalize(i) in norm for i in ids),
        "refused": bool(REFUSAL.search(answer)),
    }
