"""Answer-level evaluation: run the agent on every question and check its final answer.

    python scripts/evaluate_answers.py                                   # harder set
    python scripts/evaluate_answers.py --questions eval/questions.json --limit 5

Needs a working LLM (Ollama or an OpenAI-compatible API such as Groq, set in .env).
Each question is one agent run, i.e. a few LLM calls, so --delay waits between
questions to stay under free-tier rate limits.

Reports, per question and overall:
  value_ok  expected value / key phrase is in the answer
  cited_ok  the expected document is cited
  refused   (unanswerable questions) the agent said the documents don't cover it
Results: eval/results/<name>_answers.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from raildoc.evaluation import check_answer
from raildoc.services import build_services


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions_hard.json")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds to wait between questions")
    args = ap.parse_args()

    services = build_services()
    if services.store.count() == 0:
        sys.exit("Index is empty - run `python scripts/ingest.py data/samples` first.")
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    agent = services.agent()
    rows = []
    for i, q in enumerate(questions, 1):
        try:
            ans = agent.chat(q["question"])
            text, tools, error = ans.text, [tc.name for tc in ans.tool_calls], ""
        except Exception as exc:  # keep going; one failed call shouldn't stop the run
            text, tools, error = "", [], str(exc)[:200]
        res = check_answer(q, text)
        rows.append({"type": q.get("type", "basic"), "question": q["question"], "tools": " > ".join(tools),
                     **res, "error": error, "answer": text})
        if res["answerable"]:
            mark = "ok " if (res["value_ok"] is not False and res["cited_ok"]) else "CHECK"
        else:
            mark = "ok " if res["refused"] else "CHECK"
        print(f"[{i:2}/{len(questions)}] {mark}  {q['question']}" + (f"  (error: {error})" if error else ""))
        if i < len(questions):
            time.sleep(args.delay)

    df = pd.DataFrame(rows)
    out = Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(args.questions).stem}_answers.csv"
    df.to_csv(path, index=False)

    ans = df[df["answerable"]]
    una = df[~df["answerable"]]
    print(f"\nModel: {services.settings.llm_model} | {len(df)} questions | errors: {(df['error'] != '').sum()}")
    if len(ans):
        with_value = ans[ans["value_ok"].notna()]
        print(f"Answerable ({len(ans)}): value correct {with_value['value_ok'].astype(bool).mean():.0%} "
              f"of {len(with_value)} | correct document cited {ans['cited_ok'].astype(bool).mean():.0%}")
    if len(una):
        print(f"Unanswerable ({len(una)}): said 'not in the documents' {una['refused'].astype(bool).mean():.0%}")
    print(f"\nFull answers: {path}  (read every CHECK row - the string checks are strict)")


if __name__ == "__main__":
    main()
