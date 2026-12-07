"""Measure retrieval quality: Hit@k and MRR for vector, keyword and hybrid search.

* Hit@k - share of questions whose correct section is among the top-k results.
* MRR   - mean of 1/rank of the first correct result (1.0 = always first).

Run after ingesting the sample docs:
    python scripts/evaluate.py --k 3                                    # basic set (15 questions)
    python scripts/evaluate.py --k 3 --questions eval/questions_hard.json  # harder set
Writes eval/results/<name>.csv and a bar chart PNG.

Question format: {"question", "source", "section"} or, when several sections are
acceptable, {"question", "answers": [{"source", "section"}, ...]}. Questions with
"source": null are unanswerable from the documents; they are skipped here (there is
no correct section to find) and used by scripts/evaluate_answers.py instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from raildoc.services import build_services


def targets(q: dict) -> set[tuple[str, str]]:
    """Acceptable (source, section) pairs for a question; empty set = unanswerable."""
    if "answers" in q:
        return {(a["source"], a["section"]) for a in q["answers"]}
    return {(q["source"], q["section"])} if q.get("source") else set()


def evaluate(services, questions: list[dict], k: int = 3) -> pd.DataFrame:
    rows = []
    answerable = [q for q in questions if targets(q)]
    for mode in ("vector", "keyword", "hybrid"):
        for q in answerable:
            results = services.retriever.search(q["question"], k=k, mode=mode)
            ok = targets(q)
            rank = next((i for i, r in enumerate(results, 1) if (r.chunk.source, r.chunk.section) in ok), None)
            rows.append({"mode": mode, "type": q.get("type", "basic"), "question": q["question"],
                         "rank": rank, "hit": rank is not None, "rr": 1 / rank if rank else 0.0})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, k: int) -> pd.DataFrame:
    return df.groupby("mode").agg(**{f"hit@{k}": ("hit", "mean"), "mrr": ("rr", "mean")}).round(3).loc[["vector", "keyword", "hybrid"]]


def plot(summary: pd.DataFrame, path: Path, k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = summary.plot.bar(rot=0, figsize=(6, 3.5), ylim=(0, 1.05))
    ax.set_title(f"Retrieval quality (k={k})")
    ax.set_ylabel("score")
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    services = build_services()
    if services.store.count() == 0:
        sys.exit("Index is empty - run `python scripts/ingest.py data/samples` first.")
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    df = evaluate(services, questions, args.k)
    summary = summarize(df, args.k)
    out = Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.questions).stem
    df.to_csv(out / f"{name}_retrieval.csv", index=False)
    plot(summary, out / f"{name}_retrieval.png", args.k)
    skipped = len(questions) - df["question"].nunique()
    print(f"Embedding model: {services.embedder.name} | {df['question'].nunique()} answerable questions"
          + (f" ({skipped} unanswerable skipped)" if skipped else "") + "\n")
    print(summary.to_string())
    if df["type"].nunique() > 1:
        by_type = df[df["mode"] == "hybrid"].groupby("type").agg(n=("hit", "size"), **{f"hit@{args.k}": ("hit", "mean"), "mrr": ("rr", "mean")})
        print("\nHybrid by question type:\n" + by_type.round(3).to_string())
    misses = df[(df["mode"] == "hybrid") & ~df["hit"]]
    if len(misses):
        print("\nHybrid misses:\n" + "\n".join(" - " + q for q in misses["question"]))


if __name__ == "__main__":
    main()
