"""Command-line interface.

    python scripts/ask.py "What is the maximum cant on slab track?"          # agent (needs an LLM)
    python scripts/ask.py --search "sleeper spacing"                         # retrieval only, no LLM
    python scripts/ask.py --chat                                             # multi-turn chat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raildoc.services import build_services


def print_answer(ans) -> None:
    for tc in ans.tool_calls:
        print(f"  [tool] {tc.name}({tc.arguments})")
    print("\n" + ans.text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--search", action="store_true", help="only run hybrid search")
    ap.add_argument("--chat", action="store_true", help="interactive multi-turn chat")
    ap.add_argument("-k", type=int, default=4)
    args = ap.parse_args()
    services = build_services()

    if args.search:
        print(services.toolbox.search_documents(args.question, top_k=args.k))
        return
    agent = services.agent()
    if not args.chat:
        print_answer(agent.chat(args.question))
        return
    history: list[dict] = []
    while True:
        q = input("you> ").strip()
        if q in {"", "exit", "quit"}:
            break
        ans = agent.chat(q, history)
        print_answer(ans)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": ans.text}]


if __name__ == "__main__":
    main()
