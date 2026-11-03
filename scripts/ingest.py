"""Ingest files or folders into the index.

    python scripts/ingest.py data/samples
    python scripts/ingest.py my_spec.pdf --parser docling --force
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raildoc.services import build_services


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="files or folders")
    ap.add_argument("--parser", default="auto", choices=["auto", "pymupdf", "pdfplumber", "docling"])
    ap.add_argument("--force", action="store_true", help="re-ingest even if the file is unchanged")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    services = build_services()
    reports = []
    for p in map(Path, args.paths):
        if p.is_dir():
            reports += services.pipeline.ingest_dir(p, parser=args.parser, force=args.force)
        else:
            reports.append(services.pipeline.ingest_file(p, parser=args.parser, force=args.force))
    services.retriever.refresh()

    for r in reports:
        print(f"{r.status:9} {r.source:40} sections={r.sections:3} chunks={r.chunks:3} params={r.parameters:3} {r.message}")
    print(f"\nIndex now holds {services.store.count()} chunks.")


if __name__ == "__main__":
    main()
