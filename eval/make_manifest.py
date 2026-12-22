"""Record which PDFs an evaluation used, and check them against the gold set.

Page numbers differ between versions of a paper, so scores only mean something
together with the exact files. The PDFs are not in the repository; their
arXiv version, page count and SHA-256 are.

Usage:
    uv run python eval/make_manifest.py data/corpus/*.pdf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent


def describe(pdf: Path) -> dict:
    with pymupdf.open(pdf) as doc:
        pages = doc.page_count
        stamp = re.search(r"arXiv:(\d{4}\.\d{4,5}v\d+)", doc[0].get_text())
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    arxiv = stamp.group(1) if stamp else None
    return {"doc_id": pdf.stem, "arxiv": arxiv, "pages": pages, "sha256": digest}


def problems(corpus: list[dict], gold: list[dict]) -> list[str]:
    """Gold papers without a PDF, and gold pages past the end of the PDF."""
    pages = {d["doc_id"]: d["pages"] for d in corpus}
    found = [f"no PDF named {d}.pdf" for d in sorted({r["doc_id"] for r in gold} - set(pages))]
    for r in gold:
        last = max(r["answer_pages"])
        if last > pages.get(r["doc_id"], last):
            found.append(f"{r['id']}: gold page {last}, but {r['doc_id']} ends earlier")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", type=Path, nargs="+")
    ap.add_argument("--gold", type=Path, default=HERE / "gold.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "corpus.json")
    args = ap.parse_args(argv)

    corpus = [describe(p) for p in sorted(args.pdfs, key=lambda p: p.stem)]
    gold = [json.loads(line) for line in args.gold.read_text().splitlines() if line.strip()]
    found = problems(corpus, gold)
    if found:
        print("The PDFs do not fit the gold set:", *found, sep="\n  ", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(corpus, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}: {len(corpus)} PDFs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
