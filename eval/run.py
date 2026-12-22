"""Evaluation harness: score each retrieval arm against the gold set.

Runs dense-only, BM25-only, RRF-fused, and RRF+rerank over every gold question
and reports Recall@k, MRR, nDCG@k for each — the table that proves (or
disproves) that hybrid+rerank beats single-method retrieval.

Split-aware: --split dev or test. Tune on dev; report final numbers on test.

Usage:
    uv run python eval/run.py eval/gold.jsonl --split test
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

from citegrep.config import get_settings
from citegrep.embeddings import BGEM3Dense, BM25Sparse
from citegrep.index import DENSE_NAME, SPARSE_NAME
from citegrep.retrieval import BGEReranker, hybrid_search, retrieve

sys.path.insert(0, str(Path(__file__).parent))
from metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def load_gold(path: Path, split: str | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if split:
        rows = [r for r in rows if r.get("split", "test") == split]
    return rows


def count_relevant(gold: list[dict], client: QdrantClient, collection: str) -> list[int]:
    """For each question, how many indexed chunks lie on a gold page of its document.

    nDCG needs this for the ideal ranking. A count of zero means the paper is
    not indexed or its doc_id differs from the PDF file name. That would score
    as a retrieval miss, so it is an error instead.
    """
    counts = []
    for row in gold:
        on_gold_page = models.Filter(
            must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=row["doc_id"])),
                models.FieldCondition(key="pages", match=models.MatchAny(any=row["answer_pages"])),
            ]
        )
        counts.append(client.count(collection, count_filter=on_gold_page, exact=True).count)
    missing = [f"{r['id']} ({r['doc_id']})" for r, n in zip(gold, counts, strict=True) if n == 0]
    if missing:
        raise ValueError(f"no indexed chunk on the gold pages of: {', '.join(missing)}")
    return counts


def _pages_in_doc(pairs: list[tuple[str, list[int]]], doc_id: str) -> list[list[int]]:
    """Page lists in rank order; a chunk of another document gets no pages, so it never hits."""
    return [pages if d == doc_id else [] for d, pages in pairs]


def evaluate(
    gold: list[dict],
    n_relevant: list[int],
    client,
    collection,
    dense,
    sparse,
    reranker,
    k=5,
    candidates=20,
):
    arms = {"dense_only": [], "bm25_only": [], "rrf": [], "rrf_rerank": []}
    for row, n_rel in zip(gold, n_relevant, strict=True):
        q = row["question"]
        gold_pages = set(row["answer_pages"])

        dvec = dense.embed([q])[0]
        svec = sparse.embed_query(q)
        sparse_vec = models.SparseVector(indices=svec.indices, values=svec.values)

        d = client.query_points(
            collection_name=collection, query=dvec, using=DENSE_NAME, limit=k, with_payload=True
        ).points
        b = client.query_points(
            collection_name=collection,
            query=sparse_vec,
            using=SPARSE_NAME,
            limit=k,
            with_payload=True,
        ).points
        fused = hybrid_search(client, collection, q, dense, sparse, candidates=candidates)
        reranked = retrieve(
            client, collection, q, dense, sparse, reranker, candidates=candidates, top_k=k
        )

        for name, pairs in [
            ("dense_only", [(p.payload["doc_id"], p.payload["pages"]) for p in d]),
            ("bm25_only", [(p.payload["doc_id"], p.payload["pages"]) for p in b]),
            ("rrf", [(c.doc_id, c.pages) for c in fused[:k]]),
            ("rrf_rerank", [(c.doc_id, c.pages) for c in reranked]),
        ]:
            chunks = _pages_in_doc(pairs, row["doc_id"])
            arms[name].append(
                {
                    "recall": recall_at_k(chunks, gold_pages, k),
                    "mrr": reciprocal_rank(chunks, gold_pages),
                    "ndcg": ndcg_at_k(chunks, gold_pages, k, n_rel),
                }
            )
    return arms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path)
    ap.add_argument("--split", default=None, help="dev | test | (all if omitted)")
    ap.add_argument("--collection", default="chunks")
    ap.add_argument("--qdrant-url", default=get_settings().qdrant_url, help="default: QDRANT_URL")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=20)
    args = ap.parse_args(argv)

    gold = load_gold(args.gold, args.split)
    if not gold:
        print(f"No gold rows for split={args.split}", file=sys.stderr)
        return 1
    print(
        f"Evaluating {len(gold)} questions (split={args.split or 'all'}, k={args.k})...",
        file=sys.stderr,
    )

    client = QdrantClient(url=args.qdrant_url)
    try:
        n_relevant = count_relevant(gold, client, args.collection)
    except ValueError as e:
        print(f"Cannot evaluate: {e}", file=sys.stderr)
        return 1

    dense, sparse, reranker = BGEM3Dense(), BM25Sparse(), BGEReranker()
    arms = evaluate(
        gold,
        n_relevant,
        client,
        args.collection,
        dense,
        sparse,
        reranker,
        k=args.k,
        candidates=args.candidates,
    )

    print(f"\n{'arm':<14} {'Recall@' + str(args.k):>10} {'MRR':>8} {'nDCG@' + str(args.k):>9}")
    print("-" * 44)
    for name, scores in arms.items():
        r = statistics.mean(s["recall"] for s in scores)
        m = statistics.mean(s["mrr"] for s in scores)
        n = statistics.mean(s["ndcg"] for s in scores)
        print(f"{name:<14} {r:>10.3f} {m:>8.3f} {n:>9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
