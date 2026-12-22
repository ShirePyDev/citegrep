"""Evaluation harness: rank every gold question with each retrieval arm.

Arms: dense only, BM25 only, RRF fusion, RRF + reranking. The output is a JSON
file with one relevance flag per rank and question, plus what is needed to
repeat the run. report.py turns it into the results table and the figures.

Tune on dev. Run test once, for the final numbers.

Usage:
    uv run python eval/run.py eval/gold.jsonl --split dev --out eval/results/dev.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from qdrant_client import QdrantClient, models

from citegrep.config import get_settings
from citegrep.embeddings import DENSE_MODEL, SPARSE_MODEL, BGEM3Dense, BM25Sparse
from citegrep.index import DENSE_NAME, SPARSE_NAME
from citegrep.retrieval import BGEReranker, hybrid_search, retrieve

sys.path.insert(0, str(Path(__file__).parent))
from metrics import hit_at_k, mrr_at_k, ndcg_at_k

ARMS = ("dense_only", "bm25_only", "rrf", "rrf_rerank")
PACKAGES = (
    "qdrant-client",
    "sentence-transformers",
    "transformers",
    "torch",
    "fastembed",
    "pymupdf",
)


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


def _flags(pairs: list[tuple[str, list[int]]], row: dict) -> list[bool]:
    """Relevance in rank order: the gold paper, and at least one of its gold pages."""
    gold_pages = set(row["answer_pages"])
    return [doc == row["doc_id"] and bool(gold_pages & set(pages)) for doc, pages in pairs]


def evaluate(
    gold: list[dict],
    n_relevant: list[int],
    client,
    collection,
    dense,
    sparse,
    reranker,
    depth=20,
) -> list[dict]:
    """One record per question, with each arm's relevance flags for ranks 1 to `depth`."""
    records = []
    for row, n_rel in zip(gold, n_relevant, strict=True):
        q = row["question"]
        dvec = dense.embed([q])[0]
        svec = sparse.embed_query(q)
        sparse_vec = models.SparseVector(indices=svec.indices, values=svec.values)

        def single(vector, using):
            points = client.query_points(
                collection_name=collection,
                query=vector,
                using=using,
                limit=depth,
                with_payload=True,
            ).points
            return [(p.payload["doc_id"], p.payload["pages"]) for p in points]

        fused = hybrid_search(client, collection, q, dense, sparse, candidates=depth)
        reranked = retrieve(
            client, collection, q, dense, sparse, reranker, candidates=depth, top_k=depth
        )
        ranked = {
            "dense_only": single(dvec, DENSE_NAME),
            "bm25_only": single(sparse_vec, SPARSE_NAME),
            "rrf": [(c.doc_id, c.pages) for c in fused],
            "rrf_rerank": [(c.doc_id, c.pages) for c in reranked],
        }
        records.append(
            {
                "id": row["id"],
                "doc_id": row["doc_id"],
                "type": row["type"],
                "n_relevant": n_rel,
                "flags": {arm: _flags(pairs, row) for arm, pairs in ranked.items()},
            }
        )
    return records


def score(record: dict, arm: str, k: int) -> dict[str, float]:
    flags = record["flags"][arm]
    return {
        "hit": hit_at_k(flags, k),
        "mrr": mrr_at_k(flags, k),
        "ndcg": ndcg_at_k(flags, k, record["n_relevant"]),
    }


def _git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True).stdout.strip()


def _model_revision(repo: str) -> str | None:
    """The Hugging Face commit of the cached model, read from its snapshot folder."""
    path = try_to_load_from_cache(repo, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def run_info(args: argparse.Namespace, points: int) -> dict:
    """What someone needs to know to repeat the run."""
    corpus = json.loads(args.corpus.read_text()) if args.corpus.is_file() else None
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": args.split or "all",
        "depth": args.candidates,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_modified_files": _git("status", "--porcelain", "--untracked-files=no").splitlines(),
        "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        "corpus": corpus,
        "collection_points": points,
        "models": {
            "dense": [DENSE_MODEL, _model_revision(DENSE_MODEL)],
            "sparse": [SPARSE_MODEL, None],
            "reranker": [BGEReranker.MODEL, _model_revision(BGEReranker.MODEL)],
        },
        "packages": {name: version(name) for name in PACKAGES},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path)
    ap.add_argument("--split", default=None, help="dev | test | (all if omitted)")
    ap.add_argument("--collection", default="chunks")
    ap.add_argument("--qdrant-url", default=get_settings().qdrant_url, help="default: QDRANT_URL")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=20, help="ranks to retrieve and record")
    ap.add_argument("--corpus", type=Path, default=Path("eval/corpus.json"), help="PDF manifest")
    ap.add_argument("--out", type=Path, help="write per-question results here (JSON)")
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
    records = evaluate(
        gold,
        n_relevant,
        client,
        args.collection,
        dense,
        sparse,
        reranker,
        depth=args.candidates,
    )

    # Before the summary: a finished run must not be lost to a formatting error.
    if args.out:
        info = run_info(args, client.count(args.collection, exact=True).count)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"run": info, "questions": records}, indent=1) + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)

    k = args.k
    print(f"\n{'arm':<14} {f'Hit@{k}':>8} {f'MRR@{k}':>8} {f'nDCG@{k}':>8}")
    print("-" * 41)
    for arm in ARMS:
        scores = [score(r, arm, k) for r in records]
        means = [statistics.mean(s[m] for s in scores) for m in ("hit", "mrr", "ndcg")]
        print(f"{arm:<14} " + " ".join(f"{m:>8.3f}" for m in means))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
