"""The evaluator, run end to end on a small in-process collection."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from run import count_relevant, evaluate


class KeepOrder:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


def _gold(doc_id: str, pages: list[int]) -> list[dict]:
    return [{"id": "q1", "doc_id": doc_id, "question": "access control", "answer_pages": pages}]


def _run(gold, qdrant, dense, sparse, k=5):
    n_relevant = count_relevant(gold, qdrant, "chunks")
    return evaluate(gold, n_relevant, qdrant, "chunks", dense, sparse, KeepOrder(), k=k)


def test_same_page_of_another_paper_is_a_miss(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("other", 4, "access control")
    add_chunk("guard", 4, "unrelated words entirely")
    # k=1: only the best match counts, and that is page 4 of the wrong paper.
    arms = _run(_gold("guard", [4]), qdrant, dense, sparse, k=1)
    assert {name: s[0]["recall"] for name, s in arms.items()} == {
        "dense_only": 0.0,
        "bm25_only": 0.0,
        "rrf": 0.0,
        "rrf_rerank": 0.0,
    }


def test_right_page_of_the_right_paper_is_a_hit(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("guard", 4, "access control")
    arms = _run(_gold("guard", [4]), qdrant, dense, sparse)
    for scores in arms.values():
        assert scores == [{"recall": 1.0, "mrr": 1.0, "ndcg": 1.0}]


def test_count_relevant_counts_chunks_on_gold_pages(qdrant, add_chunk) -> None:
    add_chunk("guard", 4, "one")
    add_chunk("guard", 5, "two")
    add_chunk("guard", 6, "three")
    add_chunk("other", 4, "four")
    assert count_relevant(_gold("guard", [4, 5]), qdrant, "chunks") == [2]


def test_gold_without_indexed_chunks_is_an_error(qdrant, add_chunk) -> None:
    add_chunk("other", 4, "access control")
    with pytest.raises(ValueError, match="q1"):
        count_relevant(_gold("guard", [4]), qdrant, "chunks")
