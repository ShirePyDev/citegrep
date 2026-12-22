"""The evaluator, run end to end on a small in-process collection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
import run
from run import count_relevant, evaluate, score


class KeepOrder:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


def _gold(doc_id: str, pages: list[int]) -> list[dict]:
    return [
        {
            "id": "q1",
            "doc_id": doc_id,
            "question": "access control",
            "answer_pages": pages,
            "type": "keyword",
        }
    ]


def _run(gold, qdrant, dense, sparse, k=5) -> dict:
    n_relevant = count_relevant(gold, qdrant, "chunks")
    [record] = evaluate(gold, n_relevant, qdrant, "chunks", dense, sparse, KeepOrder())
    return {arm: score(record, arm, k) for arm in run.ARMS}


def test_same_page_of_another_paper_is_a_miss(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("other", 4, "access control")
    add_chunk("guard", 4, "unrelated words entirely")
    # k=1: only the best match counts, and that is page 4 of the wrong paper.
    arms = _run(_gold("guard", [4]), qdrant, dense, sparse, k=1)
    assert {name: s["hit"] for name, s in arms.items()} == {
        "dense_only": 0.0,
        "bm25_only": 0.0,
        "rrf": 0.0,
        "rrf_rerank": 0.0,
    }


def test_right_page_of_the_right_paper_is_a_hit(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("guard", 4, "access control")
    arms = _run(_gold("guard", [4]), qdrant, dense, sparse)
    for scores in arms.values():
        assert scores == {"hit": 1.0, "mrr": 1.0, "ndcg": 1.0}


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


def test_main_writes_the_results_file(
    monkeypatch, tmp_path, qdrant, dense, sparse, add_chunk, capsys
) -> None:
    add_chunk("guard", 4, "access control")
    monkeypatch.setattr(run, "QdrantClient", lambda url: qdrant)
    monkeypatch.setattr(run, "BGEM3Dense", lambda: dense)
    monkeypatch.setattr(run, "BM25Sparse", lambda: sparse)
    real_name = run.BGEReranker.MODEL
    monkeypatch.setattr(run, "BGEReranker", type("R", (KeepOrder,), {"MODEL": real_name}))
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps(_gold("guard", [4])[0] | {"split": "dev"}) + "\n")
    out = tmp_path / "results" / "dev.json"

    assert run.main([str(gold), "--split", "dev", "--out", str(out)]) == 0

    saved = json.loads(out.read_text())
    assert saved["run"]["split"] == "dev"
    assert saved["run"]["collection_points"] == 1
    assert len(saved["run"]["git_commit"]) == 40
    assert saved["questions"][0]["flags"] == {arm: [True] for arm in run.ARMS}
    assert "Hit@5" in capsys.readouterr().out
