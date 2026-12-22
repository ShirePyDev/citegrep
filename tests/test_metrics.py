"""Metric correctness on hand-checkable cases."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from metrics import hit_at_k, mrr_at_k, ndcg_at_k

THIRD = [False, False, True, False]  # the only relevant chunk is at rank 3


def test_hit_depends_on_the_cutoff() -> None:
    assert hit_at_k(THIRD, 3) == 1.0
    assert hit_at_k(THIRD, 2) == 0.0


def test_mrr_is_the_inverse_rank_within_the_cutoff() -> None:
    assert mrr_at_k([True, False], 5) == 1.0
    assert mrr_at_k([False, True, True], 5) == 0.5
    assert mrr_at_k(THIRD, 3) == 1 / 3
    assert mrr_at_k(THIRD, 2) == 0.0


def test_ndcg_rewards_higher_rank() -> None:
    assert ndcg_at_k([True, False, False], 3, n_relevant=1) == 1.0
    assert ndcg_at_k(THIRD, 3, n_relevant=1) == 0.5  # 1/log2(4) over an ideal of 1


def test_ndcg_penalises_relevant_chunks_that_were_not_retrieved() -> None:
    # One hit at rank 1, but the collection holds three relevant chunks.
    # DCG = 1; ideal DCG = 1 + 1/log2(3) + 1/log2(4) = 2.1309
    assert round(ndcg_at_k([True, False, False], 3, n_relevant=3), 4) == 0.4693


def test_ndcg_ideal_is_capped_at_k() -> None:
    assert ndcg_at_k([True, True], 2, n_relevant=10) == 1.0
