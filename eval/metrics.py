"""Retrieval metrics: Hit@k, MRR@k, nDCG@k. Pure functions, no dependencies.

Each takes one question's ranking as a list of flags: flags[i] is True when the
chunk at rank i+1 is relevant. What counts as relevant is decided in run.py.
"""

from __future__ import annotations

import math


def hit_at_k(flags: list[bool], k: int) -> float:
    """1.0 if any of the top k chunks is relevant, else 0.0."""
    return float(any(flags[:k]))


def mrr_at_k(flags: list[bool], k: int) -> float:
    """1/rank of the first relevant chunk in the top k; 0.0 if there is none."""
    for rank, relevant in enumerate(flags[:k], start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: list[bool], k: int, n_relevant: int) -> float:
    """Binary-relevance nDCG@k. DCG rewards relevant chunks ranked higher.

    `n_relevant` is the number of relevant chunks in the whole collection. The
    ideal ranking puts min(n_relevant, k) of them at the top, so a relevant
    chunk that was not retrieved lowers the score.
    """
    dcg = sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(flags[:k], start=1) if rel)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_relevant, k) + 1))
    return dcg / ideal if ideal > 0 else 0.0
