"""The results table and figures, on made-up results in a temporary folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
import report

RUN = {
    "created": "2000-01-01T00:00:00+00:00",
    "split": "dev",
    "depth": 5,
    "git_commit": "0" * 40,
    "git_modified_files": [],
    "gold_sha256": "0" * 64,
    "corpus": None,
    "collection_points": 3,
    "models": {"dense": ["some/model", "abc"], "sparse": ["bm25", None]},
    "packages": {"torch": "1.0"},
}
HIT, MISS = [True, False, False, False, False], [False] * 5


def _question(i: int, **flags: list[bool]) -> dict:
    arms = {arm: flags.get(arm, HIT) for arm in report.ARMS}
    return {"id": f"q{i}", "doc_id": "a", "type": "keyword", "n_relevant": 1, "flags": arms}


def test_interval_contains_the_mean_and_is_repeatable() -> None:
    values = np.array([0.0, 1.0, 1.0, 1.0])
    mean, low, high = report.interval(values)
    assert mean == 0.75
    assert low < mean < high
    assert report.interval(values) == (mean, low, high)


def test_table_shows_means_and_signed_differences() -> None:
    questions = [_question(i, bm25_only=MISS) for i in range(4)]
    text = report.markdown(RUN, questions, k=5)
    assert "| BM25 | 0.000 [0.000, 0.000] |" in text
    assert "| RRF fusion minus BM25 | +1.000 [+1.000, +1.000] |" in text
    assert "Corpus: **not recorded**" in text


def test_main_writes_the_table_and_three_figures(tmp_path) -> None:
    results = tmp_path / "dev.json"
    results.write_text(json.dumps({"run": RUN, "questions": [_question(1), _question(2)]}))
    assert report.main([str(results)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "dev.json",
        "dev.md",
        "dev-metrics.png",
        "dev-types.png",
        "dev-cutoffs.png",
    }
