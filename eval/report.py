"""Turn a results file from run.py into the results table and the figures.

Intervals are 95% percentile bootstrap intervals over questions (10,000
resamples, fixed seed). The comparison between two arms resamples their
difference per question, because both arms answered the same questions.

Usage:
    uv run python eval/report.py eval/results/test.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run import ARMS, score

LABELS = {
    "dense_only": "Dense (BGE-M3)",
    "bm25_only": "BM25",
    "rrf": "RRF fusion",
    "rrf_rerank": "RRF + reranker",
}
# Hues that stay apart for colour-blind readers; markers differ as well.
COLORS = {
    "dense_only": "#257de0",
    "bm25_only": "#f47230",
    "rrf": "#00b894",
    "rrf_rerank": "#f2a600",
}
MARKERS = {"dense_only": "o", "bm25_only": "s", "rrf": "^", "rrf_rerank": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

METRICS = {"hit": "Hit", "mrr": "MRR", "ndcg": "nDCG"}
COMPARISONS = [("rrf", "dense_only"), ("rrf", "bm25_only"), ("rrf_rerank", "rrf")]
RESAMPLES = 10_000


def interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval. The fixed seed makes reports repeatable."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(RESAMPLES, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def values(questions: list[dict], arm: str, metric: str, k: int) -> np.ndarray:
    return np.array([score(q, arm, k)[metric] for q in questions])


def _cell(stats: tuple[float, float, float], sign: str = "") -> str:
    mean, low, high = stats
    return f"{mean:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def markdown(run: dict, questions: list[dict], k: int) -> str:
    papers = len({q["doc_id"] for q in questions})
    names = [f"{name}@{k}" for name in METRICS.values()]
    arms = [
        [LABELS[a], *(_cell(interval(values(questions, a, m, k))) for m in METRICS)] for a in ARMS
    ]
    differences = [
        [
            f"{LABELS[a]} minus {LABELS[b]}",
            *(
                _cell(interval(values(questions, a, m, k) - values(questions, b, m, k)), "+")
                for m in METRICS
            ),
        ]
        for a, b in COMPARISONS
    ]
    changed = ", ".join(run["git_modified_files"]) or "none"
    corpus = f"{len(run['corpus'])} PDFs" if run["corpus"] else "**not recorded**"
    models = "\n".join(
        f"- {role} model: `{name}`" + (f" at `{revision}`" if revision else "")
        for role, (name, revision) in run["models"].items()
    )
    return f"""# Retrieval results: {run["split"]} split

{len(questions)} questions on {papers} papers. Brackets are 95% bootstrap intervals over questions.

{_table(["Method", *names], arms)}

Paired differences. If the interval contains 0, the data do not show which method is better.

{_table(["Comparison", *names], differences)}

The bootstrap treats questions as independent. Questions about one paper are
related, so the true uncertainty is probably larger than these intervals.

## Run

- Date: {run["created"]}
- Commit: `{run["git_commit"]}`, modified files: {changed}
- Gold set SHA-256: `{run["gold_sha256"]}`
- Corpus: {corpus}, {run["collection_points"]} chunks indexed
{models}
- Packages: {", ".join(f"{name} {v}" for name, v in run["packages"].items())}
"""


def _clean(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)


def _dots(ax, questions: list[dict], metric: str, k: int) -> None:
    """One row per arm: the mean as a marker, the interval as a line."""
    for y, arm in enumerate(ARMS):
        mean, low, high = interval(values(questions, arm, metric, k))
        ax.plot([low, high], [y, y], color=COLORS[arm], lw=2, solid_capstyle="round")
        ax.plot(mean, y, MARKERS[arm], color=COLORS[arm], ms=9, mec="white", mew=1.2)
        ax.annotate(
            f"{mean:.2f}",
            (mean, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(range(len(ARMS)), [LABELS[a] for a in ARMS])
    ax.set_ylim(len(ARMS) - 0.5, -0.6)
    ax.set_xlim(-0.03, 1.03)
    ax.grid(axis="x", color=GRID, lw=0.8)
    _clean(ax)
    ax.tick_params(axis="y", labelcolor=INK)


def figure_metrics(questions: list[dict], k: int, split: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True, layout="constrained")
    for ax, (metric, name) in zip(axes, METRICS.items(), strict=True):
        _dots(ax, questions, metric, k)
        ax.set_title(f"{name}@{k}", fontsize=11, color=INK)
    fig.supxlabel(
        f"Mean and 95% bootstrap interval, {split} split, n = {len(questions)} questions",
        fontsize=9,
        color=MUTED,
    )
    return fig


def figure_types(questions: list[dict], k: int, split: str) -> plt.Figure:
    counts = Counter(q["type"] for q in questions)
    types = [t for t in ("keyword", "semantic", "conceptual") if counts[t]]
    fig, axes = plt.subplots(
        1, len(types), figsize=(9.5, 2.9), sharey=True, layout="constrained", squeeze=False
    )
    for ax, kind in zip(axes[0], types, strict=True):
        _dots(ax, [q for q in questions if q["type"] == kind], "ndcg", k)
        ax.set_title(f"{kind.capitalize()} (n = {counts[kind]})", fontsize=11, color=INK)
    fig.supxlabel(
        f"nDCG@{k}, mean and 95% bootstrap interval, {split} split", fontsize=9, color=MUTED
    )
    return fig


def figure_cutoffs(questions: list[dict], depth: int, split: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
    ks = range(1, depth + 1)
    for arm in ARMS:
        hit = [values(questions, arm, "hit", k).mean() for k in ks]
        ax.plot(ks, hit, color=COLORS[arm], lw=2, marker=MARKERS[arm], ms=5, label=LABELS[arm])
    ax.set_xlabel("k (chunks returned)", color=MUTED)
    ax.set_ylabel(f"Hit@k, {split} split, n = {len(questions)}", color=MUTED)
    ax.set_ylim(0, 1.03)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    _clean(ax)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, help="JSON file from run.py")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args(argv)

    data = json.loads(args.results.read_text())
    run, questions = data["run"], data["questions"]
    base = args.results.with_suffix("")
    base.with_suffix(".md").write_text(markdown(run, questions, args.k))
    for name, fig in {
        "metrics": figure_metrics(questions, args.k, run["split"]),
        "types": figure_types(questions, args.k, run["split"]),
        "cutoffs": figure_cutoffs(questions, run["depth"], run["split"]),
    }.items():
        fig.savefig(base.with_name(f"{base.name}-{name}.png"), dpi=200, facecolor="white")
        plt.close(fig)
    print(f"Wrote {base}.md and three figures next to it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
