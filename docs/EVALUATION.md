# Evaluation

## Question

Does combining dense search and BM25 find the right page more often than either one alone, and does reranking improve it further?

## Method

Every question is ranked by four methods over the same index: dense only, BM25 only, rank fusion (RRF), and RRF followed by the cross-encoder. Each method returns 20 chunks.

A chunk is **relevant** if it comes from the labelled paper and lies on at least one of the labelled pages.

| Metric | Meaning |
| --- | --- |
| Hit@k | Share of questions with at least one relevant chunk in the top k |
| MRR@k | Mean of 1/rank of the first relevant chunk, 0 if it is not in the top k |
| nDCG@k | Rewards relevant chunks near the top, compared with the best possible ranking of the relevant chunks in the index |

The report gives k = 5, with 95% bootstrap intervals over questions. Two methods are compared by their difference on each question, because both answered the same questions.

## Data

`gold.jsonl` holds 92 questions on 7 papers: 64 dev and 28 test. The PDFs are not in the repository. `make_manifest.py` records their arXiv version, page count and SHA-256, because page numbers can change between versions of a paper.

The versions used for labelling in August 2026 were not recorded at the time. The labels are therefore checked again, paper by paper, against a named arXiv version. In December 2026, before any run recorded in this repository, 27 of the 92 labels were corrected: 12 had a wrong page and 16 lacked a page that answers the question (one had both). `eval/label_review.md` lists every change. The labels should not be changed again after the first recorded run.

| `doc_id` | arXiv | Labels that had a wrong page |
| --- | --- | --- |
| GuardAgent paper | 2406.09187v3 | 1 of 15 |
| AgentSpec | 2503.18666v3 | 1 of 13 |
| Prompt Injection attack against LLM | 2306.05499v3 | 0 of 12 |
| NemoGuardrails | 2310.10501v1 | 2 of 13 |
| Goal Misgeneralization | 2105.14111v7 | 2 of 13 |
| MI9 Agency intelligency protocol | 2508.03858v1 | 5 of 13 |
| Security of AI agent | 2406.08689v3 | 1 of 13 |

## Run

In a fresh clone, make the folder with `mkdir -p data/corpus` and put the PDFs in it. Each file name must equal the `doc_id` in `gold.jsonl`, for example `AgentSpec.pdf`. The first command checks this.

```bash
make install
make up
uv run python eval/make_manifest.py data/corpus/*.pdf
uv run python -m citegrep.cli.ingest data/corpus/*.pdf --recreate
uv run python eval/run.py eval/gold.jsonl --split dev --out eval/results/dev.json
uv run python eval/report.py eval/results/dev.json
```

`--recreate` deletes the `chunks` collection first, so that nothing from an earlier run is scored.

The last command writes `dev.md` and three figures next to `dev.json`. The JSON file holds the relevance of every rank for every question, the commit, the PDF checksums, the model revisions and the package versions. The report can be made again from it without the models or the PDFs.

Choose settings on dev only. Run `--split test` once, at the end, and report that result whatever it shows.

## Limits

- 28 test questions give wide intervals. Small differences between methods cannot be settled with this set.
- Any chunk on a labelled page counts, even if the answer is elsewhere on that page. This makes the scores slightly too high.
- Some answers also appear on pages that are not labelled, often the abstract or the introduction. A method that returns such a page is scored as a miss. The label review added 16 such cases. Three doubtful ones were left out (q003, q012, q089), and others may remain.
- It is not known whether scores on the test questions were looked at during early development. Test results should therefore not be read as results on unseen questions.
- The split is not balanced by paper: GuardAgent paper 3, AgentSpec 3, Prompt Injection attack against LLM 3, NemoGuardrails 7, Goal Misgeneralization 4, MI9 Agency intelligency protocol 7, Security of AI agent 1 test questions. Test results depend more on some papers than on others.
- One person wrote the questions and the labels. There is no second annotator.
- The questions come from papers in one field, in English.
- Questions about one paper are related. The bootstrap ignores this, so the intervals are probably too narrow.
