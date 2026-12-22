# Changelog

## Unreleased

### Fixed

- README: removed the merge-conflict markers that merge `1e66b88` had committed.
- Evaluator: a chunk is relevant only if it comes from the gold paper. Before, the same page number in any paper counted.
- Evaluator: nDCG is normalised by the relevant chunks in the collection, not by those retrieved. A gold paper that is not indexed is an error.
- Ingest: re-ingesting a paper with other chunk settings no longer leaves its old chunks in the collection.
- Ingest: missing files, and two PDFs with the same name, are refused before the models load.
- Parse: a missing file gives a message, not a traceback.
- `QDRANT_URL` is used by the API and all commands. Before, only `/readyz` read it.
- Gold set: 27 of 92 page labels corrected against the PDFs before the first recorded run. `eval/label_review.md` has the evidence.

### Security

- `/debug/retrieve` no longer accepts `qdrant_url`. A caller could use it to make the server send requests to any address. `candidates` and `top_k` are limited to 1-100.

### Added

- Tests for hybrid search, reranking, `/debug/retrieve`, the ingest command and the evaluator, with the Qdrant client in in-process mode and fake models.
- `eval/run.py --out` saves the relevance of every rank for every question, with the commit, PDF checksums, model revisions and package versions.
- `eval/report.py` makes the results table, with 95% bootstrap intervals and paired differences, and three figures.
- `eval/make_manifest.py` records the evaluation PDFs and checks them against the gold set.
- `docs/EVALUATION.md`: method, commands and limits of the evaluation.
- `make lint` and pre-commit fail when a tracked file has merge-conflict markers.

### Changed

- Recall@k is now called Hit@k. It always was a hit rate: 1 if any relevant chunk is in the top k.
- The evaluator ranks 20 chunks with every method and cuts at k when scoring.
- README rewritten, with a section on limits.
- The package description says what the project does today: retrieval, not answer generation.
