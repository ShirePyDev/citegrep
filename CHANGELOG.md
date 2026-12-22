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

### Security

- `/debug/retrieve` no longer accepts `qdrant_url`. A caller could use it to make the server send requests to any address. `candidates` and `top_k` are limited to 1-100.

### Added

- Tests for hybrid search, reranking, `/debug/retrieve`, the ingest command and the evaluator, with the Qdrant client in in-process mode and fake models.
- `make lint` and pre-commit fail when a tracked file has merge-conflict markers.

### Changed

- The package description says what the project does today: retrieval, not answer generation.
