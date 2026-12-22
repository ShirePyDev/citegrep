# citegrep

Search a collection of PDFs and get back passages with their source: the paper, the page numbers, and the position of every word on the page.

citegrep combines two kinds of search, by meaning (BGE-M3 embeddings) and by exact words (BM25). It merges the two rankings and re-orders the best candidates with a cross-encoder. Each stage can be inspected and scored separately.

It does retrieval only. It does not generate answers, and it has no user interface.

```mermaid
flowchart LR
    PDF --> P[Words and boxes<br/>PyMuPDF]
    P --> C[Chunks with pages<br/>and boxes]
    C --> Q[(Qdrant)]
    Q --> D[Dense search<br/>BGE-M3]
    Q --> B[BM25 search]
    D --> F[Rank fusion<br/>RRF]
    B --> F
    F --> R[Cross-encoder<br/>reranking]
    R --> O[Passages with<br/>paper and pages]
```

## Results

**Not run yet.** The evaluator and a labelled question set are in the repository, but no scores have been recorded with the current version. The results table and figures will be added here from a recorded run. [docs/EVALUATION.md](docs/EVALUATION.md) has the method and the commands.

The question set has 92 questions on 7 papers about AI agent safety and security. Each question is labelled with the pages that answer it. 64 questions are for tuning (dev) and 28 for the final scores (test).

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and either Docker or Podman. uv installs Python 3.12 if it is missing.

```bash
make install   # create the environment from the lockfile
make up        # start Qdrant
```

Index some PDFs. The first run downloads BGE-M3, about 2 GB.

```bash
uv run python -m citegrep.cli.ingest path/to/*.pdf
```

Start the API, then search from another terminal. The first search downloads the reranker.

```bash
make dev
```

```bash
curl "http://localhost:8000/debug/retrieve?q=your%20question"
```

The response lists the top passages of each stage side by side: `dense_only`, `bm25_only`, `fused_rrf` and `reranked`.

To see how a PDF is split, without Qdrant or any model:

```bash
uv run python -m citegrep.cli.parse path/to/paper.pdf --out chunks.jsonl
```

### Good to know

- **Paper id.** The file name without `.pdf` identifies a paper. Ingesting a file with the same name replaces that paper's chunks.
- **Qdrant address.** The API and the commands use `QDRANT_URL`, `http://localhost:6333` by default. Set it in the environment or in `.env` (see `.env.example`).
- **Health.** `/healthz` says that the process is alive. `/readyz` says that it can reach Qdrant.

## Limits

- PDFs need a text layer. Scanned files are rejected; there is no OCR.
- Text that a reader cannot see, such as white or invisible text, is extracted and indexed like any other text. Do not treat a returned passage as proof that a reader can see it on the page.
- The word boxes are stored in Qdrant, but the API does not return them yet and nothing draws them on the page.
- Words split by a hyphen at a line end are not joined.
- The API has no authentication. Do not expose it to a network you do not trust.

## Repository

| Path | Contents |
| --- | --- |
| `src/citegrep/` | Parsing, chunking, embeddings, index, retrieval, API and commands |
| `eval/` | Question set, evaluator, report script |
| `tests/` | Tests with fake models and an in-process Qdrant; no downloads needed |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How retrieval is scored, and how to repeat it |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Why the design is the way it is |
| [FAILURES.md](FAILURES.md) | Mistakes made on the way, and their causes |
| [CHANGELOG.md](CHANGELOG.md) | What changed |

## Development

```bash
make check     # lint and tests, the same command CI runs
make format    # fix style
make help      # list all targets
```

CI does not run the retrieval evaluation, because it needs the PDFs and the models.

## License

Apache License 2.0. See [LICENSE](LICENSE).
