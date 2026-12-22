"""Shared test fixtures. PDFs are generated in-code so no binary files are
committed and tests stay fast and self-contained."""

from __future__ import annotations

import zlib
from pathlib import Path

import pymupdf
import pytest
from qdrant_client import QdrantClient

from citegrep.chunking import Chunk, Span
from citegrep.embeddings import DENSE_DIM, SparseVector
from citegrep.index import IndexPoint, ensure_collection, upsert_points


@pytest.fixture
def text_pdf(tmp_path: Path) -> Path:
    """A 2-page PDF with real, selectable text laid out line by line."""
    doc = pymupdf.open()
    line = "Prompt injection is a documented attack against language model agents."
    for _ in range(2):
        page = doc.new_page()
        y = 80
        for _ in range(30):
            page.insert_text((72, y), line, fontsize=10)
            y += 18
    path = tmp_path / "text.pdf"
    doc.save(path)
    return path


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    """A PDF whose only content is a filled rectangle — no text layer."""
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(80, 80, 500, 700), fill=(0.8, 0.8, 0.8))
    path = tmp_path / "scanned.pdf"
    doc.save(path)
    return path


def _buckets(text: str) -> dict[int, float]:
    """Word counts hashed into the dense dimension, so shared words mean similarity."""
    out: dict[int, float] = {}
    for word in text.lower().split():
        i = zlib.crc32(word.encode()) % DENSE_DIM
        out[i] = out.get(i, 0.0) + 1.0
    return out


class FakeDense:
    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            v = [0.0] * DENSE_DIM
            for i, n in _buckets(t).items():
                v[i] = n
            vecs.append(v)
        return vecs


class FakeSparse:
    def embed(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        b = _buckets(text)
        return SparseVector(indices=list(b), values=list(b.values()))


@pytest.fixture
def dense() -> FakeDense:
    return FakeDense()


@pytest.fixture
def sparse() -> FakeSparse:
    return FakeSparse()


@pytest.fixture
def qdrant() -> QdrantClient:
    """The real Qdrant client in its in-process mode, with the real schema."""
    client = QdrantClient(":memory:")
    ensure_collection(client, "chunks")
    return client


@pytest.fixture
def add_chunk(qdrant: QdrantClient, dense: FakeDense, sparse: FakeSparse):
    """Index one chunk: add_chunk("paper", 3, "some text")."""

    def _add(doc_id: str, page: int, text: str) -> None:
        chunk = Chunk(
            id=f"{doc_id}::{page}",
            text=text,
            est_tokens=len(text.split()),
            pages=[page],
            spans=[Span(page=page, quads=[(1.0, 2.0, 3.0, 4.0)])],
        )
        sv = sparse.embed_query(text)
        point = IndexPoint(chunk, doc_id, dense.embed([text])[0], sv.indices, sv.values)
        upsert_points(qdrant, "chunks", [point])

    return _add
