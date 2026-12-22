"""The ingest command, run through main() with fake models and in-process Qdrant."""

from __future__ import annotations

from pathlib import Path

import pytest

from citegrep.cli import ingest, parse
from citegrep.config import get_settings


@pytest.fixture
def opened(monkeypatch, qdrant, dense, sparse) -> list[str]:
    """Replace the models and the client; return the URLs the command connects to."""
    urls: list[str] = []

    def fake_client(url: str):
        urls.append(url)
        return qdrant

    dense.device = "fake"
    monkeypatch.setattr(ingest, "BGEM3Dense", lambda device=None: dense)
    monkeypatch.setattr(ingest, "BM25Sparse", lambda: sparse)
    monkeypatch.setattr(ingest, "QdrantClient", fake_client)
    return urls


def _count(qdrant) -> int:
    return qdrant.count("chunks").count


def test_reingest_with_same_settings_keeps_the_count(opened, qdrant, text_pdf) -> None:
    assert ingest.main([str(text_pdf), "--tokens", "128"]) == 0
    first = _count(qdrant)
    assert ingest.main([str(text_pdf), "--tokens", "128"]) == 0
    assert _count(qdrant) == first > 1


def test_reingest_with_new_chunk_size_removes_old_chunks(
    opened, qdrant, add_chunk, text_pdf
) -> None:
    add_chunk("another", 1, "a chunk of another paper")
    ingest.main([str(text_pdf), "--tokens", "128"])
    ingest.main([str(text_pdf), "--tokens", "4000"])
    points, _ = qdrant.scroll("chunks", limit=100)
    assert sorted(p.payload["doc_id"] for p in points) == ["another", "text"]


def test_missing_file_stops_before_any_work(opened, qdrant, text_pdf, capsys) -> None:
    assert ingest.main([str(text_pdf), "nope.pdf"]) == 2
    assert "nope.pdf" in capsys.readouterr().err
    assert opened == []


def test_two_files_with_one_doc_id_are_refused(opened, text_pdf, tmp_path, capsys) -> None:
    other = tmp_path / "sub" / "text.pdf"
    other.parent.mkdir()
    other.write_bytes(text_pdf.read_bytes())
    assert ingest.main([str(text_pdf), str(other)]) == 2
    assert "text" in capsys.readouterr().err
    assert opened == []


def test_uses_the_configured_qdrant(opened, text_pdf, monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.internal:6333")
    get_settings.cache_clear()
    try:
        ingest.main([str(text_pdf)])
    finally:
        get_settings.cache_clear()
    assert opened == ["http://qdrant.internal:6333"]


def test_parse_reports_a_missing_file(capsys) -> None:
    assert parse.main([str(Path("nope.pdf"))]) == 2
    assert "No such file: nope.pdf" in capsys.readouterr().err
