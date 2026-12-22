"""The corpus manifest and its check against the gold set."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
import make_manifest


def _run(tmp_path: Path, pdf: Path, doc_id: str, page: int) -> tuple[int, Path]:
    gold, out = tmp_path / "gold.jsonl", tmp_path / "corpus.json"
    gold.write_text(json.dumps({"id": "q1", "doc_id": doc_id, "answer_pages": [page]}) + "\n")
    return make_manifest.main([str(pdf), "--gold", str(gold), "--out", str(out)]), out


def test_writes_pages_and_checksum(tmp_path, text_pdf) -> None:
    code, out = _run(tmp_path, text_pdf, "text", 2)
    assert code == 0
    digest = hashlib.sha256(text_pdf.read_bytes()).hexdigest()
    assert json.loads(out.read_text()) == [
        {"doc_id": "text", "arxiv": None, "pages": 2, "sha256": digest}
    ]


def test_reads_the_arxiv_version_from_the_first_page(tmp_path) -> None:
    pdf = tmp_path / "stamped.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((20, 400), "arXiv:1234.56789v2  [cs.CR]  1 Jan 2000", rotate=90)
        doc.save(pdf)
    assert make_manifest.describe(pdf)["arxiv"] == "1234.56789v2"


@pytest.mark.parametrize(
    ("doc_id", "page", "message"), [("absent", 1, "absent.pdf"), ("text", 3, "gold page 3")]
)
def test_refuses_pdfs_that_do_not_fit_the_gold_set(
    tmp_path, text_pdf, capsys, doc_id, page, message
) -> None:
    code, out = _run(tmp_path, text_pdf, doc_id, page)
    assert code == 1
    assert message in capsys.readouterr().err
    assert not out.exists()
