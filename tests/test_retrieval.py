"""Retrieval against the real Qdrant client in in-process mode.

The embedders are fakes, so no model is loaded. The fusion query, the payload
round trip, the reranking step and the truncation are the real code.
"""

from __future__ import annotations

import pytest

from citegrep.retrieval import BGEReranker, RetrievedChunk, hybrid_search, retrieve


class StubCrossEncoder:
    """Stands in for the model: a passage scores its number of 'relevant' words."""

    def predict(self, pairs):
        return [float(passage.split().count("relevant")) for _, passage in pairs]


@pytest.fixture
def reranker() -> BGEReranker:
    r = BGEReranker.__new__(BGEReranker)  # skip __init__, which downloads the model
    r._model = StubCrossEncoder()
    return r


def test_hybrid_search_finds_the_matching_chunk(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("guard", 4, "access control benchmark for agents")
    add_chunk("maze", 2, "coin reward in the maze environment")
    out = hybrid_search(qdrant, "chunks", "access control benchmark", dense, sparse)
    assert out[0].doc_id == "guard"


def test_hybrid_search_keeps_pages_and_boxes(qdrant, dense, sparse, add_chunk) -> None:
    add_chunk("guard", 4, "access control")
    [hit] = hybrid_search(qdrant, "chunks", "access control", dense, sparse)
    assert hit.pages == [4]
    assert hit.spans == [{"page": 4, "quads": [[1.0, 2.0, 3.0, 4.0]]}]


def test_retrieve_reranks_then_truncates(qdrant, dense, sparse, reranker, add_chunk) -> None:
    add_chunk("a", 1, "query words exactly")
    add_chunk("b", 2, "query relevant relevant")
    add_chunk("c", 3, "query relevant other")
    # Before reranking the exact match wins, so the order below comes from the reranker.
    assert hybrid_search(qdrant, "chunks", "query words exactly", dense, sparse)[0].doc_id == "a"
    out = retrieve(qdrant, "chunks", "query words exactly", dense, sparse, reranker, top_k=2)
    assert [c.doc_id for c in out] == ["b", "c"]
    assert [c.score for c in out] == [2.0, 1.0]


def test_retrieve_on_empty_collection(qdrant, dense, sparse, reranker) -> None:
    assert retrieve(qdrant, "chunks", "anything", dense, sparse, reranker) == []


def test_reranker_keeps_citation_data(reranker) -> None:
    spans = [{"page": 4, "quads": [[1, 2, 3, 4]]}]
    chunk = RetrievedChunk("x", "guard", "relevant", pages=[4, 5], spans=spans, score=0.0)
    [out] = reranker.rerank("q", [chunk], top_k=5)
    assert (out.doc_id, out.pages, out.spans) == ("guard", [4, 5], spans)
