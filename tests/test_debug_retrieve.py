"""/debug/retrieve with fake models and an in-process Qdrant."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from citegrep.api import retrieve as api
from citegrep.app import create_app
from citegrep.config import Settings, get_settings

CONFIGURED = "http://qdrant.internal:6333"


class KeepOrder:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


@pytest.fixture
def opened(monkeypatch, qdrant, dense, sparse) -> list[str]:
    """Replace the models and the client; return the URLs the endpoint connects to."""
    urls: list[str] = []

    def fake_client(url: str):
        urls.append(url)
        return qdrant

    monkeypatch.setattr(api, "QdrantClient", fake_client)
    monkeypatch.setattr(api._Models, "dense", dense)
    monkeypatch.setattr(api._Models, "sparse", sparse)
    monkeypatch.setattr(api._Models, "reranker", KeepOrder())
    return urls


@pytest.fixture
def client(opened) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(qdrant_url=CONFIGURED)
    return TestClient(app)


def test_returns_every_arm(client, add_chunk) -> None:
    add_chunk("guard", 4, "access control")
    body = client.get("/debug/retrieve", params={"q": "access control"}).json()
    for arm in ("dense_only", "bm25_only", "fused_rrf", "reranked"):
        assert [(c["doc_id"], c["pages"]) for c in body[arm]] == [("guard", [4])]


def test_connects_to_the_configured_qdrant(client, opened) -> None:
    client.get("/debug/retrieve", params={"q": "x"})
    assert opened == [CONFIGURED]


def test_caller_cannot_choose_the_server(client, opened) -> None:
    client.get("/debug/retrieve", params={"q": "x", "qdrant_url": "http://attacker.example"})
    assert opened == [CONFIGURED]


@pytest.mark.parametrize("param", ["candidates", "top_k"])
@pytest.mark.parametrize("value", [0, 101])
def test_limits_are_bounded(client, param, value) -> None:
    resp = client.get("/debug/retrieve", params={"q": "x", param: value})
    assert resp.status_code == 422
