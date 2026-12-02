import hashlib
import re

import fitz  # PyMuPDF
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.services.pipeline as pipeline_module
from app.config import Settings

DIM = 256

DOCS = [
    {
        "doc_id": "errors",
        "text": "Error ERR_4021 is raised when the disk quota runs out on the server.",
    },
    {
        "doc_id": "garden",
        "text": "Water tomatoes deeply twice a week and mulch to keep the soil moist.",
    },
]


class _HashEmbeddings:
    """Tiny deterministic embedder: hashed bag of words, L2-normalized.

    Stands in for sentence-transformers so tests never download bge-m3.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float32)
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            vec[int.from_bytes(digest[:4], "little") % DIM] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed(query)


@pytest.fixture
def client(monkeypatch):
    """TestClient over a fresh pipeline that uses the stub embedder and no .env."""
    settings = Settings(
        _env_file=None,
        embedding_model="stub",
        vector_dim=DIM,
        top_k=5,
        llm_api_key="",
        openai_api_key="",
        groq_api_key="",
        pdf_ocr_enabled=False,
        pdf_ocr_images=False,
    )
    monkeypatch.setattr(pipeline_module, "EmbeddingService", _HashEmbeddings)
    monkeypatch.setattr(main_module, "settings", settings)
    monkeypatch.setattr(main_module, "_pipeline", None)
    monkeypatch.setattr(main_module, "_pipeline_ready", False)
    monkeypatch.setattr(main_module, "_pipeline_error", None)
    with TestClient(main_module.app) as test_client:
        yield test_client


def _ingest(client: TestClient) -> dict:
    resp = client.post("/ingest", json={"documents": DOCS})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _tiny_pdf(text: str) -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def test_health_before_pipeline_loads(client):
    resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "model_ready": False,
        "model_error": None,
        "indexed_vectors": 0,
    }


def test_health_reports_indexed_vectors_after_ingest(client):
    ingested = _ingest(client)

    body = client.get("/health").json()
    assert body["model_ready"] is True
    assert body["indexed_vectors"] == ingested["total_chunks_indexed"] > 0


def test_ingest_counts_documents_and_chunks(client):
    body = _ingest(client)

    assert body["documents_ingested"] == 2
    assert body["chunks_created"] >= 2
    assert body["total_chunks_indexed"] == body["chunks_created"]


def test_reingesting_a_document_replaces_its_chunks(client):
    first = _ingest(client)
    second = _ingest(client)

    assert second["total_chunks_indexed"] == first["total_chunks_indexed"]


def test_ingest_rejects_too_short_text(client):
    resp = client.post("/ingest", json={"documents": [{"doc_id": "x", "text": "short"}]})

    assert resp.status_code == 422


def test_query_retrieve_only_returns_matching_chunk(client):
    _ingest(client)

    resp = client.post(
        "/query",
        json={"query": "disk quota error ERR_4021", "use_generation": False, "top_k": 2},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["route"] == "retrieve-only"
    assert body["cached"] is False
    assert 1 <= len(body["retrieved_context"]) <= 2
    top = body["retrieved_context"][0]
    assert top["doc_id"] == "errors"
    assert "ERR_4021" in body["answer"]


def test_query_on_empty_index_returns_no_context(client):
    resp = client.post("/query", json={"query": "anything at all", "use_generation": False})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["retrieved_context"] == []
    assert body["answer"] == "No context retrieved."


def test_index_documents_lists_ingested_docs(client):
    ingested = _ingest(client)

    resp = client.get("/index/documents")

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_chunks"] == ingested["total_chunks_indexed"]
    assert [d["doc_id"] for d in body["documents"]] == ["errors", "garden"]
    assert all(d["chunk_count"] >= 1 for d in body["documents"])


def test_index_clear_empties_the_index(client):
    _ingest(client)

    resp = client.post("/index/clear")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "indexed_vectors": 0}
    assert client.get("/index/documents").json() == {"total_chunks": 0, "documents": []}
    assert client.get("/health").json()["indexed_vectors"] == 0


def test_ingest_pdf_extracts_and_indexes_text(client):
    pdf = _tiny_pdf("Invoice INV-7731 was paid in full by wire transfer on March 3.")

    resp = client.post(
        "/ingest/pdf",
        files={"file": ("invoice.pdf", pdf, "application/pdf")},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["file_name"] == "invoice.pdf"
    assert body["page_count"] == 1
    assert body["documents_ingested"] == 1
    assert body["chunks_created"] >= 1
    assert body["ocr_page_count"] == 0

    docs = client.get("/index/documents").json()["documents"]
    assert docs == [
        {"doc_id": "invoice", "chunk_count": body["chunks_created"], "file_name": "invoice.pdf", "source": "pdf"}
    ]

    hits = client.post(
        "/query", json={"query": "INV-7731 payment", "use_generation": False}
    ).json()["retrieved_context"]
    assert hits and "INV-7731" in hits[0]["text"]


def test_ingest_pdf_rejects_non_pdf_upload(client):
    resp = client.post(
        "/ingest/pdf",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )

    assert resp.status_code == 400
