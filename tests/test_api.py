import hashlib
import json
import re

import fitz  # PyMuPDF
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.services.llm as llm_module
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


def _test_settings(index_dir: str = "") -> Settings:
    return Settings(
        _env_file=None,
        embedding_model="stub",
        vector_dim=DIM,
        top_k=5,
        index_dir=index_dir,
        llm_api_key="",
        openai_api_key="",
        groq_api_key="",
        pdf_ocr_enabled=False,
        pdf_ocr_images=False,
    )


def _reset_app(monkeypatch, settings: Settings) -> None:
    """Point the app at fresh settings and drop any loaded pipeline (a "restart")."""
    monkeypatch.setattr(main_module, "settings", settings)
    monkeypatch.setattr(main_module, "_pipeline", None)
    monkeypatch.setattr(main_module, "_pipeline_ready", False)
    monkeypatch.setattr(main_module, "_pipeline_error", None)


@pytest.fixture
def client(monkeypatch):
    """TestClient over a fresh in-memory pipeline that uses the stub embedder and no .env."""
    monkeypatch.setattr(pipeline_module, "EmbeddingService", _HashEmbeddings)
    _reset_app(monkeypatch, _test_settings())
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
    assert body["model"] is None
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
    assert resp.json()["detail"] == "notes.txt is not a PDF. Only .pdf files can be uploaded."


def _upload(client: TestClient, data: bytes, name: str = "scan.pdf"):
    return client.post("/ingest/pdf", files={"file": (name, data, "application/pdf")})


def test_ingest_pdf_rejects_empty_file(client):
    resp = _upload(client, b"")

    assert resp.status_code == 400
    assert resp.json()["detail"] == "scan.pdf is empty."


def test_ingest_pdf_rejects_file_over_size_limit(client, monkeypatch):
    settings = _test_settings()
    settings.pdf_max_size_mb = 0.001  # ~1 KB
    _reset_app(monkeypatch, settings)

    resp = _upload(client, b"%PDF-1.7\n" + b"0" * 4096)

    assert resp.status_code == 413
    assert resp.json()["detail"] == "scan.pdf is 0.0 MB; the upload limit is 0.001 MB."


def test_ingest_pdf_rejects_non_pdf_bytes_with_pdf_name(client):
    resp = _upload(client, b"PK\x03\x04 this is really a zip file")

    assert resp.status_code == 400
    assert "scan.pdf is not a valid PDF" in resp.json()["detail"]


def test_ingest_pdf_rejects_damaged_pdf(client):
    resp = _upload(client, b"%PDF-1.7\n" + b"\x00garbage" * 50)

    assert resp.status_code == 422
    assert resp.json()["detail"] == (
        "Could not read scan.pdf: the file is damaged or not a valid PDF."
    )


def test_ingest_pdf_rejects_password_protected_pdf(client):
    doc = fitz.open()
    try:
        doc.new_page().insert_text((72, 72), "Secret quarterly numbers.")
        pdf = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner"
        )
    finally:
        doc.close()

    resp = _upload(client, pdf)

    assert resp.status_code == 422
    assert "scan.pdf is password-protected" in resp.json()["detail"]


def test_ingest_pdf_without_text_explains_ocr_is_off(client):
    doc = fitz.open()
    try:
        doc.new_page()  # no text layer, like a scanned page
        pdf = doc.tobytes()
    finally:
        doc.close()

    resp = _upload(client, pdf)

    assert resp.status_code == 422
    assert resp.json()["detail"] == (
        "No text could be extracted from scan.pdf. "
        "It looks like a scanned PDF, and OCR is turned off on this server."
    )
    assert client.get("/index/documents").json()["documents"] == []


def test_index_survives_restart_when_index_dir_is_set(client, monkeypatch, tmp_path):
    settings = _test_settings(index_dir=str(tmp_path / "index"))
    _reset_app(monkeypatch, settings)
    ingested = _ingest(client)

    _reset_app(monkeypatch, settings)

    body = client.get("/index/documents").json()
    assert body["total_chunks"] == ingested["total_chunks_indexed"]
    assert [d["doc_id"] for d in body["documents"]] == ["errors", "garden"]
    hits = client.post(
        "/query", json={"query": "disk quota error ERR_4021", "use_generation": False}
    ).json()["retrieved_context"]
    assert hits[0]["doc_id"] == "errors"


def test_cleared_index_stays_cleared_after_restart(client, monkeypatch, tmp_path):
    settings = _test_settings(index_dir=str(tmp_path / "index"))
    _reset_app(monkeypatch, settings)
    _ingest(client)
    client.post("/index/clear")

    _reset_app(monkeypatch, settings)

    assert client.get("/index/documents").json() == {"total_chunks": 0, "documents": []}


def test_corrupted_saved_index_is_ignored_with_a_warning(client, monkeypatch, tmp_path, caplog):
    index_dir = tmp_path / "index"
    settings = _test_settings(index_dir=str(index_dir))
    _reset_app(monkeypatch, settings)
    _ingest(client)
    (index_dir / "manifest.json").write_text("{broken", encoding="utf-8")

    _reset_app(monkeypatch, settings)

    with caplog.at_level("WARNING", logger="app.services.pipeline"):
        assert client.get("/index/documents").json() == {"total_chunks": 0, "documents": []}
    assert "Ignoring saved index" in caplog.text
    # The next ingest overwrites the bad files with a good index.
    _ingest(client)
    _reset_app(monkeypatch, settings)
    assert client.get("/index/documents").json()["total_chunks"] > 0


def test_query_numbers_retrieved_chunks_for_citation(client):
    _ingest(client)

    body = client.post(
        "/query", json={"query": "disk quota error ERR_4021", "use_generation": False}
    ).json()

    hits = body["retrieved_context"]
    assert [h["citation"] for h in hits] == list(range(1, len(hits) + 1))
    assert hits[0]["doc_name"] == "errors"
    assert hits[0]["page"] is None
    assert body["answer"].startswith("[1] errors\n")


def test_pdf_chunks_carry_file_name_and_page(client):
    doc = fitz.open()
    try:
        for text in ("Cover page about the quarterly report.", "Invoice INV-7731 was paid by wire."):
            doc.new_page().insert_text((72, 72), text)
        pdf = doc.tobytes()
    finally:
        doc.close()
    client.post("/ingest/pdf", files={"file": ("report.pdf", pdf, "application/pdf")})

    body = client.post(
        "/query", json={"query": "INV-7731 wire", "use_generation": False, "top_k": 1}
    ).json()

    top = body["retrieved_context"][0]
    assert "INV-7731" in top["text"]
    assert top["doc_name"] == "report.pdf"
    assert top["page"] == 2
    assert body["answer"].startswith("[1] report.pdf, page 2\n")


def test_generation_prompt_numbers_sources_and_asks_for_citations(client, monkeypatch):
    calls = []

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "Disk quota ran out [1]."}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def post(self, url, headers=None, json=None):
            calls.append(json)
            return _FakeResponse()

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeAsyncClient)
    _ingest(client)

    resp = client.post(
        "/query",
        json={"query": "disk quota error ERR_4021", "top_k": 1},
        headers={"X-LLM-Api-Key": "sk-test"},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["answer"] == "Disk quota ran out [1]."
    assert resp.json()["route"] == "fast"
    assert resp.json()["model"] == "gpt-4o-mini"
    prompt = calls[0]["messages"][1]["content"]
    assert "[1] errors\nError ERR_4021" in prompt
    assert "Cite the sources you use" in prompt


def _sse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for frame in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_query_stream_retrieve_only_sends_meta_delta_done(client):
    _ingest(client)

    resp = client.post(
        "/query/stream",
        json={"query": "disk quota error ERR_4021", "use_generation": False, "top_k": 1},
    )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(resp.text)
    assert [kind for kind, _ in events] == ["meta", "delta", "done"]
    meta = events[0][1]
    assert (meta["route"], meta["model"], meta["cached"]) == ("retrieve-only", None, False)
    assert meta["retrieved_context"][0]["doc_id"] == "errors"
    assert meta["retrieved_context"][0]["citation"] == 1
    assert events[1][1]["text"].startswith("[1] errors\n")


def test_query_stream_streams_generated_tokens_then_serves_cache(client, monkeypatch):
    calls = []

    class _FakeStream:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def aiter_lines(self):
            for piece in ("Disk quota", " ran out [1]."):
                yield "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]})
            yield "data: [DONE]"

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        def stream(self, method, url, headers=None, json=None):
            calls.append(json)
            return _FakeStream()

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeAsyncClient)
    _ingest(client)
    request = {
        "json": {"query": "disk quota error ERR_4021", "top_k": 1},
        "headers": {"X-LLM-Api-Key": "sk-test"},
    }

    events = _sse_events(client.post("/query/stream", **request).text)

    assert [kind for kind, _ in events] == ["meta", "delta", "delta", "done"]
    assert events[0][1]["model"] == "gpt-4o-mini"
    assert events[0][1]["cached"] is False
    assert "".join(d["text"] for k, d in events if k == "delta") == "Disk quota ran out [1]."
    assert calls[0]["stream"] is True

    again = _sse_events(client.post("/query/stream", **request).text)
    assert again[0][1]["cached"] is True
    assert again[1] == ("delta", {"text": "Disk quota ran out [1]."})
    assert len(calls) == 1
    # The non-streaming endpoint shares the same answer cache.
    assert client.post("/query", **request).json()["cached"] is True


def _query_log_lines(caplog) -> list[dict]:
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "documind.request"]


def test_query_reports_stage_timings_for_retrieve_only(client):
    _ingest(client)

    body = client.post(
        "/query", json={"query": "disk quota error ERR_4021", "use_generation": False}
    ).json()

    timings = body["timings"]
    assert set(timings) == {"embed_ms", "retrieve_ms", "generate_ms", "total_ms"}
    assert timings["embed_ms"] >= 0
    assert timings["retrieve_ms"] >= 0
    assert timings["generate_ms"] is None
    assert timings["total_ms"] >= timings["embed_ms"] + timings["retrieve_ms"]


def test_query_logs_one_structured_line_without_secrets_or_text(client, monkeypatch, caplog):
    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "Disk quota ran out [1]."}}]}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def post(self, url, headers=None, json=None):
            return _FakeResponse()

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeAsyncClient)
    _ingest(client)

    with caplog.at_level("INFO", logger="documind.request"):
        resp = client.post(
            "/query",
            json={"query": "disk quota error ERR_4021", "top_k": 1},
            headers={"X-LLM-Api-Key": "sk-secret-key"},
        )

    assert resp.status_code == 200, resp.text
    lines = _query_log_lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    assert line["event"] == "query"
    assert line["status"] == "ok"
    assert line["byok"] is True
    assert line["route"] == "fast"
    assert line["hits"] == 1
    assert line["generate_ms"] is not None and line["generate_ms"] >= 0
    assert line["total_ms"] == resp.json()["timings"]["total_ms"]
    raw = caplog.text
    assert "sk-secret-key" not in raw
    assert "ERR_4021" not in raw  # neither query text nor document text
    assert "disk quota" not in raw


def test_query_failure_is_logged_with_error_status(client, monkeypatch, caplog):
    _ingest(client)

    def _boom(**kwargs):
        raise RuntimeError("search exploded")

    monkeypatch.setattr(main_module._pipeline.retriever, "hybrid_search", _boom)

    with caplog.at_level("INFO", logger="documind.request"):
        with pytest.raises(RuntimeError):
            client.post("/query", json={"query": "anything at all", "use_generation": False})

    lines = _query_log_lines(caplog)
    assert len(lines) == 1
    assert lines[0]["status"] == "error"
    assert lines[0]["error"] == "RuntimeError"
