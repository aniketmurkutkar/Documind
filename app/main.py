from __future__ import annotations

import json
import logging
import time
from threading import Lock
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.schemas import (
    ClearIndexResponse,
    IngestDocument,
    IngestRequest,
    IngestResponse,
    IngestPdfResponse,
    IndexDocumentsResponse,
    QueryRequest,
    QueryResponse,
    QueryTimings,
)

if TYPE_CHECKING:
    from app.services.pipeline import RagPipeline

settings = get_settings()

# One JSON line per /query request. Never log API keys, query text or document text.
request_logger = logging.getLogger("documind.request")
request_logger.setLevel(logging.INFO)
if not request_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    request_logger.addHandler(_handler)

_pipeline: RagPipeline | None = None
_pipeline_lock = Lock()
_pipeline_ready = False
_pipeline_error: str | None = None


def get_pipeline() -> RagPipeline:
    """Load the RAG stack on first use (not at import time)."""
    global _pipeline, _pipeline_ready, _pipeline_error
    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline
        try:
            from app.services.pipeline import RagPipeline

            _pipeline = RagPipeline(settings)
            _pipeline_ready = True
            _pipeline_error = None
            return _pipeline
        except Exception as exc:  # noqa: BLE001 — surface load failures to callers
            _pipeline_error = str(exc)
            raise


app = FastAPI(title="Documind RAG API", version="0.1.0")

_cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins or ["http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    indexed = _pipeline.store.total if _pipeline is not None else 0
    return {
        "status": "ok",
        "model_ready": _pipeline_ready,
        "model_error": _pipeline_error,
        "indexed_vectors": indexed,
    }


@app.get("/index/documents", response_model=IndexDocumentsResponse)
def list_index_documents() -> IndexDocumentsResponse:
    return get_pipeline().list_indexed_documents()


@app.post("/index/clear", response_model=ClearIndexResponse)
def clear_index() -> ClearIndexResponse:
    pipe = get_pipeline()
    pipe.clear_index()
    return ClearIndexResponse(indexed_vectors=pipe.store.total)


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    docs, chunks, total = get_pipeline().ingest(payload.documents)
    return IngestResponse(
        documents_ingested=docs,
        chunks_created=chunks,
        total_chunks_indexed=total,
    )


def _is_pdf_name(name: str | None) -> bool:
    if not name:
        return False
    return name.lower().endswith(".pdf")


@app.post("/ingest/pdf", response_model=IngestPdfResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    doc_id: str | None = Form(
        default=None,
        description="Document id; defaults to uploaded filename (stem).",
    ),
) -> IngestPdfResponse:
    from app.services.document_extract import PdfExtractionError, extract_pdf_bytes

    name = file.filename or "document.pdf"
    if not _is_pdf_name(file.filename):
        if file.content_type not in ("application/pdf", "application/x-pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{name} is not a PDF. Only .pdf files can be uploaded.",
            )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"{name} is empty.")
    max_b = int(settings.pdf_max_size_mb * 1024 * 1024)
    if len(data) > max_b:
        raise HTTPException(
            status_code=413,
            detail=(
                f"{name} is {len(data) / (1024 * 1024):.1f} MB; "
                f"the upload limit is {settings.pdf_max_size_mb:g} MB."
            ),
        )
    # The PDF header must appear within the first 1024 bytes (PDF 1.7, 7.5.2).
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(
            status_code=400,
            detail=f"{name} is not a valid PDF, even though it has a .pdf name.",
        )
    d_id = doc_id or (name.rsplit(".", 1)[0] if "." in name else name)

    try:
        extracted = extract_pdf_bytes(data, name, settings)
    except PdfExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    document = IngestDocument(
        doc_id=d_id,
        text=extracted.text,
        metadata=extracted.metadata,
    )
    docs, chunks, total = get_pipeline().ingest([document])
    s = extracted.stats
    return IngestPdfResponse(
        documents_ingested=docs,
        chunks_created=chunks,
        total_chunks_indexed=total,
        file_name=name,
        page_count=s.page_count,
        tables_extracted=s.tables_extracted,
        images_embedded=s.images_found,
        ocr_page_count=s.ocr_pages,
        image_ocr_count=s.image_ocr_runs,
    )


@app.post("/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
) -> QueryResponse:
    start = time.perf_counter()
    top_k = payload.top_k or settings.top_k
    log_fields = {
        "event": "query",
        "top_k": top_k,
        "use_generation": payload.use_generation,
        "byok": bool((x_llm_api_key or "").strip()),
        "query_chars": len(payload.query),
    }
    try:
        answer, cached, route, model, retrieved, stage_ms = await get_pipeline().query(
            query=payload.query,
            top_k=top_k,
            use_generation=payload.use_generation,
            client_api_key=x_llm_api_key,
            client_base_url=payload.llm_base_url,
            client_model=payload.llm_model,
            client_llm_route=payload.llm_route,
        )
    except Exception as exc:
        total_ms = round((time.perf_counter() - start) * 1000, 2)
        request_logger.info(
            json.dumps(
                {**log_fields, "status": "error", "error": type(exc).__name__, "total_ms": total_ms}
            )
        )
        raise
    timings = QueryTimings(
        **stage_ms, total_ms=round((time.perf_counter() - start) * 1000, 2)
    )
    request_logger.info(
        json.dumps(
            {
                **log_fields,
                "status": "ok",
                "route": route,
                "model": model,
                "cached": cached,
                "hits": len(retrieved),
                **timings.model_dump(),
            }
        )
    )
    return QueryResponse(
        answer=answer,
        cached=cached,
        route=route,
        model=model,
        retrieved_context=retrieved,
        timings=timings,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/query/stream")
async def query_stream(
    payload: QueryRequest,
    x_llm_api_key: str | None = Header(default=None, alias="X-LLM-Api-Key"),
) -> StreamingResponse:
    """Server-sent events: `meta` (route, model, cached, retrieved_context),
    then `delta` events with answer text as it is generated, then `done`."""
    events = get_pipeline().query_stream(
        query=payload.query,
        top_k=payload.top_k or settings.top_k,
        use_generation=payload.use_generation,
        client_api_key=x_llm_api_key,
        client_base_url=payload.llm_base_url,
        client_model=payload.llm_model,
        client_llm_route=payload.llm_route,
    )

    async def body():
        async for event, data in events:
            yield _sse(event, data)
        yield _sse("done", {})

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        # Stop proxies (nginx, Render) from buffering the whole stream.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
