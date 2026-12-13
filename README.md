# Documind — Hybrid-retrieval Q&A over technical documents

[![CI](https://github.com/aniketmurkutkar/Documind/actions/workflows/ci.yml/badge.svg)](https://github.com/aniketmurkutkar/Documind/actions/workflows/ci.yml)

Documind answers questions about your PDFs and text documents with cited sources. It is a retrieval-augmented generation (RAG) service: a FastAPI backend that ingests, chunks and indexes documents, then retrieves the most relevant passages with dense + keyword (BM25) search and has an LLM answer from them. A React UI talks to it.

- **PDF multimodal ingest**: text, PyMuPDF tables → Markdown, embedded images + optional Tesseract OCR
- Sentence-aware chunking with overlap for long documents
- Dense embeddings with `BAAI/bge-m3` (downloaded on first API start)
- Hybrid retrieval (`FAISS` + `BM25`) with a tunable dense/keyword weight
- Fast/deep model routing by question type, answer caching, and streaming answers over SSE
- Answers cite their source document and PDF page
- Index saved to disk and reloaded on restart (no auth)
- React UI with optional bring-your-own LLM key

**OCR (optional):** install [Tesseract](https://github.com/tesseract-ocr/tesseract) on the API host, or set `PDF_OCR_ENABLED=false` (text and tables from PDFs still work).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest: POST /ingest, /ingest/pdf"]
        A[PDF or JSON document] --> B["Extract<br/>text, tables, image OCR"]
        B --> C["Chunk<br/>chunk_size / chunk_overlap"]
        C --> D["Embed chunks<br/>BAAI/bge-m3"]
        D --> E[(FAISS vectors)]
        C --> F[(BM25 index)]
        E -. saved to .-> P[(INDEX_DIR)]
    end
    subgraph Query["Query: POST /query, /query/stream"]
        Q[Question] --> QE[Embed query]
        QE --> H["Hybrid retrieve<br/>dense top-N ∪ BM25 top-N,<br/>min-max normalized,<br/>alpha·dense + (1−alpha)·BM25"]
        Q --> H
        E --> H
        F --> H
        H --> K["Top-k chunks<br/>numbered citations"]
        K --> R{"Route<br/>fast / deep"}
        R --> L["LLM<br/>(answer cache)"]
        L --> O["Answer + sources + timings"]
    end
```

| Stage | Code | Key settings |
| --- | --- | --- |
| Extract | `app/services/document_extract.py` | `PDF_OCR_ENABLED` |
| Chunk | `app/services/chunking.py` | `CHUNK_SIZE` (1200), `CHUNK_OVERLAP` (150) |
| Embed | `app/services/embeddings.py` | `EMBEDDING_MODEL`, `VECTOR_DIM` |
| Store (dense) | `app/services/vector_store.py` | `INDEX_DIR` |
| Hybrid retrieve | `app/services/retriever.py` | `HYBRID_ALPHA` (0.7), `TOP_K` (5) |
| Route + generate | `app/services/llm.py` | `FAST_MODEL`, `DEEP_MODEL`, `PROMPT_CACHE_*` |
| Orchestration | `app/services/pipeline.py`, `app/main.py` | — |

The BM25 index is rebuilt from the stored chunks after every ingest and on startup, so only the dense vectors and chunk records are written to disk.


## 1) Local setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Fill in an LLM key in `.env` if you want generated answers. Never commit `.env`.

**Windows PowerShell** (if script activation is blocked):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000
```

Or:

```bash
uvicorn app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000
```

First boot downloads the embedding model and can take a few minutes.

**Running tests:** `pip install -r requirements-dev.txt` (runtime deps plus pytest and ruff), then run `pytest` and `ruff check .` from the repo root.

### Web UI

1. Start the API on port **8000**.
2. `cd web` → `npm install` → `npm run dev` → **http://127.0.0.1:5173**.
3. Dev proxy: `/api/*` → `http://127.0.0.1:8000`.
4. Settings: optional backend URL, LLM base URL, model id, and `chat_completions` vs `responses`.

BYOK: browser session storage → API header **`X-LLM-Api-Key`**, plus optional body fields **`llm_base_url`**, **`llm_model`**, **`llm_route`**.

## 2) API endpoints

Interactive docs: **http://127.0.0.1:8000/docs**

- `GET /health`
- `GET /index/documents` / `POST /index/clear`
- `POST /ingest` — JSON documents
- `POST /ingest/pdf` — multipart PDF upload
- `POST /query` — retrieve (+ optional generation)
- `POST /query/stream` — same as `/query`, as server-sent events: `meta` (route, model, cached, retrieved chunks), then `delta` answer text as it is generated, then `done`

If no chat API key is configured (`LLM_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`), the API returns retrieval context fallback text.

Each generated answer is routed **fast** or **deep** by question type: questions that ask to explain, compare, summarize or judge (`why`, `compare`, `difference`, `pros and cons`, ...), ask several questions at once, or run 30+ words go to `DEEP_MODEL`; single-fact lookups go to `FAST_MODEL`. Both default to `OPENAI_MODEL`, and a BYOK `llm_model` answers both routes. The response's `route` and `model` fields say which route was taken and which model answered (`model` is null for retrieve-only or fallback text). Generated answers are cached in memory with a TTL (`PROMPT_CACHE_TTL_SECONDS`, `PROMPT_CACHE_MAX_SIZE`). The cache is shared across requests, including bring-your-own-key ones, and is keyed on base URL + model + route + query + retrieved context; the API key is never part of the key. Failed LLM calls are not cached.

The index (vectors + chunk records) is saved to `INDEX_DIR` (default `data/index/`) after every ingest or clear and loaded back when the API starts its pipeline (first request after a restart), so documents survive a restart. Files from a different `EMBEDDING_MODEL` / `VECTOR_DIM`, or corrupted ones, are skipped with a warning and the API starts with an empty index. Set `INDEX_DIR=` (empty) to keep the index in memory only. On hosts with an ephemeral filesystem, point `INDEX_DIR` at a persistent disk.

**Groq (not “Grok”):**

- `GROQ_API_KEY=<your key>` (or `LLM_API_KEY`)
- `LLM_BASE_URL=https://api.groq.com/openai/v1`
- `LLM_ROUTE=responses`
- `OPENAI_MODEL=openai/gpt-oss-20b`

**xAI Grok:**

- `LLM_BASE_URL=https://api.x.ai/v1`
- `LLM_API_KEY=<your xAI API key>`
- `OPENAI_MODEL=<exact model id from the xAI console>`

## 3) Results

**Retrieval quality: not measured yet.** No quality numbers are published until there is a labeled question set ([#12](https://github.com/aniketmurkutkar/Documind/issues/12)) and an evaluation harness reporting recall@k, MRR and answer grounding ([#13](https://github.com/aniketmurkutkar/Documind/issues/13)). This section will link to the harness output, and the `HYBRID_ALPHA` / `CHUNK_SIZE` defaults above will be tuned against it ([#15](https://github.com/aniketmurkutkar/Documind/issues/15)).

**Latency: measured per request.** Every `/query` response carries a `timings` object (`embed_ms`, `retrieve_ms`, `generate_ms`, `total_ms`; `generate_ms` is null for retrieve-only queries), and the API logs one JSON line per query on the `documind.request` logger with the same timings plus route, model, cache hit and hit count. The log never includes API keys, query text or document text. To collect latency numbers for your own documents, run your queries and aggregate those log lines.

## 4) Projected next milestones

1. Reranker on top of hybrid retrieval.
2. Tracing / eval.
