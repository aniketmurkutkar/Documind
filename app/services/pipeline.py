import logging
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

from cachetools import TTLCache

from app.config import Settings
from app.schemas import IndexedDocumentInfo, IndexDocumentsResponse, RetrievedChunk
from app.services.chunking import semantic_like_chunk
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService
from app.services.retriever import HybridRetriever
from app.services.vector_store import ChunkRecord, FaissStore, IndexLoadError

logger = logging.getLogger(__name__)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class RagPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings = EmbeddingService(settings.embedding_model)
        self.store = FaissStore(settings.vector_dim)
        self.retriever = HybridRetriever(self.store, alpha=settings.hybrid_alpha)
        self._load_saved_index()
        api_key = (
            settings.llm_api_key
            or settings.openai_api_key
            or settings.groq_api_key
        ).strip()
        # One answer cache shared by every LLMService, including per-request BYOK ones.
        self.llm_cache: TTLCache = TTLCache(
            maxsize=settings.prompt_cache_max_size,
            ttl=settings.prompt_cache_ttl_seconds,
        )
        self.llm = LLMService(
            api_key=api_key,
            model=(settings.fast_model or settings.openai_model).strip(),
            deep_model=(settings.deep_model or settings.openai_model).strip(),
            cache_ttl_seconds=settings.prompt_cache_ttl_seconds,
            cache_max_size=settings.prompt_cache_max_size,
            base_url=settings.llm_base_url,
            llm_route=settings.llm_route,
            cache=self.llm_cache,
        )

    def ingest(self, documents) -> tuple[int, int, int]:
        doc_ids = {d.doc_id for d in documents}
        removed = self.store.remove_by_doc_ids(doc_ids)
        self.retriever.rebuild_sparse_index()

        all_chunks = []
        for doc in documents:
            chunks = semantic_like_chunk(
                doc_id=doc.doc_id,
                text=doc.text,
                metadata=doc.metadata,
                chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            if removed:
                self._save_index()
            return len(documents), 0, self.store.total

        vectors = self.embeddings.embed_texts([chunk.text for chunk in all_chunks])
        records = [
            ChunkRecord(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                metadata=chunk.metadata,
            )
            for chunk in all_chunks
        ]
        self.store.add(vectors=vectors, records=records)
        self.retriever.rebuild_sparse_index()
        self._save_index()
        return len(documents), len(records), self.store.total

    def clear_index(self) -> None:
        self.store.clear()
        self.retriever.rebuild_sparse_index()
        self._save_index()

    def _load_saved_index(self) -> None:
        path = self.settings.index_path
        if path is None:
            return
        try:
            loaded = self.store.load(path, embedding_model=self.settings.embedding_model)
        except IndexLoadError as exc:
            logger.warning("Ignoring saved index in %s: %s", path, exc)
            return
        if loaded:
            self.retriever.rebuild_sparse_index()
            logger.info("Loaded %d chunks from %s", self.store.total, path)

    def _save_index(self) -> None:
        path = self.settings.index_path
        if path is None:
            return
        try:
            self.store.save(path, embedding_model=self.settings.embedding_model)
        except OSError:
            # The in-memory index is still correct; don't fail the request.
            logger.warning("Could not save index to %s", path, exc_info=True)

    def list_indexed_documents(self) -> IndexDocumentsResponse:
        by_doc: dict[str, list[ChunkRecord]] = defaultdict(list)
        for r in self.store.records:
            by_doc[r.doc_id].append(r)
        docs: list[IndexedDocumentInfo] = []
        for doc_id in sorted(by_doc.keys()):
            recs = by_doc[doc_id]
            md0 = recs[0].metadata or {}
            fn = md0.get("file_name")
            file_name = fn if isinstance(fn, str) else None
            src = md0.get("source")
            source = src if isinstance(src, str) else None
            docs.append(
                IndexedDocumentInfo(
                    doc_id=doc_id,
                    chunk_count=len(recs),
                    file_name=file_name,
                    source=source,
                )
            )
        return IndexDocumentsResponse(total_chunks=self.store.total, documents=docs)

    async def query(
        self,
        query: str,
        top_k: int,
        use_generation: bool,
        *,
        client_api_key: str | None = None,
        client_base_url: str | None = None,
        client_model: str | None = None,
        client_llm_route: str | None = None,
    ):
        timings: dict[str, float | None] = {}
        joined_context, retrieved = self._retrieve(query, top_k, timings)
        if not use_generation:
            timings["generate_ms"] = None
            return joined_context, False, "retrieve-only", None, retrieved, timings

        llm = self._llm_for_request(
            client_api_key=client_api_key,
            client_base_url=client_base_url,
            client_model=client_model,
            client_llm_route=client_llm_route,
        )
        start = time.perf_counter()
        answer, cached, route, model = await llm.answer(query=query, context=joined_context)
        timings["generate_ms"] = _elapsed_ms(start)
        return answer, cached, route, model, retrieved, timings

    async def query_stream(
        self,
        query: str,
        top_k: int,
        use_generation: bool,
        *,
        client_api_key: str | None = None,
        client_base_url: str | None = None,
        client_model: str | None = None,
        client_llm_route: str | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Like query(), as a "meta" event (with retrieved_context) then "delta" text events."""
        joined_context, retrieved = self._retrieve(query, top_k)
        chunks = [r.model_dump() for r in retrieved]
        if not use_generation:
            yield "meta", {
                "cached": False,
                "route": "retrieve-only",
                "model": None,
                "retrieved_context": chunks,
            }
            yield "delta", {"text": joined_context}
            return

        llm = self._llm_for_request(
            client_api_key=client_api_key,
            client_base_url=client_base_url,
            client_model=client_model,
            client_llm_route=client_llm_route,
        )
        async for event, data in llm.answer_stream(query=query, context=joined_context):
            if event == "meta":
                data = {**data, "retrieved_context": chunks}
            yield event, data

    def _retrieve(
        self, query: str, top_k: int, timings: dict[str, float | None] | None = None
    ) -> tuple[str, list[RetrievedChunk]]:
        """Return (numbered context for the prompt, retrieved chunks).

        When `timings` is given, fill in embed_ms and retrieve_ms.
        """
        if timings is None:
            timings = {}
        start = time.perf_counter()
        q_vec = self.embeddings.embed_query(query)
        timings["embed_ms"] = _elapsed_ms(start)
        start = time.perf_counter()
        hits = self.retriever.hybrid_search(query=query, query_vector=q_vec, top_k=top_k)
        timings["retrieve_ms"] = _elapsed_ms(start)

        contexts = []
        retrieved = []
        for n, (record, score) in enumerate(hits, start=1):
            md = record.metadata or {}
            fn = md.get("file_name")
            doc_name = fn if isinstance(fn, str) and fn else record.doc_id
            pg = md.get("page")
            page = pg if isinstance(pg, int) else None
            label = f"[{n}] {doc_name}" + (f", page {page}" if page is not None else "")
            contexts.append(f"{label}\n{record.text}")
            retrieved.append(
                RetrievedChunk(
                    chunk_id=record.chunk_id,
                    doc_id=record.doc_id,
                    score=score,
                    text=record.text,
                    metadata=record.metadata,
                    citation=n,
                    doc_name=doc_name,
                    page=page,
                )
            )

        joined_context = "\n\n---\n\n".join(contexts) if contexts else "No context retrieved."
        return joined_context, retrieved

    def _llm_for_request(
        self,
        *,
        client_api_key: str | None,
        client_base_url: str | None,
        client_model: str | None,
        client_llm_route: str | None,
    ) -> LLMService:
        key = (client_api_key or "").strip()
        if key:
            base = (client_base_url or self.settings.llm_base_url).strip()
            route = (client_llm_route or self.settings.llm_route).strip()
            # A model picked by the client answers both routes.
            picked = (client_model or "").strip()
            return LLMService(
                api_key=key,
                model=picked or self.llm.model,
                deep_model=picked or self.llm.deep_model,
                cache_ttl_seconds=self.settings.prompt_cache_ttl_seconds,
                cache_max_size=self.settings.prompt_cache_max_size,
                base_url=base,
                llm_route=route,
                cache=self.llm_cache,
            )
        return self.llm
