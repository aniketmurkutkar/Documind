"""Evaluate DocuMind on NIST AI RMF 1.0 (eval/dataset.jsonl) with Inspect.

Two tasks share one in-memory index of the PDF:

- nist_retrieval: is each answerable question's evidence in the top-k chunks?
  Reports recall@k, MRR and recall per question type. No LLM call.
- nist_answers: answers every question with DocuMind's own prompt, then a
  grader model compares each answer with the reference answer.

Setup and commands are in eval/README.md.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, ModelOutput
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Target,
    accuracy,
    grouped,
    metric,
    model_graded_qa,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, TaskState, solver

from app.config import get_settings
from app.schemas import IngestDocument
from app.services.document_extract import extract_pdf_bytes
from app.services.llm import SYSTEM_PROMPT, build_prompt
from app.services.pipeline import RagPipeline

EVAL_DIR = Path(__file__).resolve().parent
PDF_PATH = EVAL_DIR / "data" / "NIST.AI.100-1.pdf"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"
DOC_ID = "nist-ai-100-1"
# Pinned so results don't depend on .env or the app's defaults.
EMBEDDING_MODEL = "BAAI/bge-m3"
VECTOR_DIM = 1024


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _load_samples(answerable_only: bool) -> MemoryDataset:
    samples = []
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if answerable_only and row["evidence"] is None:
            continue
        samples.append(
            Sample(
                id=row["id"],
                input=row["question"],
                target=row["answer"],
                metadata={k: row[k] for k in ("type", "evidence", "pdf_page")},
            )
        )
    return MemoryDataset(samples, name="nist-ai-rmf")


@lru_cache(maxsize=2)
def _pipeline(ocr: bool) -> RagPipeline:
    """Index the PDF once per OCR setting, through the same path as POST /ingest/pdf."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"{PDF_PATH} is missing: run `sh eval/fetch_pdf.sh` first")
    # In-memory index: never load or overwrite the app's saved index.
    settings = get_settings().model_copy(
        update={
            "index_dir": "",
            "embedding_model": EMBEDDING_MODEL,
            "vector_dim": VECTOR_DIM,
            "pdf_ocr_enabled": ocr,
            "pdf_ocr_images": ocr,
        }
    )
    extracted = extract_pdf_bytes(PDF_PATH.read_bytes(), PDF_PATH.name, settings)
    pipeline = RagPipeline(settings)
    pipeline.ingest(
        [IngestDocument(doc_id=DOC_ID, text=extracted.text, metadata=extracted.metadata)]
    )
    return pipeline


@solver
def documind_retrieve(top_k: int, ocr: bool):
    """Retrieve top-k chunks and record where (if anywhere) the evidence ranks."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        context, _, _, retrieved = await _pipeline(ocr).query(
            state.input_text, top_k=top_k, use_generation=False
        )
        evidence = state.metadata.get("evidence")
        rank = None
        if evidence:
            needle = _normalize(evidence)
            rank = next(
                (i + 1 for i, c in enumerate(retrieved) if needle in _normalize(c.text)),
                None,
            )
        state.metadata["evidence_rank"] = rank
        state.metadata["context"] = context
        state.metadata["retrieved"] = [
            {"chunk_id": c.chunk_id, "score": round(c.score, 4), "text": c.text}
            for c in retrieved
        ]
        state.output = ModelOutput.from_content(model="documind-retriever", content=context)
        return state

    return solve


@solver
def documind_answer():
    """Answer from the retrieved context using DocuMind's own system and user prompts."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = [
            ChatMessageSystem(content=SYSTEM_PROMPT),
            ChatMessageUser(content=build_prompt(state.input_text, state.metadata["context"])),
        ]
        return await generate(state)

    return solve


@metric
def mrr() -> Metric:
    """Mean reciprocal rank of the evidence chunk (0 when it isn't retrieved)."""

    def compute(scores: list[SampleScore]) -> float:
        ranks = [(s.score.metadata or {}).get("rank") for s in scores]
        return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0

    return compute


@scorer(metrics=[accuracy(), stderr(), mrr(), grouped(accuracy(), "type")])
def evidence_retrieved():
    """CORRECT if the evidence text is in any of the top-k chunks (recall@k)."""

    async def score(state: TaskState, target: Target) -> Score:
        rank = state.metadata.get("evidence_rank")
        return Score(
            value=CORRECT if rank else INCORRECT,
            answer=f"rank {rank}" if rank else "not retrieved",
            explanation=f"evidence: {state.metadata.get('evidence')!r}",
            metadata={"rank": rank},
        )

    return score


@scorer(metrics=[accuracy(), stderr(), grouped(accuracy(), "type")])
def answer_graded():
    """A grader model compares the answer with the reference; partial credit allowed."""
    return model_graded_qa(partial_credit=True)


@task
def nist_retrieval(top_k: int = 5, ocr: bool = False):
    _pipeline(ocr)  # index before samples start, so indexing isn't charged to one sample
    return Task(
        dataset=_load_samples(answerable_only=True),
        solver=documind_retrieve(top_k=top_k, ocr=ocr),
        scorer=evidence_retrieved(),
    )


@task
def nist_answers(top_k: int = 5, ocr: bool = False):
    _pipeline(ocr)
    return Task(
        dataset=_load_samples(answerable_only=False),
        solver=[documind_retrieve(top_k=top_k, ocr=ocr), documind_answer()],
        scorer=answer_graded(),
        # Matches LLMService's chat-completions request.
        config=GenerateConfig(temperature=0.2),
    )
