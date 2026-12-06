import asyncio

import pytest

import app.services.llm as llm_module
import app.services.pipeline as pipeline_module
from app.config import Settings
from app.services.llm import route_query
from app.services.pipeline import RagPipeline

CONTEXT = "[1] notes\nThe API rate limit is 100 requests per minute."


@pytest.mark.parametrize(
    "query",
    [
        "what is the rate limit",
        "Who owns the billing service?",
        "ERR_4021",
        "where is the config file stored",
    ],
)
def test_lookup_questions_route_fast(query):
    assert route_query(query) == "fast"


@pytest.mark.parametrize(
    "query",
    [
        "Why does the rate limit exist?",
        "compare the v1 and v2 auth flows",
        "What's the difference between a chunk and a document",
        "pros and cons of BM25 here",
        "What are the trade-offs of a larger chunk size",
        "Summarize the deployment section",
        "What is the limit? And who sets it?",
        " ".join(["word"] * 30),
    ],
)
def test_reasoning_questions_route_deep(query):
    assert route_query(query) == "deep"


def test_cue_words_match_whole_words_only():
    # "however" contains "how", "shoulder" contains "should": neither is a cue.
    assert route_query("shoulder strap size however listed") == "fast"


class _StubEmbeddings:
    def __init__(self, model_name: str) -> None:
        pass


class _FakeResponse:
    status_code = 200

    def json(self):
        return {"choices": [{"message": {"content": "ok [1]"}}]}


@pytest.fixture
def sent_models(monkeypatch):
    models: list[str] = []

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def post(self, url, headers=None, json=None):
            models.append(json["model"])
            return _FakeResponse()

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeAsyncClient)
    return models


def _pipeline(monkeypatch, **overrides) -> RagPipeline:
    monkeypatch.setattr(pipeline_module, "EmbeddingService", _StubEmbeddings)
    kwargs = dict(
        _env_file=None,
        index_dir="",
        llm_api_key="sk-server",
        openai_api_key="",
        groq_api_key="",
        openai_model="base-model",
    )
    kwargs.update(overrides)
    return RagPipeline(Settings(**kwargs))


def _answer(llm, query):
    return asyncio.run(llm.answer(query=query, context=CONTEXT))


def test_routes_use_configured_fast_and_deep_models(monkeypatch, sent_models):
    llm = _pipeline(monkeypatch, fast_model="small", deep_model="large").llm

    _, _, fast_route, fast_model = _answer(llm, "what is the rate limit")
    _, _, deep_route, deep_model = _answer(llm, "why is the rate limit 100")

    assert (fast_route, fast_model) == ("fast", "small")
    assert (deep_route, deep_model) == ("deep", "large")
    assert sent_models == ["small", "large"]


def test_unset_route_models_fall_back_to_openai_model(monkeypatch, sent_models):
    llm = _pipeline(monkeypatch).llm

    assert _answer(llm, "what is the rate limit")[3] == "base-model"
    assert _answer(llm, "explain the rate limit")[3] == "base-model"


def test_byok_client_model_answers_both_routes(monkeypatch, sent_models):
    pipeline = _pipeline(monkeypatch, fast_model="small", deep_model="large")

    def byok(client_model):
        return pipeline._llm_for_request(
            client_api_key="sk-user",
            client_base_url=None,
            client_model=client_model,
            client_llm_route=None,
        )

    picked = byok("user-model")
    assert _answer(picked, "what is the rate limit")[3] == "user-model"
    assert _answer(picked, "explain the rate limit")[3] == "user-model"

    # No client model: BYOK keys still get the server's per-route models.
    default = byok(None)
    assert _answer(default, "what is the rate limit?")[3] == "small"
    assert _answer(default, "explain the rate limit?")[3] == "large"


def test_no_model_reported_without_api_key(monkeypatch, sent_models):
    llm = _pipeline(monkeypatch, llm_api_key="").llm

    text, cached, route, model = _answer(llm, "what is the rate limit")

    assert text.startswith("No LLM API key configured")
    assert (cached, route, model) == (False, "fast", None)
    assert sent_models == []
