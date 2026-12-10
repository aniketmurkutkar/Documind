import asyncio
import json

import httpx
import pytest
from cachetools import TTLCache

import app.services.llm as llm_module
from app.services.llm import LLMService

QUERY = "what is the rate limit"
CONTEXT = "[1] notes\nThe API rate limit is 100 requests per minute."


def _chat_chunk(text: str) -> str:
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})


def _responses_delta(text: str) -> str:
    return "data: " + json.dumps({"type": "response.output_text.delta", "delta": text})


class _FakeStream:
    def __init__(self, status_code: int, lines: list[str], body: bytes = b"") -> None:
        self.status_code = status_code
        self.reason_phrase = "Error"
        self._lines = lines
        self._body = body

    async def aread(self) -> bytes:
        return self._body

    def json(self):
        return json.loads(self._body)

    @property
    def text(self) -> str:
        return self._body.decode("utf-8")

    async def aiter_lines(self):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


@pytest.fixture
def fake_http(monkeypatch):
    """Serve the next queued _FakeStream for each streamed request; record payloads."""
    state = {"responses": [], "payloads": [], "urls": []}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        def stream(self, method, url, headers=None, json=None):
            state["urls"].append(url)
            state["payloads"].append(json)
            return state["responses"].pop(0)

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeAsyncClient)
    return state


def _llm(api_key: str = "sk-test", llm_route: str = "chat_completions") -> LLMService:
    return LLMService(
        api_key=api_key,
        model="small",
        deep_model="large",
        cache_ttl_seconds=60,
        cache_max_size=10,
        llm_route=llm_route,
        cache=TTLCache(maxsize=10, ttl=60),
    )


def _collect(llm: LLMService, query: str = QUERY) -> list[tuple[str, dict]]:
    async def run():
        return [event async for event in llm.answer_stream(query=query, context=CONTEXT)]

    return asyncio.run(run())


def _text(events) -> str:
    return "".join(data["text"] for kind, data in events if kind == "delta")


def test_chat_completions_stream_yields_meta_then_deltas(fake_http):
    fake_http["responses"].append(
        _FakeStream(
            200,
            [
                _chat_chunk("100 requests"),
                "",
                _chat_chunk(" per minute [1]."),
                'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
                "data: [DONE]",
            ],
        )
    )

    events = _collect(_llm())

    assert events[0] == ("meta", {"cached": False, "route": "fast", "model": "small"})
    assert [kind for kind, _ in events[1:]] == ["delta", "delta"]
    assert _text(events) == "100 requests per minute [1]."
    assert fake_http["urls"] == ["https://api.openai.com/v1/chat/completions"]
    assert fake_http["payloads"][0]["stream"] is True


def test_responses_route_streams_output_text_deltas(fake_http):
    fake_http["responses"].append(
        _FakeStream(
            200,
            [
                "event: response.created",
                'data: {"type": "response.created", "response": {}}',
                "event: response.output_text.delta",
                _responses_delta("It is 100"),
                _responses_delta(" per minute."),
                'data: {"type": "response.completed", "response": {}}',
            ],
        )
    )

    events = _collect(_llm(llm_route="responses"))

    assert _text(events) == "It is 100 per minute."
    assert fake_http["urls"] == ["https://api.openai.com/v1/responses"]
    assert fake_http["payloads"][0]["stream"] is True


def test_streamed_answer_is_cached_and_replayed_in_one_delta(fake_http):
    fake_http["responses"].append(_FakeStream(200, [_chat_chunk(" 100/min "), _chat_chunk("[1]")]))
    llm = _llm()
    _collect(llm)

    events = _collect(llm)

    assert events == [
        ("meta", {"cached": True, "route": "fast", "model": "small"}),
        ("delta", {"text": "100/min [1]"}),
    ]
    assert len(fake_http["payloads"]) == 1


def test_stream_and_non_stream_share_the_cache(fake_http):
    fake_http["responses"].append(_FakeStream(200, [_chat_chunk("100/min [1]")]))
    llm = _llm()
    _collect(llm)

    text, cached, _, _ = asyncio.run(llm.answer(query=QUERY, context=CONTEXT))

    assert (text, cached) == ("100/min [1]", True)


def test_deep_question_streams_from_deep_model(fake_http):
    fake_http["responses"].append(_FakeStream(200, [_chat_chunk("Because [1].")]))

    events = _collect(_llm(), query="why is the rate limit 100")

    assert events[0][1]["model"] == "large"
    assert fake_http["payloads"][0]["model"] == "large"


def test_http_error_reports_message_and_is_not_cached(fake_http):
    body = json.dumps({"error": {"message": "Invalid API key"}}).encode()
    fake_http["responses"].append(_FakeStream(401, [], body))
    fake_http["responses"].append(_FakeStream(200, [_chat_chunk("ok")]))
    llm = _llm()

    events = _collect(llm)

    assert events[0] == ("meta", {"cached": False, "route": "fast", "model": None})
    assert _text(events) == "LLM request failed (401). Invalid API key"
    assert _text(_collect(llm)) == "ok"


def test_error_mid_stream_keeps_partial_text_and_is_not_cached(fake_http):
    fake_http["responses"].append(
        _FakeStream(200, [_chat_chunk("100 req"), httpx.ReadTimeout("timed out")])
    )
    fake_http["responses"].append(_FakeStream(200, [_chat_chunk("ok")]))
    llm = _llm()

    events = _collect(llm)

    assert events[0][1]["model"] == "small"
    assert _text(events) == "100 req\n\nLLM request failed. timed out"
    assert _text(_collect(llm)) == "ok"


def test_provider_error_event_is_reported(fake_http):
    fake_http["responses"].append(
        _FakeStream(200, ['data: {"type": "error", "message": "rate limited"}'])
    )

    events = _collect(_llm(llm_route="responses"))

    assert _text(events) == "LLM request failed. rate limited"


def test_empty_stream_says_so(fake_http):
    fake_http["responses"].append(_FakeStream(200, ["data: [DONE]"]))

    assert _text(_collect(_llm())) == "Model returned an empty response."


def test_no_api_key_streams_fallback_without_a_request(fake_http):
    events = _collect(_llm(api_key=""))

    assert events[0] == ("meta", {"cached": False, "route": "fast", "model": None})
    assert _text(events).startswith("No LLM API key configured")
    assert fake_http["payloads"] == []
