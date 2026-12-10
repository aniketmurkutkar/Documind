import hashlib
import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
from cachetools import TTLCache

# Words that mark a question as analytical (explain, compare, reason about)
# rather than a lookup of a single fact; those go to the deep model.
_DEEP_CUES = frozenset(
    {
        "why",
        "explain",
        "compare",
        "comparison",
        "contrast",
        "difference",
        "differences",
        "differ",
        "versus",
        "vs",
        "analyze",
        "analyse",
        "evaluate",
        "summarize",
        "summarise",
        "summary",
        "tradeoff",
        "tradeoffs",
        "pros",
        "cons",
        "implications",
        "impact",
        "relationship",
        "recommend",
        "should",
    }
)
_DEEP_MIN_WORDS = 30


def route_query(query: str) -> str:
    """Label a query fast (single-fact lookup) or deep (needs reasoning).

    Deep when the question asks to explain, compare, summarize or judge
    something, asks several questions at once, or is long.
    """
    words = re.findall(r"[a-z]+", query.lower().replace("trade-off", "tradeoff"))
    if any(w in _DEEP_CUES for w in words):
        return "deep"
    if query.count("?") > 1:
        return "deep"
    if len(words) >= _DEEP_MIN_WORDS:
        return "deep"
    return "fast"


def _error_text(response: httpx.Response) -> str:
    """User-facing message for a failed LLM request (body must already be read)."""
    try:
        detail = response.json().get("error", {}).get("message") or response.text
    except Exception:
        detail = response.text or response.reason_phrase
    return f"LLM request failed ({response.status_code}). {(detail or '')[:400]}"


class _StreamError(Exception):
    """The provider reported an error in the middle of a streamed answer."""


async def _sse_payloads(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield the JSON `data:` payloads of a server-sent-events response."""
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except ValueError:
            continue
        if isinstance(payload, dict):
            yield payload


def _stream_error_message(payload: dict[str, Any]) -> str:
    err = payload.get("error") or (payload.get("response") or {}).get("error") or payload
    message = err.get("message") if isinstance(err, dict) else None
    return message or "the provider reported an error"


class LLMService:
    def __init__(
        self,
        api_key: str,
        model: str,
        cache_ttl_seconds: int,
        cache_max_size: int,
        base_url: str = "https://api.openai.com/v1",
        llm_route: str = "chat_completions",
        cache: TTLCache | None = None,
        deep_model: str | None = None,
    ) -> None:
        self.api_key = api_key
        # `model` answers fast queries; `deep_model` (default: same) answers deep ones.
        self.model = model
        self.deep_model = deep_model or model
        self.base_url = base_url.rstrip("/")
        self.llm_route = (
            llm_route.strip().lower()
            if llm_route.strip().lower() in ("chat_completions", "responses")
            else "chat_completions"
        )
        # A shared cache lets per-request (bring-your-own-key) instances reuse answers.
        self.cache = (
            cache
            if cache is not None
            else TTLCache(maxsize=cache_max_size, ttl=cache_ttl_seconds)
        )

    def _cache_key(self, query: str, context: str, model: str | None = None) -> str:
        # Never include the API key: answers are shared across keys for the same endpoint/model.
        raw = "||".join(
            (self.base_url, model or self.model, self.llm_route, query, context)
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def model_for(self, route: str) -> str:
        return self.deep_model if route == "deep" else self.model

    def _no_key_text(self, query: str, context: str) -> str:
        return (
            "No LLM API key configured. Returning retrieved context only.\n\n"
            f"Question: {query}\n\nContext:\n{context[:1200]}"
        )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _build_request(self, query: str, context: str, model: str) -> tuple[str, dict[str, Any]]:
        """Return (url, json payload) for the configured route."""
        prompt = (
            "You are an assistant for technical document QA.\n"
            "Answer only from the provided context. If context is insufficient, say so.\n"
            "Each context source starts with a number in brackets, like [1]. Cite the "
            "sources you use inline with those numbers, e.g. [1] or [2][3].\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n"
        )

        if self.llm_route == "responses":
            return f"{self.base_url}/responses", {"model": model, "input": prompt}

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You answer questions using only the provided context. "
                        "If the answer is not in the context, say you do not have enough information. "
                        "Cite sources by their bracketed numbers, e.g. [1]."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        return f"{self.base_url}/chat/completions", payload

    async def answer(self, query: str, context: str) -> tuple[str, bool, str, str | None]:
        """Return (text, cached, route, model); model is None when no model answered."""
        route = route_query(query)
        model = self.model_for(route)
        key = self._cache_key(query, context, model)
        if key in self.cache:
            return self.cache[key], True, route, model

        if not self.api_key:
            return self._no_key_text(query, context), False, route, None

        url, payload = self._build_request(query, context, model)
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                url,
                headers=self._headers(),
                json=payload,
            )

        if response.status_code >= 400:
            return _error_text(response), False, route, None

        data = response.json()

        if self.llm_route == "responses":
            text = (data.get("output_text") or "").strip()
        else:
            choices = data.get("choices") or []
            if not choices:
                text = ""
            else:
                msg = choices[0].get("message") or {}
                text = (msg.get("content") or "").strip()
        if not text:
            text = "Model returned an empty response."
        self.cache[key] = text
        return text, False, route, model

    def _stream_piece(self, payload: dict[str, Any]) -> str:
        """Text delta carried by one streamed event; raises _StreamError on provider errors."""
        if self.llm_route == "responses":
            kind = payload.get("type")
            if kind == "response.output_text.delta":
                return payload.get("delta") or ""
            if kind in ("error", "response.failed"):
                raise _StreamError(_stream_error_message(payload))
            return ""
        if payload.get("error"):
            raise _StreamError(_stream_error_message(payload))
        choices = payload.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("delta") or {}).get("content") or ""

    async def answer_stream(
        self, query: str, context: str
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Stream an answer as ("meta", {cached, route, model}) then ("delta", {text}) events.

        Cached answers, the no-key fallback and request errors arrive as a single
        delta. Only complete, error-free answers are cached.
        """
        route = route_query(query)
        model = self.model_for(route)
        key = self._cache_key(query, context, model)

        def meta(cached: bool, used_model: str | None) -> tuple[str, dict[str, Any]]:
            return "meta", {"cached": cached, "route": route, "model": used_model}

        if key in self.cache:
            yield meta(True, model)
            yield "delta", {"text": self.cache[key]}
            return

        if not self.api_key:
            yield meta(False, None)
            yield "delta", {"text": self._no_key_text(query, context)}
            return

        url, payload = self._build_request(query, context, model)
        payload["stream"] = True
        parts: list[str] = []
        started = False
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                async with client.stream(
                    "POST", url, headers=self._headers(), json=payload
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        yield meta(False, None)
                        started = True
                        yield "delta", {"text": _error_text(response)}
                        return
                    yield meta(False, model)
                    started = True
                    async for event in _sse_payloads(response):
                        piece = self._stream_piece(event)
                        if piece:
                            parts.append(piece)
                            yield "delta", {"text": piece}
        except (httpx.HTTPError, _StreamError) as exc:
            if not started:
                yield meta(False, None)
            # Partial text already shown stays; the error follows on its own line.
            prefix = "\n\n" if parts else ""
            yield "delta", {"text": f"{prefix}LLM request failed. {str(exc)[:400]}"}
            return

        text = "".join(parts).strip()
        if not text:
            text = "Model returned an empty response."
            yield "delta", {"text": text}
        self.cache[key] = text
