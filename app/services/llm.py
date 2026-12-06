import hashlib
import re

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

    async def answer(self, query: str, context: str) -> tuple[str, bool, str, str | None]:
        """Return (text, cached, route, model); model is None when no model answered."""
        route = route_query(query)
        model = self.model_for(route)
        key = self._cache_key(query, context, model)
        if key in self.cache:
            return self.cache[key], True, route, model

        if not self.api_key:
            fallback = (
                "No LLM API key configured. Returning retrieved context only.\n\n"
                f"Question: {query}\n\nContext:\n{context[:1200]}"
            )
            return fallback, False, route, None

        prompt = (
            "You are an assistant for technical document QA.\n"
            "Answer only from the provided context. If context is insufficient, say so.\n"
            "Each context source starts with a number in brackets, like [1]. Cite the "
            "sources you use inline with those numbers, e.g. [1] or [2][3].\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n"
        )

        headers = {"Authorization": f"Bearer {self.api_key}"}

        if self.llm_route == "responses":
            payload = {"model": model, "input": prompt}
            url = f"{self.base_url}/responses"
        else:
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
            url = f"{self.base_url}/chat/completions"

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
            )

        if response.status_code >= 400:
            try:
                err = response.json()
                detail = err.get("error", {}).get("message") or response.text
            except Exception:
                detail = response.text or response.reason_phrase
            msg = (
                f"LLM request failed ({response.status_code}). "
                f"{(detail or '')[:400]}"
            )
            return msg, False, route, None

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
