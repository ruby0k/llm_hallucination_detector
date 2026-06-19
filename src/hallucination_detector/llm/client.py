"""Thin async wrapper over ``litellm.acompletion``.

Keeping all provider access behind ``LiteLLMClient`` is what makes the backend
swappable: pick any litellm model string (``anthropic/...``, ``openai/...``,
``ollama/...``) and the rest of the system is unchanged. Transient API errors are
retried with backoff; JSON parse failures are terminal (the caller decides how to
degrade).
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, cast, runtime_checkable

import litellm
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

litellm.drop_params = True  # silently drop params a given provider doesn't support

_FENCE_OPEN = re.compile(r"^```[a-zA-Z]*\n?")
_FENCE_CLOSE = re.compile(r"\n?```$")


class LLMError(Exception):
    """Raised when the model output cannot be parsed into the expected JSON."""


@runtime_checkable
class LLMClient(Protocol):
    """Structural type for anything the pipeline can use as an LLM backend."""

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]: ...


def _transient_exceptions() -> tuple[type[BaseException], ...]:
    """litellm exception types worth retrying (rate limits, timeouts, 5xx)."""
    names = [
        "RateLimitError",
        "APIConnectionError",
        "Timeout",
        "InternalServerError",
        "ServiceUnavailableError",
    ]
    excs = tuple(getattr(litellm, n) for n in names if hasattr(litellm, n))
    return excs or (ConnectionError, TimeoutError)


def _extract_json(text: str) -> dict[str, Any]:
    """Best-effort parse of a JSON object from a model response."""
    if not text or not text.strip():
        raise LLMError("empty model response")
    t = text.strip()
    if t.startswith("```"):
        t = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", t)).strip()
    try:
        return cast("dict[str, Any]", json.loads(t))
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if 0 <= start < end:
            try:
                return cast("dict[str, Any]", json.loads(t[start : end + 1]))
            except json.JSONDecodeError:
                pass
    raise LLMError(f"could not parse JSON from response: {text[:200]!r}")


class LiteLLMClient:
    """Concrete :class:`LLMClient` backed by litellm."""

    def __init__(
        self,
        *,
        model: str,
        temperature: float = 0.0,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self._transient = _transient_exceptions()

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        content = await self._complete_text(
            system=system, user=user, model=model, temperature=temperature
        )
        return _extract_json(content)

    async def _complete_text(
        self,
        *,
        system: str,
        user: str,
        model: str | None,
        temperature: float | None,
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential_jitter(initial=0.5, max=8.0),
            retry=retry_if_exception_type(self._transient),
            reraise=True,
        ):
            with attempt:
                resp = await litellm.acompletion(
                    model=model or self.model,
                    messages=messages,
                    temperature=self.temperature if temperature is None else temperature,
                    timeout=self.timeout,
                )
                return resp.choices[0].message.content or ""
        raise LLMError("retry loop exhausted without a result")  # pragma: no cover
