"""Shared test fixtures: offline fakes for the LLM client and search provider.

Detectors and the extractor take their LLM client / search provider by injection,
so substituting these fakes lets the whole pipeline be tested without network.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from hallucination_detector.search.base import SearchResult


class FakeLLMClient:
    """Stand-in for ``LiteLLMClient`` with the same ``complete_json`` surface.

    Configure either with a ``handler(system, user) -> dict`` to route by prompt
    content, or with a ``responses`` queue popped in order. All calls are recorded
    on ``.calls`` for assertions.
    """

    def __init__(
        self,
        *,
        handler: Callable[[str, str], dict] | None = None,
        responses: list[dict] | None = None,
        model: str = "fake/model",
    ) -> None:
        self.handler = handler
        self.responses = list(responses or [])
        self.model = model
        self.calls: list[dict] = []

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> dict:
        self.calls.append({"system": system, "user": user, "model": model})
        if self.handler is not None:
            return self.handler(system, user)
        if self.responses:
            return self.responses.pop(0)
        raise AssertionError("FakeLLMClient received a call but had no response configured")


class FakeSearchProvider:
    """Stand-in for a SearchProvider with canned results."""

    name = "fake"

    def __init__(
        self,
        *,
        results: list[SearchResult] | None = None,
        by_query: dict[str, list[SearchResult]] | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.by_query = by_query or {}
        self.raises = raises
        self.queries: list[str] = []

    @property
    def available(self) -> bool:
        return True

    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        self.queries.append(query)
        if self.raises is not None:
            raise self.raises
        rows = self.by_query.get(query, self.results)
        return rows[:max_results]


@pytest.fixture
def fake_llm_factory():
    """Return the FakeLLMClient class so tests can construct configured instances."""
    return FakeLLMClient


@pytest.fixture
def fake_search_factory():
    """Return the FakeSearchProvider class."""
    return FakeSearchProvider


@pytest.fixture
def make_search_result():
    """Helper to build SearchResult objects tersely."""

    def _make(title="t", url="https://example.com", snippet="s") -> SearchResult:
        return SearchResult(title=title, url=url, snippet=snippet)

    return _make
