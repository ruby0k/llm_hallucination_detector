"""Tavily search provider (optional; needs ``TAVILY_API_KEY`` + the ``tavily`` extra)."""

from __future__ import annotations

import os

from .base import SearchProvider, SearchResult, register_search_provider


@register_search_provider
class TavilyProvider(SearchProvider):
    name = "tavily"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")

    @property
    def available(self) -> bool:
        if not self.api_key:
            return False
        try:
            import tavily  # noqa: F401
        except ImportError:
            return False
        return True

    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(self.api_key)
        resp = await client.search(query, max_results=max_results)
        rows = resp.get("results", []) if isinstance(resp, dict) else []
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("url", "")),
                snippet=str(r.get("content", "")),
            )
            for r in rows
        ][:max_results]
