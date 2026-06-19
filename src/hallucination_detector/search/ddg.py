"""DuckDuckGo search via the ``ddgs`` package — the zero-config default.

``ddgs`` is synchronous, so calls run in a worker thread to keep the async
pipeline non-blocking.
"""

from __future__ import annotations

from typing import Any

import anyio
from ddgs import DDGS

from .base import SearchProvider, SearchResult, register_search_provider


@register_search_provider
class DDGProvider(SearchProvider):
    name = "ddg"

    @property
    def available(self) -> bool:
        return True  # no API key required

    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        def _run() -> list[dict[str, Any]]:
            return DDGS().text(query, max_results=max_results) or []

        rows = await anyio.to_thread.run_sync(_run)
        results = [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("href") or r.get("url") or ""),
                snippet=str(r.get("body") or r.get("content") or ""),
            )
            for r in rows
        ]
        return results[:max_results]
