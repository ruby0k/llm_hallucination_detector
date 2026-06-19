"""Brave Search provider (optional; needs ``BRAVE_API_KEY``). Uses httpx directly."""

from __future__ import annotations

import os

import httpx

from .base import SearchProvider, SearchResult, register_search_provider

_BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"


@register_search_provider
class BraveProvider(SearchProvider):
    name = "brave"

    def __init__(self, api_key: str | None = None, *, timeout: float = 15.0) -> None:
        self.api_key = api_key or os.getenv("BRAVE_API_KEY")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        headers = {
            "X-Subscription-Token": self.api_key or "",
            "Accept": "application/json",
        }
        params: dict[str, str | int] = {"q": query, "count": max_results}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(_BRAVE_ENDPOINT, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()

        rows = data.get("web", {}).get("results", []) if isinstance(data, dict) else []
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("url", "")),
                snippet=str(r.get("description", "")),
            )
            for r in rows
        ][:max_results]
