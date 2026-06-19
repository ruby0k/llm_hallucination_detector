"""Search provider abstraction: protocol, result model, registry, and factory.

Swapping search backends is config-only. ``ddg`` is the zero-config default
(no API key); ``tavily``/``brave`` are higher quality but need keys. ``auto``
picks the best-configured provider, always falling back to ddg.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel


class SearchResult(BaseModel):
    """A single normalized search hit."""

    title: str = ""
    url: str = ""
    snippet: str = ""


class SearchProviderUnavailable(Exception):
    """Raised when a selected provider is missing its API key or dependency."""


class SearchProvider(ABC):
    """Base class for search backends."""

    name: ClassVar[str]

    @property
    @abstractmethod
    def available(self) -> bool:
        """Whether this provider is usable (keys present, deps importable)."""

    @abstractmethod
    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        """Return up to ``max_results`` hits for ``query``."""


_REGISTRY: dict[str, type[SearchProvider]] = {}

# Preference order for "auto": best quality first, ddg always works.
_AUTO_ORDER = ("tavily", "brave", "ddg")


def register_search_provider(cls: type[SearchProvider]) -> type[SearchProvider]:
    _REGISTRY[cls.name] = cls
    return cls


def list_search_providers() -> list[str]:
    return sorted(_REGISTRY)


def build_search_provider(name: str = "ddg") -> SearchProvider:
    """Instantiate a search provider by name (or auto-select the best available)."""
    if name == "auto":
        for cand in _AUTO_ORDER:
            cls = _REGISTRY.get(cand)
            if cls is None:
                continue
            provider = cls()
            if provider.available:
                return provider
        return _REGISTRY["ddg"]()  # guaranteed fallback

    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"unknown search provider {name!r}; choose from {list_search_providers()} or 'auto'"
        )
    provider = cls()
    if not provider.available:
        raise SearchProviderUnavailable(
            f"search provider {name!r} is not available (missing API key or dependency)"
        )
    return provider
