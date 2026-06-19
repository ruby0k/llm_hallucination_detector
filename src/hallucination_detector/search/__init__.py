"""Search providers. Importing this package registers the built-in providers."""

from .base import (
    SearchProvider,
    SearchProviderUnavailable,
    SearchResult,
    build_search_provider,
    list_search_providers,
    register_search_provider,
)
from .brave import BraveProvider
from .ddg import DDGProvider
from .tavily import TavilyProvider

__all__ = [
    "SearchProvider",
    "SearchProviderUnavailable",
    "SearchResult",
    "BraveProvider",
    "DDGProvider",
    "TavilyProvider",
    "build_search_provider",
    "list_search_providers",
    "register_search_provider",
]
