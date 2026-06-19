"""Spec for the search provider abstraction, factory, and concrete providers."""

import httpx
import pytest
import respx

import hallucination_detector.search.ddg as ddg_mod
from hallucination_detector.search import (
    BraveProvider,
    DDGProvider,
    SearchProviderUnavailable,
    build_search_provider,
    list_search_providers,
)


def test_registry_lists_builtin_providers():
    names = list_search_providers()
    assert {"ddg", "tavily", "brave"} <= set(names)


def test_build_ddg_default():
    provider = build_search_provider("ddg")
    assert isinstance(provider, DDGProvider)
    assert provider.available is True


def test_build_unknown_raises():
    with pytest.raises(ValueError):
        build_search_provider("nope")


def test_build_keyed_provider_without_key_raises(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(SearchProviderUnavailable):
        build_search_provider("tavily")


def test_auto_falls_back_to_ddg_without_keys(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    provider = build_search_provider("auto")
    assert isinstance(provider, DDGProvider)


async def test_ddg_search_maps_rows(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results):
            assert query == "who wrote hamlet"
            return [
                {"title": "Hamlet", "href": "https://x.com", "body": "By Shakespeare."},
                {"title": "T2", "href": "https://y.com", "body": "More."},
            ]

    monkeypatch.setattr(ddg_mod, "DDGS", FakeDDGS)
    results = await DDGProvider().search("who wrote hamlet", max_results=5)
    assert len(results) == 2
    assert results[0].url == "https://x.com"
    assert results[0].snippet == "By Shakespeare."


@respx.mock
async def test_brave_search_maps_rows():
    respx.get("https://api.search.brave.com/res/v1/web/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {"title": "A", "url": "https://a.com", "description": "desc a"},
                        {"title": "B", "url": "https://b.com", "description": "desc b"},
                    ]
                }
            },
        )
    )
    results = await BraveProvider(api_key="key").search("q", max_results=5)
    assert [r.url for r in results] == ["https://a.com", "https://b.com"]
    assert results[0].snippet == "desc a"


async def test_tavily_search_maps_rows(monkeypatch):
    class FakeAsyncTavily:
        def __init__(self, api_key):
            self.api_key = api_key

        async def search(self, query, max_results):
            return {
                "results": [
                    {"title": "A", "url": "https://a.com", "content": "content a"},
                ]
            }

    monkeypatch.setattr("tavily.AsyncTavilyClient", FakeAsyncTavily)
    from hallucination_detector.search import TavilyProvider

    results = await TavilyProvider(api_key="key").search("q", max_results=5)
    assert results[0].url == "https://a.com"
    assert results[0].snippet == "content a"
