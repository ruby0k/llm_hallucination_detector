"""The public ``Detector`` facade — the main entry point of the library.

Constructs the LLM client, extractor, and detector set from a ``DetectorConfig``,
then runs the pipeline. ``check()`` is a synchronous convenience wrapper around the
async ``acheck()``; both share the same signature.

For testing or advanced use, an ``llm`` client and/or ``search_provider`` can be
injected, bypassing the litellm/network defaults entirely.
"""

from __future__ import annotations

import functools

import anyio

from .claims.extractor import ClaimExtractor
from .config import DetectorConfig
from .detectors import GroundingDetector, WebFactCheckDetector  # noqa: F401  (registers them)
from .detectors.base import get_detector_class
from .llm.client import LiteLLMClient, LLMClient
from .models import CheckResult
from .pipeline import Pipeline
from .search import SearchProvider, build_search_provider


class Detector:
    """Estimate hallucination risk for an LLM answer."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        llm: LLMClient | None = None,
        search_provider: SearchProvider | None = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self._llm = llm
        self._search = search_provider

    # -- public API --------------------------------------------------------

    def check(
        self,
        *,
        prompt: str,
        answer: str,
        context: str | None = None,
        detectors: list[str] | None = None,
    ) -> CheckResult:
        """Synchronous check. Safe to call from non-async code."""
        return anyio.run(
            functools.partial(
                self.acheck,
                prompt=prompt,
                answer=answer,
                context=context,
                detectors=detectors,
            )
        )

    async def acheck(
        self,
        *,
        prompt: str,
        answer: str,
        context: str | None = None,
        detectors: list[str] | None = None,
    ) -> CheckResult:
        """Async check. Use this when you already have an event loop."""
        names = self._resolve_detector_names(context=context, detectors=detectors)
        pipeline = self._build_pipeline(detector_names=names)
        return await pipeline.run(prompt=prompt, answer=answer, context=context)

    # -- internals ---------------------------------------------------------

    def _resolve_detector_names(
        self, *, context: str | None, detectors: list[str] | None
    ) -> list[str]:
        if detectors is not None:
            return list(detectors)
        names: list[str] = []
        if context:
            names.append("grounding")
        if self.config.enable_web:
            names.append("web_factcheck")
        return names

    def _make_llm(self) -> LLMClient:
        if self._llm is not None:
            return self._llm
        c = self.config
        return LiteLLMClient(
            model=c.judge_model,
            temperature=c.temperature,
            timeout=c.request_timeout,
            max_retries=c.max_retries,
        )

    def _build_pipeline(self, *, detector_names: list[str]) -> Pipeline:
        c = self.config
        llm = self._make_llm()
        extractor = ClaimExtractor(
            llm, model=c.effective_extractor_model, max_claims=c.max_claims
        )

        detectors = []
        search: SearchProvider | None = None
        for name in detector_names:
            try:
                cls = get_detector_class(name)
            except KeyError as exc:
                raise ValueError(f"unknown detector {name!r}") from exc
            if name == "web_factcheck" and search is None:
                search = self._search or build_search_provider(c.search_provider)
            detectors.append(cls.build(config=c, llm=llm, search_provider=search))

        return Pipeline(config=c, extractor=extractor, detectors=detectors)
