"""Open-domain web fact-check detector.

For each claim: query the search provider, hand the snippets to the judge as
untrusted evidence, and map the judgment to a verdict. Any failure (no results,
search error, unparseable judge) degrades to ``UNVERIFIABLE`` rather than crashing
the run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..llm.client import LLMClient, LLMError
from ..llm.prompts import web_judge_messages
from ..models import DetectorVerdict, Evidence, Verdict
from ..search.authority import (
    AuthorityTier,
    SourceClassifier,
    domain_of,
    tier_confidence_weight,
    tier_label,
)
from ..search.base import SearchResult
from .base import BaseDetector, JudgeInput, parse_verdict, register_detector

if TYPE_CHECKING:
    from ..config import DetectorConfig
    from ..search.base import SearchProvider

_ALLOWED = {Verdict.SUPPORTED, Verdict.REFUTED, Verdict.UNVERIFIABLE}
_MAX_FALLBACK_EVIDENCE = 3


def _unverifiable(reason: str) -> DetectorVerdict:
    return DetectorVerdict(
        detector=WebFactCheckDetector.name,
        verdict=Verdict.UNVERIFIABLE,
        confidence=0.0,
        rationale=reason,
    )


@register_detector
class WebFactCheckDetector(BaseDetector):
    name = "web_factcheck"

    def __init__(
        self,
        llm: LLMClient,
        search_provider: SearchProvider,
        *,
        model: str,
        max_results: int = 8,
        weight_by_source_authority: bool = True,
        prefer_high_authority: bool = True,
        max_low_authority_sources: int = 3,
        classifier: SourceClassifier | None = None,
    ) -> None:
        self.llm = llm
        self.search = search_provider
        self.model = model
        self.max_results = max_results
        self.weight_by_source_authority = weight_by_source_authority
        self.prefer_high_authority = prefer_high_authority
        self.max_low_authority_sources = max_low_authority_sources
        self.classifier = classifier or SourceClassifier()

    @classmethod
    def build(
        cls,
        *,
        config: DetectorConfig,
        llm: LLMClient,
        search_provider: SearchProvider | None = None,
    ) -> WebFactCheckDetector:
        if search_provider is None:
            raise ValueError("WebFactCheckDetector requires a search_provider")
        return cls(
            llm,
            search_provider,
            model=config.judge_model,
            max_results=config.max_search_results,
            weight_by_source_authority=config.weight_by_source_authority,
            prefer_high_authority=config.prefer_high_authority_sources,
            max_low_authority_sources=config.max_low_authority_sources,
            classifier=SourceClassifier(
                extra_high=config.extra_high_authority_domains,
                extra_medium=config.extra_medium_authority_domains,
            ),
        )

    def _select_for_judge(self, ranked: list[SearchResult]) -> list[SearchResult]:
        """Keep all high/medium sources, but cap low-authority ones so a flood of
        blogs/forums can't crowd authoritative sources out of the judge's view."""
        selected: list[SearchResult] = []
        low_count = 0
        for r in ranked:
            if self.classifier.classify(r.url) == AuthorityTier.LOW:
                if low_count >= self.max_low_authority_sources:
                    continue
                low_count += 1
            selected.append(r)
        return selected

    async def judge(self, inp: JudgeInput) -> DetectorVerdict | None:
        try:
            results = await self.search.search(inp.claim.text, max_results=self.max_results)
        except Exception as exc:  # network/provider failure -> degrade, don't crash
            return _unverifiable(f"search failed: {type(exc).__name__}")

        if not results:
            return _unverifiable("no search results found")

        tier = self.classifier.classify

        # Rank by source credibility (most authoritative first) and cap the number
        # of low-authority results so the judge sees the best evidence, not a pile
        # of blogs. The judge cites indices into this curated, ranked list.
        ranked = sorted(results, key=lambda r: tier(r.url), reverse=True)
        shown = self._select_for_judge(ranked)
        sources = [
            {
                "snippet": r.snippet,
                "domain": domain_of(r.url) or "unknown",
                "credibility": tier_label(tier(r.url)),
            }
            for r in shown
        ]
        system, user = web_judge_messages(claim=inp.claim.text, sources=sources)
        try:
            data = await self.llm.complete_json(system=system, user=user, model=self.model)
        except LLMError:
            return _unverifiable("web judge output was unparseable")

        verdict, confidence, rationale = parse_verdict(
            data, allowed=_ALLOWED, fallback=Verdict.UNVERIFIABLE
        )

        used = data.get("used_indices", []) if isinstance(data, dict) else []
        idxs = [i for i in used if isinstance(i, int) and 0 <= i < len(shown)]
        cited = [shown[i] for i in idxs] or shown[:_MAX_FALLBACK_EVIDENCE]

        # Prioritize the most authoritative cited sources; when a high/medium source
        # is available, drop the low-authority ones from the surfaced evidence.
        cited = sorted(cited, key=lambda r: tier(r.url), reverse=True)
        if self.prefer_high_authority and cited and tier(cited[0].url) > AuthorityTier.LOW:
            cited = [r for r in cited if tier(r.url) > AuthorityTier.LOW]

        # Scale confidence by the credibility of the cited sources: a claim only
        # "confirmed" by unknown blogs is trusted far less than one backed by a
        # high-authority source.
        if self.weight_by_source_authority and cited:
            confidence *= max(tier_confidence_weight(tier(r.url)) for r in cited)

        # Flag verdicts that rest only on low-authority evidence.
        if cited and all(tier(r.url) == AuthorityTier.LOW for r in cited):
            note = "verdict rests on low-authority sources only"
            rationale = f"{rationale}; {note}" if rationale else note

        evidence = [
            Evidence(
                source=r.url or "web",
                snippet=r.snippet,
                stance=verdict,
                authority=tier_label(tier(r.url)),
            )
            for r in cited
        ]
        return DetectorVerdict(
            detector=self.name,
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            rationale=rationale,
        )
