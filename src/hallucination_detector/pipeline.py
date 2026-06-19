"""Async orchestration: extract claims -> fan out detectors -> aggregate.

Each (claim, detector) judgment runs concurrently, bounded by a semaphore so we
stay within provider rate limits. A detector that raises is treated as "no
verdict" for that claim rather than failing the whole run.
"""

from __future__ import annotations

import asyncio

from .aggregation import aggregate, build_claim_result
from .claims.extractor import ClaimExtractor
from .config import DetectorConfig
from .detectors.base import BaseDetector, JudgeInput
from .models import CheckResult, Claim, ClaimResult, ClaimType, DetectorVerdict


class Pipeline:
    """Wires an extractor + a set of detectors into a single run."""

    def __init__(
        self,
        *,
        config: DetectorConfig,
        extractor: ClaimExtractor,
        detectors: list[BaseDetector],
    ) -> None:
        self.config = config
        self.extractor = extractor
        self.detectors = detectors

    async def run(
        self, *, prompt: str | None, answer: str, context: str | None = None
    ) -> CheckResult:
        claims, warnings = await self.extractor.extract(answer=answer, prompt=prompt)
        semaphore = asyncio.Semaphore(self.config.max_concurrency_llm)

        async def judge_with_detector(
            detector: BaseDetector, inp: JudgeInput
        ) -> DetectorVerdict | None:
            async with semaphore:
                try:
                    return await detector.judge(inp)
                except Exception:  # last-resort safety net; a detector never kills the run
                    return None

        is_qa = bool(prompt and prompt.strip())

        async def judge_claim(claim: Claim) -> ClaimResult:
            inp = JudgeInput(claim=claim, answer=answer, prompt=prompt, context=context)
            verdicts = await asyncio.gather(
                *(judge_with_detector(d, inp) for d in self.detectors)
            )
            # answer-critical claims (in a QA prompt) dominate the score
            weight = (
                self.config.answer_claim_weight
                if (is_qa and claim.answers_question)
                else 1.0
            )
            return build_claim_result(
                claim,
                [v for v in verdicts if v is not None],
                disagreement_penalty=self.config.disagreement_penalty,
                weight=weight,
            )

        claim_results = list(await asyncio.gather(*(judge_claim(c) for c in claims)))

        score = aggregate(
            claim_results,
            unverifiable_policy=self.config.unverifiable_policy,
            unverifiable_penalty=self.config.unverifiable_penalty,
        )

        if not self.detectors:
            warnings.append("no detectors enabled; provide context or enable web search")
        if not any(c.claim_type == ClaimType.FACTUAL for c in claim_results):
            warnings.append("no factual claims found in the answer; returning a neutral score")

        detectors_used = sorted(
            {dv.detector for cr in claim_results for dv in cr.detector_verdicts}
        )
        return CheckResult(
            confidence_pct=score.confidence_pct,
            hallucination_pct=score.hallucination_pct,
            coverage=score.coverage,
            claims=claim_results,
            detectors_used=detectors_used,
            model=self.config.judge_model,
            warnings=warnings,
        )
