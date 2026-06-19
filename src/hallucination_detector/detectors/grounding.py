"""Context-grounded faithfulness detector.

When a source ``context`` is provided, judge whether each claim is entailed,
contradicted, or unaddressed by that source alone (an NLI-style check). Returns
``None`` when there is no context to ground against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..llm.client import LLMClient, LLMError
from ..llm.prompts import grounding_messages
from ..models import DetectorVerdict, Evidence, Verdict
from .base import BaseDetector, JudgeInput, parse_verdict, register_detector

if TYPE_CHECKING:
    from ..config import DetectorConfig
    from ..search.base import SearchProvider

_ALLOWED = {Verdict.SUPPORTED, Verdict.REFUTED, Verdict.NEUTRAL}


@register_detector
class GroundingDetector(BaseDetector):
    name = "grounding"

    def __init__(self, llm: LLMClient, *, model: str) -> None:
        self.llm = llm
        self.model = model

    @classmethod
    def build(
        cls,
        *,
        config: DetectorConfig,
        llm: LLMClient,
        search_provider: SearchProvider | None = None,
    ) -> GroundingDetector:
        return cls(llm, model=config.judge_model)

    async def judge(self, inp: JudgeInput) -> DetectorVerdict | None:
        if not inp.context:
            return None

        system, user = grounding_messages(claim=inp.claim.text, context=inp.context)
        try:
            data = await self.llm.complete_json(system=system, user=user, model=self.model)
        except LLMError:
            return DetectorVerdict(
                detector=self.name,
                verdict=Verdict.NEUTRAL,
                confidence=0.0,
                rationale="grounding judge output was unparseable",
            )

        verdict, confidence, rationale = parse_verdict(
            data, allowed=_ALLOWED, fallback=Verdict.NEUTRAL
        )
        spans = data.get("evidence", []) if isinstance(data, dict) else []
        evidence = [
            Evidence(source="context", snippet=str(s), stance=verdict)
            for s in (spans or [])
            if str(s).strip()
        ]
        return DetectorVerdict(
            detector=self.name,
            verdict=verdict,
            confidence=confidence,
            evidence=evidence,
            rationale=rationale,
        )
