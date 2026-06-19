"""Core pydantic models for inputs, intermediate verdicts, and results.

These are the stable data contracts shared across the pipeline. Detectors emit
``DetectorVerdict``s, the aggregator merges them into ``ClaimResult``s, and the
public surface returns a single ``CheckResult``.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Verdict(str, Enum):
    """Stance of a piece of evidence (or a detector) toward a claim."""

    SUPPORTED = "supported"
    REFUTED = "refuted"
    NEUTRAL = "neutral"  # grounding: claim neither entailed nor contradicted by context
    UNVERIFIABLE = "unverifiable"  # web: no decisive evidence found


class ClaimType(str, Enum):
    """Category of an extracted claim. Only ``FACTUAL`` claims are scored."""

    FACTUAL = "factual"
    OPINION = "opinion"
    INSTRUCTION = "instruction"
    OTHER = "other"


class Claim(BaseModel):
    """A single atomic, decontextualized claim extracted from an answer."""

    id: str
    text: str
    claim_type: ClaimType = ClaimType.FACTUAL
    answers_question: bool = False  # directly answers the QA prompt -> weighted higher

    @property
    def is_factual(self) -> bool:
        return self.claim_type == ClaimType.FACTUAL


class Evidence(BaseModel):
    """A single piece of supporting/refuting evidence for a claim."""

    source: str  # "context" or a URL
    snippet: str
    stance: Verdict
    score: float | None = None  # optional relevance/similarity score from the source
    authority: str | None = None  # source credibility tier: "high" | "medium" | "low"


class DetectorVerdict(BaseModel):
    """One detector's judgment about one claim."""

    detector: str  # e.g. "grounding" | "web_factcheck"
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    rationale: str | None = None


class ClaimResult(BaseModel):
    """Merged, scored result for a single claim across all detectors."""

    claim_id: str
    claim: str
    claim_type: ClaimType
    support_score: float = Field(ge=0.0, le=1.0)
    merged_verdict: Verdict
    weight: float = Field(default=1.0, ge=0.0)  # contribution weight in the overall score
    detector_verdicts: list[DetectorVerdict] = Field(default_factory=list)


class CheckResult(BaseModel):
    """Top-level result returned by ``Detector.check()``."""

    model_config = ConfigDict(populate_by_name=True)

    confidence_pct: int = Field(ge=0, le=100)
    hallucination_pct: int = Field(ge=0, le=100)
    coverage: float = Field(ge=0.0, le=1.0)
    claims: list[ClaimResult] = Field(default_factory=list)
    detectors_used: list[str] = Field(default_factory=list)
    model: str = ""
    warnings: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"Confidence: {self.confidence_pct}% "
            f"(hallucination risk: {self.hallucination_pct}%) "
            f"across {len(self.claims)} claim(s), coverage {self.coverage:.0%}"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict (enums rendered as their string values)."""
        return self.model_dump(mode="json")
