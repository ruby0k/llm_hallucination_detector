"""Detector interface + registry that makes detection methods pluggable.

A detector judges one claim and returns a :class:`DetectorVerdict` (or ``None`` if
it doesn't apply to that claim, e.g. grounding with no context). Adding a new
method later — self-consistency, logprob uncertainty — means subclassing
``BaseDetector`` and decorating it with ``@register_detector``; the pipeline and
aggregator need no changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ..models import Claim, DetectorVerdict, Verdict

if TYPE_CHECKING:
    from ..config import DetectorConfig
    from ..llm.client import LLMClient
    from ..search.base import SearchProvider


@dataclass(frozen=True)
class JudgeInput:
    """Everything a detector might need to judge a single claim."""

    claim: Claim
    answer: str = ""
    prompt: str | None = None
    context: str | None = None


class BaseDetector(ABC):
    """Base class for all detectors."""

    name: ClassVar[str]

    @classmethod
    def build(
        cls,
        *,
        config: DetectorConfig,
        llm: LLMClient,
        search_provider: SearchProvider | None = None,
    ) -> BaseDetector:
        """Construct a detector from shared dependencies. Override per detector."""
        raise NotImplementedError

    @abstractmethod
    async def judge(self, inp: JudgeInput) -> DetectorVerdict | None:
        """Judge one claim. Return ``None`` if this detector doesn't apply."""
        raise NotImplementedError


_REGISTRY: dict[str, type[BaseDetector]] = {}


def register_detector(cls: type[BaseDetector]) -> type[BaseDetector]:
    """Class decorator that registers a detector under its ``name``."""
    _REGISTRY[cls.name] = cls
    return cls


def get_detector_class(name: str) -> type[BaseDetector]:
    return _REGISTRY[name]


def list_detectors() -> list[str]:
    return sorted(_REGISTRY)


def parse_verdict(
    data: dict[str, Any],
    *,
    allowed: set[Verdict],
    fallback: Verdict,
) -> tuple[Verdict, float, str | None]:
    """Parse a judge JSON object into ``(verdict, confidence, rationale)``.

    An invalid/missing verdict collapses to ``fallback`` with zero confidence so a
    malformed judgment can't move the score.
    """
    rationale_raw = data.get("rationale")
    rationale = str(rationale_raw) if rationale_raw is not None else None

    raw = str(data.get("verdict", "")).strip().lower()
    try:
        verdict = Verdict(raw)
    except ValueError:
        return fallback, 0.0, rationale
    if verdict not in allowed:
        return fallback, 0.0, rationale

    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))
    return verdict, confidence, rationale
