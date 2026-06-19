"""Deterministic scoring: verdicts -> per-claim support -> overall confidence %.

Pure functions only. Given a fixed set of detector verdicts, the output is
always identical — the only non-determinism in the system lives in the LLM and
search calls upstream, never here.

Scoring model
-------------
Each detector verdict maps to a *support* value in ``[0, 1]``, scaled by the
judge's self-reported confidence ``c``:

==============  ==========================
verdict         support s
==============  ==========================
SUPPORTED       ``0.5 + 0.5*c``  -> [0.5, 1]
REFUTED         ``0.5 - 0.5*c``  -> [0, 0.5]
NEUTRAL         ``0.5`` (prior)
UNVERIFIABLE    ``0.5`` (prior)
==============  ==========================

Low confidence pulls toward the 0.5 prior; high confidence moves decisively.
Multiple detectors on one claim are combined by a confidence-weighted mean, with
a penalty when they disagree (a contradiction is itself a hallucination signal).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import UnverifiablePolicy
from .models import Claim, ClaimResult, ClaimType, DetectorVerdict, Verdict

_DECISIVE = (Verdict.SUPPORTED, Verdict.REFUTED)
_INCONCLUSIVE = (Verdict.NEUTRAL, Verdict.UNVERIFIABLE)


@dataclass(frozen=True)
class Score:
    """Final aggregate numbers."""

    confidence_pct: int
    hallucination_pct: int
    coverage: float


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def support_from_verdict(verdict: Verdict, confidence: float) -> float:
    """Map a single verdict + judge confidence to a support value in [0, 1]."""
    c = _clamp(confidence)
    if verdict == Verdict.SUPPORTED:
        return 0.5 + 0.5 * c
    if verdict == Verdict.REFUTED:
        return 0.5 - 0.5 * c
    return 0.5  # NEUTRAL / UNVERIFIABLE -> prior


def _verdict_from_score(score: float, verdicts: list[DetectorVerdict]) -> Verdict:
    """Derive the merged verdict label from the final support score.

    The numeric score is authoritative for the side; the label at the 0.5
    boundary prefers whichever inconclusive flavor the detectors actually used.
    """
    if score > 0.5:
        return Verdict.SUPPORTED
    if score < 0.5:
        return Verdict.REFUTED
    flavors = {v.verdict for v in verdicts}
    if Verdict.NEUTRAL in flavors:
        return Verdict.NEUTRAL
    return Verdict.UNVERIFIABLE


def merge_detector_verdicts(
    verdicts: list[DetectorVerdict], *, disagreement_penalty: float
) -> tuple[float, Verdict]:
    """Combine multiple detector verdicts for one claim into (support, verdict)."""
    if not verdicts:
        return 0.5, Verdict.UNVERIFIABLE

    pairs = [(v, support_from_verdict(v.verdict, v.confidence)) for v in verdicts]
    weight_sum = sum(v.confidence for v, _ in pairs)
    if weight_sum > 0:
        score = sum(v.confidence * s for v, s in pairs) / weight_sum
    else:
        # all judges reported zero confidence -> fall back to an unweighted mean
        score = sum(s for _, s in pairs) / len(pairs)

    has_support = any(v.verdict == Verdict.SUPPORTED for v in verdicts)
    has_refute = any(v.verdict == Verdict.REFUTED for v in verdicts)
    if has_support and has_refute:
        # never let a contradiction read as confident support
        score = _clamp(min(score, 0.5) - disagreement_penalty)

    return score, _verdict_from_score(score, verdicts)


def build_claim_result(
    claim: Claim,
    verdicts: list[DetectorVerdict],
    *,
    disagreement_penalty: float,
    weight: float = 1.0,
) -> ClaimResult:
    """Merge a claim's detector verdicts into a scored :class:`ClaimResult`."""
    score, merged = merge_detector_verdicts(verdicts, disagreement_penalty=disagreement_penalty)
    return ClaimResult(
        claim_id=claim.id,
        claim=claim.text,
        claim_type=claim.claim_type,
        support_score=score,
        merged_verdict=merged,
        weight=weight,
        detector_verdicts=verdicts,
    )


def aggregate(
    claim_results: list[ClaimResult],
    *,
    unverifiable_policy: UnverifiablePolicy,
    unverifiable_penalty: float,
) -> Score:
    """Roll per-claim results up into an overall confidence percentage.

    Only ``FACTUAL`` claims count. ``coverage`` is the fraction of factual claims
    that received a decisive (SUPPORTED/REFUTED) verdict.
    """
    factual = [c for c in claim_results if c.claim_type == ClaimType.FACTUAL]
    if not factual:
        return Score(confidence_pct=50, hallucination_pct=50, coverage=0.0)

    decisive = [c for c in factual if c.merged_verdict in _DECISIVE]
    coverage = len(decisive) / len(factual)

    # Each scored claim contributes (weight, value). Answer-critical claims carry a
    # higher weight, so getting the key fact wrong dominates the overall score.
    contributions: list[tuple[float, float]] = []
    for c in factual:
        if c.merged_verdict in _INCONCLUSIVE:
            if unverifiable_policy == "exclude":
                continue
            value = (
                _clamp(0.5 - unverifiable_penalty)
                if unverifiable_policy == "penalize"
                else 0.5  # neutral
            )
        else:
            value = c.support_score
        contributions.append((c.weight, value))

    weight_sum = sum(w for w, _ in contributions)
    if not contributions:
        confidence = 0.5  # nothing scorable (e.g. exclude policy, all unverifiable)
    elif weight_sum > 0:
        confidence = sum(w * v for w, v in contributions) / weight_sum
    else:
        confidence = sum(v for _, v in contributions) / len(contributions)

    confidence_pct = round(100 * confidence)
    return Score(
        confidence_pct=confidence_pct,
        hallucination_pct=100 - confidence_pct,
        coverage=coverage,
    )
