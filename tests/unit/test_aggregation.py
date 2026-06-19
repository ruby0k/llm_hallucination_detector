"""Spec for the deterministic scoring math.

This is the core IP of the tool, so the spec is exhaustive. No LLM/search here —
pure functions over verdicts.
"""

import pytest

from hallucination_detector.aggregation import (
    aggregate,
    build_claim_result,
    merge_detector_verdicts,
    support_from_verdict,
)
from hallucination_detector.models import (
    Claim,
    ClaimResult,
    ClaimType,
    DetectorVerdict,
    Verdict,
)


def dv(verdict: Verdict, confidence: float, detector: str = "web_factcheck") -> DetectorVerdict:
    return DetectorVerdict(detector=detector, verdict=verdict, confidence=confidence)


def claim_result(
    verdict: Verdict, score: float, claim_type=ClaimType.FACTUAL, weight: float = 1.0
) -> ClaimResult:
    return ClaimResult(
        claim_id="x",
        claim="x",
        claim_type=claim_type,
        support_score=score,
        merged_verdict=verdict,
        weight=weight,
        detector_verdicts=[],
    )


# --- support_from_verdict -------------------------------------------------

@pytest.mark.parametrize(
    "verdict,confidence,expected",
    [
        (Verdict.SUPPORTED, 1.0, 1.0),
        (Verdict.SUPPORTED, 0.0, 0.5),
        (Verdict.SUPPORTED, 0.5, 0.75),
        (Verdict.REFUTED, 1.0, 0.0),
        (Verdict.REFUTED, 0.0, 0.5),
        (Verdict.REFUTED, 0.5, 0.25),
        (Verdict.NEUTRAL, 0.9, 0.5),
        (Verdict.UNVERIFIABLE, 0.9, 0.5),
    ],
)
def test_support_from_verdict(verdict, confidence, expected):
    assert support_from_verdict(verdict, confidence) == pytest.approx(expected)


# --- merge_detector_verdicts ----------------------------------------------

def test_merge_single_supported():
    score, verdict = merge_detector_verdicts([dv(Verdict.SUPPORTED, 0.8)], disagreement_penalty=0.1)
    assert score == pytest.approx(0.9)
    assert verdict == Verdict.SUPPORTED


def test_merge_single_refuted():
    score, verdict = merge_detector_verdicts([dv(Verdict.REFUTED, 0.9)], disagreement_penalty=0.1)
    assert score == pytest.approx(0.05)
    assert verdict == Verdict.REFUTED


def test_merge_single_unverifiable_stays_neutral():
    score, verdict = merge_detector_verdicts(
        [dv(Verdict.UNVERIFIABLE, 0.0)], disagreement_penalty=0.1
    )
    assert score == pytest.approx(0.5)
    assert verdict == Verdict.UNVERIFIABLE


def test_merge_empty_is_unverifiable():
    score, verdict = merge_detector_verdicts([], disagreement_penalty=0.1)
    assert score == pytest.approx(0.5)
    assert verdict == Verdict.UNVERIFIABLE


def test_merge_two_agreeing_is_confidence_weighted_mean():
    # SUP c=0.8 -> s=0.9 ; SUP c=0.4 -> s=0.7 ; weighted = (0.8*0.9+0.4*0.7)/1.2
    score, verdict = merge_detector_verdicts(
        [dv(Verdict.SUPPORTED, 0.8), dv(Verdict.SUPPORTED, 0.4)], disagreement_penalty=0.1
    )
    assert score == pytest.approx((0.72 + 0.28) / 1.2)
    assert verdict == Verdict.SUPPORTED


def test_merge_disagreement_is_penalized_and_refuted():
    # SUP c=0.8 -> 0.9 ; REF c=0.6 -> 0.2 ; weighted = 0.84/1.4 = 0.6
    # disagreement => min(0.6, 0.5) - 0.1 = 0.4 => REFUTED
    score, verdict = merge_detector_verdicts(
        [dv(Verdict.SUPPORTED, 0.8, "grounding"), dv(Verdict.REFUTED, 0.6, "web_factcheck")],
        disagreement_penalty=0.1,
    )
    assert score == pytest.approx(0.4)
    assert verdict == Verdict.REFUTED


def test_merge_zero_confidence_falls_back_to_plain_mean():
    # both zero confidence -> s=0.5 each -> plain mean 0.5
    score, _ = merge_detector_verdicts(
        [dv(Verdict.SUPPORTED, 0.0), dv(Verdict.REFUTED, 0.0)], disagreement_penalty=0.1
    )
    # disagreement penalty still applies: min(0.5,0.5)-0.1 = 0.4
    assert score == pytest.approx(0.4)


def test_build_claim_result_populates_fields():
    claim = Claim(id="c1", text="The sky is blue.", claim_type=ClaimType.FACTUAL)
    cr = build_claim_result(claim, [dv(Verdict.SUPPORTED, 0.8)], disagreement_penalty=0.1)
    assert cr.claim_id == "c1"
    assert cr.support_score == pytest.approx(0.9)
    assert cr.merged_verdict == Verdict.SUPPORTED
    assert len(cr.detector_verdicts) == 1


# --- aggregate ------------------------------------------------------------

def test_aggregate_neutral_policy():
    results = [
        claim_result(Verdict.SUPPORTED, 0.9),
        claim_result(Verdict.UNVERIFIABLE, 0.5),
    ]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    assert score.confidence_pct == 70  # (0.9 + 0.5) / 2
    assert score.hallucination_pct == 30
    assert score.coverage == pytest.approx(0.5)


def test_aggregate_penalize_policy():
    results = [
        claim_result(Verdict.SUPPORTED, 0.9),
        claim_result(Verdict.UNVERIFIABLE, 0.5),
    ]
    score = aggregate(results, unverifiable_policy="penalize", unverifiable_penalty=0.2)
    # unverifiable contributes 0.5 - 0.2 = 0.3 ; (0.9 + 0.3)/2 = 0.6
    assert score.confidence_pct == 60
    assert score.coverage == pytest.approx(0.5)


def test_aggregate_exclude_policy():
    results = [
        claim_result(Verdict.SUPPORTED, 0.9),
        claim_result(Verdict.UNVERIFIABLE, 0.5),
    ]
    score = aggregate(results, unverifiable_policy="exclude", unverifiable_penalty=0.2)
    # only the supported claim scores -> 0.9
    assert score.confidence_pct == 90
    assert score.coverage == pytest.approx(0.5)  # coverage still over all factual claims


def test_aggregate_ignores_non_factual_claims():
    results = [
        claim_result(Verdict.SUPPORTED, 0.9),
        claim_result(Verdict.UNVERIFIABLE, 0.5),
        claim_result(Verdict.REFUTED, 0.0, claim_type=ClaimType.OPINION),  # excluded entirely
    ]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    assert score.confidence_pct == 70
    assert score.coverage == pytest.approx(0.5)


def test_aggregate_zero_factual_claims_is_neutral():
    results = [claim_result(Verdict.SUPPORTED, 0.9, claim_type=ClaimType.OPINION)]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    assert score.confidence_pct == 50
    assert score.hallucination_pct == 50
    assert score.coverage == pytest.approx(0.0)


def test_aggregate_exclude_all_unverifiable_is_neutral():
    results = [claim_result(Verdict.UNVERIFIABLE, 0.5)]
    score = aggregate(results, unverifiable_policy="exclude", unverifiable_penalty=0.2)
    assert score.confidence_pct == 50  # nothing left to score
    assert score.coverage == pytest.approx(0.0)


def test_aggregate_all_refuted_is_low_confidence():
    results = [claim_result(Verdict.REFUTED, 0.05), claim_result(Verdict.REFUTED, 0.0)]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    assert score.confidence_pct < 10
    assert score.coverage == pytest.approx(1.0)


# --- answer-critical weighting --------------------------------------------

def test_weighted_answer_critical_claim_dominates():
    # the answer-critical claim is refuted (weight 10); a side claim is supported (weight 1)
    results = [
        claim_result(Verdict.REFUTED, 0.05, weight=10.0),
        claim_result(Verdict.SUPPORTED, 0.9, weight=1.0),
    ]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    # weighted: (10*0.05 + 1*0.9) / 11 = 1.4/11 ~= 0.127 -> 13%
    assert score.confidence_pct == 13


def test_uniform_weights_match_plain_mean():
    results = [
        claim_result(Verdict.REFUTED, 0.05, weight=1.0),
        claim_result(Verdict.SUPPORTED, 0.9, weight=1.0),
    ]
    score = aggregate(results, unverifiable_policy="neutral", unverifiable_penalty=0.2)
    # plain mean (0.05 + 0.9)/2 = 0.475 -> 48% (47.5 rounds to even 48)
    assert score.confidence_pct == 48


def test_build_claim_result_sets_weight():
    from hallucination_detector.aggregation import build_claim_result
    from hallucination_detector.models import Claim

    claim = Claim(id="c1", text="x", claim_type=ClaimType.FACTUAL, answers_question=True)
    cr = build_claim_result(
        claim, [dv(Verdict.REFUTED, 0.9)], disagreement_penalty=0.1, weight=10.0
    )
    assert cr.weight == 10.0
