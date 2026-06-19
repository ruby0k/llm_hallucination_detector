"""Spec for the pydantic result/IO models."""

import pytest
from pydantic import ValidationError

from hallucination_detector.models import (
    CheckResult,
    Claim,
    ClaimResult,
    ClaimType,
    DetectorVerdict,
    Evidence,
    Verdict,
)


def test_verdict_enum_values():
    assert Verdict.SUPPORTED == "supported"
    assert Verdict.REFUTED == "refuted"
    assert Verdict.NEUTRAL == "neutral"
    assert Verdict.UNVERIFIABLE == "unverifiable"


def test_claim_type_enum_values():
    assert set(ClaimType) == {
        ClaimType.FACTUAL,
        ClaimType.OPINION,
        ClaimType.INSTRUCTION,
        ClaimType.OTHER,
    }


def test_claim_construction():
    claim = Claim(id="c1", text="The sky is blue.", claim_type=ClaimType.FACTUAL)
    assert claim.id == "c1"
    assert claim.is_factual is True


def test_non_factual_claim_is_not_factual():
    claim = Claim(id="c2", text="Blue is the best color.", claim_type=ClaimType.OPINION)
    assert claim.is_factual is False


def test_detector_verdict_confidence_must_be_in_unit_interval():
    DetectorVerdict(detector="grounding", verdict=Verdict.SUPPORTED, confidence=1.0)
    with pytest.raises(ValidationError):
        DetectorVerdict(detector="grounding", verdict=Verdict.SUPPORTED, confidence=1.5)
    with pytest.raises(ValidationError):
        DetectorVerdict(detector="grounding", verdict=Verdict.SUPPORTED, confidence=-0.1)


def test_evidence_defaults():
    ev = Evidence(source="https://example.com", snippet="...", stance=Verdict.SUPPORTED)
    assert ev.score is None


def test_check_result_summary_and_to_dict():
    cr = CheckResult(
        confidence_pct=82,
        hallucination_pct=18,
        coverage=1.0,
        claims=[
            ClaimResult(
                claim_id="c1",
                claim="The sky is blue.",
                claim_type=ClaimType.FACTUAL,
                support_score=0.9,
                merged_verdict=Verdict.SUPPORTED,
                detector_verdicts=[
                    DetectorVerdict(
                        detector="web_factcheck",
                        verdict=Verdict.SUPPORTED,
                        confidence=0.8,
                    )
                ],
            )
        ],
        detectors_used=["web_factcheck"],
        model="anthropic/claude-sonnet-4-6",
    )
    summary = cr.summary()
    assert "82%" in summary
    assert "%" in summary
    d = cr.to_dict()
    assert d["confidence_pct"] == 82
    assert d["claims"][0]["merged_verdict"] == "supported"


def test_check_result_pct_bounds():
    with pytest.raises(ValidationError):
        CheckResult(
            confidence_pct=120,
            hallucination_pct=0,
            coverage=1.0,
            claims=[],
            detectors_used=[],
            model="m",
        )
