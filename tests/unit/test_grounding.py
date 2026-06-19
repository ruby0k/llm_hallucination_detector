"""Spec for the grounding (context-faithfulness) detector + registry."""

from hallucination_detector.config import DetectorConfig
from hallucination_detector.detectors import (
    GroundingDetector,
    get_detector_class,
    list_detectors,
)
from hallucination_detector.detectors.base import JudgeInput
from hallucination_detector.llm.client import LLMError
from hallucination_detector.models import Claim, ClaimType, Verdict


def make_input(context=None):
    return JudgeInput(
        claim=Claim(id="c1", text="The sky is blue.", claim_type=ClaimType.FACTUAL),
        answer="The sky is blue.",
        prompt="What color is the sky?",
        context=context,
    )


def test_registry_contains_grounding():
    assert "grounding" in list_detectors()
    assert get_detector_class("grounding") is GroundingDetector


def test_build_from_config(fake_llm_factory):
    cfg = DetectorConfig(judge_model="openai/gpt-4o")
    det = GroundingDetector.build(config=cfg, llm=fake_llm_factory())
    assert det.model == "openai/gpt-4o"


async def test_returns_none_without_context(fake_llm_factory):
    det = GroundingDetector(fake_llm_factory(), model="m")
    assert await det.judge(make_input(context=None)) is None


async def test_supported_verdict_with_evidence(fake_llm_factory):
    llm = fake_llm_factory(
        responses=[
            {
                "verdict": "supported",
                "confidence": 0.9,
                "rationale": "stated directly",
                "evidence": ["the sky is blue"],
            }
        ]
    )
    det = GroundingDetector(llm, model="m")
    v = await det.judge(make_input(context="The text says the sky is blue."))
    assert v is not None
    assert v.verdict == Verdict.SUPPORTED
    assert v.confidence == 0.9
    assert v.evidence[0].source == "context"
    assert v.evidence[0].snippet == "the sky is blue"


async def test_refuted_verdict(fake_llm_factory):
    llm = fake_llm_factory(responses=[{"verdict": "refuted", "confidence": 0.8}])
    det = GroundingDetector(llm, model="m")
    v = await det.judge(make_input(context="The sky is green."))
    assert v.verdict == Verdict.REFUTED


async def test_parse_failure_yields_neutral_zero_confidence(fake_llm_factory):
    def raiser(system, user):
        raise LLMError("bad")

    det = GroundingDetector(fake_llm_factory(handler=raiser), model="m")
    v = await det.judge(make_input(context="something"))
    assert v.verdict == Verdict.NEUTRAL
    assert v.confidence == 0.0


async def test_invalid_verdict_collapses_to_neutral(fake_llm_factory):
    llm = fake_llm_factory(responses=[{"verdict": "definitely-true", "confidence": 0.99}])
    det = GroundingDetector(llm, model="m")
    v = await det.judge(make_input(context="ctx"))
    assert v.verdict == Verdict.NEUTRAL
    assert v.confidence == 0.0  # malformed verdict can't move the score
