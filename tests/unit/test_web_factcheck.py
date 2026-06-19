"""Spec for the web fact-check detector."""

import pytest

from hallucination_detector.config import DetectorConfig
from hallucination_detector.detectors.base import JudgeInput
from hallucination_detector.detectors.web_factcheck import WebFactCheckDetector
from hallucination_detector.llm.client import LLMError
from hallucination_detector.models import Claim, ClaimType, Verdict


def make_input(text="Hamlet was written by Marlowe."):
    return JudgeInput(
        claim=Claim(id="c1", text=text, claim_type=ClaimType.FACTUAL),
        answer=text,
    )


def test_build_requires_search_provider(fake_llm_factory):
    cfg = DetectorConfig()
    try:
        WebFactCheckDetector.build(config=cfg, llm=fake_llm_factory(), search_provider=None)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


async def test_refuted_with_cited_evidence(
    fake_llm_factory, fake_search_factory, make_search_result
):
    search = fake_search_factory(
        results=[
            make_search_result(url="https://a.com", snippet="Shakespeare wrote Hamlet."),
            make_search_result(url="https://b.com", snippet="Marlowe wrote Doctor Faustus."),
        ]
    )
    llm = fake_llm_factory(
        responses=[{"verdict": "refuted", "confidence": 0.9, "used_indices": [0]}]
    )
    # authority weighting off here to assert the raw judge confidence
    det = WebFactCheckDetector(
        llm, search, model="m", max_results=5, weight_by_source_authority=False
    )
    v = await det.judge(make_input())
    assert v.verdict == Verdict.REFUTED
    assert v.confidence == 0.9
    assert [e.source for e in v.evidence] == ["https://a.com"]
    assert search.queries == ["Hamlet was written by Marlowe."]


async def test_no_results_is_unverifiable_without_llm_call(fake_llm_factory, fake_search_factory):
    search = fake_search_factory(results=[])
    llm = fake_llm_factory()  # no responses configured; must not be called
    det = WebFactCheckDetector(llm, search, model="m")
    v = await det.judge(make_input())
    assert v.verdict == Verdict.UNVERIFIABLE
    assert v.confidence == 0.0
    assert llm.calls == []


async def test_search_failure_is_unverifiable(fake_llm_factory, fake_search_factory):
    search = fake_search_factory(raises=RuntimeError("boom"))
    det = WebFactCheckDetector(fake_llm_factory(), search, model="m")
    v = await det.judge(make_input())
    assert v.verdict == Verdict.UNVERIFIABLE


async def test_llm_parse_failure_is_unverifiable(
    fake_search_factory, fake_llm_factory, make_search_result
):
    search = fake_search_factory(results=[make_search_result()])

    def raiser(system, user):
        raise LLMError("bad")

    det = WebFactCheckDetector(fake_llm_factory(handler=raiser), search, model="m")
    v = await det.judge(make_input())
    assert v.verdict == Verdict.UNVERIFIABLE


async def test_empty_used_indices_falls_back_to_top_results(
    fake_llm_factory, fake_search_factory, make_search_result
):
    search = fake_search_factory(
        results=[make_search_result(url=f"https://{i}.com") for i in range(5)]
    )
    llm = fake_llm_factory(responses=[{"verdict": "supported", "confidence": 0.7}])
    det = WebFactCheckDetector(llm, search, model="m", weight_by_source_authority=False)
    v = await det.judge(make_input())
    assert v.verdict == Verdict.SUPPORTED
    assert 1 <= len(v.evidence) <= 3  # falls back to top-N


# --- source authority -----------------------------------------------------

async def test_high_authority_source_keeps_confidence(
    fake_llm_factory, fake_search_factory, make_search_result
):
    search = fake_search_factory(
        results=[make_search_result(url="https://en.wikipedia.org/wiki/Hamlet", snippet="...")]
    )
    llm = fake_llm_factory(
        responses=[{"verdict": "refuted", "confidence": 0.8, "used_indices": [0]}]
    )
    det = WebFactCheckDetector(llm, search, model="m")  # weighting on (default)
    v = await det.judge(make_input())
    assert v.confidence == pytest.approx(0.8)  # HIGH tier factor = 1.0
    assert v.evidence[0].authority == "high"


async def test_low_authority_source_dampens_confidence(
    fake_llm_factory, fake_search_factory, make_search_result
):
    search = fake_search_factory(
        results=[make_search_result(url="https://random-blog-77.com/post", snippet="...")]
    )
    llm = fake_llm_factory(
        responses=[{"verdict": "supported", "confidence": 0.8, "used_indices": [0]}]
    )
    det = WebFactCheckDetector(llm, search, model="m")
    v = await det.judge(make_input())
    assert v.confidence == pytest.approx(0.32)  # 0.8 * 0.4 (LOW tier)
    assert v.evidence[0].authority == "low"


async def test_results_ranked_by_authority(
    fake_llm_factory, fake_search_factory, make_search_result
):
    # low-authority source listed first, high-authority second
    search = fake_search_factory(
        results=[
            make_search_result(url="https://random-blog.com/p", snippet="blog says"),
            make_search_result(url="https://en.wikipedia.org/wiki/X", snippet="wikipedia says"),
        ]
    )
    # judge cites index 0 -> after ranking that is the high-authority source
    llm = fake_llm_factory(
        responses=[{"verdict": "supported", "confidence": 0.9, "used_indices": [0]}]
    )
    det = WebFactCheckDetector(llm, search, model="m")
    v = await det.judge(make_input())
    assert "wikipedia.org" in v.evidence[0].source
    assert v.evidence[0].authority == "high"


async def test_low_authority_dropped_when_high_also_cited(
    fake_llm_factory, fake_search_factory, make_search_result
):
    # judge cites BOTH a high-authority and a low-authority source
    search = fake_search_factory(
        results=[
            make_search_result(url="https://en.wikipedia.org/wiki/X", snippet="wiki"),
            make_search_result(url="https://random-blog.com/p", snippet="blog"),
        ]
    )
    llm = fake_llm_factory(
        responses=[{"verdict": "supported", "confidence": 0.8, "used_indices": [0, 1]}]
    )
    det = WebFactCheckDetector(llm, search, model="m")
    v = await det.judge(make_input())
    # the low-authority blog is dropped from the surfaced evidence
    assert [e.authority for e in v.evidence] == ["high"]
    assert all("random-blog" not in e.source for e in v.evidence)
    assert v.confidence == pytest.approx(0.8)  # high tier -> factor 1.0


async def test_caps_low_authority_sources_shown_to_judge(
    fake_llm_factory, fake_search_factory, make_search_result
):
    # 1 high + 6 low; with max_low=3 the judge should see high + 3 low = 4 sources
    results = [make_search_result(url="https://en.wikipedia.org/wiki/X", snippet="wiki")]
    results += [make_search_result(url=f"https://blog{i}.com/p", snippet=f"b{i}") for i in range(6)]
    search = fake_search_factory(results=results)
    llm = fake_llm_factory(
        responses=[{"verdict": "supported", "confidence": 0.7, "used_indices": [0]}]
    )
    det = WebFactCheckDetector(llm, search, model="m", max_low_authority_sources=3)
    await det.judge(make_input())
    judge_prompt = llm.calls[-1]["user"]
    assert "[3]" in judge_prompt  # 4 sources -> indices 0..3
    assert "[4]" not in judge_prompt
    assert "wikipedia.org" in judge_prompt  # the authoritative source survived the cap


async def test_low_authority_only_adds_warning_note(
    fake_llm_factory, fake_search_factory, make_search_result
):
    search = fake_search_factory(
        results=[make_search_result(url="https://random-blog.com/p", snippet="blog")]
    )
    llm = fake_llm_factory(
        responses=[{"verdict": "supported", "confidence": 0.8, "used_indices": [0]}]
    )
    det = WebFactCheckDetector(llm, search, model="m")
    v = await det.judge(make_input())
    assert "low-authority" in (v.rationale or "")


async def test_build_uses_configured_extra_high_domains(fake_llm_factory, fake_search_factory):
    from hallucination_detector.config import DetectorConfig

    cfg = DetectorConfig(extra_high_authority_domains=["mytrusted.example"])
    det = WebFactCheckDetector.build(
        config=cfg, llm=fake_llm_factory(), search_provider=fake_search_factory()
    )
    from hallucination_detector.search.authority import AuthorityTier

    assert det.classifier.classify("https://mytrusted.example/x") == AuthorityTier.HIGH
