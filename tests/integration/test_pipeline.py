"""End-to-end pipeline + Detector facade tests, fully offline via injected fakes.

A single routing handler plays all three LLM roles (extraction, grounding judge,
web judge) by inspecting the system prompt, so one FakeLLMClient drives a full run.
"""

from hallucination_detector import CheckResult, Detector, DetectorConfig
from hallucination_detector.models import Verdict


def routing_handler(claims, grounding=None, web=None):
    """Build a handler that returns canned JSON depending on the prompt role."""

    def handler(system: str, user: str) -> dict:
        s = system.lower()
        if "decompose the answer" in s:
            return {"claims": claims}
        if "natural-language-inference" in s:
            return grounding or {"verdict": "neutral", "confidence": 0.0}
        if "fact-checking judge" in s:
            return web or {"verdict": "unverifiable", "confidence": 0.0}
        raise AssertionError(f"unexpected system prompt: {system[:60]!r}")

    return handler


async def test_web_only_refuted_answer_scores_low(
    fake_llm_factory, fake_search_factory, make_search_result
):
    handler = routing_handler(
        claims=[{"text": "Hamlet was written by Marlowe.", "type": "factual"}],
        web={"verdict": "refuted", "confidence": 0.9, "used_indices": [0]},
    )
    llm = fake_llm_factory(handler=handler)
    search = fake_search_factory(
        results=[
            make_search_result(
                url="https://en.wikipedia.org/wiki/Hamlet", snippet="Shakespeare wrote Hamlet."
            )
        ]
    )

    detector = Detector(DetectorConfig(enable_web=True), llm=llm, search_provider=search)
    result = await detector.acheck(prompt="Who wrote Hamlet?", answer="Marlowe wrote Hamlet.")

    assert isinstance(result, CheckResult)
    assert result.confidence_pct < 20
    assert result.hallucination_pct > 80
    assert result.detectors_used == ["web_factcheck"]
    assert result.claims[0].merged_verdict == Verdict.REFUTED
    assert result.coverage == 1.0


async def test_grounding_only_supported_answer_scores_high(fake_llm_factory):
    handler = routing_handler(
        claims=[
            {"text": "The capital of France is Paris.", "type": "factual"},
            {"text": "Paris is lovely.", "type": "opinion"},
        ],
        grounding={"verdict": "supported", "confidence": 0.9, "evidence": ["Paris is the capital"]},
    )
    llm = fake_llm_factory(handler=handler)

    # web disabled, context provided -> grounding only
    detector = Detector(DetectorConfig(enable_web=False), llm=llm)
    result = await detector.acheck(
        prompt="What is the capital of France?",
        answer="The capital of France is Paris. Paris is lovely.",
        context="Paris is the capital of France.",
    )

    assert result.detectors_used == ["grounding"]
    assert result.confidence_pct > 80
    # the opinion claim is excluded from scoring but still present in the breakdown
    assert len(result.claims) == 2
    assert result.coverage == 1.0  # the single factual claim was decisively judged


def test_sync_check_wrapper(fake_llm_factory, fake_search_factory, make_search_result):
    handler = routing_handler(
        claims=[{"text": "Water boils at 100C at sea level.", "type": "factual"}],
        web={"verdict": "supported", "confidence": 0.8, "used_indices": [0]},
    )
    llm = fake_llm_factory(handler=handler)
    search = fake_search_factory(
        results=[
            make_search_result(
                url="https://en.wikipedia.org/wiki/Boiling_point", snippet="Water boils at 100C."
            )
        ]
    )

    detector = Detector(DetectorConfig(enable_web=True), llm=llm, search_provider=search)
    result = detector.check(prompt="At what temp does water boil?", answer="100C at sea level.")

    assert result.confidence_pct > 60
    assert result.claims[0].merged_verdict == Verdict.SUPPORTED


async def test_unknown_detector_name_raises(fake_llm_factory):
    detector = Detector(llm=fake_llm_factory())
    try:
        await detector.acheck(prompt="q", answer="a", detectors=["does_not_exist"])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


async def test_no_detectors_emits_warning(fake_llm_factory):
    handler = routing_handler(claims=[{"text": "X.", "type": "factual"}])
    detector = Detector(DetectorConfig(enable_web=False), llm=fake_llm_factory(handler=handler))
    # no context + web disabled -> no detectors
    result = await detector.acheck(prompt="q", answer="X.")
    assert result.confidence_pct == 50
    assert any("no detectors" in w.lower() for w in result.warnings)
