"""Spec for claim extraction, including the single-claim fallback."""

from hallucination_detector.claims.extractor import ClaimExtractor
from hallucination_detector.llm.client import LLMError
from hallucination_detector.models import ClaimType


async def test_extracts_and_types_claims(fake_llm_factory):
    llm = fake_llm_factory(
        responses=[
            {
                "claims": [
                    {"text": "The sky is blue.", "type": "factual"},
                    {"text": "Blue is calming.", "type": "opinion"},
                ]
            }
        ]
    )
    extractor = ClaimExtractor(llm, model="m")
    claims, warnings = await extractor.extract(answer="The sky is blue. Blue is calming.")

    assert [c.id for c in claims] == ["c1", "c2"]
    assert claims[0].claim_type == ClaimType.FACTUAL
    assert claims[1].claim_type == ClaimType.OPINION
    assert warnings == []


async def test_parses_answers_question_flag(fake_llm_factory):
    llm = fake_llm_factory(
        responses=[
            {
                "claims": [
                    {"text": "Paris is the capital.", "type": "factual", "answers_question": True},
                    {"text": "France is in Europe.", "type": "factual", "answers_question": False},
                ]
            }
        ]
    )
    extractor = ClaimExtractor(llm, model="m")
    claims, _ = await extractor.extract(answer="...", prompt="What is the capital of France?")
    assert claims[0].answers_question is True
    assert claims[1].answers_question is False


async def test_answers_question_defaults_false_when_missing(fake_llm_factory):
    llm = fake_llm_factory(responses=[{"claims": [{"text": "X", "type": "factual"}]}])
    extractor = ClaimExtractor(llm, model="m")
    claims, _ = await extractor.extract(answer="X")
    assert claims[0].answers_question is False


async def test_unknown_type_maps_to_other(fake_llm_factory):
    llm = fake_llm_factory(responses=[{"claims": [{"text": "X", "type": "wibble"}]}])
    extractor = ClaimExtractor(llm, model="m")
    claims, _ = await extractor.extract(answer="X")
    assert claims[0].claim_type == ClaimType.OTHER


async def test_blank_claim_text_is_skipped(fake_llm_factory):
    llm = fake_llm_factory(
        responses=[
            {"claims": [{"text": "  ", "type": "factual"}, {"text": "Real.", "type": "factual"}]}
        ]
    )
    extractor = ClaimExtractor(llm, model="m")
    claims, _ = await extractor.extract(answer="Real.")
    assert [c.text for c in claims] == ["Real."]


async def test_truncates_to_max_claims_with_warning(fake_llm_factory):
    llm = fake_llm_factory(
        responses=[{"claims": [{"text": f"claim {i}", "type": "factual"} for i in range(10)]}]
    )
    extractor = ClaimExtractor(llm, model="m", max_claims=3)
    claims, warnings = await extractor.extract(answer="...")
    assert len(claims) == 3
    assert any("truncated" in w.lower() for w in warnings)


async def test_parse_failure_falls_back_to_single_claim(fake_llm_factory):
    def raiser(system, user):
        raise LLMError("bad json")

    llm = fake_llm_factory(handler=raiser)
    extractor = ClaimExtractor(llm, model="m")
    claims, warnings = await extractor.extract(answer="Whole answer text.")
    assert len(claims) == 1
    assert claims[0].text == "Whole answer text."
    assert claims[0].claim_type == ClaimType.FACTUAL
    assert warnings  # a warning was emitted


async def test_empty_claim_list_falls_back_to_single_claim(fake_llm_factory):
    llm = fake_llm_factory(responses=[{"claims": []}])
    extractor = ClaimExtractor(llm, model="m")
    claims, warnings = await extractor.extract(answer="Some answer.")
    assert len(claims) == 1
    assert claims[0].text == "Some answer."
    assert warnings
