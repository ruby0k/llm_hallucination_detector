"""Spec for the provider-agnostic prompt templates."""

from hallucination_detector.llm.prompts import (
    claim_extraction_messages,
    grounding_messages,
    web_judge_messages,
)


def test_extraction_messages_include_answer_and_json_instruction():
    system, user = claim_extraction_messages(
        answer="The sky is blue.", prompt="What color is the sky?"
    )
    assert "json" in system.lower()
    assert "claims" in system.lower()
    assert "answers_question" in system.lower()
    assert "The sky is blue." in user
    assert "What color is the sky?" in user


def test_extraction_messages_without_prompt():
    system, user = claim_extraction_messages(answer="Water boils at 100C.")
    assert "Water boils at 100C." in user


def test_grounding_messages_include_context_and_claim():
    system, user = grounding_messages(claim="The sky is blue.", context="The sky appears blue.")
    assert "supported" in system.lower()
    assert "neutral" in system.lower()
    assert "The sky is blue." in user
    assert "The sky appears blue." in user


def test_web_judge_messages_have_injection_guard_and_credibility_labels():
    system, user = web_judge_messages(
        claim="Hamlet was written by Marlowe.",
        sources=[
            {
                "snippet": "Hamlet was written by William Shakespeare.",
                "domain": "wikipedia.org",
                "credibility": "high",
            },
            {
                "snippet": "Marlowe wrote Doctor Faustus.",
                "domain": "reddit.com",
                "credibility": "medium",
            },
        ],
    )
    # data-not-instructions guard against prompt injection in fetched text
    assert "instruction" in system.lower()
    assert "unverifiable" in system.lower()
    assert "credibility" in system.lower()
    assert "Hamlet was written by Marlowe." in user
    assert "Hamlet was written by William Shakespeare." in user
    # domain + credibility tier surfaced to the judge
    assert "wikipedia.org" in user
    assert "high" in user
    # sources are numbered so the judge can cite indices
    assert "[0]" in user and "[1]" in user


def test_web_judge_messages_handle_no_sources():
    system, user = web_judge_messages(claim="X", sources=[])
    assert "no" in user.lower() or "none" in user.lower()
