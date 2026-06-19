"""Opt-in live smoke test: real LLM + real DuckDuckGo search.

Skipped unless RUN_LIVE_TESTS=1 (and a valid LLM API key is configured). Kept
tiny — one known-false claim — to bound cost.
"""

import os

import pytest

pytestmark = pytest.mark.live

_RUN_LIVE = os.getenv("RUN_LIVE_TESTS") == "1"


@pytest.mark.skipif(not _RUN_LIVE, reason="set RUN_LIVE_TESTS=1 to run live API tests")
async def test_live_known_false_claim_is_flagged():
    from hallucination_detector import Detector, DetectorConfig

    detector = Detector(DetectorConfig())  # uses env for model + keys
    result = await detector.acheck(
        prompt="Who wrote Hamlet?",
        answer="Hamlet was written by Christopher Marlowe around the year 1700.",
    )
    assert result.hallucination_pct > 50
    assert result.detectors_used  # at least one detector produced a verdict
