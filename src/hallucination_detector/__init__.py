"""LLM Hallucination Detector.

Detect and score hallucinations in an LLM answer via context-grounded
faithfulness and open-domain web fact-checking.

Example
-------
    from hallucination_detector import Detector, DetectorConfig

    detector = Detector(DetectorConfig(judge_model="anthropic/claude-sonnet-4-6"))
    result = detector.check(prompt="Who wrote Hamlet?", answer="Marlowe did.")
    print(result.summary())
"""

from .config import DetectorConfig
from .detector import Detector
from .models import (
    CheckResult,
    Claim,
    ClaimResult,
    ClaimType,
    DetectorVerdict,
    Evidence,
    Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "Detector",
    "DetectorConfig",
    "CheckResult",
    "ClaimResult",
    "Claim",
    "ClaimType",
    "DetectorVerdict",
    "Evidence",
    "Verdict",
    "__version__",
]
