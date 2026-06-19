"""Pluggable detectors. Importing this package registers the built-in detectors."""

from .base import (
    BaseDetector,
    JudgeInput,
    get_detector_class,
    list_detectors,
    parse_verdict,
    register_detector,
)
from .grounding import GroundingDetector
from .web_factcheck import WebFactCheckDetector

__all__ = [
    "BaseDetector",
    "JudgeInput",
    "GroundingDetector",
    "WebFactCheckDetector",
    "get_detector_class",
    "list_detectors",
    "parse_verdict",
    "register_detector",
]
