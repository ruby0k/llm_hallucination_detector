"""Configuration for the detector.

``DetectorConfig`` is a pydantic-settings model: it reads ``HALLUDETECT_*`` env
vars (and an optional ``.env``) for defaults, while explicit constructor kwargs
always win. This gives the precedence chain *explicit args > env > defaults*.

Provider **secrets** (``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, ``TAVILY_API_KEY``,
...) are intentionally *not* held here — they are read directly by litellm and by
the search providers from their own standard env vars.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Sensible, current default. Any litellm model string works
# (e.g. "openai/gpt-4o", "ollama/llama3").
DEFAULT_JUDGE_MODEL = "anthropic/claude-sonnet-4-6"

SearchProviderName = Literal["ddg", "tavily", "brave", "auto"]
UnverifiablePolicy = Literal["neutral", "penalize", "exclude"]


class DetectorConfig(BaseSettings):
    """Tunable knobs for a :class:`~hallucination_detector.detector.Detector`."""

    model_config = SettingsConfigDict(
        env_prefix="HALLUDETECT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- models ---
    judge_model: str = DEFAULT_JUDGE_MODEL
    extractor_model: str | None = None  # falls back to judge_model

    # --- detectors ---
    enable_web: bool = True
    search_provider: SearchProviderName = "ddg"
    max_search_results: int = Field(default=8, ge=1, le=20)

    # --- source authority (web fact-check) ---
    # scale a web verdict's confidence by the credibility of its cited sources
    weight_by_source_authority: bool = True
    # prefer high/medium-authority sources for the cited evidence, dropping
    # low-authority ones when a more credible source is available
    prefer_high_authority_sources: bool = True
    # cap how many low-authority results are shown to the judge, so a flood of
    # blogs/forums can't crowd out the few authoritative sources
    max_low_authority_sources: int = Field(default=3, ge=0)
    # extend the built-in trusted-domain lists (bare host or URL; e.g. "ucar.edu")
    extra_high_authority_domains: list[str] = Field(default_factory=list)
    extra_medium_authority_domains: list[str] = Field(default_factory=list)

    # --- scoring ---
    unverifiable_policy: UnverifiablePolicy = "neutral"
    disagreement_penalty: float = Field(default=0.1, ge=0.0, le=1.0)
    unverifiable_penalty: float = Field(default=0.25, ge=0.0, le=0.5)
    risk_threshold: int = Field(default=50, ge=0, le=100)  # CLI exit-code threshold
    # weight given to claims that directly answer a QA prompt (vs. 1.0 for the rest)
    answer_claim_weight: float = Field(default=10.0, ge=1.0)

    # --- limits / robustness ---
    max_claims: int = Field(default=25, ge=1)
    max_concurrency_llm: int = Field(default=8, ge=1)
    max_concurrency_search: int = Field(default=4, ge=1)
    max_retries: int = Field(default=3, ge=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    request_timeout: float = Field(default=30.0, gt=0.0)

    @property
    def effective_extractor_model(self) -> str:
        return self.extractor_model or self.judge_model
