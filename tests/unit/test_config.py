"""Spec for DetectorConfig (env-aware settings)."""

from hallucination_detector.config import DetectorConfig


def test_defaults():
    cfg = DetectorConfig()
    assert cfg.judge_model
    assert cfg.enable_web is True
    assert cfg.search_provider == "ddg"
    assert cfg.unverifiable_policy == "neutral"
    assert 0.0 <= cfg.disagreement_penalty <= 1.0
    assert cfg.temperature == 0.0


def test_extractor_model_defaults_to_judge_model():
    cfg = DetectorConfig(judge_model="openai/gpt-4o")
    assert cfg.effective_extractor_model == "openai/gpt-4o"


def test_extractor_model_override():
    cfg = DetectorConfig(judge_model="openai/gpt-4o", extractor_model="openai/gpt-4o-mini")
    assert cfg.effective_extractor_model == "openai/gpt-4o-mini"


def test_env_override(monkeypatch):
    monkeypatch.setenv("HALLUDETECT_JUDGE_MODEL", "anthropic/claude-haiku-4-5")
    monkeypatch.setenv("HALLUDETECT_SEARCH_PROVIDER", "tavily")
    monkeypatch.setenv("HALLUDETECT_ENABLE_WEB", "false")
    cfg = DetectorConfig()
    assert cfg.judge_model == "anthropic/claude-haiku-4-5"
    assert cfg.search_provider == "tavily"
    assert cfg.enable_web is False


def test_explicit_kwarg_beats_env(monkeypatch):
    monkeypatch.setenv("HALLUDETECT_JUDGE_MODEL", "anthropic/claude-haiku-4-5")
    cfg = DetectorConfig(judge_model="openai/gpt-4o")
    assert cfg.judge_model == "openai/gpt-4o"
