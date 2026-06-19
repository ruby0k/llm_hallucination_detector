"""Spec for the litellm async wrapper (no real network)."""

import types

import pytest

import hallucination_detector.llm.client as client_mod
from hallucination_detector.llm.client import LiteLLMClient, LLMError, _extract_json


def make_resp(content: str):
    """Mimic litellm's ModelResponse shape: resp.choices[0].message.content."""
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))]
    )


# --- JSON extraction ------------------------------------------------------

def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_surrounded_by_prose():
    assert _extract_json('Sure, here you go:\n{"a": 1}\nHope that helps!') == {"a": 1}


def test_extract_json_unparseable_raises():
    with pytest.raises(LLMError):
        _extract_json("there is no json here")


def test_extract_json_empty_raises():
    with pytest.raises(LLMError):
        _extract_json("")


# --- complete_json --------------------------------------------------------

async def test_complete_json_invokes_litellm(monkeypatch):
    captured: dict = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return make_resp('{"verdict": "supported", "confidence": 0.9}')

    monkeypatch.setattr(client_mod.litellm, "acompletion", fake_acompletion)
    client = LiteLLMClient(model="anthropic/claude-x", temperature=0.0)
    out = await client.complete_json(system="sys", user="usr")

    assert out["verdict"] == "supported"
    assert captured["model"] == "anthropic/claude-x"
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1]["content"] == "usr"
    assert captured["temperature"] == 0.0


async def test_complete_json_retries_transient_then_succeeds(monkeypatch):
    class Transient(Exception):
        pass

    # make our custom error count as transient
    monkeypatch.setattr(client_mod, "_transient_exceptions", lambda: (Transient,))
    attempts = {"n": 0}

    async def flaky(**kwargs):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise Transient("rate limited")
        return make_resp('{"ok": true}')

    monkeypatch.setattr(client_mod.litellm, "acompletion", flaky)
    client = LiteLLMClient(model="m", max_retries=3)
    out = await client.complete_json(system="s", user="u")

    assert out == {"ok": True}
    assert attempts["n"] == 2


async def test_complete_json_parse_failure_is_not_retried(monkeypatch):
    attempts = {"n": 0}

    async def bad(**kwargs):
        attempts["n"] += 1
        return make_resp("not json")

    monkeypatch.setattr(client_mod.litellm, "acompletion", bad)
    client = LiteLLMClient(model="m", max_retries=3)
    with pytest.raises(LLMError):
        await client.complete_json(system="s", user="u")
    assert attempts["n"] == 1  # parse errors are terminal, no retry
