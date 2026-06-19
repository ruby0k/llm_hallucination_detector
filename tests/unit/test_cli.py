"""Spec for the Typer CLI (offline: the Detector is monkeypatched)."""

import json

from typer.testing import CliRunner

import hallucination_detector.cli as cli_mod
from hallucination_detector import __version__
from hallucination_detector.models import (
    CheckResult,
    ClaimResult,
    ClaimType,
    DetectorVerdict,
    Verdict,
)

runner = CliRunner()


def make_result(confidence=10, hallucination=90):
    return CheckResult(
        confidence_pct=confidence,
        hallucination_pct=hallucination,
        coverage=1.0,
        claims=[
            ClaimResult(
                claim_id="c1",
                claim="Hamlet was written by Marlowe.",
                claim_type=ClaimType.FACTUAL,
                support_score=0.05,
                merged_verdict=Verdict.REFUTED,
                detector_verdicts=[
                    DetectorVerdict(
                        detector="web_factcheck", verdict=Verdict.REFUTED, confidence=0.9
                    )
                ],
            )
        ],
        detectors_used=["web_factcheck"],
        model="stub",
    )


class StubDetector:
    """Records calls and returns a canned result."""

    last_call: dict = {}

    def __init__(self, config=None, **kwargs):
        self.config = config

    def check(self, *, prompt, answer, context=None, detectors=None):
        StubDetector.last_call = {
            "prompt": prompt,
            "answer": answer,
            "context": context,
            "detectors": detectors,
        }
        return make_result()


def patch_detector(monkeypatch, result=None):
    if result is None:
        monkeypatch.setattr(cli_mod, "Detector", StubDetector)
    else:
        class _D(StubDetector):
            def check(self, **kw):
                StubDetector.last_call = kw
                return result

        monkeypatch.setattr(cli_mod, "Detector", _D)


def test_version():
    res = runner.invoke(cli_mod.app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.stdout


def test_providers_lists_ddg():
    res = runner.invoke(cli_mod.app, ["providers"])
    assert res.exit_code == 0
    assert "ddg" in res.stdout


def test_check_json_output(monkeypatch):
    patch_detector(monkeypatch)
    res = runner.invoke(
        cli_mod.app,
        ["check", "-p", "Who wrote Hamlet?", "-a", "Marlowe did.", "--json"],
    )
    # high hallucination -> exit code 1
    assert res.exit_code == 1
    payload = json.loads(res.stdout)
    assert payload["confidence_pct"] == 10
    assert payload["hallucination_pct"] == 90
    assert payload["claims"][0]["merged_verdict"] == "refuted"


def test_check_exit_code_zero_when_below_threshold(monkeypatch):
    patch_detector(monkeypatch, result=make_result(confidence=95, hallucination=5))
    res = runner.invoke(cli_mod.app, ["check", "-a", "2+2=4.", "--json"])
    assert res.exit_code == 0


def test_check_custom_threshold(monkeypatch):
    # hallucination 90 but threshold 95 -> below -> exit 0
    patch_detector(monkeypatch)
    res = runner.invoke(cli_mod.app, ["check", "-a", "x", "--threshold", "95", "--json"])
    assert res.exit_code == 0


def test_check_reads_answer_from_stdin(monkeypatch):
    patch_detector(monkeypatch)
    res = runner.invoke(
        cli_mod.app, ["check", "-p", "Q?", "--json"], input="answer from stdin"
    )
    assert res.exit_code == 1
    assert StubDetector.last_call["answer"] == "answer from stdin"


def test_check_input_json_file(monkeypatch, tmp_path):
    patch_detector(monkeypatch)
    f = tmp_path / "in.json"
    f.write_text(json.dumps({"prompt": "Q?", "answer": "A.", "context": "CTX"}))
    res = runner.invoke(cli_mod.app, ["check", "--input", str(f), "--json"])
    assert res.exit_code == 1
    assert StubDetector.last_call["answer"] == "A."
    assert StubDetector.last_call["context"] == "CTX"


def test_check_missing_answer_is_usage_error(monkeypatch):
    patch_detector(monkeypatch)
    res = runner.invoke(cli_mod.app, ["check", "-p", "Q?"], input="")
    assert res.exit_code == 2


def test_check_human_output_renders(monkeypatch):
    patch_detector(monkeypatch)
    res = runner.invoke(cli_mod.app, ["check", "-a", "Marlowe wrote Hamlet."])
    assert res.exit_code == 1
    assert "Hallucination" in res.stdout
    assert "Marlowe" in res.stdout
