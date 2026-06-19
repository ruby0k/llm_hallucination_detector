"""Command-line interface: ``halludetect``.

Commands:
    check       score an answer for hallucination risk
    providers   show which LLM/search backends are configured
    version     print the version

Exit codes for ``check``: 0 = below the risk threshold, 1 = at/above it
(CI-friendly), 2 = usage error (e.g. no answer supplied).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .config import DetectorConfig
from .detector import Detector
from .models import CheckResult, Verdict
from .search import SearchProviderUnavailable, build_search_provider, list_search_providers

app = typer.Typer(
    add_completion=False,
    help="Detect and score LLM hallucinations via grounding + web fact-checking.",
)

_VERDICT_STYLE = {
    Verdict.SUPPORTED: ("green", "✓ supported"),
    Verdict.REFUTED: ("red", "✗ refuted"),
    Verdict.NEUTRAL: ("yellow", "~ neutral"),
    Verdict.UNVERIFIABLE: ("yellow", "? unverifiable"),
}


def _resolve_inputs(
    *,
    prompt: str | None,
    answer: str | None,
    context: str | None,
    context_file: Path | None,
    input_file: Path | None,
) -> tuple[str, str, str | None]:
    """Apply the precedence: explicit flags > --input JSON > stdin."""
    if input_file is not None:
        data = json.loads(input_file.read_text())
        prompt = prompt or data.get("prompt")
        answer = answer or data.get("answer")
        context = context or data.get("context")

    if context_file is not None:
        context = context_file.read_text()

    if not answer and not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            answer = piped

    if not answer:
        raise typer.BadParameter("no answer provided (use --answer, --input, or pipe via stdin)")

    return prompt or "", answer, context


def _build_config(
    *,
    model: str | None,
    search_provider: str | None,
    no_web: bool,
    max_results: int | None,
    threshold: int | None,
) -> DetectorConfig:
    overrides: dict[str, Any] = {}
    if model:
        overrides["judge_model"] = model
    if search_provider:
        overrides["search_provider"] = search_provider
    if no_web:
        overrides["enable_web"] = False
    if max_results:
        overrides["max_search_results"] = max_results
    if threshold is not None:
        overrides["risk_threshold"] = threshold
    return DetectorConfig(**overrides)


def _render_human(result: CheckResult, console: Console) -> None:
    risk_color = "red" if result.hallucination_pct >= 50 else (
        "yellow" if result.hallucination_pct >= 20 else "green"
    )
    console.print(
        Panel(
            f"[bold {risk_color}]Confidence: {result.confidence_pct}%[/]   "
            f"Hallucination risk: [bold {risk_color}]{result.hallucination_pct}%[/]\n"
            f"Coverage: {result.coverage:.0%}   "
            f"Detectors: {', '.join(result.detectors_used) or 'none'}   "
            f"Model: {result.model}",
            title="Hallucination Check",
            expand=False,
        )
    )

    if result.claims:
        table = Table(show_lines=False, expand=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Claim")
        table.add_column("Type", width=10)
        table.add_column("Verdict", width=16)
        table.add_column("Support", justify="right", width=8)
        table.add_column("Evidence")
        for i, claim in enumerate(result.claims, 1):
            color, label = _VERDICT_STYLE.get(claim.merged_verdict, ("white", claim.merged_verdict))
            seen: set[str] = set()
            source_labels: list[str] = []
            for dv in claim.detector_verdicts:
                for e in dv.evidence:
                    if e.source in seen:
                        continue
                    seen.add(e.source)
                    source_labels.append(
                        f"{e.source} [{e.authority}]" if e.authority else e.source
                    )
            # mark answer-critical claims (weighted higher in QA scoring)
            claim_text = ("★ " if claim.weight > 1 else "") + claim.claim
            table.add_row(
                str(i),
                claim_text,
                claim.claim_type.value,
                f"[{color}]{label}[/]",
                f"{claim.support_score:.2f}",
                ", ".join(source_labels) or "—",
            )
        console.print(table)
        console.print("[dim]★ = answer-critical claim (weighted higher in QA scoring)[/]")

    for w in result.warnings:
        console.print(f"[yellow]! {w}[/]")


@app.command()
def check(
    prompt: str = typer.Option(None, "-p", "--prompt", help="The question/prompt."),
    answer: str = typer.Option(None, "-a", "--answer", help="The answer to check."),
    context: str = typer.Option(None, "-c", "--context", help="Optional source text to ground on."),
    context_file: Path = typer.Option(None, "--context-file", help="Read context from a file."),
    input_file: Path = typer.Option(
        None, "--input", help='JSON file: {"prompt","answer","context"}.'
    ),
    model: str = typer.Option(None, "--model", help="litellm judge model string."),
    search_provider: str = typer.Option(None, "--search-provider", help="ddg|tavily|brave|auto."),
    no_web: bool = typer.Option(False, "--no-web", help="Disable web fact-checking."),
    detectors: str = typer.Option(None, "--detectors", help="Comma list to force-enable."),
    max_results: int = typer.Option(None, "--max-results", help="Max search results per claim."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON only."),
    quiet: bool = typer.Option(False, "-q", "--quiet", help="Suppress non-essential output."),
    threshold: int = typer.Option(
        None, "--threshold", help="Hallucination%% at/above which exit code is 1."
    ),
) -> None:
    """Check an ANSWER for hallucination risk and print a confidence score."""
    console = Console(stderr=False, quiet=quiet and not json_out)

    p, a, c = _resolve_inputs(
        prompt=prompt,
        answer=answer,
        context=context,
        context_file=context_file,
        input_file=input_file,
    )
    config = _build_config(
        model=model,
        search_provider=search_provider,
        no_web=no_web,
        max_results=max_results,
        threshold=threshold,
    )
    det_list = [d.strip() for d in detectors.split(",")] if detectors else None

    detector = Detector(config)
    result = detector.check(prompt=p, answer=a, context=c, detectors=det_list)

    if json_out:
        typer.echo(result.model_dump_json(indent=2))
    else:
        _render_human(result, console)

    if result.hallucination_pct >= config.risk_threshold:
        raise typer.Exit(code=1)


@app.command()
def providers() -> None:
    """Show available search providers and their configuration status."""
    console = Console()
    table = Table(title="Search providers")
    table.add_column("Provider")
    table.add_column("Status")
    for name in list_search_providers():
        try:
            build_search_provider(name)
            status = "[green]available[/]"
        except SearchProviderUnavailable:
            status = "[yellow]missing API key[/]"
        except Exception as exc:  # pragma: no cover - defensive
            status = f"[red]error: {exc}[/]"
        table.add_row(name, status)
    console.print(table)
    console.print(
        "\nLLM backend is any [bold]litellm[/] model string "
        "(e.g. anthropic/claude-sonnet-4-6, openai/gpt-4o, ollama/llama3).\n"
        "Set the matching provider key (ANTHROPIC_API_KEY, OPENAI_API_KEY, ...) in your env."
    )


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
