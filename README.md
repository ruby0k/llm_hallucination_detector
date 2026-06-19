# LLM Hallucination Detector

Estimate how likely an LLM answer is **hallucinated** and get a **confidence
percentage** plus a per-claim breakdown. Ships as a CLI (`halludetect`) and an
importable Python module (`hallucination_detector`).

It works by decomposing the answer into atomic claims and judging each with two
layered detectors:

1. **Context-grounded faithfulness** — when you pass a `context`/source, each
   claim is checked for support/contradiction against that source (NLI-style).
2. **Open-domain web fact-check** — each claim is verified against live web
   search evidence (supported / refuted / unverifiable).

Verdicts (scaled by judge confidence) roll up into a single confidence score.
The LLM backend is **multi-provider** via [litellm](https://github.com/BerriAI/litellm) —
use any `anthropic/...`, `openai/...`, or local `ollama/...` model string.

## Install

This project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # runtime + dev deps
uv sync --extra tavily       # also install the optional Tavily provider
```

Set the API key for whichever LLM provider your model uses (search defaults to
DuckDuckGo, which needs no key):

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # or OPENAI_API_KEY, etc.
export TAVILY_API_KEY=tvly-...           # optional, better search
```

See [.env.example](.env.example) for all settings.

## CLI

```bash
# Basic (web fact-check)
uv run halludetect check -p "Who wrote Hamlet?" -a "Christopher Marlowe wrote Hamlet."

# Ground against a provided source (enables the grounding detector)
uv run halludetect check -a "Paris is the capital of France." -c "France's capital is Paris."

# JSON output (CI-friendly; exit code 1 when risk >= threshold)
uv run halludetect check -a "The moon is made of cheese." --json

# Pipe the answer in via stdin, choose a model, disable web search
echo "2 + 2 = 5" | uv run halludetect check -p "What is 2+2?" --model openai/gpt-4o --no-web

# Which backends are configured?
uv run halludetect providers
```

Key flags: `-p/--prompt`, `-a/--answer`, `-c/--context`, `--context-file`,
`--input` (JSON file), `--model`, `--search-provider ddg|tavily|brave|auto`,
`--no-web`, `--detectors`, `--max-results`, `--json`, `--threshold`.

Exit codes: `0` below the risk threshold, `1` at/above it, `2` usage error.

## Python API

```python
from hallucination_detector import Detector, DetectorConfig

detector = Detector(DetectorConfig(
    judge_model="anthropic/claude-sonnet-4-6",   # any litellm model string
    enable_web=True,
    search_provider="ddg",                       # "ddg" | "tavily" | "brave" | "auto"
    unverifiable_policy="neutral",               # "neutral" | "penalize" | "exclude"
))

result = detector.check(
    prompt="Who wrote Hamlet?",
    answer="Hamlet was written by Christopher Marlowe.",
    context=None,                                # optional source -> grounding check
)

print(result.summary())            # Confidence: 8% (hallucination risk: 92%) ...
print(result.confidence_pct)       # 8
print(result.hallucination_pct)    # 92
print(result.coverage)             # fraction of factual claims that were verifiable
for c in result.claims:
    print(c.claim, c.merged_verdict, c.support_score)

# Already in an event loop? Use the async variant:
# result = await detector.acheck(prompt=..., answer=...)
```

`Detector` also accepts injected `llm=` / `search_provider=` for testing or custom backends.

## How the score works

| Verdict | Support `s` (scaled by judge confidence `c`) |
|---|---|
| supported | `0.5 + 0.5·c` |
| refuted | `0.5 − 0.5·c` |
| neutral / unverifiable | `0.5` (prior) |

Multiple detectors on one claim are combined by a confidence-weighted mean, with
a penalty when they disagree. Only **factual** claims count; `coverage` reports
how many of them were decisively verifiable. `unverifiable_policy` controls
whether unverifiable claims stay neutral, are penalized, or are excluded.

### Answer-critical claim weighting (QA prompts)

For QA-style prompts, a claim that **directly answers the question** is weighted
much more heavily than incidental claims, so getting the key fact wrong dominates
the score:

```
weight = answer_claim_weight (default 10)  if the claim directly answers the question
weight = 1                                 otherwise
confidence = Σ wᵢ·sᵢ / Σ wᵢ
```

The extractor flags `answers_question` per claim (only when a real question is
present). Tune via `DetectorConfig(answer_claim_weight=...)`.

### Source-authority ranking (web fact-check)

Web evidence is ranked and weighted by source credibility:

| Tier | Examples | Confidence factor |
|---|---|---|
| **high** | Wikipedia, NASA, `.gov`/`.edu`, Nature, Reuters, BBC, WHO | ×1.0 |
| **medium** | Reddit, Quora, Instagram, YouTube, Medium, Stack Exchange | ×0.7 |
| **low** | unknown blogs and forums (default) | ×0.4 |

To keep authoritative sources from being crowded out by a pile of blogs, the web
detector:

- **ranks** results most-credible-first and labels each source's domain + tier in
  the judge prompt;
- **caps** how many low-authority results the judge even sees
  (`max_low_authority_sources`, default 3) so high/medium sources always get slots;
- **prioritizes** high/medium sources in the surfaced evidence, dropping
  low-authority citations when a more credible source is available
  (`prefer_high_authority_sources`, default on);
- **scales** the verdict's confidence by the best cited source's tier (×1.0/×0.7/×0.4);
- **flags** in the rationale when a verdict rests on low-authority sources only.

No built-in list is exhaustive, so the trusted domains are extensible — add your
own (e.g. a specific `.ca`/`.cn` university, or an internal source):

```python
DetectorConfig(
    extra_high_authority_domains=["ucar.edu", "uottawa.ca"],
    extra_medium_authority_domains=["myforum.example"],
    weight_by_source_authority=False,   # to disable confidence scaling entirely
)
```

## Extending

Detectors are a pluggable registry. Subclass `BaseDetector`, implement
`judge()` + `build()`, decorate with `@register_detector`, and it slots into the
pipeline and scoring with no other changes (e.g. add self-consistency or
logprob-uncertainty detectors).

## Development

```bash
uv run pytest                 # full offline test suite
uv run pytest -m live         # opt-in live tests (needs RUN_LIVE_TESTS=1 + API keys)
uv run ruff check
uv run mypy src
```
