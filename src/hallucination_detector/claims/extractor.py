"""Decompose an answer into atomic, typed claims via one LLM call.

If extraction fails or yields nothing, the whole answer is treated as a single
factual claim so the pipeline always has something to score (with a warning).
"""

from __future__ import annotations

from ..llm.client import LLMClient, LLMError
from ..llm.prompts import claim_extraction_messages
from ..models import Claim, ClaimType


def _to_claim_type(raw: object) -> ClaimType:
    try:
        return ClaimType(str(raw).strip().lower())
    except ValueError:
        return ClaimType.OTHER


class ClaimExtractor:
    """Turns ``(prompt, answer)`` into a list of :class:`Claim`."""

    def __init__(self, llm: LLMClient, *, model: str, max_claims: int = 25) -> None:
        self.llm = llm
        self.model = model
        self.max_claims = max_claims

    async def extract(
        self, *, answer: str, prompt: str | None = None
    ) -> tuple[list[Claim], list[str]]:
        system, user = claim_extraction_messages(answer=answer, prompt=prompt)
        warnings: list[str] = []

        try:
            data = await self.llm.complete_json(system=system, user=user, model=self.model)
            raw_claims = data.get("claims", []) if isinstance(data, dict) else []
        except LLMError:
            raw_claims = []
            warnings.append(
                "claim extraction failed to parse; treating the whole answer as one claim"
            )

        claims: list[Claim] = []
        for item in raw_claims:
            answers_question = False
            if isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                ctype = _to_claim_type(item.get("type", "factual"))
                answers_question = bool(item.get("answers_question", False))
            elif isinstance(item, str):
                text, ctype = item.strip(), ClaimType.FACTUAL
            else:
                continue
            if not text:
                continue
            claims.append(
                Claim(
                    id=f"c{len(claims) + 1}",
                    text=text,
                    claim_type=ctype,
                    answers_question=answers_question,
                )
            )

        if len(claims) > self.max_claims:
            warnings.append(
                f"answer produced {len(claims)} claims; truncated to {self.max_claims}"
            )
            claims = claims[: self.max_claims]

        if not claims:
            claims = [Claim(id="c1", text=answer.strip(), claim_type=ClaimType.FACTUAL)]
            if not warnings:
                warnings.append("no claims extracted; treating the whole answer as one claim")

        return claims, warnings
