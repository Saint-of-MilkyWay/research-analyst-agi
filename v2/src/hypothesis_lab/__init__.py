"""
Hypothesis Lab — owns thesis formation and falsification.

Inputs:  user prompt / hypothesis, ticker, prior related theses, retrieved analyst skills.
Outputs: hypothesis.json, questions.md, falsification_map.json

Responsibilities:
  - decompose thesis into claims
  - identify key unknowns
  - define disconfirming evidence
  - define catalysts / risks / milestones
  - assign confidence per claim
"""

from __future__ import annotations

import json
import logging
import os
import pty
import select
import shutil
import subprocess
from pathlib import Path
from typing import Any

from v2.schemas.artifacts import (
    Claim,
    FalsificationEntry,
    Hypothesis,
    ProvenanceTag,
    Skill,
)
from v2.schemas.serialization import save_artifact
from v2.src.llm_backends import call_llm_json

logger = logging.getLogger(__name__)

DECOMPOSITION_PROMPT = """
You are an equity research analyst. Decompose the following investment
thesis into 5-7 atomic, falsifiable claims.

Thesis: {thesis}

Relevant analyst skills:
{skills}

For each claim, provide:
1. claim_text: The atomic claim (one sentence, verifiable)
2. confidence: Your confidence 0-1 based on current evidence
3. disconfirmation: What specific evidence would prove this wrong

Respond in JSON format:
{{
  "claims": [
    {{
      "text": "...",
      "confidence": 0.7,
      "disconfirmation_test": "..."
    }}
  ]
}}
""".strip()

FALSIFICATION_MAP_PROMPT = """
You are an equity research analyst building a falsification map.

Claims:
{claims}

For each claim, provide:
1. claim_id: The provided claim id
2. falsifying_condition: The clearest evidence pattern that would refute the claim
3. evidence_search_hint: Specific places or document types to search to verify or falsify it

Respond in JSON format:
{{
  "entries": [
    {{
      "claim_id": "...",
      "falsifying_condition": "...",
      "evidence_search_hint": "..."
    }}
  ]
}}
""".strip()

QUESTION_GENERATION_PROMPT = """
You are an equity research analyst preparing a research plan.

Thesis: {thesis}

Claims:
{claims}

Generate 5-10 high-value research questions that would most efficiently evaluate the thesis.
Questions should target uncertain assumptions, key drivers, disconfirming evidence, catalysts,
and the most decision-relevant unknowns.

Respond in JSON format:
{{
  "questions": [
    "..."
  ]
}}
""".strip()


class HypothesisLab:
    """
    Decomposes a user thesis into a structured claim tree with falsification map.

    All outputs are written to ``workspace/hypothesis/``.
    """

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.output_dir = workspace / "hypothesis"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        ticker: str,
        user_thesis: str,
        skills: list[Skill] | None = None,
    ) -> Hypothesis:
        """
        Execute hypothesis decomposition.

        Returns a Hypothesis object and persists artifacts to disk.
        """
        logger.info("HypothesisLab.run — ticker=%s", ticker)

        claims = self._decompose_thesis(user_thesis, skills or [])
        falsification_map = self._build_falsification_map(claims)
        questions = self._generate_questions(user_thesis, claims)

        hypothesis = Hypothesis(
            job_id="",  # set by orchestrator
            ticker=ticker,
            user_thesis=user_thesis,
            claims=claims,
            falsification_map=falsification_map,
            questions=questions,
        )

        save_artifact(hypothesis, self.output_dir / "hypothesis.json")
        self._write_questions_md(questions)
        save_artifact(
            {"entries": [f.__dict__ for f in falsification_map]},
            self.output_dir / "falsification_map.json",
        )

        return hypothesis

    def _decompose_thesis(self, user_thesis: str, skills: list[Skill]) -> list[Claim]:
        """Decompose a thesis into 5-7 atomic, falsifiable claims via an LLM."""
        skills_text = self._format_skills(skills)
        prompt = DECOMPOSITION_PROMPT.format(thesis=user_thesis.strip(), skills=skills_text)
        payload = self._call_llm_json(prompt)
        raw_claims = payload.get("claims", [])

        claims: list[Claim] = []
        for item in raw_claims:
            text = str(item.get("text", "")).strip()
            disconfirmation = str(item.get("disconfirmation_test", "")).strip()
            if not text or not disconfirmation:
                continue
            claims.append(
                Claim(
                    text=text,
                    confidence=self._clamp_confidence(item.get("confidence", 0.5)),
                    provenance=ProvenanceTag.UNVERIFIED,
                    disconfirmation_test=disconfirmation,
                    status="open",
                )
            )
            if len(claims) == 7:
                break

        if len(claims) < 5:
            raise ValueError(
                f"LLM returned {len(claims)} usable claims; expected at least 5"
            )

        return claims[:7]

    def _build_falsification_map(self, claims: list[Claim]) -> list[FalsificationEntry]:
        """Build one falsification entry per claim via an LLM."""
        prompt = FALSIFICATION_MAP_PROMPT.format(claims=self._format_claims(claims))
        payload = self._call_llm_json(prompt)
        raw_entries = payload.get("entries", [])
        entry_by_claim_id: dict[str, dict[str, Any]] = {}
        for item in raw_entries:
            claim_id = str(item.get("claim_id", "")).strip()
            if claim_id:
                entry_by_claim_id[claim_id] = item

        entries: list[FalsificationEntry] = []
        for claim in claims:
            matched = entry_by_claim_id.get(claim.claim_id, {})
            falsifying_condition = str(
                matched.get("falsifying_condition", claim.disconfirmation_test)
            ).strip()
            evidence_search_hint = str(matched.get("evidence_search_hint", "")).strip()
            if not evidence_search_hint:
                evidence_search_hint = (
                    "Check company filings, earnings transcripts, management guidance, "
                    "industry data, and credible third-party channel checks relevant to this claim."
                )
            entries.append(
                FalsificationEntry(
                    claim_id=claim.claim_id,
                    falsifying_condition=falsifying_condition or claim.disconfirmation_test,
                    evidence_search_hint=evidence_search_hint,
                    found=None,
                )
            )

        return entries

    def _generate_questions(self, user_thesis: str, claims: list[Claim]) -> list[str]:
        """Generate 5-10 research questions via an LLM."""
        prompt = QUESTION_GENERATION_PROMPT.format(
            thesis=user_thesis.strip(),
            claims=self._format_claims(claims),
        )
        payload = self._call_llm_json(prompt)
        raw_questions = payload.get("questions", [])

        questions: list[str] = []
        for question in raw_questions:
            text = str(question).strip()
            if text and text not in questions:
                questions.append(text)
            if len(questions) == 10:
                break

        if len(questions) < 5:
            raise ValueError(
                f"LLM returned {len(questions)} usable questions; expected at least 5"
            )

        return questions

    def _call_llm_json(self, prompt: str) -> dict[str, Any]:
        """Call LLM via unified backend (OpenCode primary)."""
        return call_llm_json(prompt, workspace=self.workspace)

    def _format_skills(self, skills: list[Skill]) -> str:
        """Format retrieved skills into a compact prompt block."""
        if not skills:
            return "- None"
        lines = []
        for skill in skills:
            description = skill.description.strip() or skill.content.strip() or "No description"
            lines.append(f"- {skill.name} ({skill.skill_type.value}): {description}")
        return "\n".join(lines)

    def _format_claims(self, claims: list[Claim]) -> str:
        """Format claim ids and metadata for prompt use."""
        lines = []
        for claim in claims:
            lines.append(
                "\n".join(
                    [
                        f"claim_id: {claim.claim_id}",
                        f"text: {claim.text}",
                        f"confidence: {claim.confidence:.2f}",
                        f"disconfirmation_test: {claim.disconfirmation_test}",
                    ]
                )
            )
        return "\n\n".join(lines)

    def _clamp_confidence(self, value: Any) -> float:
        """Clamp arbitrary LLM output into the schema's 0-1 confidence range."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = 0.5
        return max(0.0, min(1.0, numeric))

    def _write_questions_md(self, questions: list[str]) -> None:
        path = self.output_dir / "questions.md"
        lines = ["# Research Questions\n"]
        for i, q in enumerate(questions, 1):
            lines.append(f"{i}. {q}")
        path.write_text("\n".join(lines) + "\n")
