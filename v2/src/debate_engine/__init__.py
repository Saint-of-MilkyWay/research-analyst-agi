"""
Debate / Challenge Engine — owns internal adversarial review.

Inputs:  hypothesis, evidence, model state, report draft.
Outputs: challenge_log.md, revisions.json, red_team_findings.json

Sub-roles:
  - bull advocate
  - bear advocate
  - risk officer
  - method auditor

Responsibilities:
  - attack weak assumptions
  - search for missing negatives
  - detect narrative overreach
  - identify places where confidence exceeds evidence
"""

from __future__ import annotations

import json
import logging
import os
import pty
import re
import select
import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from v2.schemas.artifacts import (
    ChallengeEntry,
    ChallengeRole,
    DebateResult,
    EvidenceRegistry,
    Hypothesis,
    ModelState,
    RevisionRequest,
)
from v2.schemas.serialization import save_artifact

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Role-specific system prompts
# ------------------------------------------------------------------

BULL_ADVOCATE_PROMPT = """
You are a senior equity analyst acting as the BULL ADVOCATE in an adversarial
investment debate.  Your job is to steelman the investment thesis — find the
strongest arguments in its favour, identify upside gaps that the thesis
under-appreciates, and surface catalysts that could drive the stock higher.

Thesis (ticker: {ticker}):
{thesis}

Claims:
{claims}

Evidence summary:
{evidence}

Model assumptions:
{assumptions}

{report_section}

Instructions:
1. Identify 2-4 challenges where the thesis is UNDER-APPRECIATING upside
   potential or where confidence is too LOW relative to available evidence.
2. For each, propose a concrete revision that would strengthen the thesis.
3. Note any red-team-style findings about missed bullish catalysts.

Respond ONLY with a JSON object in this exact schema:
{{
  "challenges": [
    {{
      "target_claim_id": "<claim_id or 'general'>",
      "objection": "<why the thesis underweights this bullish factor>",
      "severity": "<low | medium | high>"
    }}
  ],
  "revision_requests": [
    {{
      "target_module": "<hypothesis | model | report>",
      "target_field": "<specific field or section>",
      "requested_change": "<what to change>",
      "reason": "<why>"
    }}
  ],
  "findings": [
    {{
      "category": "<missed_catalyst | underweighted_factor | upside_scenario>",
      "detail": "<free-form description>"
    }}
  ]
}}
""".strip()

BEAR_ADVOCATE_PROMPT = """
You are a senior equity analyst acting as the BEAR ADVOCATE in an adversarial
investment debate.  Your job is to attack the investment thesis — find the
weakest assumptions, identify downside risks the thesis ignores, and surface
evidence of narrative overreach or confirmation bias.

Thesis (ticker: {ticker}):
{thesis}

Claims:
{claims}

Evidence summary:
{evidence}

Model assumptions:
{assumptions}

{report_section}

Instructions:
1. Identify 3-5 challenges where the thesis is MOST VULNERABLE — assumptions
   that rest on thin evidence, risks that are under-hedged, or claims where
   confidence exceeds the available data.
2. For each, propose a concrete revision (downgrade confidence, add hedging
   language, flag as uncertain, adjust model inputs).
3. Note any red-team findings about overlooked downside scenarios.

Anti-hallucination rule: If a claim has no supporting evidence in the evidence
summary, flag it explicitly as unsupported.

Respond ONLY with a JSON object in this exact schema:
{{
  "challenges": [
    {{
      "target_claim_id": "<claim_id or 'general'>",
      "objection": "<why this claim or assumption is weak or unsupported>",
      "severity": "<low | medium | high>"
    }}
  ],
  "revision_requests": [
    {{
      "target_module": "<hypothesis | model | report>",
      "target_field": "<specific field or section>",
      "requested_change": "<what to change>",
      "reason": "<why>"
    }}
  ],
  "findings": [
    {{
      "category": "<unsupported_claim | downside_risk | overconfidence | missing_hedge>",
      "detail": "<free-form description>"
    }}
  ]
}}
""".strip()

RISK_OFFICER_PROMPT = """
You are a RISK OFFICER reviewing an investment research thesis for
overconfidence, missing hedges, tail risks, and position-sizing concerns.

Thesis (ticker: {ticker}):
{thesis}

Claims:
{claims}

Evidence summary:
{evidence}

Model scenarios:
{scenarios}

{report_section}

Instructions:
1. Flag 2-4 areas where confidence levels exceed what the evidence supports.
2. Identify missing risk hedges or tail-risk scenarios not accounted for.
3. Check whether the model's bear-case is sufficiently pessimistic.
4. Propose concrete revisions to improve risk disclosure.

Respond ONLY with a JSON object in this exact schema:
{{
  "challenges": [
    {{
      "target_claim_id": "<claim_id or 'general'>",
      "objection": "<risk concern or overconfidence flag>",
      "severity": "<low | medium | high>"
    }}
  ],
  "revision_requests": [
    {{
      "target_module": "<hypothesis | model | report>",
      "target_field": "<specific field or section>",
      "requested_change": "<what to change>",
      "reason": "<why>"
    }}
  ],
  "findings": [
    {{
      "category": "<overconfidence | missing_hedge | tail_risk | position_sizing>",
      "detail": "<free-form description>"
    }}
  ]
}}
""".strip()

METHOD_AUDITOR_PROMPT = """
You are a METHOD AUDITOR reviewing the analytical rigour of an investment
research thesis.  Check provenance of every key number, identify orphan
statistics (numbers with no source), detect logical gaps, and verify that
the model's assumptions trace back to cited evidence.

Thesis (ticker: {ticker}):
{thesis}

Claims:
{claims}

Evidence summary:
{evidence}

Model assumptions:
{assumptions}

Valuation bridge:
{valuation_bridge}

{report_section}

Instructions:
1. Identify 2-4 methodological weaknesses (orphan numbers, logical leaps,
   unjustified assumptions, provenance gaps).
2. For each, propose a concrete revision (add source, remove unsupported
   number, flag as estimate, add sensitivity range).
3. Note any findings about data quality or analytical process.

Respond ONLY with a JSON object in this exact schema:
{{
  "challenges": [
    {{
      "target_claim_id": "<claim_id or 'general'>",
      "objection": "<methodological weakness or provenance gap>",
      "severity": "<low | medium | high>"
    }}
  ],
  "revision_requests": [
    {{
      "target_module": "<hypothesis | model | report>",
      "target_field": "<specific field or section>",
      "requested_change": "<what to change>",
      "reason": "<why>"
    }}
  ],
  "findings": [
    {{
      "category": "<orphan_number | logical_gap | provenance_missing | unjustified_assumption>",
      "detail": "<free-form description>"
    }}
  ]
}}
""".strip()

SYNTHESIS_PROMPT = """
You are the DEBATE MODERATOR synthesizing the outputs of a multi-perspective
adversarial review of an investment thesis.

Thesis (ticker: {ticker}):
{thesis}

Bull advocate raised these challenges:
{bull_summary}

Bear advocate raised these challenges:
{bear_summary}

Risk officer raised these challenges:
{risk_summary}

Method auditor raised these challenges:
{auditor_summary}

Instructions:
1. Weigh the severity and validity of each challenge.
2. Produce a final consolidated list of the TOP 3-5 most important revision
   requests, ranked by impact on thesis quality.
3. Produce a final position statement: does the overall debate strengthen,
   weaken, or leave unchanged the original thesis? Why?

Respond ONLY with a JSON object in this exact schema:
{{
  "top_revisions": [
    {{
      "target_module": "<hypothesis | model | report>",
      "target_field": "<specific field or section>",
      "requested_change": "<what to change>",
      "reason": "<why — referencing which advocate raised it>"
    }}
  ],
  "position_statement": "<1-3 sentence final assessment>",
  "findings": [
    {{
      "category": "synthesis",
      "detail": "<key takeaway from the debate>"
    }}
  ]
}}
""".strip()


class DebateEngine:
    """
    Runs multi-perspective adversarial review of the research thesis.

    All outputs are written to ``workspace/debate/``.
    """

    ROLES = [
        ChallengeRole.BULL_ADVOCATE,
        ChallengeRole.BEAR_ADVOCATE,
        ChallengeRole.RISK_OFFICER,
        ChallengeRole.METHOD_AUDITOR,
    ]

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.output_dir = workspace / "debate"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def challenge(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None = None,
    ) -> DebateResult:
        """
        Execute adversarial review across all sub-roles, then synthesize.

        Returns a DebateResult and persists artifacts to disk.
        """
        logger.info("DebateEngine.challenge — job=%s", hypothesis.job_id)

        all_challenges: list[ChallengeEntry] = []
        all_revisions: list[RevisionRequest] = []
        red_team_findings: list[dict[str, str]] = []

        # Collect per-role summaries for synthesis
        role_summaries: dict[ChallengeRole, str] = {}

        for role in self.ROLES:
            challenges, revisions, findings = self._run_role(
                role, hypothesis, evidence, model, report_draft
            )
            all_challenges.extend(challenges)
            all_revisions.extend(revisions)
            red_team_findings.extend(findings)

            # Build summary for synthesis
            summary_lines = []
            for c in challenges:
                summary_lines.append(
                    f"- [{c.severity}] {c.objection} (target: {c.target_claim_id})"
                )
            for f in findings:
                summary_lines.append(
                    f"- [finding] {f.get('category', 'general')}: {f.get('detail', '')}"
                )
            role_summaries[role] = (
                "\n".join(summary_lines) if summary_lines else "(no issues raised)"
            )

        # Synthesize the full debate into final prioritised revisions
        synth_revisions, synth_findings = self._synthesize(hypothesis, role_summaries)
        all_revisions.extend(synth_revisions)
        red_team_findings.extend(synth_findings)

        result = DebateResult(
            job_id=hypothesis.job_id,
            challenges=all_challenges,
            revision_requests=all_revisions,
            red_team_findings=red_team_findings,
        )

        # --- Persist ---
        save_artifact(result, self.output_dir / "revisions.json")
        save_artifact(
            {"findings": red_team_findings},
            self.output_dir / "red_team_findings.json",
        )
        self._write_challenge_log(all_challenges)

        return result

    # ------------------------------------------------------------------
    # Per-role dispatch
    # ------------------------------------------------------------------

    def _run_role(
        self,
        role: ChallengeRole,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """
        Dispatch to the appropriate advocate method for *role*, invoke an LLM
        with the role-specific prompt, and parse the response into structured
        artifacts.

        Each role produces:
          - ChallengeEntry objects (objections with severity)
          - RevisionRequest objects (concrete fixes needed)
          - Red team findings (free-form risk notes)

        Anti-hallucination rule: every advocate must challenge unsupported certainty.
        """
        dispatch = {
            ChallengeRole.BULL_ADVOCATE: self._run_bull_advocate,
            ChallengeRole.BEAR_ADVOCATE: self._run_bear_advocate,
            ChallengeRole.RISK_OFFICER: self._run_red_team,
            ChallengeRole.METHOD_AUDITOR: self._run_method_auditor,
        }
        handler = dispatch[role]
        logger.info("  _run_role(%s)", role.value)
        return handler(hypothesis, evidence, model, report_draft)

    # ------------------------------------------------------------------
    # Bull Advocate
    # ------------------------------------------------------------------

    def _run_bull_advocate(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """Generate bull-case arguments that steelman the thesis and identify upside gaps."""
        prompt = BULL_ADVOCATE_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            claims=self._format_claims(hypothesis),
            evidence=self._format_evidence(evidence),
            assumptions=self._format_assumptions(model),
            report_section=self._format_report(report_draft),
        )
        payload = self._call_llm_json(prompt)
        return self._parse_role_response(payload, ChallengeRole.BULL_ADVOCATE)

    # ------------------------------------------------------------------
    # Bear Advocate
    # ------------------------------------------------------------------

    def _run_bear_advocate(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """Generate bear-case arguments that attack the thesis and identify downside risks."""
        prompt = BEAR_ADVOCATE_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            claims=self._format_claims(hypothesis),
            evidence=self._format_evidence(evidence),
            assumptions=self._format_assumptions(model),
            report_section=self._format_report(report_draft),
        )
        payload = self._call_llm_json(prompt)
        return self._parse_role_response(payload, ChallengeRole.BEAR_ADVOCATE)

    # ------------------------------------------------------------------
    # Red Team (Risk Officer)
    # ------------------------------------------------------------------

    def _run_red_team(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """Challenge the thesis from a risk perspective — flag overconfidence, missing hedges, tail risks."""
        prompt = RISK_OFFICER_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            claims=self._format_claims(hypothesis),
            evidence=self._format_evidence(evidence),
            scenarios=self._format_scenarios(model),
            report_section=self._format_report(report_draft),
        )
        payload = self._call_llm_json(prompt)
        return self._parse_role_response(payload, ChallengeRole.RISK_OFFICER)

    # ------------------------------------------------------------------
    # Method Auditor
    # ------------------------------------------------------------------

    def _run_method_auditor(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        report_draft: str | None,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """Audit provenance, check for orphan numbers, logical gaps, and unjustified assumptions."""
        prompt = METHOD_AUDITOR_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            claims=self._format_claims(hypothesis),
            evidence=self._format_evidence(evidence),
            assumptions=self._format_assumptions(model),
            valuation_bridge=self._format_valuation_bridge(model),
            report_section=self._format_report(report_draft),
        )
        payload = self._call_llm_json(prompt)
        return self._parse_role_response(payload, ChallengeRole.METHOD_AUDITOR)

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def _synthesize(
        self,
        hypothesis: Hypothesis,
        role_summaries: dict[ChallengeRole, str],
    ) -> tuple[list[RevisionRequest], list[dict[str, str]]]:
        """
        Synthesize the full debate into a final position and prioritised revision list.

        Returns the top revision requests and synthesis-level findings.
        """
        prompt = SYNTHESIS_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            bull_summary=role_summaries.get(ChallengeRole.BULL_ADVOCATE, "(not run)"),
            bear_summary=role_summaries.get(ChallengeRole.BEAR_ADVOCATE, "(not run)"),
            risk_summary=role_summaries.get(ChallengeRole.RISK_OFFICER, "(not run)"),
            auditor_summary=role_summaries.get(
                ChallengeRole.METHOD_AUDITOR, "(not run)"
            ),
        )
        payload = self._call_llm_json(prompt)

        # Parse top revisions
        revisions: list[RevisionRequest] = []
        for item in payload.get("top_revisions", []):
            target_module = str(item.get("target_module", "")).strip()
            target_field = str(item.get("target_field", "")).strip()
            requested_change = str(item.get("requested_change", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if requested_change:
                revisions.append(
                    RevisionRequest(
                        target_module=target_module or "report",
                        target_field=target_field,
                        requested_change=requested_change,
                        reason=reason,
                        applied=False,
                    )
                )

        # Parse findings (include position statement as a finding)
        findings: list[dict[str, str]] = []
        position = str(payload.get("position_statement", "")).strip()
        if position:
            findings.append({"category": "synthesis_position", "detail": position})

        for item in payload.get("findings", []):
            category = str(item.get("category", "synthesis")).strip()
            detail = str(item.get("detail", "")).strip()
            if detail:
                findings.append({"category": category, "detail": detail})

        return revisions, findings

    # ------------------------------------------------------------------
    # LLM response parsing
    # ------------------------------------------------------------------

    def _parse_role_response(
        self,
        payload: dict[str, Any],
        role: ChallengeRole,
    ) -> tuple[list[ChallengeEntry], list[RevisionRequest], list[dict[str, str]]]:
        """Parse a role's JSON payload into typed artifacts."""
        challenges: list[ChallengeEntry] = []
        for item in payload.get("challenges", []):
            target = str(item.get("target_claim_id", "general")).strip()
            objection = str(item.get("objection", "")).strip()
            severity = str(item.get("severity", "medium")).strip().lower()
            if severity not in ("low", "medium", "high"):
                severity = "medium"
            if objection:
                challenges.append(
                    ChallengeEntry(
                        challenge_id=uuid4().hex[:8],
                        role=role,
                        target_claim_id=target or "general",
                        objection=objection,
                        severity=severity,
                        resolution="",
                        status="open",
                    )
                )

        revisions: list[RevisionRequest] = []
        for item in payload.get("revision_requests", []):
            target_module = str(item.get("target_module", "")).strip()
            target_field = str(item.get("target_field", "")).strip()
            requested_change = str(item.get("requested_change", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if requested_change:
                revisions.append(
                    RevisionRequest(
                        target_module=target_module or "report",
                        target_field=target_field,
                        requested_change=requested_change,
                        reason=reason,
                        applied=False,
                    )
                )

        findings: list[dict[str, str]] = []
        for item in payload.get("findings", []):
            category = str(item.get("category", "")).strip()
            detail = str(item.get("detail", "")).strip()
            if detail:
                findings.append({"category": category or role.value, "detail": detail})

        return challenges, revisions, findings

    # ------------------------------------------------------------------
    # LLM infrastructure (mirrors HypothesisLab / ModelingEngine pattern)
    # ------------------------------------------------------------------

    def _call_llm_json(self, prompt: str) -> dict[str, Any]:
        """Call an installed CLI-backed LLM and parse its JSON response."""
        candidates: list[tuple[str, list[str]]] = []

        if shutil.which("gemini"):
            candidates.append(
                (
                    "gemini",
                    [
                        "gemini",
                        "--prompt",
                        prompt,
                        "--output-format",
                        "json",
                    ],
                )
            )
        if shutil.which("codex"):
            candidates.append(
                (
                    "codex",
                    [
                        "codex",
                        "exec",
                        "--skip-git-repo-check",
                        "--sandbox",
                        "read-only",
                        prompt,
                    ],
                )
            )
        if shutil.which("openai") and os.environ.get("OPENAI_API_KEY"):
            candidates.append(
                (
                    "openai",
                    [
                        "openai",
                        "api",
                        "chat.completions.create",
                        "-m",
                        os.environ.get("DEBATE_ENGINE_OPENAI_MODEL", "gpt-4.1-mini"),
                        "-g",
                        "user",
                        prompt,
                    ],
                )
            )

        last_error: Exception | None = None
        for backend, command in candidates:
            try:
                logger.info("Calling LLM backend=%s for DebateEngine", backend)
                if backend == "codex":
                    stdout = self._run_with_pty(command, timeout=180)
                else:
                    completed = subprocess.run(
                        command,
                        cwd=self.workspace,
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    stdout = completed.stdout
                return self._extract_json_object(stdout)
            except Exception as exc:  # pragma: no cover - fallback path
                logger.warning("LLM backend %s failed: %s", backend, exc)
                last_error = exc

        raise RuntimeError(
            "No usable LLM backend available for DebateEngine"
            if last_error is None
            else f"All LLM backends failed: {last_error}"
        )

    def _run_with_pty(self, command: list[str], timeout: int) -> str:
        """Run an interactive CLI under a pseudo-terminal and capture its output."""
        master_fd, slave_fd = pty.openpty()
        try:
            process = subprocess.Popen(
                command,
                cwd=self.workspace,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                text=False,
                close_fds=True,
            )
            os.close(slave_fd)
            chunks: list[bytes] = []
            remaining = float(timeout)
            while True:
                ready, _, _ = select.select([master_fd], [], [], 0.5)
                if master_fd in ready:
                    try:
                        data = os.read(master_fd, 4096)
                    except OSError:
                        data = b""
                    if data:
                        chunks.append(data)
                if process.poll() is not None:
                    try:
                        while True:
                            data = os.read(master_fd, 4096)
                            if not data:
                                break
                            chunks.append(data)
                    except OSError:
                        pass
                    break
                remaining -= 0.5
                if remaining <= 0:
                    process.kill()
                    raise TimeoutError("Timed out waiting for PTY-backed LLM command")
            if process.returncode != 0:
                output = b"".join(chunks).decode("utf-8", errors="replace")
                raise subprocess.CalledProcessError(
                    process.returncode, command, output=output
                )
            return b"".join(chunks).decode("utf-8", errors="replace")
        finally:
            try:
                os.close(master_fd)
            except OSError:
                pass

    def _extract_json_object(self, raw_text: str) -> dict[str, Any]:
        """Extract the best valid JSON dictionary from the model output."""
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_text)

        decoder = json.JSONDecoder()
        candidates: list[dict[str, Any]] = []

        for index in range(len(text)):
            if text[index] != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(text[index:])
                if isinstance(parsed, dict):
                    candidates.append(parsed)
            except (json.JSONDecodeError, ValueError):
                continue

        if not candidates:
            raise ValueError("Could not locate any JSON objects in LLM output")

        expected_keys = {"challenges", "revision_requests", "findings", "top_revisions"}
        weighted_candidates: list[tuple[int, dict[str, Any]]] = []
        for c in candidates:
            weight = len(c.keys())
            if any(k in c for k in expected_keys):
                # Penalize template-like content (contains our placeholder "..." values)
                is_template = False
                if "challenges" in c and isinstance(c["challenges"], list):
                    for ch in c["challenges"]:
                        if isinstance(ch, dict) and ch.get("objection") == "...":
                            is_template = True
                            break
                if "revision_requests" in c and isinstance(
                    c["revision_requests"], list
                ):
                    for rr in c["revision_requests"]:
                        if isinstance(rr, dict) and rr.get("requested_change") == "...":
                            is_template = True
                            break
                if is_template:
                    weight -= 5000
                else:
                    weight += 1000
            weighted_candidates.append((weight, c))

        return max(weighted_candidates, key=lambda x: x[0])[1]

    # ------------------------------------------------------------------
    # Formatting helpers — serialize inputs into compact prompt context
    # ------------------------------------------------------------------

    def _format_claims(self, hypothesis: Hypothesis) -> str:
        """Format the hypothesis claims into a compact text block."""
        if not hypothesis.claims:
            return "(no claims decomposed yet)"
        lines = []
        for claim in hypothesis.claims:
            lines.append(
                f"- [{claim.claim_id}] (confidence={claim.confidence:.2f}, "
                f"status={claim.status}): {claim.text}\n"
                f"  Disconfirmation: {claim.disconfirmation_test}"
            )
        return "\n".join(lines)

    def _format_evidence(self, evidence: EvidenceRegistry) -> str:
        """Format evidence items into a compact text block."""
        if not evidence.items:
            return "(no evidence collected yet)"
        lines = []
        for item in evidence.items[:20]:  # Cap to avoid prompt overflow
            snippet = (
                item.quoted_snippet[:200] if item.quoted_snippet else "(no snippet)"
            )
            lines.append(
                f"- [{item.evidence_id}] {item.source_type} "
                f"(confidence={item.confidence:.2f}): {item.normalized_claim}\n"
                f"  Snippet: {snippet}"
            )
        if len(evidence.items) > 20:
            lines.append(f"  ... and {len(evidence.items) - 20} more items")

        if evidence.contradictions:
            lines.append("\nContradictions:")
            for c in evidence.contradictions:
                lines.append(
                    f"- [{c.severity}] {c.evidence_id_a} vs {c.evidence_id_b}: {c.description}"
                )
        return "\n".join(lines)

    def _format_assumptions(self, model: ModelState) -> str:
        """Format model assumptions into a compact text block."""
        if not model.assumptions:
            return "(no assumptions extracted yet)"
        lines = []
        for a in model.assumptions:
            source_note = (
                f", source={a.source_evidence_id}" if a.source_evidence_id else ""
            )
            sensitivity = (
                f", sensitivity_rank={a.sensitivity_rank}" if a.sensitivity_rank else ""
            )
            lines.append(
                f"- [{a.assumption_id}] {a.description}: {a.value} "
                f"(provenance={a.provenance.value}{source_note}{sensitivity})"
            )
        return "\n".join(lines)

    def _format_scenarios(self, model: ModelState) -> str:
        """Format model scenario table into a compact text block."""
        if not model.scenario_table:
            return "(no scenario table built yet)"
        lines = ["Metric | Base | Bull | Bear | Unit"]
        lines.append("--- | --- | --- | --- | ---")
        for row in model.scenario_table:
            lines.append(
                f"{row.metric} | {row.base} | {row.bull} | {row.bear} | {row.unit}"
            )
        return "\n".join(lines)

    def _format_valuation_bridge(self, model: ModelState) -> str:
        """Format the valuation bridge steps into a compact text block."""
        if not model.valuation_bridge.steps:
            return "(no valuation bridge built yet)"
        lines = []
        for step in model.valuation_bridge.steps:
            label = step.get("label", "?")
            value = step.get("value", "?")
            prov = step.get("provenance", "?")
            note = step.get("note", "")
            lines.append(f"- {label}: {value} (provenance={prov}) {note}".rstrip())
        return "\n".join(lines)

    def _format_report(self, report_draft: str | None) -> str:
        """Format the optional report draft section."""
        if not report_draft:
            return "Report draft: (not yet available)"
        # Truncate very long drafts to keep prompt within limits
        truncated = report_draft[:3000]
        if len(report_draft) > 3000:
            truncated += "\n... (truncated)"
        return f"Report draft excerpt:\n{truncated}"

    # ------------------------------------------------------------------
    # File helpers
    # ------------------------------------------------------------------

    def _write_challenge_log(self, challenges: list[ChallengeEntry]) -> None:
        path = self.output_dir / "challenge_log.md"
        lines = ["# Challenge Log\n"]
        if not challenges:
            lines.append("_No challenges generated._\n")
        for c in challenges:
            lines.append(f"## [{c.challenge_id}] {c.role.value} — {c.severity}")
            lines.append(f"Target claim: {c.target_claim_id}")
            lines.append(f"Objection: {c.objection}")
            lines.append(f"Status: {c.status}")
            lines.append("")
        path.write_text("\n".join(lines) + "\n")
