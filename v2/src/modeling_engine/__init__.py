"""
Modeling Engine — owns the actual analytical model.

Inputs:  hypothesis claims, evidence registry, prior model templates, analyst skills.
Outputs: model_state.json, scenario_table.json, valuation_bridge.json, assumptions_ledger.json

Design rule: Every output number must map back to a cited source,
an analyst assumption, or a modeled transformation. No orphan numbers.

Responsibilities:
  - build base / bull / bear scenarios
  - bridge revenue, margin, capex, FCF, valuation
  - track assumptions explicitly
  - run sensitivity analysis
  - surface what assumptions matter most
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
    Assumption,
    EvidenceItem,
    EvidenceRegistry,
    Hypothesis,
    ModelState,
    ProvenanceTag,
    ScenarioRow,
    Skill,
    ValuationBridge,
)
from v2.schemas.serialization import save_artifact
from v2.src.llm_backends import call_llm_json

logger = logging.getLogger(__name__)

ASSUMPTION_EXTRACTION_PROMPT = """
You are a financial modeling analyst. Extract the key modeling assumptions
from the hypothesis and supporting evidence below.

Every assumption must be tagged with provenance:
  - SOURCED: directly backed by a specific evidence item (cite its evidence_id)
  - ASSUMPTION: analyst judgment not directly supported by evidence
  - DERIVED: calculated or inferred from other assumptions / evidence

Hypothesis:
  Ticker: {ticker}
  Thesis: {thesis}

Claims:
{claims}

Evidence:
{evidence}

For each assumption provide:
1. description: A clear, one-sentence description of the assumption
2. value: The assumed numeric or qualitative value (e.g. "12.5%", "accelerating", "$4.2B")
3. provenance: One of SOURCED, ASSUMPTION, or DERIVED
4. source_evidence_id: The evidence_id backing this assumption (required if SOURCED, null otherwise)

Return 8-15 assumptions covering revenue drivers, margins, capex, FCF, and valuation multiples.

Respond in JSON format:
{{
  "assumptions": [
    {{
      "description": "...",
      "value": "...",
      "provenance": "SOURCED",
      "source_evidence_id": "abc123"
    }}
  ]
}}
""".strip()

SCENARIO_BUILD_PROMPT = """
You are a financial modeling analyst building a scenario table (base / bull / bear)
for {ticker}.

Using the assumptions and evidence below, produce scenario rows covering at minimum:
  - Revenue (total or key segment)
  - Revenue growth (%)
  - Gross margin (%)
  - Operating margin (%)
  - Capex (absolute or % of revenue)
  - Free cash flow
  - Valuation multiple (EV/EBITDA or P/E)
  - Target price

Assumptions:
{assumptions}

Evidence:
{evidence}

Rules:
- Base case = most-likely outcome grounded in current evidence.
- Bull case = upside scenario (better growth, margin expansion, re-rating).
- Bear case = downside scenario (slowdown, margin compression, de-rating).
- Every value must be numeric where possible.
- Provenance for each row: SOURCED if directly from evidence, ASSUMPTION if analyst
  judgment, DERIVED if calculated from other rows.

Respond in JSON:
{{
  "rows": [
    {{
      "metric": "Revenue",
      "base": 10.5,
      "bull": 12.0,
      "bear": 9.0,
      "unit": "$B",
      "provenance": "SOURCED"
    }}
  ]
}}
""".strip()

VALUATION_BRIDGE_PROMPT = """
You are a financial analyst constructing a step-by-step valuation bridge for {ticker}.

Starting from revenue, walk through each step to arrive at a target price.
The bridge must include at minimum these steps (add more if appropriate):
  1. Revenue
  2. Gross profit
  3. EBITDA or Operating income
  4. Net income or Free cash flow
  5. Valuation multiple applied
  6. Enterprise value
  7. Equity value (after net debt adjustment)
  8. Target price per share

Scenario table (base case values):
{scenario_summary}

Assumptions:
{assumptions}

For each step provide:
- label: short description of the step
- value: the numeric value at that step
- provenance: SOURCED, ASSUMPTION, or DERIVED
- note: one-sentence explanation of how this value was reached

Respond in JSON:
{{
  "steps": [
    {{
      "label": "Revenue",
      "value": 10500.0,
      "provenance": "SOURCED",
      "note": "FY25 consensus revenue from earnings estimates."
    }}
  ]
}}
""".strip()

SENSITIVITY_RANKING_PROMPT = """
You are a financial analyst ranking modeling assumptions by their impact on the
final target-price valuation for {ticker}.

Below are the assumptions used in the model and a summary of the scenario table
showing base / bull / bear values for key metrics.

Assumptions:
{assumptions}

Scenario table:
{scenario_summary}

For each assumption, estimate how much a +/- 1 standard-deviation change in that
assumption would move the target price (in percentage terms).  Rank assumptions
from 1 (most sensitive) to N (least sensitive).

Respond in JSON:
{{
  "rankings": [
    {{
      "assumption_id": "abc123",
      "sensitivity_rank": 1,
      "impact_description": "A 1pp change in revenue growth moves target price ~8%"
    }}
  ]
}}
""".strip()


class ModelingEngine:
    """
    Builds base / bull / bear scenario models with full assumption tracking.

    All outputs are written to ``workspace/model/``.
    """

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.output_dir = workspace / "model"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._ticker: str = "UNKNOWN"

    def build(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        skills: list[Skill] | None = None,
    ) -> ModelState:
        """
        Build the full scenario model.

        Returns a ModelState and persists individual artifacts to disk.
        """
        logger.info("ModelingEngine.build — ticker=%s", hypothesis.ticker)
        self._ticker = hypothesis.ticker

        # --- Step 1: extract and tag assumptions ---
        assumptions = self._extract_assumptions(hypothesis, evidence)

        # --- Step 2: build scenario table ---
        scenario_table = self._build_scenarios(assumptions, evidence)

        # --- Step 3: build valuation bridge ---
        valuation_bridge = self._build_valuation_bridge(scenario_table, assumptions)

        # --- Step 4: sensitivity ranking ---
        assumptions = self._rank_sensitivity(assumptions, scenario_table)

        model = ModelState(
            job_id=hypothesis.job_id,
            assumptions=assumptions,
            scenario_table=scenario_table,
            valuation_bridge=valuation_bridge,
        )

        # --- Persist ---
        save_artifact(model, self.output_dir / "model_state.json")
        save_artifact(
            {"rows": [r.__dict__ for r in scenario_table]},
            self.output_dir / "scenario_table.json",
        )
        save_artifact(valuation_bridge, self.output_dir / "valuation_bridge.json")
        save_artifact(
            {"assumptions": [a.__dict__ for a in assumptions]},
            self.output_dir / "assumptions_ledger.json",
        )

        return model

    # ------------------------------------------------------------------
    # Modeling steps (LLM + calculation driven)
    # ------------------------------------------------------------------

    def _extract_assumptions(
        self, hypothesis: Hypothesis, evidence: EvidenceRegistry
    ) -> list[Assumption]:
        """Use LLM + evidence registry to produce a tagged assumption list.

        Each assumption carries a ProvenanceTag (SOURCED, ASSUMPTION, or
        DERIVED).  SOURCED assumptions are linked to a specific evidence item.
        """
        evidence_ids = {item.evidence_id for item in evidence.items}

        prompt = ASSUMPTION_EXTRACTION_PROMPT.format(
            ticker=hypothesis.ticker,
            thesis=hypothesis.user_thesis.strip(),
            claims=self._format_claims(hypothesis.claims),
            evidence=self._format_evidence(evidence.items),
        )
        payload = self._call_llm_json(prompt)
        raw_assumptions = payload.get("assumptions", [])

        assumptions: list[Assumption] = []
        for item in raw_assumptions:
            description = str(item.get("description", "")).strip()
            if not description:
                continue

            value_raw = item.get("value")
            provenance_str = str(item.get("provenance", "ASSUMPTION")).upper().strip()
            provenance = self._parse_provenance(provenance_str)

            source_evidence_id: str | None = None
            if provenance == ProvenanceTag.SOURCED:
                candidate_id = str(item.get("source_evidence_id", "")).strip()
                if candidate_id in evidence_ids:
                    source_evidence_id = candidate_id
                else:
                    # Evidence id not in the registry — downgrade to ASSUMPTION
                    provenance = ProvenanceTag.ASSUMPTION

            assumptions.append(
                Assumption(
                    description=description,
                    value=value_raw,
                    provenance=provenance,
                    source_evidence_id=source_evidence_id,
                )
            )
            if len(assumptions) == 15:
                break

        if len(assumptions) < 5:
            raise ValueError(
                f"LLM returned {len(assumptions)} usable assumptions; expected at least 5"
            )

        return assumptions

    def _build_scenarios(
        self,
        assumptions: list[Assumption],
        evidence: EvidenceRegistry,
    ) -> list[ScenarioRow]:
        """Build base / bull / bear scenario rows via LLM.

        Bridge: revenue -> margin -> capex -> FCF -> valuation.
        Every cell traces to an assumption or evidence item.
        """
        prompt = SCENARIO_BUILD_PROMPT.format(
            ticker=self._ticker_from_assumptions(assumptions),
            assumptions=self._format_assumptions(assumptions),
            evidence=self._format_evidence(evidence.items),
        )
        payload = self._call_llm_json(prompt)
        raw_rows = payload.get("rows", [])

        rows: list[ScenarioRow] = []
        for item in raw_rows:
            metric = str(item.get("metric", "")).strip()
            if not metric:
                continue
            rows.append(
                ScenarioRow(
                    metric=metric,
                    base=self._to_numeric(item.get("base", 0.0)),
                    bull=self._to_numeric(item.get("bull", 0.0)),
                    bear=self._to_numeric(item.get("bear", 0.0)),
                    unit=str(item.get("unit", "")),
                    provenance=self._parse_provenance(
                        str(item.get("provenance", "DERIVED")).upper().strip()
                    ),
                )
            )

        if len(rows) < 3:
            raise ValueError(
                f"LLM returned {len(rows)} scenario rows; expected at least 3"
            )

        return rows

    def _build_valuation_bridge(
        self,
        scenario_table: list[ScenarioRow],
        assumptions: list[Assumption],
    ) -> ValuationBridge:
        """Step-by-step build from revenue to target price via LLM.

        Each step carries provenance and a human-readable note.
        """
        prompt = VALUATION_BRIDGE_PROMPT.format(
            ticker=self._ticker_from_assumptions(assumptions),
            scenario_summary=self._format_scenario_summary(scenario_table),
            assumptions=self._format_assumptions(assumptions),
        )
        payload = self._call_llm_json(prompt)
        raw_steps = payload.get("steps", [])

        steps: list[dict[str, Any]] = []
        for item in raw_steps:
            label = str(item.get("label", "")).strip()
            if not label:
                continue
            steps.append(
                {
                    "label": label,
                    "value": self._to_numeric(item.get("value", 0.0)),
                    "provenance": self._parse_provenance(
                        str(item.get("provenance", "DERIVED")).upper().strip()
                    ),
                    "note": str(item.get("note", "")),
                }
            )

        if len(steps) < 3:
            raise ValueError(
                f"LLM returned {len(steps)} valuation bridge steps; expected at least 3"
            )

        return ValuationBridge(steps=steps)

    def _rank_sensitivity(
        self,
        assumptions: list[Assumption],
        scenario_table: list[ScenarioRow],
    ) -> list[Assumption]:
        """Run LLM-driven sensitivity analysis to rank assumptions by valuation impact.

        Assigns ``sensitivity_rank`` (1 = most sensitive) to each Assumption.
        """
        if not assumptions:
            return assumptions

        prompt = SENSITIVITY_RANKING_PROMPT.format(
            ticker=self._ticker_from_assumptions(assumptions),
            assumptions=self._format_assumptions(assumptions),
            scenario_summary=self._format_scenario_summary(scenario_table),
        )
        payload = self._call_llm_json(prompt)
        raw_rankings = payload.get("rankings", [])

        # Build a lookup: assumption_id -> rank
        rank_map: dict[str, int] = {}
        for item in raw_rankings:
            aid = str(item.get("assumption_id", "")).strip()
            rank = item.get("sensitivity_rank")
            if aid and isinstance(rank, (int, float)):
                rank_map[aid] = int(rank)

        # Apply ranks; assumptions not returned by the LLM get the lowest rank
        max_rank = len(assumptions) + 1
        for assumption in assumptions:
            assumption.sensitivity_rank = rank_map.get(
                assumption.assumption_id, max_rank
            )

        # If the LLM failed to rank any assumptions, fall back to ordinal ranking
        if not rank_map:
            for idx, assumption in enumerate(assumptions, start=1):
                assumption.sensitivity_rank = idx

        return assumptions

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_claims(self, claims: list[Any]) -> str:
        """Format hypothesis claims into a compact prompt block."""
        if not claims:
            return "- None"
        lines = []
        for claim in claims:
            lines.append(
                "\n".join(
                    [
                        f"claim_id: {claim.claim_id}",
                        f"text: {claim.text}",
                        f"confidence: {claim.confidence:.2f}",
                    ]
                )
            )
        return "\n\n".join(lines)

    def _format_evidence(self, items: list[EvidenceItem]) -> str:
        """Format evidence items into a compact prompt block."""
        if not items:
            return "- None"
        lines = []
        for item in items:
            parts = [
                f"evidence_id: {item.evidence_id}",
                f"source_type: {item.source_type}",
                f"normalized_claim: {item.normalized_claim}",
            ]
            if item.quoted_snippet:
                snippet = item.quoted_snippet[:200]
                parts.append(f"snippet: {snippet}")
            if item.source_date:
                parts.append(f"date: {item.source_date}")
            lines.append("\n".join(parts))
        return "\n\n".join(lines)

    @staticmethod
    def _parse_provenance(raw: str) -> ProvenanceTag:
        """Map an LLM-returned provenance string to a ProvenanceTag enum."""
        mapping = {
            "SOURCED": ProvenanceTag.SOURCED,
            "ASSUMPTION": ProvenanceTag.ASSUMPTION,
            "DERIVED": ProvenanceTag.DERIVED,
        }
        return mapping.get(raw, ProvenanceTag.ASSUMPTION)

    @staticmethod
    def _format_assumptions(assumptions: list[Assumption]) -> str:
        """Format assumptions into a compact prompt block."""
        if not assumptions:
            return "- None"
        lines = []
        for a in assumptions:
            parts = [
                f"assumption_id: {a.assumption_id}",
                f"description: {a.description}",
                f"value: {a.value}",
                f"provenance: {a.provenance.value if hasattr(a.provenance, 'value') else a.provenance}",
            ]
            if a.source_evidence_id:
                parts.append(f"source_evidence_id: {a.source_evidence_id}")
            lines.append("\n".join(parts))
        return "\n\n".join(lines)

    @staticmethod
    def _format_scenario_summary(scenario_table: list[ScenarioRow]) -> str:
        """Format scenario table rows into a compact prompt block."""
        if not scenario_table:
            return "- None"
        lines = []
        for row in scenario_table:
            lines.append(
                f"{row.metric}: base={row.base} bull={row.bull} bear={row.bear} ({row.unit})"
            )
        return "\n".join(lines)

    def _ticker_from_assumptions(self, assumptions: list[Assumption]) -> str:
        """Return the ticker for the current build run.

        Uses the ticker stored during ``build()``, falling back to 'UNKNOWN'.
        """
        return self._ticker or "UNKNOWN"

    @staticmethod
    def _to_numeric(val: Any) -> float | str:
        """Coerce a value to float if possible, otherwise return as string."""
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            # Strip common formatting: "$", "%", ",", spaces
            cleaned = val.replace("$", "").replace(",", "").replace("%", "").strip()
            try:
                return float(cleaned)
            except (ValueError, TypeError):
                return val
        return str(val)
