"""
Machine-readable schemas for every core artifact produced by the v2 research pipeline.

Design rules from the spec:
  - Every output number must map to a cited source, an analyst assumption, or a modeled transformation.
  - No orphan numbers.
  - Every important claim must have provenance.
  - Explicit labels: SOURCED | ASSUMPTION | DERIVED | UNVERIFIED
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ProvenanceTag(str, enum.Enum):
    SOURCED = "SOURCED"
    ASSUMPTION = "ASSUMPTION"
    DERIVED = "DERIVED"
    UNVERIFIED = "UNVERIFIED"


class Scenario(str, enum.Enum):
    BASE = "base"
    BULL = "bull"
    BEAR = "bear"


class SkillType(str, enum.Enum):
    PREFERENCE = "preference"
    PROCESS = "process"
    DOMAIN = "domain"


class JobStatus(str, enum.Enum):
    CREATED = "created"
    HYPOTHESIS = "hypothesis"
    EVIDENCE = "evidence"
    MODELING = "modeling"
    DEBATE = "debate"
    REPORTING = "reporting"
    POST_RUN = "post_run"
    COMPLETED = "completed"
    FAILED = "failed"


class ChallengeRole(str, enum.Enum):
    BULL_ADVOCATE = "bull_advocate"
    BEAR_ADVOCATE = "bear_advocate"
    RISK_OFFICER = "risk_officer"
    METHOD_AUDITOR = "method_auditor"


class EvalVerdict(str, enum.Enum):
    PROMOTED = "promoted"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


# ---------------------------------------------------------------------------
# Hypothesis Lab artifacts
# ---------------------------------------------------------------------------


@dataclass
class Claim:
    """An individual claim decomposed from the user thesis."""

    claim_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str = ""
    parent_claim_id: str | None = None
    confidence: float = 0.0  # 0-1
    provenance: ProvenanceTag = ProvenanceTag.UNVERIFIED
    disconfirmation_test: str = ""
    status: str = "open"  # open | supported | refuted | uncertain


@dataclass
class FalsificationEntry:
    """What evidence would falsify a claim."""

    claim_id: str = ""
    falsifying_condition: str = ""
    evidence_search_hint: str = ""
    found: bool | None = None  # None = not yet checked


@dataclass
class Hypothesis:
    """Top-level hypothesis artifact — the central thesis object."""

    job_id: str = ""
    ticker: str = ""
    user_thesis: str = ""
    claims: list[Claim] = field(default_factory=list)
    falsification_map: list[FalsificationEntry] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Evidence Engine artifacts
# ---------------------------------------------------------------------------


@dataclass
class EvidenceItem:
    """A single piece of evidence with full provenance."""

    evidence_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    source_type: str = ""  # filing | transcript | news | estimate | alt_data | note
    source_date: str = ""
    source_url: str = ""
    quoted_snippet: str = ""
    normalized_claim: str = ""
    linked_claim_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    provenance: ProvenanceTag = ProvenanceTag.SOURCED
    contradiction_tags: list[str] = field(default_factory=list)
    stale: bool = False


@dataclass
class Contradiction:
    """A detected conflict between two evidence items or claims."""

    evidence_id_a: str = ""
    evidence_id_b: str = ""
    description: str = ""
    resolution: str = ""  # empty until resolved
    severity: str = "medium"  # low | medium | high


@dataclass
class EvidenceRegistry:
    """Full evidence set for a research job."""

    job_id: str = ""
    items: list[EvidenceItem] = field(default_factory=list)
    contradictions: list[Contradiction] = field(default_factory=list)
    source_coverage: dict[str, int] = field(
        default_factory=dict
    )  # source_type -> count
    collected_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Modeling Engine artifacts
# ---------------------------------------------------------------------------


@dataclass
class Assumption:
    """A single modeling assumption with explicit tagging."""

    assumption_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    value: Any = None
    provenance: ProvenanceTag = ProvenanceTag.ASSUMPTION
    source_evidence_id: str | None = None
    sensitivity_rank: int | None = None  # 1 = most sensitive


@dataclass
class ScenarioRow:
    """One row in the scenario table."""

    metric: str = ""
    base: float | str = 0.0
    bull: float | str = 0.0
    bear: float | str = 0.0
    unit: str = ""
    provenance: ProvenanceTag = ProvenanceTag.DERIVED


@dataclass
class ValuationBridge:
    """Step-by-step build from revenue to target price."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    # Each step: { "label": str, "value": float, "provenance": ProvenanceTag, "note": str }


@dataclass
class ModelState:
    """Full model output for a research job."""

    job_id: str = ""
    assumptions: list[Assumption] = field(default_factory=list)
    scenario_table: list[ScenarioRow] = field(default_factory=list)
    valuation_bridge: ValuationBridge = field(default_factory=ValuationBridge)
    built_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Debate Engine artifacts
# ---------------------------------------------------------------------------


@dataclass
class ChallengeEntry:
    """A single objection or challenge raised during adversarial review."""

    challenge_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    role: ChallengeRole = ChallengeRole.BEAR_ADVOCATE
    target_claim_id: str = ""
    objection: str = ""
    severity: str = "medium"  # low | medium | high
    resolution: str = ""
    status: str = "open"  # open | accepted | dismissed | revised


@dataclass
class RevisionRequest:
    """A requested change to hypothesis, model, or report."""

    target_module: str = ""  # hypothesis | model | report
    target_field: str = ""
    requested_change: str = ""
    reason: str = ""
    applied: bool = False


@dataclass
class DebateResult:
    """Full debate / challenge output for a job."""

    job_id: str = ""
    challenges: list[ChallengeEntry] = field(default_factory=list)
    revision_requests: list[RevisionRequest] = field(default_factory=list)
    red_team_findings: list[dict[str, str]] = field(default_factory=list)
    debated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Skill Memory artifacts
# ---------------------------------------------------------------------------


@dataclass
class Skill:
    """A reusable analyst skill."""

    skill_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = ""
    skill_type: SkillType = SkillType.PROCESS
    version: int = 1
    description: str = ""
    content: str = ""  # the actual skill body / instructions
    source_job_ids: list[str] = field(default_factory=list)
    usage_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Self-Improvement artifacts
# ---------------------------------------------------------------------------


@dataclass
class EvalMetrics:
    """Immediate quality metrics scored after a run (spec section 6A)."""

    factual_grounding: float = 0.0  # % claims linked to evidence
    citation_support_rate: float = 0.0  # % nontrivial statements with source
    internal_consistency: float = 0.0  # contradiction score (lower = better)
    coverage: float = 0.0  # topic coverage score
    analyst_usefulness: float = 0.0  # human/LLM judge score
    overclaiming_penalty: float = 0.0  # confidence not justified by evidence


@dataclass
class WorkflowVariant:
    """A candidate mutation of the research workflow."""

    variant_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_variant_id: str | None = None
    mutated_target: str = ""  # e.g. "hypothesis_decomposition_prompt"
    config_diff: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class EvalResult:
    """Result of evaluating a workflow variant against a benchmark suite."""

    variant_id: str = ""
    benchmark_suite: str = ""
    baseline_metrics: EvalMetrics = field(default_factory=EvalMetrics)
    candidate_metrics: EvalMetrics = field(default_factory=EvalMetrics)
    verdict: EvalVerdict = EvalVerdict.INCONCLUSIVE
    delta_summary: dict[str, float] = field(default_factory=dict)
    evaluated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Orchestrator / Job metadata
# ---------------------------------------------------------------------------


@dataclass
class RunMeta:
    """Metadata for a single research job run."""

    job_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    ticker: str = ""
    user_thesis: str = ""
    status: JobStatus = JobStatus.CREATED
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    checkpoints: list[str] = field(default_factory=list)  # completed stages
    error: str | None = None
    eval_metrics: EvalMetrics | None = None
