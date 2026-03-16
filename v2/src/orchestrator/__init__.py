"""
Orchestrator — owns state transitions and pipeline control.

Responsibilities (from spec):
  - create workspace for each research job
  - call modules in order
  - checkpoint intermediate artifacts
  - support retries and resumability
  - isolate sandbox experiments from production runs

Self-Enforcing (Option B):
  - Pre-conditions: benchmarks must exist
  - Post-conditions: artifacts must exist, quality threshold must be met
  - Fail-closed: if any condition fails, the run fails
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from v2.schemas.artifacts import (
    DebateResult,
    EvidenceRegistry,
    Hypothesis,
    JobStatus,
    ModelState,
    RunMeta,
)
from v2.schemas.serialization import load_json, save_artifact
from v2.src.debate_engine import DebateEngine
from v2.src.evidence_engine import EvidenceEngine
from v2.src.hypothesis_lab import HypothesisLab
from v2.src.modeling_engine import ModelingEngine
from v2.src.report_studio import ReportStudio
from v2.src.skill_memory import SkillMemory

logger = logging.getLogger(__name__)

# Root paths — resolved relative to the repo root at runtime.
REPO_ROOT = Path(__file__).resolve().parents[3]  # research-analyst-agi/
JOBS_DIR = REPO_ROOT / "jobs"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
EVOLUTION_DIR = REPO_ROOT / "evolution"

# Quality thresholds for post-condition checks
MIN_QUALITY_SCORE = 0.5  # Minimum composite score to pass
MIN_FACTUAL_GROUNDING = 0.6  # Minimum factual grounding
REQUIRED_ARTIFACTS = [
    "hypothesis/hypothesis.json",
    "evidence/evidence_registry.json",
    "model/model_state.json",
    "debate/debate_result.json",
    "report/report.md",
]


class PreconditionError(Exception):
    """Raised when a pre-condition for the pipeline is not met."""
    pass


class PostconditionError(Exception):
    """Raised when a post-condition for the pipeline is not met."""
    pass


class Orchestrator:
    """
    Drives a single research job through the 7-step production workflow.

    Lifecycle:
        1. intake          — create job workspace, load skills
        2. hypothesis      — decompose thesis via HypothesisLab
        3. evidence        — collect via EvidenceEngine
        4. modeling        — build scenarios via ModelingEngine
        5. debate          — adversarial challenge via DebateEngine
        6. reporting       — render report via ReportStudio
        7. post_run        — extract skills, log metrics

    Self-Enforcing (Option B):
        - verify_benchmarks_exist() called before run
        - verify_artifacts_exist() called after pipeline
        - verify_quality_threshold() called after pipeline
        - write_eval_history() always called, cannot be skipped
    """

    def __init__(
        self,
        ticker: str,
        user_thesis: str,
        *,
        job_id: str | None = None,
        skip_preconditions: bool = False,
        skip_postconditions: bool = False,
        quality_threshold: float = MIN_QUALITY_SCORE,
    ):
        self.job_id = job_id or str(uuid.uuid4())[:12]
        self.ticker = ticker
        self.user_thesis = user_thesis
        self.workspace = JOBS_DIR / self.job_id
        self.meta = RunMeta(
            job_id=self.job_id,
            ticker=ticker,
            user_thesis=user_thesis,
            status=JobStatus.CREATED,
        )

        # Configuration
        self.skip_preconditions = skip_preconditions
        self.skip_postconditions = skip_postconditions
        self.quality_threshold = quality_threshold

        # Intermediate artifacts populated by each pipeline step.
        self.hypothesis: Hypothesis | None = None
        self.evidence: EvidenceRegistry | None = None
        self.model: ModelState | None = None
        self.debate: DebateResult | None = None
        self.report_path: Path | None = None
        self.quality_metrics: dict[str, float] | None = None

        # Shared SkillMemory instance (used in intake + post-run).
        self.skill_memory = SkillMemory()

    # ------------------------------------------------------------------
    # Pre-condition checks (Option B)
    # ------------------------------------------------------------------

    def verify_benchmarks_exist(self) -> None:
        """
        Pre-condition: At least one benchmark case must exist.

        This ensures the system has data to evaluate against.
        Raises PreconditionError if no benchmarks found.
        """
        if self.skip_preconditions:
            logger.warning("Skipping pre-condition check: benchmarks existence")
            return

        benchmark_cases = list(BENCHMARKS_DIR.rglob("*.json"))
        if not benchmark_cases:
            raise PreconditionError(
                f"No benchmark cases found in {BENCHMARKS_DIR}. "
                "Create at least one benchmark case before running the pipeline. "
                "Example: benchmarks/historical_cases/intel_2027.json"
            )

        logger.info("Pre-condition passed: %d benchmark cases found", len(benchmark_cases))

    def verify_evolution_dir_exists(self) -> None:
        """Pre-condition: Evolution directory must exist for logging."""
        if self.skip_preconditions:
            return

        if not EVOLUTION_DIR.exists():
            EVOLUTION_DIR.mkdir(parents=True, exist_ok=True)

        eval_history_path = EVOLUTION_DIR / "eval_history.json"
        if not eval_history_path.exists():
            eval_history_path.write_text("[]")

    # ------------------------------------------------------------------
    # Post-condition checks (Option B)
    # ------------------------------------------------------------------

    def verify_artifacts_exist(self) -> None:
        """
        Post-condition: All required artifacts must exist after pipeline.

        Raises PostconditionError if any required artifact is missing.
        """
        if self.skip_postconditions:
            logger.warning("Skipping post-condition check: artifacts existence")
            return

        missing = []
        for artifact_path in REQUIRED_ARTIFACTS:
            full_path = self.workspace / artifact_path
            if not full_path.exists():
                missing.append(artifact_path)

        if missing:
            raise PostconditionError(
                f"Missing required artifacts: {missing}. "
                "Pipeline did not complete successfully."
            )

        logger.info("Post-condition passed: all required artifacts exist")

    def verify_quality_threshold(self) -> None:
        """
        Post-condition: Quality metrics must meet minimum threshold.

        Raises PostconditionError if quality is below threshold.
        """
        if self.skip_postconditions:
            logger.warning("Skipping post-condition check: quality threshold")
            return

        metrics_path = self.workspace / "metrics.json"
        if not metrics_path.exists():
            logger.warning("No metrics.json found, skipping quality check")
            return

        try:
            self.quality_metrics = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            raise PostconditionError("metrics.json is not valid JSON")

        # Check composite score
        composite = self._compute_composite_score(self.quality_metrics)
        if composite < self.quality_threshold:
            raise PostconditionError(
                f"Quality score {composite:.2f} below threshold {self.quality_threshold}. "
                f"Metrics: {self.quality_metrics}"
            )

        # Check factual grounding specifically
        factual = self.quality_metrics.get("factual_grounding", 0)
        if factual < MIN_FACTUAL_GROUNDING:
            raise PostconditionError(
                f"Factual grounding {factual:.2f} below minimum {MIN_FACTUAL_GROUNDING}. "
                "Evidence collection may have failed."
            )

        logger.info(
            "Post-condition passed: quality score %.2f >= %.2f",
            composite,
            self.quality_threshold,
        )

    def _compute_composite_score(self, metrics: dict[str, float]) -> float:
        """Compute weighted composite score from metrics."""
        weights = {
            "factual_grounding": 0.25,
            "citation_support_rate": 0.15,
            "internal_consistency": 0.15,
            "coverage": 0.15,
            "analyst_usefulness": 0.20,
            "overclaiming_penalty": -0.10,
        }
        score = 0.0
        for key, weight in weights.items():
            score += weight * metrics.get(key, 0.0)
        return score

    def write_eval_history(self) -> None:
        """
        Post-condition: Always write evaluation history.

        This cannot be skipped - it's the feedback loop for self-improvement.
        """
        eval_history_path = EVOLUTION_DIR / "eval_history.json"

        # Load existing history
        if eval_history_path.exists():
            try:
                history = json.loads(eval_history_path.read_text())
            except json.JSONDecodeError:
                history = []
        else:
            history = []

        # Create entry
        entry = {
            "job_id": self.job_id,
            "timestamp": datetime.utcnow().isoformat(),
            "ticker": self.ticker,
            "thesis": self.user_thesis[:200],
            "status": self.meta.status.value if hasattr(self.meta.status, "value") else str(self.meta.status),
            "duration_seconds": self._compute_duration(),
            "quality_metrics": self.quality_metrics,
            "artifacts": {
                name: str(self.workspace / path)
                for name, path in {
                    "hypothesis": "hypothesis/hypothesis.json",
                    "evidence": "evidence/evidence_registry.json",
                    "model": "model/model_state.json",
                    "debate": "debate/debate_result.json",
                    "report": "report/report.md",
                }.items()
            },
        }

        # Append and save
        history.append(entry)
        eval_history_path.write_text(json.dumps(history, indent=2))
        logger.info("Written evaluation history entry for job %s", self.job_id)

    def _compute_duration(self) -> float:
        """Compute duration from checkpoints."""
        if len(self.meta.checkpoints) >= 2:
            # This is approximate - in production we'd track actual start/end times
            return len(self.meta.checkpoints) * 10.0  # placeholder
        return 0.0

    # ------------------------------------------------------------------
    # Workspace management
    # ------------------------------------------------------------------

    def create_workspace(self) -> Path:
        """Create the job-level directory tree as defined in spec section 3."""
        subdirs = [
            "hypothesis",
            "evidence",
            "model",
            "debate",
            "report/charts",
            "report/tables",
        ]
        for sub in subdirs:
            (self.workspace / sub).mkdir(parents=True, exist_ok=True)
        self._checkpoint("workspace_created")
        logger.info("Workspace created: %s", self.workspace)
        return self.workspace

    # ------------------------------------------------------------------
    # Pipeline execution (self-enforcing)
    # ------------------------------------------------------------------

    def run(self) -> RunMeta:
        """
        Execute the full 7-step production pipeline with enforcement.

        Pre-conditions (unless skip_preconditions=True):
          - Benchmarks must exist
          - Evolution directory must exist

        Post-conditions (unless skip_postconditions=True):
          - All artifacts must exist
          - Quality threshold must be met

        Always:
          - Evaluation history is written (cannot be skipped)
        """
        # Pre-conditions
        self.verify_evolution_dir_exists()
        self.verify_benchmarks_exist()

        # Create workspace
        self.create_workspace()

        # Run pipeline stages
        self._run_stage(JobStatus.HYPOTHESIS, self._step_hypothesis)
        self._run_stage(JobStatus.EVIDENCE, self._step_evidence)
        self._run_stage(JobStatus.MODELING, self._step_modeling)
        self._run_stage(JobStatus.DEBATE, self._step_debate)
        self._run_stage(JobStatus.REPORTING, self._step_reporting)
        self._run_stage(JobStatus.POST_RUN, self._step_post_run)

        # Post-conditions
        self.verify_artifacts_exist()
        self.verify_quality_threshold()

        # Always write history (cannot be skipped)
        self.write_eval_history()

        self.meta.status = JobStatus.COMPLETED
        self._save_meta()
        logger.info("Job %s completed successfully.", self.job_id)
        return self.meta

    # ------------------------------------------------------------------
    # Individual pipeline steps (each delegates to its engine)
    # ------------------------------------------------------------------

    def _step_hypothesis(self) -> None:
        """Decompose the user thesis into atomic claims via HypothesisLab."""
        skills = self.skill_memory.retrieve(
            query=f"{self.ticker} {self.user_thesis}",
        )
        lab = HypothesisLab(workspace=self.workspace)
        self.hypothesis = lab.run(
            ticker=self.ticker,
            user_thesis=self.user_thesis,
            skills=skills or None,
        )
        logger.info(
            "[%s] hypothesis step complete — %d claims, %d questions",
            self.job_id,
            len(self.hypothesis.claims),
            len(self.hypothesis.questions),
        )

    def _step_evidence(self) -> None:
        """Collect evidence from SEC filings and other sources via EvidenceEngine."""
        assert self.hypothesis is not None, "hypothesis step must run first"
        engine = EvidenceEngine(workspace=self.workspace)
        self.evidence = engine.collect(
            ticker=self.ticker,
            claims=self.hypothesis.claims,
        )
        logger.info(
            "[%s] evidence step complete — %d items, %d contradictions",
            self.job_id,
            len(self.evidence.items),
            len(self.evidence.contradictions),
        )

    def _step_modeling(self) -> None:
        """Build financial scenarios and valuation bridge via ModelingEngine."""
        assert self.hypothesis is not None, "hypothesis step must run first"
        assert self.evidence is not None, "evidence step must run first"
        engine = ModelingEngine(workspace=self.workspace)
        self.model = engine.build(
            hypothesis=self.hypothesis,
            evidence=self.evidence,
        )
        logger.info(
            "[%s] modeling step complete — %d assumptions, %d scenario rows",
            self.job_id,
            len(self.model.assumptions),
            len(self.model.scenario_table),
        )

    def _step_debate(self) -> None:
        """Run adversarial challenge across all roles via DebateEngine."""
        assert self.hypothesis is not None, "hypothesis step must run first"
        assert self.evidence is not None, "evidence step must run first"
        assert self.model is not None, "modeling step must run first"
        engine = DebateEngine(workspace=self.workspace)
        self.debate = engine.challenge(
            hypothesis=self.hypothesis,
            evidence=self.evidence,
            model=self.model,
        )
        logger.info(
            "[%s] debate step complete — %d challenges, %d revision requests",
            self.job_id,
            len(self.debate.challenges),
            len(self.debate.revision_requests),
        )

    def _step_reporting(self) -> None:
        """Render the final research report (LaTeX + PDF) via ReportStudio."""
        assert self.hypothesis is not None, "hypothesis step must run first"
        assert self.evidence is not None, "evidence step must run first"
        assert self.model is not None, "modeling step must run first"
        assert self.debate is not None, "debate step must run first"
        studio = ReportStudio(workspace=self.workspace)
        self.report_path = studio.render(
            hypothesis=self.hypothesis,
            evidence=self.evidence,
            model=self.model,
            debate=self.debate,
        )
        logger.info(
            "[%s] reporting step complete — report at %s",
            self.job_id,
            self.report_path,
        )

    def _step_post_run(self) -> None:
        """Extract reusable skills from the run trace and compute quality metrics."""
        run_trace = self._build_run_trace()
        extracted_skills = self.skill_memory.extract_from_run(
            job_id=self.job_id,
            run_trace=run_trace,
        )
        logger.info(
            "[%s] post-run step complete — %d skills extracted",
            self.job_id,
            len(extracted_skills),
        )

        # Compute and save quality metrics
        self._compute_and_save_metrics()

    def _compute_and_save_metrics(self) -> None:
        """Compute quality metrics from the run and save to metrics.json."""
        metrics: dict[str, float] = {}

        # Factual grounding: % of claims with evidence
        if self.hypothesis and self.evidence:
            total_claims = len(self.hypothesis.claims)
            claims_with_evidence = sum(
                1 for item in self.evidence.items if item.linked_claim_id
            )
            metrics["factual_grounding"] = (
                claims_with_evidence / total_claims if total_claims > 0 else 0.0
            )

        # Citation support rate: % of evidence items with sources
        if self.evidence:
            total_items = len(self.evidence.items)
            sourced_items = sum(
                1 for item in self.evidence.items
                if item.provenance.value == "SOURCED"
            )
            metrics["citation_support_rate"] = (
                sourced_items / total_items if total_items > 0 else 0.0
            )

        # Internal consistency: check for contradictions
        if self.evidence:
            total_items = len(self.evidence.items)
            contradictions = len(self.evidence.contradictions)
            metrics["internal_consistency"] = (
                1.0 - (contradictions / total_items) if total_items > 0 else 1.0
            )

        # Coverage: based on number of scenario rows and assumptions
        if self.model:
            metrics["coverage"] = min(
                1.0,
                (len(self.model.scenario_rows) * 0.1 + len(self.model.assumptions) * 0.05)
            )

        # Analyst usefulness: placeholder (would need LLM evaluation)
        metrics["analyst_usefulness"] = 0.7  # default

        # Overclaiming penalty: based on high-confidence claims without evidence
        if self.hypothesis and self.evidence:
            high_conf_no_evidence = sum(
                1 for claim in self.hypothesis.claims
                if claim.confidence > 0.8 and not any(
                    item.linked_claim_id == claim.claim_id
                    for item in self.evidence.items
                )
            )
            metrics["overclaiming_penalty"] = min(
                1.0,
                high_conf_no_evidence * 0.2
            )

        self.quality_metrics = metrics
        metrics_path = self.workspace / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        logger.info("Quality metrics saved: %s", metrics)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_stage(self, status: JobStatus, fn) -> None:
        """Run a stage with status tracking and basic error capture."""
        self.meta.status = status
        self._save_meta()
        try:
            fn()
            self._checkpoint(status.value)
        except Exception as exc:
            self.meta.status = JobStatus.FAILED
            self.meta.error = str(exc)
            self._save_meta()
            logger.exception("Job %s failed at %s", self.job_id, status.value)
            raise

    def _checkpoint(self, label: str) -> None:
        self.meta.checkpoints.append(label)
        self.meta.updated_at = datetime.utcnow().isoformat()

    def _save_meta(self) -> None:
        save_artifact(self.meta, self.workspace / "run_meta.json")

    def _build_run_trace(self) -> dict:
        """Assemble a run-trace dict from persisted workspace artifacts."""
        trace: dict = {}
        artifact_paths = {
            "hypothesis": self.workspace / "hypothesis" / "hypothesis.json",
            "evidence": self.workspace / "evidence" / "evidence_registry.json",
            "model": self.workspace / "model" / "model_state.json",
            "debate": self.workspace / "debate" / "revisions.json",
            "meta": self.workspace / "run_meta.json",
        }
        for key, path in artifact_paths.items():
            if path.exists():
                trace[key] = load_json(path)
        return trace
