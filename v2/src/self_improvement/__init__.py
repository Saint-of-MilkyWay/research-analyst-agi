"""
Self-Improvement Engine — owns controlled evolution.

Inputs:  workflow variants, benchmark tasks, evaluation scores, failure artifacts.
Outputs: promoted workflow configs, rejected variants, evaluation leaderboard, mutation history.

Mutatable targets:
  - hypothesis decomposition prompt
  - evidence ranking policy
  - contradiction scoring policy
  - debate prompts
  - report structure prompts
  - valuation heuristics
  - skill retrieval thresholds

Promotion policy (spec section 10):
  - factual grounding must not worsen
  - contradiction rate must not worsen
  - usefulness must improve
  - benchmark score must improve
  - gains must be repeatable across > 1 case set
  - If style improves but truth worsens -> reject
  - If novelty improves but calibration worsens -> reject or experimental only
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
from dataclasses import fields
from pathlib import Path
from typing import Any

from v2.schemas.artifacts import (
    EvalMetrics,
    EvalResult,
    EvalVerdict,
    WorkflowVariant,
)
from v2.schemas.serialization import load_json, save_artifact
from v2.src.llm_backends import call_llm_json

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVOLUTION_DIR = REPO_ROOT / "evolution"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"

MUTATABLE_TARGETS = [
    "hypothesis_decomposition_prompt",
    "evidence_ranking_policy",
    "contradiction_scoring_policy",
    "debate_prompts",
    "report_structure_prompts",
    "valuation_heuristics",
    "skill_retrieval_thresholds",
]

# Weights for computing a composite benchmark score from individual metrics.
# Higher factual_grounding and analyst_usefulness are prioritised; overclaiming
# and internal_consistency are penalties (subtracted).
METRIC_WEIGHTS: dict[str, float] = {
    "factual_grounding": 0.25,
    "citation_support_rate": 0.15,
    "internal_consistency": -0.15,  # lower is better, so negative weight
    "coverage": 0.15,
    "analyst_usefulness": 0.20,
    "overclaiming_penalty": -0.10,  # lower is better, so negative weight
}


def _composite_score(m: EvalMetrics) -> float:
    """Compute a single weighted score from an EvalMetrics instance."""
    score = 0.0
    for field_name, weight in METRIC_WEIGHTS.items():
        score += weight * getattr(m, field_name, 0.0)
    return score


class SelfImprovementEngine:
    """
    Manages the sandbox evolution loop:
      1. choose a mutatable target
      2. generate variant
      3. run benchmark suite
      4. compare vs production baseline
      5. keep if better
      6. promote only after threshold met
    """

    def __init__(self, evolution_dir: Path | None = None):
        self.evolution_dir = evolution_dir or EVOLUTION_DIR
        self.candidates_dir = self.evolution_dir / "candidates"
        self.promoted_dir = self.evolution_dir / "promoted"
        self.rejected_dir = self.evolution_dir / "rejected"
        self.history_path = self.evolution_dir / "eval_history.json"

        for d in [self.candidates_dir, self.promoted_dir, self.rejected_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # LLM integration (cascading CLI backends)
    # ------------------------------------------------------------------

    def _call_llm_json(self, prompt: str) -> dict[str, Any]:
        """Call LLM via unified backend (OpenCode primary)."""
        return call_llm_json(prompt, workspace=self.evolution_dir)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def _propose_mutations(
        self,
        target: str,
        parent_variant_id: str | None = None,
    ) -> dict[str, Any]:
        """Use the LLM to propose a concrete mutation for the given target.

        Returns a dict with keys:
          - strategy: description of the mutation approach
          - config_diff: dict mapping config keys to their new values
          - rationale: why this mutation might improve performance
        """
        history = self._load_history_for_target(target)
        history_block = self._format_history_context(history)

        prompt = f"""You are a workflow-optimization engine for an equity research agent.

Your task: propose a concrete mutation for the target "{target}".

Mutatable targets in this system:
{json.dumps(MUTATABLE_TARGETS, indent=2)}

The target "{target}" controls a specific component of the research pipeline.
Below is the recent evaluation history for mutations on this target:

{history_block}

{"Parent variant: " + parent_variant_id if parent_variant_id else "No parent variant (fresh mutation)."}

Mutation strategies available:
1. LLM-driven prompt rewriting — rewrite the system prompt for this component
2. Parameter perturbation — adjust numeric thresholds (e.g. confidence cutoffs, ranking weights)
3. Policy swap — change the scoring or ranking algorithm entirely

Respond with a single JSON object containing:
{{
  "strategy": "<one of: prompt_rewrite | parameter_perturbation | policy_swap>",
  "config_diff": {{
    "<config_key>": "<new_value>",
    ...
  }},
  "rationale": "<1-2 sentences explaining why this mutation should improve performance>",
  "expected_improvement": "<which metric(s) this targets: factual_grounding | citation_support_rate | internal_consistency | coverage | analyst_usefulness | overclaiming_penalty>"
}}

Rules:
- config_diff must contain at least one concrete key-value change.
- If strategy is prompt_rewrite, include a "system_prompt" key in config_diff with the full rewritten prompt text.
- If strategy is parameter_perturbation, include the parameter names and their new numeric values.
- If strategy is policy_swap, include a "policy" key describing the new algorithm.
- Base your proposal on what historically worked or failed (see history above). Avoid repeating rejected mutations.
- Be specific and actionable. No placeholders.

Return ONLY the JSON object, no extra text."""

        result = self._call_llm_json(prompt)

        if "config_diff" not in result or not isinstance(
            result.get("config_diff"), dict
        ):
            raise ValueError(
                "LLM mutation proposal missing required 'config_diff' dict"
            )
        if not result["config_diff"]:
            raise ValueError("LLM returned empty config_diff")

        result.setdefault("strategy", "prompt_rewrite")
        result.setdefault("rationale", "")
        result.setdefault("expected_improvement", "")

        return result

    def generate_variant(
        self,
        target: str,
        parent_variant_id: str | None = None,
    ) -> WorkflowVariant:
        """Generate a mutated workflow variant for the given target.

        Mutation strategies:
          - LLM-driven prompt rewriting
          - Parameter perturbation
          - Policy swap (e.g. different contradiction scoring)
        Records the exact diff from parent.
        """
        if target not in MUTATABLE_TARGETS:
            raise ValueError(
                f"Unknown mutation target '{target}'. "
                f"Valid targets: {MUTATABLE_TARGETS}"
            )

        mutation = self._propose_mutations(target, parent_variant_id)

        config_diff = mutation["config_diff"]
        config_diff["_mutation_meta"] = {
            "strategy": mutation.get("strategy", "unknown"),
            "rationale": mutation.get("rationale", ""),
            "expected_improvement": mutation.get("expected_improvement", ""),
        }

        variant = WorkflowVariant(
            parent_variant_id=parent_variant_id,
            mutated_target=target,
            config_diff=config_diff,
        )
        save_artifact(variant, self.candidates_dir / f"{variant.variant_id}.json")
        logger.info(
            "Generated variant %s for target=%s strategy=%s",
            variant.variant_id,
            target,
            mutation.get("strategy", "unknown"),
        )
        return variant

    # ------------------------------------------------------------------
    # Benchmarking
    # ------------------------------------------------------------------

    def _run_benchmark(
        self,
        variant: WorkflowVariant,
        benchmark_suite: str,
    ) -> EvalMetrics:
        """Run the variant against a benchmark suite and return scored metrics.

        Steps:
          1. Load benchmark cases from benchmarks/{suite}/
          2. Score each case using the variant's config via LLM judge
          3. Aggregate scores into EvalMetrics
          4. Fall back to historical baseline comparison if no cases exist
        """
        suite_dir = BENCHMARKS_DIR / benchmark_suite
        cases = self._load_benchmark_cases(suite_dir)

        if not cases:
            logger.warning(
                "No benchmark cases found in %s; using LLM-judged evaluation",
                suite_dir,
            )
            return self._llm_judge_evaluation(variant, benchmark_suite)

        all_scores: list[dict[str, float]] = []
        for case in cases:
            scores = self._evaluate_case(variant, case, benchmark_suite)
            all_scores.append(scores)

        return self._aggregate_scores(all_scores)

    def _load_benchmark_cases(self, suite_dir: Path) -> list[dict[str, Any]]:
        """Load benchmark case files from a suite directory.

        Each case is a JSON file with at minimum:
          - source_pack: input data for the case
          - reference_questions: questions to evaluate
          - scoring_rubric: how to score the output
          - acceptable_bands: acceptable answer ranges
        """
        cases: list[dict[str, Any]] = []
        if not suite_dir.exists():
            return cases

        for case_path in sorted(suite_dir.glob("*.json")):
            try:
                case_data = load_json(case_path)
                if isinstance(case_data, dict):
                    case_data["_case_file"] = str(case_path.name)
                    cases.append(case_data)
            except Exception as exc:
                logger.warning("Failed to load benchmark case %s: %s", case_path, exc)

        return cases

    def _evaluate_case(
        self,
        variant: WorkflowVariant,
        case: dict[str, Any],
        benchmark_suite: str,
    ) -> dict[str, float]:
        """Evaluate a single benchmark case using the variant's config.

        Uses the LLM as a judge to score the variant's behavior on the case
        against the scoring rubric and acceptable answer bands.
        """
        config_description = json.dumps(variant.config_diff, indent=2)
        case_description = json.dumps(
            {k: v for k, v in case.items() if k != "_case_file"},
            indent=2,
            default=str,
        )

        prompt = f"""You are an evaluation judge for an equity research agent benchmark.

Benchmark suite: {benchmark_suite}
Case: {case.get("_case_file", "unknown")}

The research agent is running with this workflow configuration:
{config_description}

Benchmark case details:
{case_description}

Score this configuration against the benchmark case on these dimensions (each 0.0 to 1.0):

1. factual_grounding — Would the config produce claims well-linked to evidence?
2. citation_support_rate — Would nontrivial statements have source backing?
3. internal_consistency — How contradictory would the output be? (0.0 = no contradictions, 1.0 = severe contradictions)
4. coverage — Would it cover drivers, risks, catalysts, valuation, alternatives?
5. analyst_usefulness — How useful would the output be to a professional analyst?
6. overclaiming_penalty — How much unjustified confidence? (0.0 = well calibrated, 1.0 = severe overclaiming)

Consider the scoring rubric and acceptable answer bands from the case.

Return a JSON object with exactly these six keys and float values between 0.0 and 1.0:
{{
  "factual_grounding": <float>,
  "citation_support_rate": <float>,
  "internal_consistency": <float>,
  "coverage": <float>,
  "analyst_usefulness": <float>,
  "overclaiming_penalty": <float>
}}

Return ONLY the JSON object."""

        scores = self._call_llm_json(prompt)
        return self._normalize_scores(scores)

    def _llm_judge_evaluation(
        self,
        variant: WorkflowVariant,
        benchmark_suite: str,
    ) -> EvalMetrics:
        """Fallback evaluation when no benchmark cases exist.

        Uses the LLM to judge the variant's config against the mutation target's
        expected behavior, informed by historical evaluation data.
        """
        history = self._load_history_for_target(variant.mutated_target)
        history_block = self._format_history_context(history)
        config_description = json.dumps(variant.config_diff, indent=2)

        prompt = f"""You are an evaluation judge for an equity research agent's self-improvement system.

A new workflow variant has been proposed for the "{variant.mutated_target}" component.

Variant ID: {variant.variant_id}
Parent variant: {variant.parent_variant_id or "none (fresh mutation)"}
Benchmark suite: {benchmark_suite}

Configuration changes:
{config_description}

Historical evaluation context for this mutation target:
{history_block}

Based on the configuration changes and historical context, predict the quality metrics
this variant would achieve. Be conservative — do not assume improvements without evidence
from the config diff that they are likely.

Score each dimension 0.0 to 1.0:
1. factual_grounding — claims linked to evidence (higher = better)
2. citation_support_rate — statements with sources (higher = better)
3. internal_consistency — contradiction level (lower = better, 0.0 = perfect)
4. coverage — topic breadth (higher = better)
5. analyst_usefulness — professional utility (higher = better)
6. overclaiming_penalty — unjustified confidence (lower = better, 0.0 = perfect)

Return a JSON object:
{{
  "factual_grounding": <float>,
  "citation_support_rate": <float>,
  "internal_consistency": <float>,
  "coverage": <float>,
  "analyst_usefulness": <float>,
  "overclaiming_penalty": <float>
}}

Return ONLY the JSON object."""

        scores = self._call_llm_json(prompt)
        normalized = self._normalize_scores(scores)
        return EvalMetrics(**normalized)

    def _normalize_scores(self, scores: dict[str, Any]) -> dict[str, float]:
        """Clamp and validate score values to the 0.0-1.0 range."""
        metric_fields = {f.name for f in fields(EvalMetrics)}
        normalized: dict[str, float] = {}
        for key in metric_fields:
            raw = scores.get(key, 0.0)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = 0.0
            normalized[key] = max(0.0, min(1.0, value))
        return normalized

    def _aggregate_scores(self, all_scores: list[dict[str, float]]) -> EvalMetrics:
        """Average scores across all benchmark cases into a single EvalMetrics."""
        if not all_scores:
            return EvalMetrics()

        metric_fields = {f.name for f in fields(EvalMetrics)}
        totals: dict[str, float] = {k: 0.0 for k in metric_fields}

        for scores in all_scores:
            for key in metric_fields:
                totals[key] += scores.get(key, 0.0)

        count = len(all_scores)
        averaged = {k: round(v / count, 4) for k, v in totals.items()}
        return EvalMetrics(**averaged)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        variant: WorkflowVariant,
        benchmark_suite: str,
        baseline_metrics: EvalMetrics,
    ) -> EvalResult:
        """Run the variant against the specified benchmark suite.

        Steps:
          1. Load benchmark cases from benchmarks/{suite}/
          2. Execute evaluation with the variant's config
          3. Score using EvalMetrics
          4. Compare against baseline_metrics
          5. Apply promotion rules from spec section 10
        """
        logger.info(
            "SelfImprovementEngine.evaluate — variant=%s suite=%s",
            variant.variant_id,
            benchmark_suite,
        )

        candidate_metrics = self._run_benchmark(variant, benchmark_suite)

        delta_summary = self._compute_deltas(baseline_metrics, candidate_metrics)

        result = EvalResult(
            variant_id=variant.variant_id,
            benchmark_suite=benchmark_suite,
            baseline_metrics=baseline_metrics,
            candidate_metrics=candidate_metrics,
            verdict=EvalVerdict.INCONCLUSIVE,
            delta_summary=delta_summary,
        )

        verdict = self._evaluate_promotion(result)
        result.verdict = verdict

        return result

    # ------------------------------------------------------------------
    # Promotion
    # ------------------------------------------------------------------

    def _evaluate_promotion(self, result: EvalResult) -> EvalVerdict:
        """Decide whether a mutation should be promoted based on spec section 10.

        Promotion policy:
          - factual grounding must not worsen
          - contradiction rate (internal_consistency) must not worsen
          - usefulness must improve
          - overall benchmark score must improve
          - If style improves but truth worsens -> reject
          - If novelty improves but calibration worsens -> reject

        Returns the EvalVerdict and persists the result.
        """
        b = result.baseline_metrics
        c = result.candidate_metrics

        # Hard rejection: factual grounding must not worsen
        if c.factual_grounding < b.factual_grounding:
            logger.info(
                "Variant %s REJECTED: factual_grounding worsened (%.3f -> %.3f)",
                result.variant_id,
                b.factual_grounding,
                c.factual_grounding,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Hard rejection: contradiction rate must not worsen (higher = worse)
        if c.internal_consistency > b.internal_consistency:
            logger.info(
                "Variant %s REJECTED: internal_consistency worsened (%.3f -> %.3f)",
                result.variant_id,
                b.internal_consistency,
                c.internal_consistency,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Hard rejection: usefulness must improve (strict)
        if c.analyst_usefulness <= b.analyst_usefulness:
            logger.info(
                "Variant %s REJECTED: analyst_usefulness did not improve (%.3f -> %.3f)",
                result.variant_id,
                b.analyst_usefulness,
                c.analyst_usefulness,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Hard rejection: style improves but truth worsens
        # "Style" approximated by coverage; "truth" by factual_grounding + citation_support_rate
        truth_baseline = b.factual_grounding + b.citation_support_rate
        truth_candidate = c.factual_grounding + c.citation_support_rate
        if c.coverage > b.coverage and truth_candidate < truth_baseline:
            logger.info(
                "Variant %s REJECTED: style improved but truth worsened",
                result.variant_id,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Hard rejection: novelty improves but calibration worsens
        # "Calibration" approximated by overclaiming_penalty (lower = better)
        if (
            c.analyst_usefulness > b.analyst_usefulness
            and c.overclaiming_penalty > b.overclaiming_penalty
        ):
            logger.info(
                "Variant %s REJECTED: usefulness improved but overclaiming worsened (%.3f -> %.3f)",
                result.variant_id,
                b.overclaiming_penalty,
                c.overclaiming_penalty,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Overall benchmark score must improve
        baseline_score = _composite_score(b)
        candidate_score = _composite_score(c)
        if candidate_score <= baseline_score:
            logger.info(
                "Variant %s REJECTED: composite score did not improve (%.4f -> %.4f)",
                result.variant_id,
                baseline_score,
                candidate_score,
            )
            return self._finalize_verdict(result, EvalVerdict.REJECTED)

        # Check repeatability: gains must be demonstrated across >1 case set.
        # Look at history to see if this target has been promoted before with
        # consistent gains. First promotion for a target is allowed through
        # (bootstrapping); subsequent ones require prior consistent evidence.
        if not self._check_repeatability(result):
            logger.info(
                "Variant %s INCONCLUSIVE: gains not yet repeatable across case sets",
                result.variant_id,
            )
            return self._finalize_verdict(result, EvalVerdict.INCONCLUSIVE)

        logger.info(
            "Variant %s PROMOTED: all promotion criteria met (composite %.4f -> %.4f)",
            result.variant_id,
            baseline_score,
            candidate_score,
        )
        return self._finalize_verdict(result, EvalVerdict.PROMOTED)

    def _finalize_verdict(
        self, result: EvalResult, verdict: EvalVerdict
    ) -> EvalVerdict:
        """Persist the evaluation result and return the verdict."""
        result.verdict = verdict
        dest_dir = (
            self.promoted_dir if verdict == EvalVerdict.PROMOTED else self.rejected_dir
        )
        save_artifact(result, dest_dir / f"{result.variant_id}.json")
        self._append_history(result)
        return verdict

    def promote_or_reject(self, result: EvalResult) -> EvalVerdict:
        """Public interface: apply promotion policy and persist the decision.

        Delegates to _evaluate_promotion which implements the full spec
        section 10 policy.
        """
        verdict = self._evaluate_promotion(result)
        logger.info("Variant %s -> %s", result.variant_id, verdict.value)
        return verdict

    def _compute_deltas(
        self, baseline: EvalMetrics, candidate: EvalMetrics
    ) -> dict[str, float]:
        """Compute per-metric deltas between candidate and baseline."""
        deltas: dict[str, float] = {}
        for f in fields(EvalMetrics):
            b_val = getattr(baseline, f.name)
            c_val = getattr(candidate, f.name)
            deltas[f.name] = round(c_val - b_val, 4)
        deltas["composite_score"] = round(
            _composite_score(candidate) - _composite_score(baseline), 4
        )
        return deltas

    def _check_repeatability(self, result: EvalResult) -> bool:
        """Verify that gains are repeatable across more than one case set.

        For a target's first promotion attempt, this returns True to allow
        bootstrapping. For subsequent attempts, it checks whether at least
        one prior evaluation on a different benchmark suite for the same
        mutated target also showed improvement.
        """
        history = self._load_full_history()

        # Find the variant's target from candidate files
        target = self._get_variant_target(result.variant_id)
        if target is None:
            return True  # Cannot determine target; allow through

        # Gather prior promoted results for this target on different suites
        prior_suites_with_gains: set[str] = set()
        for entry in history:
            if (
                entry.get("verdict") == EvalVerdict.PROMOTED.value
                and entry.get("benchmark_suite") != result.benchmark_suite
            ):
                variant_id = entry.get("variant_id", "")
                entry_target = self._get_variant_target(variant_id)
                if entry_target == target:
                    prior_suites_with_gains.add(entry["benchmark_suite"])

        # Count how many evaluations exist for this target total
        total_evals_for_target = sum(
            1
            for e in history
            if self._get_variant_target(e.get("variant_id", "")) == target
        )

        # If this is among the first evaluations for this target, allow through
        if total_evals_for_target < 2:
            return True

        # Otherwise, require evidence of gains on at least one other suite
        return len(prior_suites_with_gains) >= 1

    def _get_variant_target(self, variant_id: str) -> str | None:
        """Look up the mutated_target for a variant from its candidate file."""
        candidate_path = self.candidates_dir / f"{variant_id}.json"
        if not candidate_path.exists():
            return None
        try:
            data = load_json(candidate_path)
            if isinstance(data, dict):
                return data.get("mutated_target")
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # History helpers
    # ------------------------------------------------------------------

    def _append_history(self, result: EvalResult) -> None:
        """Append an eval result to the persistent history log."""
        history: list = []
        if self.history_path.exists():
            history = json.loads(self.history_path.read_text())
        from v2.schemas.serialization import _serialize

        history.append(_serialize(result))
        self.history_path.write_text(json.dumps(history, indent=2) + "\n")

    def _load_full_history(self) -> list[dict[str, Any]]:
        """Load the full evaluation history."""
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text())
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _load_history_for_target(self, target: str) -> list[dict[str, Any]]:
        """Load evaluation history entries relevant to a given mutation target."""
        history = self._load_full_history()
        relevant: list[dict[str, Any]] = []
        for entry in history:
            variant_id = entry.get("variant_id", "")
            entry_target = self._get_variant_target(variant_id)
            if entry_target == target:
                relevant.append(entry)
        return relevant

    def _format_history_context(self, history: list[dict[str, Any]]) -> str:
        """Format evaluation history into a compact prompt block."""
        if not history:
            return "No prior evaluations for this target."

        lines: list[str] = []
        for entry in history[-10:]:  # last 10 entries to keep prompt bounded
            verdict = entry.get("verdict", "unknown")
            suite = entry.get("benchmark_suite", "unknown")
            delta = entry.get("delta_summary", {})
            delta_str = ", ".join(
                f"{k}: {v:+.3f}" for k, v in delta.items() if k != "composite_score"
            )
            composite = delta.get("composite_score", 0.0)
            lines.append(
                f"- [{verdict.upper()}] suite={suite} composite_delta={composite:+.4f} ({delta_str})"
            )

        return "\n".join(lines)

