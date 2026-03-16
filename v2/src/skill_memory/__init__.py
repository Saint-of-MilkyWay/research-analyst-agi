"""
Skill Memory Layer — owns reusable analyst skill extraction.

Inputs:  successful runs, user feedback, challenge/revision traces, historical conversations.
Outputs: versioned skills, retrieval index, skill usage stats.

Skill types:
  1. Preference skills — report tone, format preferences, preferred table style
  2. Process skills    — how to falsify a thesis, how to check guidance
  3. Domain skills     — semis capex analysis, SaaS cohort quality, banks NIM sensitivity

Rules:
  - Extract when: workflow repeats, user gives stable feedback, challenge pattern reusable.
  - Do NOT extract when: one-off, purely cosmetic, low-confidence, unsupported reasoning.
  - Merge policy: update existing > version bump > preserve provenance. Avoid duplicates.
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
from datetime import datetime
from pathlib import Path
from typing import Any

from v2.schemas.artifacts import Skill, SkillType
from v2.schemas.serialization import load_json, save_artifact

logger = logging.getLogger(__name__)

# Root skills directory
REPO_ROOT = Path(__file__).resolve().parents[3]
SKILLS_DIR = REPO_ROOT / "skills"

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SKILL_EXTRACTION_PROMPT = """
You are an expert equity research process analyst. Analyze the following
completed research run trace and optional user feedback. Extract reusable
analyst skills that could improve future research runs.

Run trace:
{run_trace}

User feedback:
{user_feedback}

Extraction rules — extract a skill ONLY when:
  - A workflow pattern was repeated successfully across claims or steps.
  - User gave stable, positive feedback about an approach.
  - A challenge/revision pattern is clearly reusable for other tickers or theses.
  - A domain-specific analytical technique was applied effectively.

Do NOT extract when:
  - The pattern is one-off or purely cosmetic.
  - Confidence in the reasoning is low or unsupported by evidence.
  - The pattern is too generic to be useful (e.g., "do good research").

For each extracted skill provide:
  - name: Short descriptive name (e.g., "SaaS cohort retention analysis")
  - skill_type: One of "preference", "process", or "domain"
  - description: One-sentence summary of when and why to use this skill
  - content: Detailed instructions an analyst would follow to apply this skill

Respond in JSON:
{{
  "skills": [
    {{
      "name": "...",
      "skill_type": "process",
      "description": "...",
      "content": "..."
    }}
  ],
  "extraction_rationale": "Brief explanation of why these skills were extracted"
}}

If no reusable skills are found, return {{"skills": [], "extraction_rationale": "..."}}.
""".strip()

SKILL_SIMILARITY_PROMPT = """
You are a skill deduplication engine. Compare the candidate skill against
existing skills and determine if the candidate is a near-duplicate or
significant update to any existing skill.

Candidate skill:
  Name: {candidate_name}
  Type: {candidate_type}
  Description: {candidate_description}
  Content: {candidate_content}

Existing skills:
{existing_skills}

Respond in JSON:
{{
  "match_found": true or false,
  "matched_skill_id": "id of the matching existing skill or empty string",
  "merge_action": "update" or "new",
  "merged_content": "If update, provide the merged content combining both. If new, copy candidate content.",
  "merged_description": "Updated description if merging, otherwise candidate description."
}}
""".strip()


class SkillMemory:
    """
    Manages extraction, versioning, retrieval, and merging of analyst skills.
    """

    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = skills_dir or SKILLS_DIR
        self.user_dir = self.skills_dir / "user"
        self.common_dir = self.skills_dir / "common"
        self.user_dir.mkdir(parents=True, exist_ok=True)
        self.common_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # LLM infrastructure (same pattern as HypothesisLab / ModelingEngine)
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
                        os.environ.get("SKILL_MEMORY_OPENAI_MODEL", "gpt-4.1-mini"),
                        "-g",
                        "user",
                        prompt,
                    ],
                )
            )

        last_error: Exception | None = None
        for backend, command in candidates:
            try:
                logger.info("SkillMemory: calling LLM backend=%s", backend)
                if backend == "codex":
                    stdout = self._run_with_pty(command, timeout=180)
                else:
                    completed = subprocess.run(
                        command,
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    stdout = completed.stdout
                return self._extract_json_object(stdout)
            except Exception as exc:
                logger.warning("SkillMemory: LLM backend %s failed: %s", backend, exc)
                last_error = exc

        raise RuntimeError(
            "No usable LLM backend available for SkillMemory"
            if last_error is None
            else f"All LLM backends failed: {last_error}"
        )

    def _run_with_pty(self, command: list[str], timeout: int) -> str:
        """Run an interactive CLI under a pseudo-terminal and capture its output."""
        master_fd, slave_fd = pty.openpty()
        try:
            process = subprocess.Popen(
                command,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                text=False,
                close_fds=True,
            )
            os.close(slave_fd)
            chunks: list[bytes] = []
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
                timeout -= 0.5  # type: ignore[assignment]
                if timeout <= 0:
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
        """Extract the largest valid JSON dictionary from the model output."""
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

        expected_keys = {
            "skills",
            "extraction_rationale",
            "match_found",
            "merge_action",
        }
        weighted_candidates: list[tuple[int, dict[str, Any]]] = []
        for c in candidates:
            weight = len(c.keys())
            if any(k in c for k in expected_keys):
                # Penalize template-like content where values are placeholders
                if "skills" in c and isinstance(c["skills"], list):
                    if any(
                        isinstance(s, dict) and s.get("name") == "..."
                        for s in c["skills"]
                    ):
                        weight -= 5000
                    else:
                        weight += 1000
                else:
                    weight += 1000
            weighted_candidates.append((weight, c))

        return max(weighted_candidates, key=lambda x: x[0])[1]

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        skill_types: list[SkillType] | None = None,
        top_k: int = 5,
    ) -> list[Skill]:
        """
        Retrieve skills relevant to *query* using keyword-based relevance scoring.

        Scores each stored skill by token overlap between the query and the
        skill's name, description, and content fields. Filters by skill_type
        if specified. Increments usage_count on each returned skill and
        persists the updated count. Returns up to *top_k* results ranked by
        descending relevance.
        """
        logger.info("SkillMemory.retrieve — query=%r", query[:80])
        all_skills = self._load_all_skills()
        if not all_skills:
            logger.info("SkillMemory.retrieve — no stored skills found")
            return []

        # Filter by type if requested
        if skill_types:
            type_values = {t.value for t in skill_types}
            all_skills = [s for s in all_skills if s.skill_type.value in type_values]

        if not all_skills:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return all_skills[:top_k]

        scored: list[tuple[float, Skill]] = []
        for skill in all_skills:
            score = self._relevance_score(query_tokens, skill)
            scored.append((score, skill))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Only return skills with a positive relevance signal
        results: list[Skill] = []
        for score, skill in scored[:top_k]:
            if score <= 0.0:
                break
            skill.usage_count += 1
            skill.updated_at = datetime.utcnow().isoformat()
            self.save_skill(skill)
            results.append(skill)

        logger.info(
            "SkillMemory.retrieve — returning %d skills (top score=%.3f)",
            len(results),
            scored[0][0] if scored else 0.0,
        )
        return results

    def _relevance_score(self, query_tokens: set[str], skill: Skill) -> float:
        """
        Compute relevance score between query tokens and a skill.

        Weights: name (3x), description (2x), content (1x).
        Score is the weighted Jaccard-like overlap normalized by query size.
        """
        name_tokens = self._tokenize(skill.name)
        desc_tokens = self._tokenize(skill.description)
        content_tokens = self._tokenize(skill.content)

        name_overlap = len(query_tokens & name_tokens)
        desc_overlap = len(query_tokens & desc_tokens)
        content_overlap = len(query_tokens & content_tokens)

        weighted_hits = (
            (name_overlap * 3.0) + (desc_overlap * 2.0) + (content_overlap * 1.0)
        )
        return weighted_hits / len(query_tokens)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Lowercase tokenize, removing short tokens and stopwords."""
        stopwords = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "shall",
            "can",
            "of",
            "in",
            "to",
            "for",
            "with",
            "on",
            "at",
            "from",
            "by",
            "as",
            "or",
            "and",
            "but",
            "if",
            "not",
            "no",
            "so",
            "it",
            "its",
            "this",
            "that",
            "these",
            "those",
            "then",
            "than",
        }
        words = re.findall(r"[a-z0-9]+", text.lower())
        return {w for w in words if len(w) > 2 and w not in stopwords}

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_from_run(
        self,
        job_id: str,
        run_trace: dict,
        user_feedback: str | None = None,
    ) -> list[Skill]:
        """
        Analyze a completed run to extract reusable skills via LLM.

        The LLM evaluates the run trace against extraction criteria:
          - Workflow repeated successfully → extract
          - User gave stable feedback → extract
          - Challenge/revision pattern reusable → extract
          - One-off or cosmetic → skip
          - Low confidence or unsupported reasoning → skip

        Each extracted skill is passed through merge_or_update to avoid
        duplicates, then persisted. Returns the list of new or updated skills.
        """
        logger.info("SkillMemory.extract_from_run — job=%s", job_id)

        # Truncate the run trace to avoid exceeding LLM context limits
        trace_text = json.dumps(run_trace, indent=1, default=str)
        max_trace_chars = 12_000
        if len(trace_text) > max_trace_chars:
            trace_text = trace_text[:max_trace_chars] + "\n... [truncated]"

        feedback_text = (
            user_feedback.strip() if user_feedback else "No user feedback provided."
        )

        prompt = SKILL_EXTRACTION_PROMPT.format(
            run_trace=trace_text,
            user_feedback=feedback_text,
        )

        try:
            payload = self._call_llm_json(prompt)
        except RuntimeError as exc:
            logger.error("SkillMemory.extract_from_run — LLM call failed: %s", exc)
            return []

        rationale = payload.get("extraction_rationale", "")
        logger.info("SkillMemory extraction rationale: %s", rationale)

        raw_skills = payload.get("skills", [])
        if not isinstance(raw_skills, list):
            logger.warning("SkillMemory: LLM returned non-list skills field")
            return []

        extracted: list[Skill] = []
        for item in raw_skills:
            if not isinstance(item, dict):
                continue

            name = str(item.get("name", "")).strip()
            content = str(item.get("content", "")).strip()
            description = str(item.get("description", "")).strip()
            raw_type = str(item.get("skill_type", "process")).strip().lower()

            # Validate: must have substantive name and content
            if not name or not content or len(content) < 20:
                logger.debug("SkillMemory: skipping low-quality candidate: %r", name)
                continue

            # Map skill type
            type_map = {
                "preference": SkillType.PREFERENCE,
                "process": SkillType.PROCESS,
                "domain": SkillType.DOMAIN,
            }
            skill_type = type_map.get(raw_type, SkillType.PROCESS)

            candidate = Skill(
                name=name,
                skill_type=skill_type,
                description=description or name,
                content=content,
                source_job_ids=[job_id],
            )

            # Merge or save as new — avoids duplicates
            final_skill = self.merge_or_update(candidate)
            extracted.append(final_skill)

        logger.info(
            "SkillMemory.extract_from_run — extracted %d skills from job %s",
            len(extracted),
            job_id,
        )
        return extracted

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_skill(self, skill: Skill) -> Path:
        """Save a skill to the appropriate directory."""
        target_dir = (
            self.user_dir
            if skill.skill_type == SkillType.PREFERENCE
            else self.common_dir
        )
        path = target_dir / f"{skill.skill_id}.json"
        save_artifact(skill, path)
        logger.info("Saved skill %s -> %s", skill.skill_id, path)
        return path

    def list_skills(self, skill_type: SkillType | None = None) -> list[Path]:
        """List all skill files, optionally filtered by type."""
        all_files = list(self.user_dir.glob("*.json")) + list(
            self.common_dir.glob("*.json")
        )
        if skill_type is None:
            return all_files
        filtered: list[Path] = []
        for path in all_files:
            try:
                data = load_json(path)
                if (
                    isinstance(data, dict)
                    and data.get("skill_type") == skill_type.value
                ):
                    filtered.append(path)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Could not read skill file %s: %s", path, exc)
        return filtered

    def _load_all_skills(self) -> list[Skill]:
        """Load every stored skill from disk into Skill dataclass instances."""
        skills: list[Skill] = []
        all_files = list(self.user_dir.glob("*.json")) + list(
            self.common_dir.glob("*.json")
        )
        for path in all_files:
            try:
                data = load_json(path)
                if not isinstance(data, dict):
                    continue
                skill = self._dict_to_skill(data)
                skills.append(skill)
            except (json.JSONDecodeError, OSError, KeyError) as exc:
                logger.warning("Could not load skill from %s: %s", path, exc)
        return skills

    @staticmethod
    def _dict_to_skill(data: dict[str, Any]) -> Skill:
        """Reconstruct a Skill dataclass from a JSON-loaded dict."""
        type_map = {
            "preference": SkillType.PREFERENCE,
            "process": SkillType.PROCESS,
            "domain": SkillType.DOMAIN,
        }
        return Skill(
            skill_id=data.get("skill_id", ""),
            name=data.get("name", ""),
            skill_type=type_map.get(
                data.get("skill_type", "process"), SkillType.PROCESS
            ),
            version=int(data.get("version", 1)),
            description=data.get("description", ""),
            content=data.get("content", ""),
            source_job_ids=data.get("source_job_ids", []),
            usage_count=int(data.get("usage_count", 0)),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    # ------------------------------------------------------------------
    # Merging / Versioning
    # ------------------------------------------------------------------

    def merge_or_update(self, candidate: Skill) -> Skill:
        """
        Check for near-duplicate skills. If a match is found, update and
        version-bump the existing skill. If no match, save as new.
        Preserves provenance (source_job_ids are accumulated).
        """
        logger.info("SkillMemory.merge_or_update — candidate=%r", candidate.name)
        existing_skills = self._load_all_skills()

        if not existing_skills:
            # No existing skills — save as new
            self.save_skill(candidate)
            logger.info(
                "Saved new skill: %s (id=%s)", candidate.name, candidate.skill_id
            )
            return candidate

        # Try keyword-based similarity first for fast matching
        match = self._find_keyword_match(candidate, existing_skills)

        if match is None:
            # Fall back to LLM-based similarity if we have a backend available
            match = self._find_llm_match(candidate, existing_skills)

        if match is not None:
            # Merge: version-bump the existing skill
            return self._apply_merge(match, candidate)

        # No match found — save as new
        self.save_skill(candidate)
        logger.info("Saved new skill: %s (id=%s)", candidate.name, candidate.skill_id)
        return candidate

    def _find_keyword_match(
        self, candidate: Skill, existing: list[Skill]
    ) -> Skill | None:
        """
        Fast keyword-overlap check to find near-duplicate skills.
        Returns the best match if similarity exceeds a threshold, else None.
        """
        candidate_tokens = (
            self._tokenize(candidate.name)
            | self._tokenize(candidate.description)
            | self._tokenize(candidate.content)
        )
        if not candidate_tokens:
            return None

        best_score = 0.0
        best_match: Skill | None = None

        for skill in existing:
            skill_tokens = (
                self._tokenize(skill.name)
                | self._tokenize(skill.description)
                | self._tokenize(skill.content)
            )
            if not skill_tokens:
                continue

            # Jaccard similarity
            intersection = len(candidate_tokens & skill_tokens)
            union = len(candidate_tokens | skill_tokens)
            score = intersection / union if union > 0 else 0.0

            # Also require same skill type for a keyword match
            if skill.skill_type == candidate.skill_type and score > best_score:
                best_score = score
                best_match = skill

        # Threshold: 0.5 Jaccard similarity for keyword-based matching
        if best_score >= 0.5 and best_match is not None:
            logger.info(
                "Keyword match found: %r ~ %r (score=%.3f)",
                candidate.name,
                best_match.name,
                best_score,
            )
            return best_match

        return None

    def _find_llm_match(self, candidate: Skill, existing: list[Skill]) -> Skill | None:
        """Use LLM to find semantically similar skills when keyword match fails."""
        if not existing:
            return None

        # Format existing skills for the prompt
        existing_lines: list[str] = []
        for skill in existing[:20]:  # Limit to avoid context overflow
            existing_lines.append(
                f"  ID: {skill.skill_id}\n"
                f"  Name: {skill.name}\n"
                f"  Type: {skill.skill_type.value}\n"
                f"  Description: {skill.description}\n"
                f"  Content (first 200 chars): {skill.content[:200]}\n"
            )

        prompt = SKILL_SIMILARITY_PROMPT.format(
            candidate_name=candidate.name,
            candidate_type=candidate.skill_type.value,
            candidate_description=candidate.description,
            candidate_content=candidate.content[:500],
            existing_skills="\n---\n".join(existing_lines),
        )

        try:
            payload = self._call_llm_json(prompt)
        except RuntimeError as exc:
            logger.warning(
                "LLM similarity check failed: %s — treating as new skill", exc
            )
            return None

        if not payload.get("match_found", False):
            return None

        matched_id = str(payload.get("matched_skill_id", "")).strip()
        if not matched_id:
            return None

        # Find the matched skill by ID
        for skill in existing:
            if skill.skill_id == matched_id:
                # Attach the LLM's merged content for use during merge
                skill._llm_merged_content = payload.get("merged_content", "")  # type: ignore[attr-defined]
                skill._llm_merged_description = payload.get("merged_description", "")  # type: ignore[attr-defined]
                logger.info("LLM match found: %r ~ %r", candidate.name, skill.name)
                return skill

        return None

    def _apply_merge(self, existing: Skill, candidate: Skill) -> Skill:
        """
        Merge candidate into existing skill: version-bump, merge provenance,
        update content. Persists the updated skill.
        """
        existing.version += 1
        existing.updated_at = datetime.utcnow().isoformat()

        # Accumulate provenance — never lose source job IDs
        for job_id in candidate.source_job_ids:
            if job_id not in existing.source_job_ids:
                existing.source_job_ids.append(job_id)

        # Use LLM-merged content if available, otherwise prefer the longer/newer content
        llm_content = getattr(existing, "_llm_merged_content", "")
        llm_description = getattr(existing, "_llm_merged_description", "")

        if llm_content and len(llm_content) > 20:
            existing.content = llm_content
        elif len(candidate.content) > len(existing.content):
            existing.content = candidate.content

        if llm_description and len(llm_description) > 10:
            existing.description = llm_description
        elif len(candidate.description) > len(existing.description):
            existing.description = candidate.description

        # Clean up transient attributes
        for attr in ("_llm_merged_content", "_llm_merged_description"):
            if hasattr(existing, attr):
                delattr(existing, attr)

        self.save_skill(existing)
        logger.info(
            "Merged skill: %s v%d (id=%s, jobs=%s)",
            existing.name,
            existing.version,
            existing.skill_id,
            existing.source_job_ids,
        )
        return existing
