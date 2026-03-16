# Handoff Notes — Equity Research Agent Design

Date: 2026-03-12
Context: conversation approaching context window limit; this file is a continuity handoff.

## User Goal
Design a **self-improving equity research agent** inspired by several repos and by attached Morgan-Stanley-style LaTeX report examples.

Requested repos:
- `yb235/PaperClaw`
- `yb235/AutoSkill`
- `yb235/openevolve`
- `yb235/autoresearch`

## Download / Inspection Status
All four repos were brought into a readable local state under:
- `/Users/openclawmacos/research-analyst-agi/`

Notes:
- `PaperClaw` was inspected most deeply, including docs.
- `AutoSkill`, `openevolve`, and `autoresearch` were inspected primarily through README / top-level design materials after transport issues were worked around.
- Git clone repeatedly failed for some repos via normal transport; final workaround used sparse / lightweight retrieval sufficient for design analysis.

## Files Already Created Earlier
Created during prior design pass:
- `research-analyst-agi/designs/equity-research-agent-v1.md`
- `research-analyst-agi/designs/equity-research-agent-architecture.md`

A later requested cross-repo analysis file was attempted by a coding agent but not successfully written.

## Attachments Insight
The two user attachments are effectively **LaTeX source examples** for polished sell-side / Morgan Stanley style reports.

Key implication:
- report generation should be **template-driven**
- reasoning/data generation should be separated from presentation rendering
- system should first produce structured thesis/evidence/model outputs, then render LaTeX/PDF

## Repo-by-Repo Design Takeaways

### 1) PaperClaw
Core idea:
- structured research operations pipeline
- search → summarize → score → registry → synthesis/report

Strongest ideas:
- layered architecture
- file-based workflow handoffs
- machine-readable JSON + human-readable Markdown
- explicit scoring / evaluation rubric
- deferred evaluation pattern
- auditability and recoverability

Why it matters:
- best repo for **workflow structure**, research registry, traceability, periodic synthesis

Limitation:
- not deeply self-improving on its own
- mostly operational discipline + memory rather than adaptive learning

### 2) AutoSkill
Core idea:
- experience-driven lifelong learning via skill extraction and self-evolution
- extracts reusable skills from interactions/behavior, merges similar skills, versions them, retrieves them later

Strongest ideas:
- learn from real usage, not only hand-authored prompts
- skill extraction / merge / update / versioning
- retrieval at runtime
- offline extraction from archived conversations

Why it matters:
- best repo for **behavioral memory** and evolving reusable workflows/preferences

Limitation:
- can learn style/preferences faster than truth
- needs external evaluation if used for equity research quality improvement

### 3) OpenEvolve
Core idea:
- mutate programs/prompts/code and keep improvements only when they score better under explicit evaluators

Strongest ideas:
- evaluator-first improvement
- benchmark-gated mutation / selection
- diversity-preserving search
- artifact feedback from failures
- reproducibility

Why it matters:
- best repo for **real self-improvement under hard metrics**
- crucial if we want the agent to become better instead of merely more stylistically aligned

Limitation:
- needs strong evaluators; otherwise it optimizes the wrong thing
- not a full workflow or memory system by itself

### 4) autoresearch
Core idea:
- autonomous experiment loop on a single mutable research core
- edit → run short experiment → measure → keep/discard → repeat

Strongest ideas:
- tight empirical iteration loop
- fixed-budget experimentation
- simple acceptance/rejection based on result
- human modifies program/org logic, agent modifies experimental core

Why it matters:
- best repo for **rapid local experimentation**
- useful as an inner optimization loop for research heuristics/workflows

Limitation:
- narrow by itself
- needs surrounding memory, governance, and orchestration

## Main Synthesis
These repos are **complementary**, not substitutes.

Best hybrid principle:
- **PaperClaw** gives the outer workflow and audit trail
- **AutoSkill** gives evolving skill memory
- **OpenEvolve** gives benchmark-gated improvement pressure
- **autoresearch** gives the fast experiment heartbeat

Concise design principle:
> Learn like AutoSkill, validate/promote only like OpenEvolve, operate cleanly like PaperClaw, and iterate quickly like autoresearch.

## Recommended Architecture for Self-Improving Equity Research Agent

### Core Modules
1. **Hypothesis Lab**
   - thesis decomposition
   - key claims / assumptions
   - confirming vs disconfirming evidence
   - explicit falsification paths

2. **Evidence Engine**
   - filings, transcripts, estimates, news, alt data, prior notes
   - provenance tracking
   - contradiction/conflict detection
   - evidence quality scoring

3. **Modeling Engine**
   - base / bull / bear scenarios
   - bridge models
   - valuation trees
   - assumptions ledger

4. **Report Studio**
   - LaTeX template rendering
   - Morgan Stanley style structure
   - tables/charts generated from structured outputs
   - “what changes our mind” / risks / catalysts sections

5. **Skill Memory Layer**
   - extract reusable analyst skills from successful runs
   - merge / version / retrieve workflows
   - capture durable research heuristics and user preferences

6. **Self-Improvement Engine**
   - mutate prompts/rubrics/workflows
   - evaluate on benchmark cases
   - promote changes only if they improve metrics

### Suggested Learning Loop
1. Run full workflow on thesis/company.
2. Score output on:
   - factual grounding
   - citation/source coverage
   - internal consistency
   - novelty / insightfulness
   - usefulness/readability
3. Later, where feasible, score on delayed outcomes:
   - forecast accuracy
   - scenario calibration
   - thesis durability
   - estimate revision quality
4. Extract reusable skills from strong runs.
5. Mutate workflow variants in sandbox.
6. Promote only winners into production.

## Critical Design Cautions

### Do not borrow blindly from PaperClaw
- static rubric forever
- no true adaptive improvement loop

### Do not borrow blindly from AutoSkill
- preference/style learning without truth constraints
- skill bloat
- retrieval overload

### Do not borrow blindly from OpenEvolve
- optimizing whatever is easiest to score
- benchmark hacking
- insufficient governance over mutations

### Do not borrow blindly from autoresearch
- narrow single-metric optimization
- free mutation of core logic without controls
- assuming local experimental wins generalize

## Strongest Current Conclusion
The self-improving equity research agent should be built with:
- **PaperClaw-style auditable pipeline**
- **AutoSkill-style evolving memory**
- **OpenEvolve-style evaluation gate**
- **autoresearch-style rapid experiment loop**

Most important conceptual bridge:
- skills can be learned from experience
- but they should not be trusted/promoted until they survive evaluator-based testing

## Best Next Steps
Recommended immediate next task:
1. turn the hybrid idea into a **v2 architecture spec** with:
   - modules
   - data flow
   - schemas
   - evaluation loop
   - promotion rules
   - safety / anti-hallucination controls

Then after that:
2. implement project skeleton in `research-analyst-agi`
3. add benchmark set for historical equity research cases
4. connect report renderer to LaTeX templates

## Useful Repo-Level Summary for Future Reference
- **PaperClaw** = structured research ops
- **AutoSkill** = evolving skill memory
- **OpenEvolve** = measured optimization
- **autoresearch** = fast experimental loop

## Context / Operational Notes
- The conversation hit critical context-window utilization.
- This file was written as a persistence/handoff artifact so future sessions can continue without losing analysis.
- If continuing in a fresh session, start from this file plus the two earlier design docs in `designs/`.
