# Research Analyst AGI — v2

Self-improving equity research agent. Produces traceable, falsifiable research reports with measured self-improvement.

## Architecture

See [`designs/equity-research-agent-v2-concrete-architecture.md`](designs/equity-research-agent-v2-concrete-architecture.md) for the full spec.

**Core loops:**
- **PaperClaw** — outer research pipeline
- **AutoSkill** — memory / reusable skill extraction
- **OpenEvolve** — benchmark-gated self-improvement
- **autoresearch** — experiment loop

## v2 Module Map

| Module | Location | Status |
|---|---|---|
| Schemas / Artifacts | `v2/schemas/artifacts.py` | Defined (dataclasses + enums) |
| Serialization | `v2/schemas/serialization.py` | Implemented (JSON file I/O) |
| Orchestrator | `v2/src/orchestrator/` | Scaffold (7-step pipeline, checkpointing) |
| Hypothesis Lab | `v2/src/hypothesis_lab/` | Scaffold (claim decomposition, falsification map) |
| Evidence Engine | `v2/src/evidence_engine/` | Scaffold (collection, normalization, contradiction detection) |
| Modeling Engine | `v2/src/modeling_engine/` | Scaffold (scenario table, valuation bridge, assumptions) |
| Debate Engine | `v2/src/debate_engine/` | Scaffold (4 adversarial roles, challenge log) |
| Report Studio | `v2/src/report_studio/` | Scaffold (LaTeX rendering, tables, charts) |
| Skill Memory | `v2/src/skill_memory/` | Scaffold (extraction, retrieval, versioning) |
| Self-Improvement | `v2/src/self_improvement/` | Scaffold (mutation, evaluation, promotion policy) |

## Data Layout

```
jobs/{job_id}/          — per-run workspace (hypothesis/, evidence/, model/, debate/, report/)
skills/                 — versioned analyst skills (user/, common/, benchmarks/)
benchmarks/             — evaluation suites (historical_cases/, report_quality/, factuality/, calibration/)
templates/              — LaTeX + report section templates
evolution/              — workflow variants (candidates/, promoted/, rejected/, eval_history.json)
```

## Design Principles

1. **File-driven & auditable** — every artifact is a JSON or Markdown file on disk. No hidden state.
2. **Provenance on everything** — every number is tagged `SOURCED`, `ASSUMPTION`, `DERIVED`, or `UNVERIFIED`.
3. **No fake integrations** — stubs have explicit `TODO` markers explaining what needs to be built.
4. **Benchmark-gated promotion** — workflow changes are only promoted if they improve measured criteria.
5. **Report layer cannot invent analysis** — it formats validated upstream outputs only.

## Quick Start

```bash
# No external dependencies needed for the skeleton.
python -c "from v2.src.orchestrator import Orchestrator; print('v2 skeleton loaded')"
```

## Build Order (from spec)

- **Phase 1:** Orchestrator, Hypothesis Lab, Evidence Registry, Report templates
- **Phase 2:** Modeling Engine, Debate Engine, provenance enforcement
- **Phase 3:** Skill extraction, benchmark datasets, evaluation harness
- **Phase 4:** Mutation engine, sandbox evolution loop, promotion logic
