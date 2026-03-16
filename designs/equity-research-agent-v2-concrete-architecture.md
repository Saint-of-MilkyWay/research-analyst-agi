# Equity Research Agent v2 — Concrete Architecture Spec

## Core design principle

**Outer loop:** PaperClaw  
**Memory loop:** AutoSkill  
**Improvement loop:** OpenEvolve  
**Experiment loop:** autoresearch

In one sentence:

**Run a disciplined research pipeline, store reusable analyst skills, mutate workflow variants in sandbox, and only promote changes that win on explicit evaluation.**

---

## 1. System goals

The system should:

1. take a **live investment hypothesis**
2. collect and structure evidence
3. build a **base / bull / bear** model
4. generate a high-quality research report
5. learn from good and bad runs
6. improve itself only through **benchmark-gated promotion**

---

## 2. Top-level modules

### A. Hypothesis Lab
Owns thesis formation and falsification.

**Inputs**
- user prompt / hypothesis
- ticker / company / theme
- prior related theses
- retrieved analyst skills

**Outputs**
- `hypothesis.json`
- `questions.md`
- `falsification_map.json`

**Responsibilities**
- decompose thesis into claims
- identify key unknowns
- define disconfirming evidence
- define catalysts / risks / milestones
- assign confidence per claim

---

### B. Evidence Engine
Owns source gathering and evidence normalization.

**Inputs**
- ticker
- hypothesis claims
- source policies
- retrieval skills

**Outputs**
- `evidence_registry.json`
- `source_notes.md`
- `contradictions.json`

**Responsibilities**
- ingest filings, transcripts, news, estimates, alt-data, prior notes
- assign provenance to every fact
- score evidence quality
- detect conflicting evidence
- track stale vs fresh data

**Evidence schema**
Each evidence item should contain:
- source type
- source date
- source URL / file
- quoted snippet
- normalized claim
- linked thesis claim
- confidence
- contradiction tags

---

### C. Modeling Engine
Owns the actual analytical model.

**Inputs**
- hypothesis claims
- evidence registry
- prior model templates
- analyst skills

**Outputs**
- `model_state.json`
- `scenario_table.json`
- `valuation_bridge.json`
- `assumptions_ledger.json`

**Responsibilities**
- build base / bull / bear scenarios
- bridge revenue, margin, capex, FCF, valuation
- track assumptions explicitly
- run sensitivity analysis
- surface what assumptions matter most

**Design rule**
Every output number must map back to:
- a cited source
- an analyst assumption
- or a modeled transformation

No orphan numbers.

---

### D. Debate / Challenge Engine
Owns internal adversarial review.

**Inputs**
- hypothesis
- evidence
- model state
- report draft

**Outputs**
- `challenge_log.md`
- `revisions.json`
- `red_team_findings.json`

**Responsibilities**
- attack weak assumptions
- search for missing negatives
- detect narrative overreach
- identify places where confidence exceeds evidence

**Sub-roles**
- bull advocate
- bear advocate
- risk officer
- method auditor

---

### E. Report Studio
Owns final communication layer.

**Inputs**
- hypothesis state
- evidence registry
- scenario outputs
- chart/table data
- LaTeX template

**Outputs**
- `report.tex`
- `charts/`
- `tables/`
- `report.pdf`

**Responsibilities**
- render Morgan-Stanley-style report format
- standardize titles, sidebars, tables, conclusions
- keep presentation separate from reasoning
- ensure every table/chart is generated from structured data

**Rule**
The report layer **must not invent analysis**. It only formats validated structured outputs.

---

### F. Skill Memory Layer
Owns reusable analyst skill extraction.

**Inputs**
- successful runs
- user feedback
- challenge/revision traces
- historical conversations / archived work

**Outputs**
- versioned skills
- retrieval index
- skill usage stats

**Responsibilities**
- extract reusable workflows/preferences
- merge duplicate skills
- version and retrieve skills
- separate user-style skills from truth-seeking skills

**Skill types**
1. **Preference skills**
   - report tone
   - format preferences
   - preferred table style
2. **Process skills**
   - how to falsify a thesis
   - how to check guidance
   - how to write catalysts/risks
3. **Domain skills**
   - semis capex analysis
   - SaaS cohort quality checks
   - banks NIM sensitivity workflow

---

### G. Self-Improvement Engine
Owns controlled evolution.

**Inputs**
- workflow variants
- benchmark tasks
- evaluation scores
- failure artifacts

**Outputs**
- promoted workflow configs
- rejected variants
- evaluation leaderboard
- mutation history

**Responsibilities**
- mutate prompts / rubrics / workflow order / challenge policies
- run against benchmark suite
- compare against baseline
- promote only if materially better

**Mutatable targets**
- hypothesis decomposition prompt
- evidence ranking policy
- contradiction scoring policy
- debate prompts
- report structure prompts
- valuation heuristics
- skill retrieval thresholds

---

### H. Orchestrator
Owns state transitions and pipeline control.

**Responsibilities**
- create workspace for each research job
- call modules in order
- checkpoint intermediate artifacts
- support retries and resumability
- isolate sandbox experiments from production runs

---

## 3. Data / folder structure

```text
research-analyst-agi/
├── jobs/
│   └── {job_id}/
│       ├── hypothesis/
│       │   ├── hypothesis.json
│       │   ├── questions.md
│       │   └── falsification_map.json
│       ├── evidence/
│       │   ├── evidence_registry.json
│       │   ├── source_notes.md
│       │   └── contradictions.json
│       ├── model/
│       │   ├── model_state.json
│       │   ├── scenario_table.json
│       │   ├── valuation_bridge.json
│       │   └── assumptions_ledger.json
│       ├── debate/
│       │   ├── challenge_log.md
│       │   ├── revisions.json
│       │   └── red_team_findings.json
│       ├── report/
│       │   ├── report.tex
│       │   ├── report.pdf
│       │   ├── charts/
│       │   └── tables/
│       └── run_meta.json
├── skills/
│   ├── user/
│   ├── common/
│   └── benchmarks/
├── benchmarks/
│   ├── historical_cases/
│   ├── report_quality/
│   ├── factuality/
│   └── calibration/
├── templates/
│   ├── latex/
│   └── report_sections/
└── evolution/
    ├── candidates/
    ├── promoted/
    ├── rejected/
    └── eval_history.json
```

---

## 4. Main production workflow

### Step 1 — Intake
- user submits thesis / ticker / question
- orchestrator creates `job_id`
- load relevant skills
- initialize hypothesis workspace

### Step 2 — Hypothesis decomposition
- turn thesis into explicit claims
- define what must be true
- define what would falsify it

### Step 3 — Evidence collection
- gather internal + external sources
- normalize facts into evidence objects
- attach provenance

### Step 4 — Modeling
- build scenario model
- generate sensitivity / bridge tables
- classify assumptions vs sourced facts

### Step 5 — Adversarial challenge
- run bear / red-team / risk review
- patch unsupported claims and overconfidence

### Step 6 — Report generation
- render structured analysis into LaTeX
- generate PDF + machine-readable outputs

### Step 7 — Post-run learning
- capture successful workflow traces
- extract candidate skills
- log metrics for evaluation

---

## 5. Self-improvement workflow

### Production path
Stable workflow only.

### Sandbox path
Experimental variants only.

### Sandbox cycle
1. choose a mutatable target
2. generate variant
3. run benchmark suite
4. compare vs production baseline
5. keep if better
6. promote only after threshold met

### Promotion rule
A variant should not be promoted because it looks smarter.
It must improve on measured criteria.

---

## 6. Evaluation framework

### A. Immediate quality metrics
Scored right after each run:

1. **Factual grounding**
   - percent of claims linked to evidence
2. **Citation support rate**
   - percent of nontrivial statements with source backing
3. **Internal consistency**
   - contradictions between model, thesis, and report
4. **Coverage**
   - drivers, risks, catalysts, valuation, alternatives
5. **Analyst usefulness**
   - human/LLM judge score
6. **Overclaiming penalty**
   - confidence not justified by evidence

### B. Delayed outcome metrics
Scored later when reality unfolds:

1. forecast calibration
2. scenario realism
3. estimate revision quality
4. thesis durability
5. surprise sensitivity around earnings/events

### C. Benchmark suites
Create benchmark sets for:
- semis
- SaaS
- industrials
- cyclicals
- financials

Each benchmark should include:
- source pack
- reference questions
- scoring rubric
- acceptable answer bands

---

## 7. Skill memory rules

### Extract when
- a workflow repeats successfully
- user gives stable feedback
- a challenge/revision pattern proves reusable

### Do not extract when
- one-off task
- purely cosmetic variance
- low-confidence pattern
- unsupported reasoning habit

### Merge policy
Prefer:
- update existing skill
- version bump
- preserve provenance

Avoid:
- duplicate near-identical skills
- giant bloated skills
- mixing preference and truth constraints into one artifact

---

## 8. Safety / anti-hallucination design

### Hard rules
1. Every important claim must have provenance.
2. Every important number must be:
   - sourced
   - assumption-tagged
   - or formula-derived
3. Report generator cannot introduce new claims.
4. Debate engine must challenge unsupported certainty.
5. Promotion engine cannot use subjective “felt better” logic alone.

### Required flags
Use explicit labels:
- `SOURCED`
- `ASSUMPTION`
- `DERIVED`
- `UNVERIFIED`

### Failure conditions
Auto-fail or red-flag if:
- unsupported key thesis claims
- missing valuation provenance
- contradiction between scenario table and narrative
- overconfident recommendation without evidence depth

---

## 9. Concrete module interfaces

### Hypothesis Lab API
Input:
- ticker
- user thesis
- retrieved skills

Output:
- thesis object
- claim tree
- disconfirmation tests

### Evidence Engine API
Input:
- ticker
- claim tree
- source policy

Output:
- evidence objects
- contradiction graph
- source coverage stats

### Modeling Engine API
Input:
- thesis object
- evidence objects

Output:
- scenario model
- assumption ledger
- valuation outputs

### Debate Engine API
Input:
- hypothesis + evidence + model

Output:
- objections
- revision requests
- residual uncertainty map

### Report Studio API
Input:
- all validated structured outputs

Output:
- `.tex`
- `.pdf`
- tables/charts

### Self-Improvement API
Input:
- workflow config
- benchmark suite
- baseline

Output:
- promoted / rejected decision
- delta metrics
- artifact log

---

## 10. Promotion policy

Promote a workflow mutation only if:
- factual grounding does not worsen
- contradiction rate does not worsen
- usefulness improves
- benchmark score improves
- gains are repeatable across more than one case set

If style improves but truth worsens:
- reject

If novelty improves but calibration worsens:
- reject or keep in experimental branch only

---

## 11. Recommended v2 build order

### Phase 1
- orchestrator
- hypothesis lab
- evidence registry
- report template system

### Phase 2
- modeling engine
- debate engine
- provenance enforcement

### Phase 3
- skill extraction / versioned memory
- benchmark datasets
- evaluation harness

### Phase 4
- mutation engine
- sandbox evolution loop
- promotion logic

---

## 12. Final opinion

The core mistake to avoid is building a system that is only:
- polished
- verbose
- smart sounding

The v2 architecture should instead optimize for:

**traceability + falsifiability + measured improvement**

That is the real bridge from AI research assistant to self-improving research organization.
