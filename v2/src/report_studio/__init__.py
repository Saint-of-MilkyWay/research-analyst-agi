"""
Report Studio — owns final communication layer.

Inputs:  hypothesis state, evidence registry, scenario outputs, chart/table data, LaTeX template.
Outputs: report.tex, charts/, tables/, report.pdf

Rule: The report layer MUST NOT invent analysis. It only formats validated structured outputs.

Responsibilities:
  - render Morgan-Stanley-style report format
  - standardize titles, sidebars, tables, conclusions
  - keep presentation separate from reasoning
  - ensure every table/chart is generated from structured data
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from v2.schemas.artifacts import (
    ChallengeRole,
    DebateResult,
    EvidenceRegistry,
    Hypothesis,
    ModelState,
    ProvenanceTag,
)
from v2.schemas.serialization import save_artifact

logger = logging.getLogger(__name__)

# Try importing matplotlib; charts degrade gracefully if unavailable.
try:
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend for headless rendering
    import matplotlib.pyplot as plt

    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

# Default LaTeX template directory
TEMPLATES_DIR = Path(__file__).resolve().parents[3] / "templates" / "latex"

# Characters that need escaping in LaTeX body text.
_LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    # Process backslash first to avoid double-escaping.
    text = text.replace("\\", r"\textbackslash{}")
    for char, replacement in _LATEX_SPECIAL.items():
        text = text.replace(char, replacement)
    return text


def _fmt_number(value: float | str) -> str:
    """Format a number for display, passing strings through."""
    if isinstance(value, str):
        return _tex_escape(value)
    if isinstance(value, float):
        if value == int(value):
            return f"{int(value):,}"
        return f"{value:,.2f}"
    return str(value)


class ReportStudio:
    """
    Renders validated structured outputs into a LaTeX research report.

    Hard constraint: this module cannot introduce new analysis or claims.
    All data must come from upstream artifacts.
    """

    def __init__(self, workspace: Path, template_dir: Path | None = None):
        self.workspace = workspace
        self.output_dir = workspace / "report"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.charts_dir = self.output_dir / "charts"
        self.charts_dir.mkdir(exist_ok=True)
        self.tables_dir = self.output_dir / "tables"
        self.tables_dir.mkdir(exist_ok=True)
        self.template_dir = template_dir or TEMPLATES_DIR

    def render(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        debate: DebateResult,
    ) -> Path:
        """
        Render the full research report.

        Returns path to the generated report.tex.
        """
        logger.info("ReportStudio.render — job=%s", hypothesis.job_id)

        # --- Step 1: generate tables from structured data ---
        self._generate_tables(model)

        # --- Step 2: generate charts from structured data ---
        self._generate_charts(model)

        # --- Step 3: render LaTeX body ---
        tex_path = self._render_latex(hypothesis, evidence, model, debate)

        # --- Step 4: compile PDF ---
        self._compile_pdf(tex_path)

        return tex_path

    # ------------------------------------------------------------------
    # Section rendering — builds LaTeX fragments from each artifact
    # ------------------------------------------------------------------

    def _render_sections(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        debate: DebateResult,
    ) -> dict[str, str]:
        """
        Generate report sections from upstream artifacts.

        Returns a dict mapping section names to LaTeX body text.
        Every piece of text traces back to a specific artifact field — no
        content is invented by this method.
        """
        sections: dict[str, str] = {}

        # ---- Executive Summary ----
        exec_lines: list[str] = []
        supported = [c for c in hypothesis.claims if c.status == "supported"]
        refuted = [c for c in hypothesis.claims if c.status == "refuted"]
        open_claims = [c for c in hypothesis.claims if c.status == "open"]
        exec_lines.append(
            f"This report evaluates the thesis: "
            f"\\textit{{{_tex_escape(hypothesis.user_thesis)}}} "
            f"for \\textbf{{{_tex_escape(hypothesis.ticker)}}}."
        )
        exec_lines.append("")
        exec_lines.append(
            f"Of {len(hypothesis.claims)} decomposed claims, "
            f"{len(supported)} are supported, {len(refuted)} are refuted, "
            f"and {len(open_claims)} remain open."
        )
        exec_lines.append("")
        exec_lines.append(
            f"Evidence base: {len(evidence.items)} items across "
            f"{len(evidence.source_coverage)} source types, "
            f"with {len(evidence.contradictions)} contradictions identified."
        )
        if model.valuation_bridge.steps:
            final_step = model.valuation_bridge.steps[-1]
            exec_lines.append("")
            exec_lines.append(
                f"Valuation conclusion: "
                f"\\textbf{{{_tex_escape(str(final_step.get('label', 'Target')))}: "
                f"{_fmt_number(final_step.get('value', 'N/A'))}}}."
            )
        high_sev = [ch for ch in debate.challenges if ch.severity == "high"]
        if high_sev:
            exec_lines.append("")
            exec_lines.append(
                f"The adversarial review raised {len(high_sev)} high-severity "
                f"challenge(s) requiring attention."
            )
        sections["Executive Summary"] = "\n".join(exec_lines)

        # ---- Thesis & Claim Decomposition ----
        thesis_lines: list[str] = []
        thesis_lines.append(
            f"\\textbf{{Original thesis:}} \\textit{{{_tex_escape(hypothesis.user_thesis)}}}"
        )
        thesis_lines.append("")
        if hypothesis.claims:
            thesis_lines.append("\\begin{enumerate}")
            for claim in hypothesis.claims:
                prov = (
                    claim.provenance.value
                    if hasattr(claim.provenance, "value")
                    else str(claim.provenance)
                )
                thesis_lines.append(
                    f"  \\item \\textbf{{{_tex_escape(claim.text)}}} "
                    f"— status: {_tex_escape(claim.status)}, "
                    f"confidence: {claim.confidence:.0%}, "
                    f"provenance: {_tex_escape(prov)}"
                )
                if claim.disconfirmation_test:
                    thesis_lines.append(
                        f"    \\\\\\textit{{Disconfirmation test:}} "
                        f"{_tex_escape(claim.disconfirmation_test)}"
                    )
            thesis_lines.append("\\end{enumerate}")
        sections["Thesis \\& Claim Decomposition"] = "\n".join(thesis_lines)

        # ---- Falsification Map ----
        if hypothesis.falsification_map:
            fals_lines: list[str] = []
            fals_lines.append("\\begin{tabular}{l l l l}")
            fals_lines.append("\\hline")
            fals_lines.append(
                "\\textbf{Claim ID} & \\textbf{Falsifying Condition} & "
                "\\textbf{Search Hint} & \\textbf{Found} \\\\"
            )
            fals_lines.append("\\hline")
            for entry in hypothesis.falsification_map:
                found_str = (
                    "Yes"
                    if entry.found is True
                    else "No"
                    if entry.found is False
                    else "Pending"
                )
                fals_lines.append(
                    f"{_tex_escape(entry.claim_id)} & "
                    f"{_tex_escape(entry.falsifying_condition[:60])} & "
                    f"{_tex_escape(entry.evidence_search_hint[:40])} & "
                    f"{found_str} \\\\"
                )
            fals_lines.append("\\hline")
            fals_lines.append("\\end{tabular}")
            sections["Falsification Map"] = "\n".join(fals_lines)

        # ---- Evidence Summary ----
        ev_lines: list[str] = []
        if evidence.source_coverage:
            ev_lines.append("\\textbf{Source coverage:}")
            ev_lines.append("\\begin{itemize}")
            for src_type, count in sorted(evidence.source_coverage.items()):
                ev_lines.append(f"  \\item {_tex_escape(src_type)}: {count} item(s)")
            ev_lines.append("\\end{itemize}")
            ev_lines.append("")

        if evidence.items:
            ev_lines.append("\\textbf{Key evidence items:}")
            ev_lines.append("\\begin{enumerate}")
            for item in evidence.items[:20]:  # cap for readability
                prov = (
                    item.provenance.value
                    if hasattr(item.provenance, "value")
                    else str(item.provenance)
                )
                ev_lines.append(
                    f"  \\item [{_tex_escape(item.evidence_id)}] "
                    f"\\textit{{{_tex_escape(item.source_type)}}} "
                    f"({_tex_escape(item.source_date)}): "
                    f"{_tex_escape(item.normalized_claim)}"
                )
                if item.quoted_snippet:
                    snippet = item.quoted_snippet[:200]
                    ev_lines.append(f"    \\\\\\small{{``{_tex_escape(snippet)}''}}")
                ev_lines.append(
                    f"    \\\\\\footnotesize{{Provenance: {_tex_escape(prov)}, "
                    f"Confidence: {item.confidence:.0%}}}"
                )
            ev_lines.append("\\end{enumerate}")

        if evidence.contradictions:
            ev_lines.append("")
            ev_lines.append(
                f"\\textbf{{Contradictions ({len(evidence.contradictions)}):}}"
            )
            ev_lines.append("\\begin{itemize}")
            for contra in evidence.contradictions:
                resolution_note = (
                    f" Resolution: {_tex_escape(contra.resolution)}"
                    if contra.resolution
                    else " (unresolved)"
                )
                ev_lines.append(
                    f"  \\item [{_tex_escape(contra.severity)}] "
                    f"{_tex_escape(contra.description)}"
                    f"{resolution_note}"
                )
            ev_lines.append("\\end{itemize}")
        sections["Evidence Summary"] = "\n".join(ev_lines)

        # ---- Model & Scenarios ----
        model_lines: list[str] = []

        # Assumptions subsection
        if model.assumptions:
            model_lines.append("\\subsection*{Key Assumptions}")
            ranked = sorted(
                model.assumptions,
                key=lambda a: (
                    a.sensitivity_rank if a.sensitivity_rank is not None else 999
                ),
            )
            model_lines.append("\\begin{enumerate}")
            for assumption in ranked:
                prov = (
                    assumption.provenance.value
                    if hasattr(assumption.provenance, "value")
                    else str(assumption.provenance)
                )
                rank_note = (
                    f" (sensitivity rank: {assumption.sensitivity_rank})"
                    if assumption.sensitivity_rank is not None
                    else ""
                )
                model_lines.append(
                    f"  \\item {_tex_escape(assumption.description)}: "
                    f"\\textbf{{{_fmt_number(assumption.value) if assumption.value is not None else 'N/A'}}} "
                    f"[{_tex_escape(prov)}]{_tex_escape(rank_note)}"
                )
            model_lines.append("\\end{enumerate}")
            model_lines.append("")

        # Scenario table (included from generated file)
        if model.scenario_table:
            model_lines.append("\\subsection*{Scenario Table}")
            model_lines.append("\\input{tables/scenario_table.tex}")
            model_lines.append("")

        # Valuation bridge (included from generated file)
        if model.valuation_bridge.steps:
            model_lines.append("\\subsection*{Valuation Bridge}")
            model_lines.append("\\input{tables/valuation_bridge.tex}")

        sections["Model \\& Scenarios"] = "\n".join(model_lines)

        # ---- Charts ----
        chart_lines: list[str] = []
        chart_files = sorted(self.charts_dir.glob("*.png"))
        if chart_files:
            for chart_path in chart_files:
                rel = chart_path.relative_to(self.output_dir)
                caption = chart_path.stem.replace("_", " ").title()
                chart_lines.append("\\begin{figure}[htbp]")
                chart_lines.append("\\centering")
                chart_lines.append(f"\\includegraphics[width=0.85\\textwidth]{{{rel}}}")
                chart_lines.append(f"\\caption{{{_tex_escape(caption)}}}")
                chart_lines.append(f"\\label{{fig:{chart_path.stem}}}")
                chart_lines.append("\\end{figure}")
                chart_lines.append("")
        else:
            chart_lines.append(
                "\\textit{Charts unavailable — matplotlib not installed or no scenario data.}"
            )
        sections["Charts"] = "\n".join(chart_lines)

        # ---- Risks & Challenges ----
        risk_lines: list[str] = []
        if debate.challenges:
            risk_lines.append(
                f"The adversarial review produced {len(debate.challenges)} challenge(s)."
            )
            risk_lines.append("")
            # Group by severity
            for severity in ("high", "medium", "low"):
                group = [ch for ch in debate.challenges if ch.severity == severity]
                if not group:
                    continue
                risk_lines.append(
                    f"\\subsection*{{{_tex_escape(severity.title())}-Severity Challenges}}"
                )
                risk_lines.append("\\begin{enumerate}")
                for ch in group:
                    role_label = (
                        ch.role.value if hasattr(ch.role, "value") else str(ch.role)
                    )
                    risk_lines.append(
                        f"  \\item \\textbf{{{_tex_escape(role_label)}}}: "
                        f"{_tex_escape(ch.objection)}"
                    )
                    if ch.resolution:
                        risk_lines.append(
                            f"    \\\\\\textit{{Resolution:}} {_tex_escape(ch.resolution)} "
                            f"(status: {_tex_escape(ch.status)})"
                        )
                    else:
                        risk_lines.append(f"    \\\\Status: {_tex_escape(ch.status)}")
                risk_lines.append("\\end{enumerate}")
                risk_lines.append("")
        else:
            risk_lines.append("No challenges were raised during adversarial review.")

        if debate.red_team_findings:
            risk_lines.append("\\subsection*{Red Team Findings}")
            risk_lines.append("\\begin{itemize}")
            for finding in debate.red_team_findings:
                title = finding.get("title", finding.get("finding", ""))
                detail = finding.get("detail", finding.get("description", ""))
                risk_lines.append(
                    f"  \\item \\textbf{{{_tex_escape(title)}}}: {_tex_escape(detail)}"
                )
            risk_lines.append("\\end{itemize}")
        sections["Risks \\& Challenges"] = "\n".join(risk_lines)

        # ---- Revision Requests ----
        if debate.revision_requests:
            rev_lines: list[str] = []
            rev_lines.append("\\begin{tabular}{l l p{5cm} l}")
            rev_lines.append("\\hline")
            rev_lines.append(
                "\\textbf{Module} & \\textbf{Field} & "
                "\\textbf{Requested Change} & \\textbf{Applied} \\\\"
            )
            rev_lines.append("\\hline")
            for rev in debate.revision_requests:
                rev_lines.append(
                    f"{_tex_escape(rev.target_module)} & "
                    f"{_tex_escape(rev.target_field)} & "
                    f"{_tex_escape(rev.requested_change[:80])} & "
                    f"{'Yes' if rev.applied else 'No'} \\\\"
                )
            rev_lines.append("\\hline")
            rev_lines.append("\\end{tabular}")
            sections["Revision Requests"] = "\n".join(rev_lines)

        # ---- Appendix: Open Questions ----
        if hypothesis.questions:
            q_lines: list[str] = []
            q_lines.append("\\begin{enumerate}")
            for q in hypothesis.questions:
                q_lines.append(f"  \\item {_tex_escape(q)}")
            q_lines.append("\\end{enumerate}")
            sections["Appendix: Open Questions"] = "\n".join(q_lines)

        return sections

    # ------------------------------------------------------------------
    # Table generation
    # ------------------------------------------------------------------

    def _generate_tables(self, model: ModelState) -> None:
        """
        Convert scenario_table and valuation_bridge into LaTeX table files.
        Each table traces back to ModelState data — no invented rows.
        """
        logger.info("  _generate_tables — writing LaTeX tables")

        # Scenario table
        if model.scenario_table:
            lines: list[str] = []
            lines.append("\\begin{tabular}{l r r r l l}")
            lines.append("\\hline")
            lines.append(
                "\\textbf{Metric} & \\textbf{Base} & \\textbf{Bull} & "
                "\\textbf{Bear} & \\textbf{Unit} & \\textbf{Provenance} \\\\"
            )
            lines.append("\\hline")
            for row in model.scenario_table:
                prov = (
                    row.provenance.value
                    if hasattr(row.provenance, "value")
                    else str(row.provenance)
                )
                lines.append(
                    f"{_tex_escape(row.metric)} & "
                    f"{_fmt_number(row.base)} & "
                    f"{_fmt_number(row.bull)} & "
                    f"{_fmt_number(row.bear)} & "
                    f"{_tex_escape(row.unit)} & "
                    f"\\footnotesize{{{_tex_escape(prov)}}} \\\\"
                )
            lines.append("\\hline")
            lines.append("\\end{tabular}")
            table_path = self.tables_dir / "scenario_table.tex"
            table_path.write_text("\n".join(lines) + "\n")
            logger.info("    wrote %s", table_path)

        # Valuation bridge table
        if model.valuation_bridge.steps:
            lines = []
            lines.append("\\begin{tabular}{l r l p{6cm}}")
            lines.append("\\hline")
            lines.append(
                "\\textbf{Step} & \\textbf{Value} & "
                "\\textbf{Provenance} & \\textbf{Note} \\\\"
            )
            lines.append("\\hline")
            for step in model.valuation_bridge.steps:
                label = step.get("label", "")
                value = step.get("value", "")
                prov = step.get("provenance", "")
                if hasattr(prov, "value"):
                    prov = prov.value
                note = step.get("note", "")
                lines.append(
                    f"{_tex_escape(str(label))} & "
                    f"{_fmt_number(value)} & "
                    f"\\footnotesize{{{_tex_escape(str(prov))}}} & "
                    f"\\small{{{_tex_escape(str(note)[:100])}}} \\\\"
                )
            lines.append("\\hline")
            lines.append("\\end{tabular}")
            table_path = self.tables_dir / "valuation_bridge.tex"
            table_path.write_text("\n".join(lines) + "\n")
            logger.info("    wrote %s", table_path)

    # ------------------------------------------------------------------
    # Chart generation
    # ------------------------------------------------------------------

    def _generate_charts(self, model: ModelState) -> None:
        """
        Generate charts from scenario data.  Produces PNG files if matplotlib
        is available, otherwise writes JSON chart specifications as fallback.

        Charts include:
          - Sensitivity tornado (ranked assumptions)
          - Scenario comparison (grouped bar chart)
          - Valuation bridge (waterfall chart)

        All chart data comes from model artifacts.
        """
        logger.info("  _generate_charts — building chart specs")
        specs = self._build_charts(model)

        if not specs:
            logger.info("    no chart data available — skipping")
            return

        if _HAS_MATPLOTLIB:
            self._render_charts_matplotlib(specs)
        else:
            # Degrade gracefully: persist specs as JSON so they can be
            # rendered later by any tool that reads them.
            logger.warning("    matplotlib not available — writing JSON chart specs")
            for spec in specs:
                spec_path = self.charts_dir / f"{spec['id']}.json"
                spec_path.write_text(json.dumps(spec, indent=2) + "\n")
                logger.info("    wrote chart spec %s", spec_path)

    def _build_charts(self, model: ModelState) -> list[dict[str, Any]]:
        """
        Create chart specifications from ModelState data.

        Returns a list of chart spec dicts.  Each spec contains:
          - id: filename stem
          - type: chart type (tornado | grouped_bar | waterfall)
          - title: display title
          - data: chart-specific data extracted from model artifacts
        """
        specs: list[dict[str, Any]] = []

        # --- Sensitivity tornado ---
        ranked_assumptions = [
            a for a in model.assumptions if a.sensitivity_rank is not None
        ]
        if ranked_assumptions:
            ranked_assumptions.sort(key=lambda a: a.sensitivity_rank)  # type: ignore[arg-type]
            specs.append(
                {
                    "id": "sensitivity_tornado",
                    "type": "tornado",
                    "title": "Sensitivity Tornado — Ranked Assumptions",
                    "data": {
                        "labels": [a.description for a in ranked_assumptions],
                        "ranks": [a.sensitivity_rank for a in ranked_assumptions],
                        "values": [
                            a.value if isinstance(a.value, (int, float)) else 0
                            for a in ranked_assumptions
                        ],
                    },
                }
            )

        # --- Scenario comparison (grouped bar) ---
        numeric_rows = [
            r
            for r in model.scenario_table
            if isinstance(r.base, (int, float))
            and isinstance(r.bull, (int, float))
            and isinstance(r.bear, (int, float))
        ]
        if numeric_rows:
            specs.append(
                {
                    "id": "scenario_comparison",
                    "type": "grouped_bar",
                    "title": "Scenario Comparison — Base / Bull / Bear",
                    "data": {
                        "metrics": [r.metric for r in numeric_rows],
                        "base": [float(r.base) for r in numeric_rows],
                        "bull": [float(r.bull) for r in numeric_rows],
                        "bear": [float(r.bear) for r in numeric_rows],
                        "units": [r.unit for r in numeric_rows],
                    },
                }
            )

        # --- Valuation bridge (waterfall) ---
        if model.valuation_bridge.steps:
            step_labels = [
                str(s.get("label", "")) for s in model.valuation_bridge.steps
            ]
            step_values = [
                float(s.get("value", 0))
                if isinstance(s.get("value"), (int, float))
                else 0.0
                for s in model.valuation_bridge.steps
            ]
            if any(v != 0 for v in step_values):
                specs.append(
                    {
                        "id": "valuation_bridge",
                        "type": "waterfall",
                        "title": "Valuation Bridge",
                        "data": {
                            "labels": step_labels,
                            "values": step_values,
                        },
                    }
                )

        return specs

    def _render_charts_matplotlib(self, specs: list[dict[str, Any]]) -> None:
        """Render chart specifications to PNG files using matplotlib."""
        for spec in specs:
            fig, ax = plt.subplots(figsize=(10, 6))  # type: ignore[union-attr]
            chart_type = spec["type"]
            data = spec["data"]

            if chart_type == "tornado":
                labels = data["labels"]
                values = data["values"]
                y_pos = list(range(len(labels)))
                # For tornado: show bars extending left (bear-side impact)
                # and right (bull-side impact) from center.  With only rank
                # data we approximate by showing value magnitude.
                ax.barh(y_pos, values, align="center", color="#2E86AB")
                ax.set_yticks(y_pos)
                ax.set_yticklabels(labels, fontsize=8)
                ax.invert_yaxis()  # highest rank at top
                ax.set_xlabel("Assumption Value")
                ax.set_title(spec["title"], fontsize=11)

            elif chart_type == "grouped_bar":
                import itertools

                metrics = data["metrics"]
                base_vals = data["base"]
                bull_vals = data["bull"]
                bear_vals = data["bear"]
                x = list(range(len(metrics)))
                width = 0.25
                ax.bar(
                    [i - width for i in x],
                    bear_vals,
                    width,
                    label="Bear",
                    color="#E74C3C",
                )
                ax.bar(x, base_vals, width, label="Base", color="#3498DB")
                ax.bar(
                    [i + width for i in x],
                    bull_vals,
                    width,
                    label="Bull",
                    color="#2ECC71",
                )
                ax.set_xticks(x)
                ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=8)
                ax.legend()
                ax.set_title(spec["title"], fontsize=11)

            elif chart_type == "waterfall":
                labels = data["labels"]
                values = data["values"]
                cumulative = []
                running = 0.0
                for v in values:
                    cumulative.append(running)
                    running += v
                colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in values]
                ax.bar(labels, values, bottom=cumulative, color=colors)
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
                ax.set_title(spec["title"], fontsize=11)
                ax.axhline(y=0, color="black", linewidth=0.5)

            fig.tight_layout()
            out_path = self.charts_dir / f"{spec['id']}.png"
            fig.savefig(str(out_path), dpi=150)
            plt.close(fig)  # type: ignore[union-attr]
            logger.info("    rendered chart %s", out_path)

    # ------------------------------------------------------------------
    # LaTeX rendering
    # ------------------------------------------------------------------

    def _render_latex(
        self,
        hypothesis: Hypothesis,
        evidence: EvidenceRegistry,
        model: ModelState,
        debate: DebateResult,
    ) -> Path:
        """
        Populate LaTeX document with structured data.

        Sections: Executive Summary, Thesis, Evidence, Model,
        Risks, Catalysts, Valuation, Appendix.

        Includes generated tables and charts via \\input / \\includegraphics.
        Adds provenance footnotes for key claims.

        Anti-hallucination rule: this method does NOT generate new analysis.
        It formats data from upstream artifacts only.
        """
        sections = self._render_sections(hypothesis, evidence, model, debate)

        # Build the full document
        lines: list[str] = []
        lines.append("\\documentclass[11pt,a4paper]{article}")
        lines.append("")
        lines.append("% --- packages ---")
        lines.append("\\usepackage[utf8]{inputenc}")
        lines.append("\\usepackage[T1]{fontenc}")
        lines.append("\\usepackage{geometry}")
        lines.append("\\geometry{margin=1in}")
        lines.append("\\usepackage{graphicx}")
        lines.append("\\usepackage{booktabs}")
        lines.append("\\usepackage{longtable}")
        lines.append("\\usepackage{hyperref}")
        lines.append("\\usepackage{xcolor}")
        lines.append("\\usepackage{parskip}")
        lines.append("")
        lines.append("% --- metadata ---")
        lines.append(
            f"\\title{{Equity Research Report: {_tex_escape(hypothesis.ticker)}}}"
        )
        lines.append(
            f"\\author{{Automated Research Pipeline — Job {_tex_escape(hypothesis.job_id)}}}"
        )
        lines.append("\\date{\\today}")
        lines.append("")
        lines.append("\\begin{document}")
        lines.append("\\maketitle")
        lines.append("\\tableofcontents")
        lines.append("\\newpage")
        lines.append("")

        # Render each section
        section_order = [
            "Executive Summary",
            "Thesis \\& Claim Decomposition",
            "Falsification Map",
            "Evidence Summary",
            "Model \\& Scenarios",
            "Charts",
            "Risks \\& Challenges",
            "Revision Requests",
            "Appendix: Open Questions",
        ]
        for section_name in section_order:
            if section_name in sections and sections[section_name].strip():
                lines.append(f"\\section{{{section_name}}}")
                lines.append(sections[section_name])
                lines.append("")

        # Provenance legend
        lines.append("\\section*{Provenance Legend}")
        lines.append("\\begin{description}")
        lines.append(
            "  \\item[SOURCED] Directly cited from a primary source "
            "(filing, transcript, data provider)."
        )
        lines.append(
            "  \\item[ASSUMPTION] Analyst assumption — not backed by direct evidence."
        )
        lines.append(
            "  \\item[DERIVED] Computed or inferred from sourced data and/or assumptions."
        )
        lines.append("  \\item[UNVERIFIED] Not yet verified against any source.")
        lines.append("\\end{description}")
        lines.append("")

        lines.append("\\end{document}")

        tex_path = self.output_dir / "report.tex"
        tex_path.write_text("\n".join(lines) + "\n")
        logger.info("  wrote %s", tex_path)
        return tex_path

    # ------------------------------------------------------------------
    # PDF compilation
    # ------------------------------------------------------------------

    def _compile_pdf(self, tex_path: Path) -> Path | None:
        """
        Compile .tex to .pdf via pdflatex or tectonic.

        Attempts pdflatex first (two passes for TOC), then falls back to
        tectonic.  Returns the path to the generated PDF, or None if no
        LaTeX compiler is available.
        """
        pdf_path = tex_path.with_suffix(".pdf")

        # Try pdflatex
        pdflatex = shutil.which("pdflatex")
        if pdflatex:
            logger.info("  _compile_pdf — using pdflatex")
            try:
                for pass_num in (1, 2):
                    result = subprocess.run(
                        [
                            pdflatex,
                            "-interaction=nonstopmode",
                            "-output-directory",
                            str(tex_path.parent),
                            str(tex_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        cwd=str(tex_path.parent),
                    )
                    if result.returncode != 0:
                        logger.warning(
                            "  pdflatex pass %d exited %d: %s",
                            pass_num,
                            result.returncode,
                            result.stderr[-500:] if result.stderr else "(no stderr)",
                        )
                        break
                if pdf_path.exists():
                    logger.info("  compiled %s", pdf_path)
                    return pdf_path
                logger.warning("  pdflatex ran but PDF not found at %s", pdf_path)
            except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
                logger.warning("  pdflatex failed: %s", exc)

        # Try tectonic
        tectonic = shutil.which("tectonic")
        if tectonic:
            logger.info("  _compile_pdf — using tectonic")
            try:
                result = subprocess.run(
                    [tectonic, str(tex_path)],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    cwd=str(tex_path.parent),
                )
                if result.returncode == 0 and pdf_path.exists():
                    logger.info("  compiled %s", pdf_path)
                    return pdf_path
                logger.warning(
                    "  tectonic exited %d: %s",
                    result.returncode,
                    result.stderr[-500:] if result.stderr else "(no stderr)",
                )
            except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
                logger.warning("  tectonic failed: %s", exc)

        # No compiler available — degrade gracefully
        logger.warning(
            "  _compile_pdf — no LaTeX compiler found (pdflatex, tectonic). "
            "Skipping PDF compilation. The .tex file is available at %s",
            tex_path,
        )
        return None
