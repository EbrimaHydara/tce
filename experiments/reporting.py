"""Research-facing report generation for the active TCE study."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from data.processes.common import configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS, PAIRWISE_FIELDS


def generate_report(config: Mapping[str, Any]) -> Path:
    root = configured_path(config, "results_root", "experiments/results")
    cond = read_csv_rows(root / "condition_summary.csv", CONDITION_FIELDS)
    pair = read_csv_rows(root / "pairwise_summary.csv", PAIRWISE_FIELDS)
    stats = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    lines = [
        "# Temporal Context Evaluation Results",
        "",
        "TCE evaluates the same human-grounded target event as continuous same-video bidirectional context expands from ITE to CTX1, CTX2, and CTX3. All trials use the canonical 4 fps global-grid samples.",
        "",
        "## Main results",
        "",
    ]
    for model in sorted({r["model"] for r in cond}):
        lines.append(f"### {model}")
        lines.append("")
        q = stats["models"][model]["cochran_q"]
        p = stats["models"][model]["p_value"]
        lines.append(f"Cochran's Q across ITE/CTX1/CTX2/CTX3: Q={q:.6g}, p={p:.6g}.")
        lines.append("")
        lines.append("| Condition | Accuracy | 95% percentile bootstrap CI | Valid / n |")
        lines.append("|---|---:|---:|---:|")
        for r in [x for x in cond if x["model"] == model]:
            lines.append(f"| {r['condition']} | {r['accuracy']} | [{r['ci_lower']}, {r['ci_upper']}] | {r['valid']} / {r['n']} |")
        lines.append("")
        lines.append("| Planned contrast | Delta | 95% CI | Gain | Loss | Exact McNemar p | Holm p |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in [x for x in pair if x["model"] == model]:
            lines.append(
                f"| {r['comparison']} | {r['delta_accuracy']} | "
                f"[{r['ci_lower']}, {r['ci_upper']}] | "
                f"{r['gain']} | {r['loss']} | "
                f"{r['p_value']} | {r['holm_p_value']} |"
            )
        lines.append("")
    lines += [
        "## Interpretation boundary",
        "",
        "These benchmark results concern controlled selection of visible event descriptions. They do not establish identity, intent, guilt, legal culpability, courtroom reliability, or autonomous investigative capability.",
        "",
    ]
    out = root / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {out}")
    return out
