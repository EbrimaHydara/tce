"""Compact Markdown tables generated from TCE statistical summaries."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.common import configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS, PAIRWISE_FIELDS


def generate_tables(config: Mapping[str, Any]) -> dict[str, Path]:
    root = configured_path(config, "results_root", "experiments/results")
    cond = read_csv_rows(root / "condition_summary.csv", CONDITION_FIELDS)
    pair = read_csv_rows(root / "pairwise_summary.csv", PAIRWISE_FIELDS)
    lines = [
        "# TCE Main Results",
        "",
        "| Model | ITE | CTX1 | CTX2 | CTX3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in sorted({r["model"] for r in cond if r["scope"] == "main"}):
        rows = {r["condition"]: r for r in cond if r["model"] == model and r["scope"] == "main"}
        lines.append(
            f"| {model} | {rows['ITE']['accuracy']} | {rows['CTX1']['accuracy']} | "
            f"{rows['CTX2']['accuracy']} | {rows['CTX3']['accuracy']} |"
        )
    lines += [
        "",
        "| Model | Contrast | Delta | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for r in pair:
        lines.append(
            f"| {r['model']} | {r['comparison']} | {r['delta_accuracy']} | "
            f"[{r['ci_lower']}, {r['ci_upper']}] | {r['holm_p_value']} |"
        )
    main = root / "main_results.md"
    main.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"main": main}
