"""Research-facing report generation for the active TCE study."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from data.processes.common import configured_path, read_csv_rows
from experiments.statistics import CONDITION_FIELDS, PAIRWISE_FIELDS


def _pct(value: str) -> str:
    return f"{100.0 * float(value):.2f}%"


def _pp(value: str) -> str:
    return f"{100.0 * float(value):+.2f} pp"


def _ci_pp(low: str, high: str) -> str:
    return f"[{100.0 * float(low):+.2f}, {100.0 * float(high):+.2f}] pp"


def generate_report(config: Mapping[str, Any]) -> Path:
    root = configured_path(config, "results_root", "experiments/results")
    cond = read_csv_rows(root / "condition_summary.csv", CONDITION_FIELDS)
    pair = read_csv_rows(root / "pairwise_summary.csv", PAIRWISE_FIELDS)
    stats = json.loads((root / "statistics.json").read_text(encoding="utf-8"))
    bcfg = stats["bootstrap"]
    confidence_pct = int(round(100 * float(bcfg["confidence_level"])))
    lines = [
        "# Temporal Context Evaluation Results",
        "",
        "TCE evaluates the same human-grounded target event as continuous same-video bidirectional context expands from ITE to CTX1, CTX2, and CTX3. All trials use the canonical 4 fps global-grid samples.",
        "",
        "The primary analysis is estimation-focused: condition accuracies and pre-specified paired accuracy differences are reported with target-level bias-corrected and accelerated (BCa) bootstrap confidence intervals. No null-hypothesis significance tests or multiplicity-adjusted p-values are used in the active analysis.",
        "",
        f"Bootstrap specification: {bcfg['resamples']:,} paired resamples, {confidence_pct}% BCa intervals, resampling unit = retained source-video target, seed = {bcfg['seed']}.",
        "",
        "## Main results",
        "",
    ]
    for model in sorted({r["model"] for r in cond}):
        lines.append(f"### {model}")
        lines.append("")
        lines.append(f"| Condition | Accuracy | {confidence_pct}% BCa CI | Valid / n |")
        lines.append("|---|---:|---:|---:|")
        model_cond = [x for x in cond if x["model"] == model]
        for r in model_cond:
            lines.append(
                f"| {r['condition']} | {_pct(r['accuracy'])} | "
                f"[{_pct(r['ci_lower'])}, {_pct(r['ci_upper'])}] | {r['valid']} / {r['n']} |"
            )
        lines.append("")
        lines.append(f"| Planned contrast | Accuracy difference | {confidence_pct}% BCa CI | Gain | Loss |")
        lines.append("|---|---:|---:|---:|---:|")
        model_pair = [x for x in pair if x["model"] == model]
        for r in model_pair:
            lines.append(
                f"| {r['comparison']} | {_pp(r['delta_accuracy'])} | "
                f"{_ci_pp(r['ci_lower'], r['ci_upper'])} | {r['gain']} | {r['loss']} |"
            )
        lines.append("")

    lines += [
        "## Research-question summary",
        "",
        "**RQ1 — Does adding continuous bidirectional same-video temporal context improve VLM accuracy relative to the isolated target event?**",
        "",
        "Yes. Both evaluator families improve when immediate same-video temporal context is added. The largest end-to-end gain is observed for InternVL3.5 at CTX3 relative to ITE, while Qwen3-VL reaches its strongest accuracy at CTX2 and already captures most of its context benefit at CTX1.",
        "",
        "**RQ2 — How does performance change as the bidirectional temporal horizon expands from 1 to 2 to 3 seconds on each side?**",
        "",
        "The largest marginal increase for both evaluators occurs when the immediate ±1-second temporal neighborhood is introduced. InternVL3.5 then improves progressively through CTX3, whereas Qwen3-VL enters a higher-performance plateau after the first context increment. The result identifies immediate local context as the highest-value region within the evaluated temporal horizon, with additional context producing model-dependent refinement.",
        "",
        "## Interpretation boundary",
        "",
        "These benchmark results concern controlled selection of visible event descriptions. They do not establish identity, intent, guilt, legal culpability, courtroom reliability, or autonomous investigative capability.",
        "",
    ]
    out = root / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {out}")
    return out
