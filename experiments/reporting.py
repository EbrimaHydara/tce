"""Phase-14 analysis orchestration and Markdown reporting for TCE."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.processes.dataset import DatasetError, configured_path, load_config, parse_bool, read_csv_rows, resolve_repo_path
from data.processes.freeze import verify_scientific_freeze
from experiments.benchmark import BENCHMARK_FIELDS, BENCHMARK_SUMMARY_FIELDS
from experiments.scoring import PREDICTION_FIELDS, SCORE_FIELDS, score_run
from experiments.statistics import ACCURACY_FIELDS, CI_FIELDS, PAIRED_FIELDS, analyze_run
from experiments.tables import MAIN_RESULT_FIELDS, SIGNIFICANCE_FIELDS, generate_tables


@dataclass(frozen=True, slots=True)
class ReportResult:
    run_id: str
    scored_rows: int
    invalid_rows: int
    model_count: int
    target_count: int
    experiment_summary_path: str
    error_summary_path: str
    benchmark_report_path: str


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = text.encode("utf-8")
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _fmt_pct(value: str | float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    freeze_cfg = config.get("freeze", {})
    if not isinstance(freeze_cfg, Mapping):
        freeze_cfg = {}
    path = resolve_repo_path(str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json")))
    if not path.is_file():
        raise DatasetError(f"Scientific freeze manifest is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "frozen":
        raise DatasetError(f"Scientific freeze manifest is not frozen: {path}")
    return payload


def _benchmark_markdown(config: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    results_root = configured_path(config, "results_root", "experiments/results")
    benchmark_id = str(manifest["benchmark_evidence"]["benchmark_id"])
    raw = [row for row in read_csv_rows(results_root / "benchmarks" / "benchmark.csv", BENCHMARK_FIELDS) if row["benchmark_id"] == benchmark_id]
    summary = [row for row in read_csv_rows(results_root / "benchmarks" / "benchmark_summary.csv", BENCHMARK_SUMMARY_FIELDS) if row["benchmark_id"] == benchmark_id]
    if len(raw) != int(manifest["benchmark_evidence"]["rows"]):
        raise DatasetError(f"Benchmark report source rows do not match frozen evidence for {benchmark_id}")

    lines = [
        "# TCE Benchmark Report",
        "",
        f"- Benchmark version: `{manifest['benchmark_version']}`",
        f"- Freeze ID: `{manifest['freeze_id']}`",
        f"- Benchmark ID: `{benchmark_id}`",
        f"- Sample targets: {manifest['benchmark_evidence']['sample_targets']}",
        f"- Benchmark rows: {len(raw)}",
        f"- Success/failure: {manifest['benchmark_evidence']['success_rows']} / {manifest['benchmark_evidence']['failure_rows']}",
        f"- Valid parses: {manifest['benchmark_evidence']['valid_parse_rows']}",
        f"- Final target decision: {manifest['decision']['final_target_count']}",
        "",
        "## Frozen runtime",
        "",
    ]
    for key, value in manifest.get("runtime_at_freeze", {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Evaluators", "", "| Model | Checkpoint | Revision | Quantization |", "|---|---|---|---|"])
    for model_id in sorted(key for key in manifest.get("models", {}) if key != "mistral"):
        model = manifest["models"][model_id]
        lines.append(
            f"| {model_id} | {model['model_id']} | `{model['revision']}` | {model['quantization']} |"
        )
    lines.extend(
        [
            "",
            "## Runtime / VRAM by condition",
            "",
            "| Model | Condition | n | Success | Mean total (s) | P95 total (s) | Peak VRAM (MB) | Projected all targets (h) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            f"| {row['model_id']} | {row['condition']} | {row['n']} | {row['success_count']} | "
            f"{row['mean_total_time_sec']} | {row['p95_total_time_sec']} | {row['peak_vram_mb']} | "
            f"{row['projected_all_eligible_hours']} |"
        )
    lines.extend(
        [
            "",
            "## Freeze decision evidence",
            "",
            str(manifest["decision"]["rationale"]),
            "",
            "This report records feasibility evidence only; it does not interpret evaluator accuracy.",
            "",
        ]
    )
    return "\n".join(lines)


def _representative_examples(*, run_id: str, config: Mapping[str, Any]) -> list[str]:
    """Return deterministic paired examples for human review, without interpretation."""

    root = configured_path(config, "results_root", "experiments/results")
    scores = [
        row
        for row in read_csv_rows(root / "scored" / "scores.csv", SCORE_FIELDS)
        if row["run_id"] == run_id
    ]
    by_key = {(row["model_id"], row["target_id"], row["condition"]): row for row in scores}
    model_ids = sorted({row["model_id"] for row in scores})
    target_ids = sorted({row["target_id"] for row in scores})

    def score(model_id: str, target_id: str, condition: str) -> int | None:
        row = by_key.get((model_id, target_id, condition))
        return None if row is None else int(row["score"])

    def describe(model_id: str, target_id: str) -> str:
        parts = []
        for condition in ("TO", "RTC", "ITC"):
            row = by_key[(model_id, target_id, condition)]
            pred = row["prediction"] or "invalid"
            parts.append(
                f"{condition}={pred} ({'correct' if row['score'] == '1' else 'wrong'})"
            )
        return f"`{target_id}` — " + "; ".join(parts)

    definitions = (
        ("Real context helpful (TO wrong → RTC correct)", lambda m, t: score(m, t, "TO") == 0 and score(m, t, "RTC") == 1),
        ("Real context distracting (TO correct → RTC wrong)", lambda m, t: score(m, t, "TO") == 1 and score(m, t, "RTC") == 0),
        ("Irrelevant context distracting (RTC correct → ITC wrong)", lambda m, t: score(m, t, "RTC") == 1 and score(m, t, "ITC") == 0),
        ("Irrelevant context helpful (RTC wrong → ITC correct)", lambda m, t: score(m, t, "RTC") == 0 and score(m, t, "ITC") == 1),
    )

    lines: list[str] = []
    for model_id in model_ids:
        lines.extend([f"### {model_id}", ""])
        complete_targets = [
            target_id
            for target_id in target_ids
            if all((model_id, target_id, c) in by_key for c in ("TO", "RTC", "ITC"))
        ]
        for label, predicate in definitions:
            matches = [target_id for target_id in complete_targets if predicate(model_id, target_id)]
            lines.append(f"- **{label}:**")
            if not matches:
                lines.append("  - none")
            else:
                for target_id in matches[:3]:
                    lines.append("  - " + describe(model_id, target_id))
        lines.append("")
    return lines


def _experiment_markdown(
    *,
    run_id: str,
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> str:
    root = configured_path(config, "results_root", "experiments/results")
    accuracy = [row for row in read_csv_rows(root / "statistics" / "condition_accuracy.csv", ACCURACY_FIELDS) if row["run_id"] == run_id]
    paired = [row for row in read_csv_rows(root / "statistics" / "paired_tests.csv", PAIRED_FIELDS) if row["run_id"] == run_id]
    predictions = [row for row in read_csv_rows(root / "raw" / "predictions.csv", PREDICTION_FIELDS) if row["run_id"] == run_id]
    main = read_csv_rows(root / "tables" / "table_main_results.csv", MAIN_RESULT_FIELDS)
    significance = read_csv_rows(root / "tables" / "table_significance.csv", SIGNIFICANCE_FIELDS)
    if not accuracy or not main or not predictions:
        raise DatasetError(f"Missing derived/raw results for run {run_id}")

    model_ids = sorted({row["model_id"] for row in accuracy})
    target_counts = {int(row["n"]) for row in accuracy}
    expected_models = sorted(key for key in manifest.get("models", {}) if key != "mistral")
    expected_targets = int(manifest["decision"]["final_target_count"])
    expected_rows = expected_targets * 3 * len(expected_models)
    observed_keys = {(row["model_id"], row["trial_id"]) for row in predictions}
    full_complete = len(observed_keys) == expected_rows and {row["model_id"] for row in predictions} == set(expected_models)
    lines = [
        "# TCE Experiment Summary",
        "",
        f"- Run ID: `{run_id}`",
        f"- Frozen benchmark version: `{manifest['benchmark_version']}`",
        f"- Freeze ID: `{manifest['freeze_id']}`",
        f"- Models analyzed: {len(model_ids)}",
        f"- Paired targets/model: {', '.join(str(v) for v in sorted(target_counts))}",
        f"- Raw completion: {len(observed_keys)} / {expected_rows} frozen model × trial pairs",
        f"- Phase-15 full-run gate: {'PASS' if full_complete else 'INCOMPLETE'}",
        "",
        "## Condition accuracy and deltas",
        "",
        "| Model | TO | RTC | ITC | RTC−TO | ITC−TO | RTC−ITC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in main:
        lines.append(
            f"| {row['model_id']} | {_fmt_pct(row['to_accuracy'])} | {_fmt_pct(row['rtc_accuracy'])} | "
            f"{_fmt_pct(row['itc_accuracy'])} | {_fmt_pct(row['delta_rtc_to'])} | "
            f"{_fmt_pct(row['delta_itc_to'])} | {_fmt_pct(row['delta_rtc_itc'])} |"
        )

    lines.extend(
        [
            "",
            "## Paired tests",
            "",
            "| Model | Comparison | Test | Statistic | Raw p | Holm p | Significant | Delta |",
            "|---|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for row in paired:
        delta = _fmt_pct(row["delta_accuracy"]) if row["delta_accuracy"] else ""
        lines.append(
            f"| {row['model_id']} | {row['comparison']} | {row['test']} | {row['statistic']} | "
            f"{row['p_value']} | {row['adjusted_p_value']} | {row['significant']} | {delta} |"
        )

    lines.extend(
        [
            "",
            "## Bootstrap intervals for paired deltas",
            "",
            "| Model | Comparison | Delta | CI lower | CI upper |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in significance:
        lines.append(
            f"| {row['model_id']} | {row['comparison']} | {_fmt_pct(row['delta_accuracy'])} | "
            f"{_fmt_pct(row['ci_lower'])} | {_fmt_pct(row['ci_upper'])} |"
        )
    lines.extend(
        [
            "",
            "## Invalid / empty response rates",
            "",
            "| Model | Condition | n | Invalid | Invalid rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in sorted(accuracy, key=lambda r: (r["model_id"], ("TO", "RTC", "ITC").index(r["condition"]))):
        n = int(row["n"])
        invalid = int(row["invalid_count"])
        rate = invalid / n if n else 0.0
        lines.append(
            f"| {row['model_id']} | {row['condition']} | {n} | {invalid} | {100.0 * rate:.2f}% |"
        )

    lines.extend(["", "## Representative paired examples", ""] )
    lines.extend(_representative_examples(run_id=run_id, config=config))
    lines.extend(
        [
            "These examples are deterministic review pointers selected from persisted scores; "
            "the reporting code does not assign causal interpretation.",
            "",
            "These are measured descriptive/statistical outputs from the persisted run. "
            "No causal interpretation is inferred by the reporting code.",
            "",
        ]
    )
    return "\n".join(lines)


def _error_markdown(*, run_id: str, config: Mapping[str, Any]) -> str:
    root = configured_path(config, "results_root", "experiments/results")
    predictions = [row for row in read_csv_rows(root / "raw" / "predictions.csv", PREDICTION_FIELDS) if row["run_id"] == run_id]
    if not predictions:
        raise DatasetError(f"No raw prediction rows found for run {run_id}")

    groups: defaultdict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in predictions:
        groups[(row["model_id"], row["condition"])].append(row)
    lines = [
        "# TCE Error Summary",
        "",
        f"- Run ID: `{run_id}`",
        f"- Raw prediction rows: {len(predictions)}",
        "",
        "| Model | Condition | Runtime failures | Invalid/empty responses | Parse errors | OOMs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (model_id, condition), rows in sorted(groups.items()):
        runtime = sum(not parse_bool(row["success"]) for row in rows)
        invalid = sum(str(row["parse_status"]).lower() != "valid" for row in rows)
        parse_errors = sum(str(row["error_type"]).lower() == "parse" for row in rows)
        ooms = sum(str(row["error_type"]).lower() == "oom" for row in rows)
        lines.append(f"| {model_id} | {condition} | {runtime} | {invalid} | {parse_errors} | {ooms} |")

    error_types = Counter(row["error_type"] or "none" for row in predictions if row["error_type"])
    lines.extend(["", "## Error types", ""])
    if error_types:
        for error_type, count in sorted(error_types.items()):
            lines.append(f"- {error_type}: {count}")
    else:
        lines.append("- none")

    diagnostics = [row for row in predictions if row["error_message"]][:10]
    lines.extend(["", "## Representative diagnostics", ""])
    if diagnostics:
        for row in diagnostics:
            message = row["error_message"].replace("\n", " ").strip()
            lines.append(f"- `{row['model_id']} / {row['trial_id']}`: {message}")
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def generate_reports(
    *,
    run_id: str | None = None,
    config_path: str | Path = "configs/tce.yaml",
    verbose: bool = False,
) -> ReportResult:
    verify_scientific_freeze(config_path=config_path)
    config = load_config(config_path)
    manifest = _manifest(config)
    scoring = score_run(run_id=run_id, config_path=config_path, verbose=verbose)
    stats = analyze_run(run_id=scoring.run_id, config_path=config_path, verbose=verbose)
    generate_tables(run_id=scoring.run_id, config_path=config_path, verbose=verbose)
    results_root = configured_path(config, "results_root", "experiments/results")
    reports_root = results_root / "reports"
    benchmark_path = reports_root / "benchmark.md"
    experiment_path = reports_root / "experiment-summary.md"
    error_path = reports_root / "error-summary.md"
    _atomic_write_text(benchmark_path, _benchmark_markdown(config, manifest))
    _atomic_write_text(
        experiment_path,
        _experiment_markdown(run_id=scoring.run_id, config=config, manifest=manifest),
    )
    _atomic_write_text(error_path, _error_markdown(run_id=scoring.run_id, config=config))

    if verbose:
        print(f"[reports] {scoring.run_id}: output={reports_root}")
    return ReportResult(
        run_id=scoring.run_id,
        scored_rows=scoring.scored_rows,
        invalid_rows=scoring.invalid_rows,
        model_count=stats.model_count,
        target_count=stats.target_count,
        experiment_summary_path=str(experiment_path),
        error_summary_path=str(error_path),
        benchmark_report_path=str(benchmark_path),
    )


__all__ = ["ReportResult", "generate_reports"]
