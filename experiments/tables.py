"""Phase-14 deterministic paper-table generation from persisted TCE results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.processes.dataset import (
    DatasetError,
    SOURCE_FIELDS,
    atomic_write_csv,
    configured_path,
    load_config,
    parse_bool,
    read_csv_rows,
    resolve_repo_path,
)
from data.processes.targets import TARGET_FIELDS
from experiments.statistics import ACCURACY_FIELDS, CI_FIELDS, PAIRED_FIELDS


DATASET_MODEL_FIELDS = (
    "target_count",
    "category_count",
    "context_before_sec",
    "context_after_sec",
    "target_frames",
    "before_frames",
    "after_frames",
    "model_id",
    "model_name",
    "family",
    "quantization",
)
MAIN_RESULT_FIELDS = (
    "model_id",
    "to_accuracy",
    "rtc_accuracy",
    "itc_accuracy",
    "delta_rtc_to",
    "delta_itc_to",
    "delta_rtc_itc",
)
SIGNIFICANCE_FIELDS = (
    "model_id",
    "comparison",
    "delta_accuracy",
    "p_value",
    "adjusted_p_value",
    "significant",
    "ci_lower",
    "ci_upper",
)


@dataclass(frozen=True, slots=True)
class TableResult:
    run_id: str
    dataset_models_path: str
    main_results_path: str
    significance_path: str




def _format_delta(value: float) -> str:
    if abs(value) < 5e-15:
        value = 0.0
    return f"{value:.10g}"

def _family(model_id: str, model_name: str) -> str:
    mapping = {
        "qwen": "Qwen2.5-VL",
        "internvl": "InternVL2.5",
        "llava": "LLaVA-NeXT-Video",
    }
    return mapping.get(model_id, model_name.split("/")[-1])


def _filter_run(rows: Sequence[Mapping[str, str]], run_id: str, label: str) -> list[dict[str, str]]:
    selected = [dict(row) for row in rows if row.get("run_id") == run_id]
    if not selected:
        raise DatasetError(f"No {label} rows found for run {run_id}")
    return selected


def generate_tables(
    *,
    run_id: str,
    config_path: str | Path = "configs/tce.yaml",
    dry_run: bool = False,
    verbose: bool = False,
) -> TableResult:
    config = load_config(config_path)
    results_root = configured_path(config, "results_root", "experiments/results")
    stats_root = results_root / "statistics"
    tables_root = results_root / "tables"
    metadata_root = configured_path(config, "metadata_root", "data/metadata")

    accuracy = _filter_run(read_csv_rows(stats_root / "condition_accuracy.csv", ACCURACY_FIELDS), run_id, "accuracy")
    paired = _filter_run(read_csv_rows(stats_root / "paired_tests.csv", PAIRED_FIELDS), run_id, "paired-test")
    ci = _filter_run(read_csv_rows(stats_root / "confidence_intervals.csv", CI_FIELDS), run_id, "confidence-interval")

    targets = read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)
    sources = read_csv_rows(metadata_root / "sources.csv", SOURCE_FIELDS)
    source_by_id = {row["source_id"]: row for row in sources}
    selected_targets = [row for row in targets if parse_bool(row["selected"])]
    categories = {
        source_by_id[row["source_id"]]["crime_category"]
        for row in selected_targets
        if row["source_id"] in source_by_id
    }

    freeze_cfg = config.get("freeze", {})
    if not isinstance(freeze_cfg, Mapping):
        freeze_cfg = {}
    manifest_path = resolve_repo_path(str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json")))
    if not manifest_path.is_file():
        raise DatasetError(f"Scientific freeze manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_models = manifest.get("models", {})

    context_cfg = config.get("context", {}) if isinstance(config.get("context", {}), Mapping) else {}
    frame_cfg = config.get("frames", {}) if isinstance(config.get("frames", {}), Mapping) else {}
    dataset_model_rows: list[dict[str, str]] = []
    model_ids = sorted({row["model_id"] for row in accuracy})
    for model_id in model_ids:
        model = manifest_models.get(model_id)
        if not isinstance(model, Mapping):
            raise DatasetError(f"Scientific freeze manifest has no evaluator model entry for {model_id}")
        dataset_model_rows.append(
            {
                "target_count": str(len(selected_targets)),
                "category_count": str(len(categories)),
                "context_before_sec": str(context_cfg.get("before_sec", "")),
                "context_after_sec": str(context_cfg.get("after_sec", "")),
                "target_frames": str(frame_cfg.get("target_frames", "")),
                "before_frames": str(frame_cfg.get("before_frames", "")),
                "after_frames": str(frame_cfg.get("after_frames", "")),
                "model_id": model_id,
                "model_name": str(model.get("model_id", "")),
                "family": _family(model_id, str(model.get("model_id", ""))),
                "quantization": str(model.get("quantization", "")),
            }
        )

    accuracy_lookup = {(row["model_id"], row["condition"]): row["accuracy"] for row in accuracy}
    delta_lookup = {
        (row["model_id"], row["comparison"]): row["delta_accuracy"]
        for row in paired
        if row["test"] == "mcnemar"
    }
    main_rows: list[dict[str, str]] = []
    for model_id in model_ids:
        main_rows.append(
            {
                "model_id": model_id,
                "to_accuracy": accuracy_lookup[(model_id, "TO")],
                "rtc_accuracy": accuracy_lookup[(model_id, "RTC")],
                "itc_accuracy": accuracy_lookup[(model_id, "ITC")],
                "delta_rtc_to": delta_lookup[(model_id, "RTC_vs_TO")],
                "delta_itc_to": _format_delta(-float(delta_lookup[(model_id, "TO_vs_ITC")])),
                "delta_rtc_itc": delta_lookup[(model_id, "RTC_vs_ITC")],
            }
        )

    ci_lookup = {(row["model_id"], row["estimand"]): row for row in ci}
    significance_rows: list[dict[str, str]] = []
    for row in paired:
        if row["test"] != "mcnemar":
            continue
        ci_row = ci_lookup.get((row["model_id"], row["comparison"]))
        if ci_row is None:
            raise DatasetError(
                f"Missing bootstrap CI for {row['model_id']} × {row['comparison']}"
            )
        significance_rows.append(
            {
                "model_id": row["model_id"],
                "comparison": row["comparison"],
                "delta_accuracy": row["delta_accuracy"],
                "p_value": row["p_value"],
                "adjusted_p_value": row["adjusted_p_value"],
                "significant": row["significant"],
                "ci_lower": ci_row["ci_lower"],
                "ci_upper": ci_row["ci_upper"],
            }
        )
    significance_rows.sort(key=lambda row: (row["model_id"], row["comparison"]))

    dataset_path = tables_root / "table_dataset_models.csv"
    main_path = tables_root / "table_main_results.csv"
    significance_path = tables_root / "table_significance.csv"
    atomic_write_csv(dataset_path, DATASET_MODEL_FIELDS, dataset_model_rows, dry_run=dry_run)
    atomic_write_csv(main_path, MAIN_RESULT_FIELDS, main_rows, dry_run=dry_run)
    atomic_write_csv(significance_path, SIGNIFICANCE_FIELDS, significance_rows, dry_run=dry_run)

    if verbose:
        print(f"[tables] {run_id}: {len(dataset_model_rows)} model rows; output={tables_root}")
    return TableResult(
        run_id=run_id,
        dataset_models_path=str(dataset_path),
        main_results_path=str(main_path),
        significance_path=str(significance_path),
    )


__all__ = [
    "DATASET_MODEL_FIELDS",
    "MAIN_RESULT_FIELDS",
    "SIGNIFICANCE_FIELDS",
    "TableResult",
    "generate_tables",
]
