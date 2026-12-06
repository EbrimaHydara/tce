"""Conservative scoring of persisted TCE model outputs."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from data.processes.common import TCEError, configured_path, read_csv_rows, write_csv_atomic
from data.processes.trials import construct_trials, load_main_trials
from experiments.runner import RAW_FIELDS, raw_predictions_path

SCORE_FIELDS = (
    "model", "trial_id", "target_id", "source_id", "condition", "sampling_fps", "raw_response",
    "parsed_choice", "valid_parse", "runtime_success", "correct_option", "correct", "error_type",
)


def _truth(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    rows = load_main_trials(config) + construct_trials(config, sampling_fps=8, ablation_only=True)
    return {row["trial_id"]: row for row in rows}


def score_results(config: Mapping[str, Any]) -> Path:
    raw_path = raw_predictions_path(config)
    if not raw_path.is_file(): raise TCEError(f"No raw predictions found: {raw_path}")
    raw = read_csv_rows(raw_path, RAW_FIELDS); truth = _truth(config)
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pred in raw:
        key = (pred["model"], pred["trial_id"])
        if key in seen: raise TCEError(f"Duplicate raw prediction row: {key}")
        seen.add(key)
        trial = truth.get(pred["trial_id"])
        if trial is None: raise TCEError(f"Prediction references unknown trial {pred['trial_id']}")
        runtime = pred["runtime_success"].lower() == "true"; valid = pred["valid_parse"].lower() == "true"
        correct = "" if not runtime else ("1" if valid and pred["parsed_choice"] == trial["correct_option"] else "0")
        rows.append({
            "model": pred["model"], "trial_id": pred["trial_id"], "target_id": pred["target_id"],
            "source_id": pred["source_id"], "condition": pred["condition"], "sampling_fps": pred["sampling_fps"],
            "raw_response": pred["raw_response"], "parsed_choice": pred["parsed_choice"], "valid_parse": pred["valid_parse"],
            "runtime_success": pred["runtime_success"], "correct_option": trial["correct_option"], "correct": correct,
            "error_type": pred["error_type"],
        })
    rows.sort(key=lambda r: (r["model"], int(r["sampling_fps"]), r["target_id"], r["condition"]))
    out = configured_path(config, "results_root", "experiments/results") / "scores.csv"
    write_csv_atomic(out, SCORE_FIELDS, rows)
    print(f"scored rows: {len(rows)} -> {out}")
    return out
