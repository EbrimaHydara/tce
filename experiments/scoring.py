"""analysis scoring for persisted TCE evaluator outputs.

Scoring is deliberately downstream of inference.  Raw responses remain the
auditable source record in ``results/raw/predictions.csv``; this module joins
those records to the frozen model-independent exam in ``trials.csv``, verifies
the conservative A/B/C parser result, applies the frozen invalid-output rule,
and writes deterministic per-trial scores.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.processes.dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    load_config,
    parse_bool,
    read_csv_rows,
    resolve_repo_path,
)
from data.processes.trials import TRIAL_FIELDS
from models.evaluators.base import normalize_prediction


CONDITIONS = ("TO", "RTC", "ITC")
PREDICTION_FIELDS = (
    "run_id",
    "trial_id",
    "target_id",
    "model_id",
    "model_revision",
    "condition",
    "prediction",
    "raw_response",
    "inference_time_sec",
    "preprocess_time_sec",
    "total_time_sec",
    "peak_vram_mb",
    "success",
    "parse_status",
    "error_type",
    "error_message",
    "prompt_version",
    "started_at",
    "completed_at",
)
SCORE_FIELDS = (
    "run_id",
    "trial_id",
    "target_id",
    "model_id",
    "condition",
    "prediction",
    "correct_option",
    "correct",
    "valid_response",
    "answer_type_selected",
    "score",
)


@dataclass(frozen=True, slots=True)
class ScoringResult:
    run_id: str
    prediction_rows: int
    scored_rows: int
    invalid_rows: int
    output_path: str


def _paths(config: Mapping[str, Any]) -> tuple[Path, Path]:
    root = configured_path(config, "results_root", "experiments/results")
    return root / "raw" / "predictions.csv", root / "scored" / "scores.csv"


def _resolve_run_id(rows: Sequence[Mapping[str, str]], run_id: str | None) -> str:
    available = sorted({str(row.get("run_id", "")).strip() for row in rows if str(row.get("run_id", "")).strip()})
    if run_id is not None:
        value = str(run_id).strip()
        if not value:
            raise DatasetError("--run-id cannot be empty")
        if value not in available:
            raise DatasetError(f"Run {value!r} is not present in predictions.csv; available: {available}")
        return value
    if not available:
        raise DatasetError("predictions.csv contains no experiment runs")
    if len(available) != 1:
        raise DatasetError(
            "predictions.csv contains multiple runs; specify --run-id explicitly: "
            + ", ".join(available)
        )
    return available[0]


def _validate_prediction_row(row: Mapping[str, str], trial: Mapping[str, str]) -> tuple[str, str]:
    """Return the authoritative normalized prediction and parse status.

    Successful rows are re-parsed from the exact persisted raw response.  The
    persisted ``prediction`` and ``parse_status`` fields must agree with that
    conservative parser.  Runtime-failure rows are scored invalid regardless
    of any stray textual payload.
    """

    if str(row.get("target_id", "")) != str(trial.get("target_id", "")):
        raise DatasetError(f"Prediction target_id mismatch for trial {row.get('trial_id')}")
    if str(row.get("condition", "")) != str(trial.get("condition", "")):
        raise DatasetError(f"Prediction condition mismatch for trial {row.get('trial_id')}")
    if str(row.get("prompt_version", "")) != str(trial.get("prompt_version", "")):
        raise DatasetError(f"Prediction prompt_version mismatch for trial {row.get('trial_id')}")

    if not parse_bool(row.get("success")):
        return "", "invalid"

    prediction, parse_status = normalize_prediction(row.get("raw_response", ""))
    recorded_prediction = str(row.get("prediction", "")).strip().upper()
    recorded_status = str(row.get("parse_status", "")).strip().lower()
    if recorded_prediction != prediction or recorded_status != parse_status:
        raise DatasetError(
            f"Prediction parser mismatch for {row.get('model_id')} × {row.get('trial_id')}: "
            f"recorded=({recorded_prediction!r}, {recorded_status!r}) "
            f"reparsed=({prediction!r}, {parse_status!r})"
        )
    return prediction, parse_status


def _answer_type(trial: Mapping[str, str], prediction: str) -> str:
    if not prediction:
        return ""
    if prediction == trial["correct_option"]:
        return "original"
    if prediction == trial["distractor_1_option"]:
        return "distractor_1"
    if prediction == trial["distractor_2_option"]:
        return "distractor_2"
    raise DatasetError(
        f"Trial {trial['trial_id']} has no answer-type mapping for option {prediction!r}"
    )


def score_run(
    *,
    run_id: str | None = None,
    config_path: str | Path = "configs/tce.yaml",
    dry_run: bool = False,
    verbose: bool = False,
) -> ScoringResult:
    config = load_config(config_path)
    predictions_path, scores_path = _paths(config)
    predictions = read_csv_rows(predictions_path, PREDICTION_FIELDS)
    resolved_run_id = _resolve_run_id(predictions, run_id)
    selected = [row for row in predictions if row["run_id"] == resolved_run_id]
    if not selected:
        raise DatasetError(f"No predictions found for run {resolved_run_id}")

    freeze_cfg = config.get("freeze", {})
    if not isinstance(freeze_cfg, Mapping):
        freeze_cfg = {}
    manifest_path = resolve_repo_path(
        str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json"))
    )
    if not manifest_path.is_file():
        raise DatasetError(f"Scientific freeze manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_models = {
        key: value
        for key, value in manifest.get("models", {}).items()
        if key != "mistral" and isinstance(value, Mapping)
    }

    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    trials = read_csv_rows(metadata_root / "trials.csv", TRIAL_FIELDS)
    trial_by_id = {row["trial_id"]: row for row in trials}
    if len(trial_by_id) != len(trials):
        raise DatasetError("trials.csv contains duplicate trial_id values")

    seen: set[tuple[str, str]] = set()
    scored: list[dict[str, str]] = []
    invalid_count = 0
    for raw in selected:
        key = (raw["model_id"], raw["trial_id"])
        if key in seen:
            raise DatasetError(
                f"Duplicate prediction row for run/model/trial: {resolved_run_id} / {key[0]} / {key[1]}"
            )
        seen.add(key)
        trial = trial_by_id.get(raw["trial_id"])
        if trial is None:
            raise DatasetError(f"Prediction references unknown trial_id {raw['trial_id']}")
        frozen_model = frozen_models.get(raw["model_id"])
        if frozen_model is None:
            raise DatasetError(f"Prediction uses evaluator not present in the scientific freeze: {raw['model_id']!r}")
        if raw["model_revision"] != str(frozen_model.get("revision", "")):
            raise DatasetError(
                f"Prediction model revision mismatch for {raw['model_id']}: "
                f"{raw['model_revision']!r} != {frozen_model.get('revision')!r}"
            )
        prediction, parse_status = _validate_prediction_row(raw, trial)
        valid = parse_bool(raw.get("success")) and parse_status == "valid" and prediction in {"A", "B", "C"}
        correct = valid and prediction == trial["correct_option"]
        if not valid:
            invalid_count += 1
        scored.append(
            {
                "run_id": resolved_run_id,
                "trial_id": raw["trial_id"],
                "target_id": raw["target_id"],
                "model_id": raw["model_id"],
                "condition": raw["condition"],
                "prediction": prediction if valid else "",
                "correct_option": trial["correct_option"],
                "correct": "true" if correct else "false",
                "valid_response": "true" if valid else "false",
                "answer_type_selected": _answer_type(trial, prediction) if valid else "",
                "score": "1" if correct else "0",
            }
        )

    condition_rank = {name: index for index, name in enumerate(CONDITIONS)}
    scored.sort(key=lambda row: (row["model_id"], row["target_id"], condition_rank[row["condition"]], row["trial_id"]))

    existing = read_csv_rows(scores_path, SCORE_FIELDS)
    preserved = [row for row in existing if row["run_id"] != resolved_run_id]
    combined = preserved + scored
    combined.sort(
        key=lambda row: (
            row["run_id"],
            row["model_id"],
            row["target_id"],
            condition_rank.get(row["condition"], 99),
            row["trial_id"],
        )
    )
    atomic_write_csv(scores_path, SCORE_FIELDS, combined, dry_run=dry_run)

    if verbose:
        print(
            f"[score] {resolved_run_id}: {len(scored)} rows; "
            f"{invalid_count} invalid; output={scores_path}"
        )
    return ScoringResult(
        run_id=resolved_run_id,
        prediction_rows=len(selected),
        scored_rows=len(scored),
        invalid_rows=invalid_count,
        output_path=str(scores_path),
    )


__all__ = [
    "CONDITIONS",
    "PREDICTION_FIELDS",
    "SCORE_FIELDS",
    "ScoringResult",
    "score_run",
]
