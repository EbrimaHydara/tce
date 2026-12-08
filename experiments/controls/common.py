"""Shared helpers for additive TCE Group A controls."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import TCEError, configured_path, format_float, read_csv_rows, write_csv_atomic
from data.processes.trials import load_main_trials
from experiments.scoring import SCORE_FIELDS
from experiments.statistics import _bootstrap_indices, bca_interval

CONTROL_RESAMPLES = 10_000
CONTROL_CONFIDENCE = 0.95
CONTROL_SEED = 42
CONTROL_CI_METHOD = "BCa"

CONTROL_SCORE_FIELDS = (
    "model", "trial_id", "target_id", "source_id", "condition", "prompt_id",
    "frame_count", "effective_sampling_fps", "model_input_fps", "raw_response",
    "parsed_choice", "valid_parse", "runtime_success", "correct_option", "correct",
    "error_type",
)


def results_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "results_root", "experiments/results")


def controls_root(config: Mapping[str, Any]) -> Path:
    path = results_root(config) / "controls"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bootstrap_settings(config: Mapping[str, Any]) -> tuple[int, float, int]:
    bcfg = config.get("statistics", {}).get("bootstrap", {})
    resamples = int(bcfg.get("resamples", CONTROL_RESAMPLES))
    confidence = float(bcfg.get("confidence_level", CONTROL_CONFIDENCE))
    seed = int(bcfg.get("seed", CONTROL_SEED))
    method = str(bcfg.get("method", "bca")).strip().lower()
    if resamples != CONTROL_RESAMPLES:
        raise TCEError(f"Group A controls require exactly {CONTROL_RESAMPLES} bootstrap resamples; configured={resamples}")
    if abs(confidence - CONTROL_CONFIDENCE) > 1e-12:
        raise TCEError(f"Group A controls require 95% confidence intervals; configured={confidence}")
    if seed != CONTROL_SEED:
        raise TCEError(f"Group A controls require bootstrap seed {CONTROL_SEED}; configured={seed}")
    if method != "bca":
        raise TCEError(f"Group A controls require BCa intervals; configured method={method!r}")
    return resamples, confidence, seed


def bca_mean(values: Sequence[float] | np.ndarray, config: Mapping[str, Any]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise TCEError("BCa control analysis requires at least two target-level values")
    resamples, confidence, seed = bootstrap_settings(config)
    indices = _bootstrap_indices(n=arr.size, resamples=resamples, seed=seed)
    boot = arr[indices].mean(axis=1, dtype=np.float64)
    return bca_interval(arr, boot, confidence=confidence)


def paired_bca(
    first: Sequence[float] | np.ndarray,
    second: Sequence[float] | np.ndarray,
    config: Mapping[str, Any],
) -> tuple[float, float, float]:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise TCEError("Paired BCa inputs must be equal-length one-dimensional target vectors with n >= 2")
    values = a - b
    low, high = bca_mean(values, config)
    return float(values.mean()), low, high


def main_scores(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = results_root(config) / "scores.csv"
    if not path.is_file():
        raise TCEError(f"Frozen main scores are missing: {path}")
    return read_csv_rows(path, SCORE_FIELDS)


def ite_trials(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    rows = [row for row in load_main_trials(config) if row["condition"] == "ITE"]
    result = {row["target_id"]: row for row in rows}
    if len(result) != len(rows):
        raise TCEError("Duplicate ITE target rows in frozen trials.csv")
    return result


def score_control_rows(
    config: Mapping[str, Any],
    raw_rows: Sequence[Mapping[str, str]],
    *,
    output_path: Path,
) -> Path:
    truth = ite_trials(config)
    scored: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pred in raw_rows:
        key = (str(pred.get("model", "")), str(pred.get("trial_id", "")))
        if key in seen:
            raise TCEError(f"Duplicate control raw prediction row: {key}")
        seen.add(key)
        target_id = str(pred.get("target_id", ""))
        trial = truth.get(target_id)
        if trial is None:
            raise TCEError(f"Control prediction references unknown target {target_id}")
        runtime = str(pred.get("runtime_success", "")).lower() == "true"
        valid = str(pred.get("valid_parse", "")).lower() == "true"
        correct = "" if not runtime else (
            "1" if valid and str(pred.get("parsed_choice", "")) == trial["correct_option"] else "0"
        )
        scored.append({
            "model": str(pred.get("model", "")),
            "trial_id": str(pred.get("trial_id", "")),
            "target_id": target_id,
            "source_id": str(pred.get("source_id", "")),
            "condition": str(pred.get("condition", "")),
            "prompt_id": str(pred.get("prompt_id", "")),
            "frame_count": str(pred.get("frame_count", "")),
            "effective_sampling_fps": str(pred.get("effective_sampling_fps", "")),
            "model_input_fps": str(pred.get("model_input_fps", "")),
            "raw_response": str(pred.get("raw_response", "")),
            "parsed_choice": str(pred.get("parsed_choice", "")),
            "valid_parse": str(pred.get("valid_parse", "")),
            "runtime_success": str(pred.get("runtime_success", "")),
            "correct_option": trial["correct_option"],
            "correct": correct,
            "error_type": str(pred.get("error_type", "")),
        })
    scored.sort(key=lambda row: (row["model"], row["target_id"]))
    write_csv_atomic(output_path, CONTROL_SCORE_FIELDS, scored)
    return output_path


def transition_counts(before: np.ndarray, after: np.ndarray) -> tuple[int, int]:
    before = np.asarray(before, dtype=np.int8)
    after = np.asarray(after, dtype=np.int8)
    if before.shape != after.shape:
        raise TCEError("Transition vectors must be paired")
    wrong_to_right = int(np.sum((before == 0) & (after == 1)))
    right_to_wrong = int(np.sum((before == 1) & (after == 0)))
    return wrong_to_right, right_to_wrong


def fmt(value: float) -> str:
    return format_float(float(value))
