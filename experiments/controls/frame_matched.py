"""Frame-matched target-only control, isolated from the frozen main TCE study."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import TCEError, format_float, read_csv_rows, stable_id, write_csv_atomic
from data.processes.frames import FRAME_FIELDS, load_frame_sampling, nearest_native_frame
from data.processes.sources import source_index, video_path_for_source
from data.processes.targets import load_targets
from data.processes.trials import SAMPLING_FPS
from experiments.controls.common import (
    CONTROL_CI_METHOD,
    CONTROL_SCORE_FIELDS,
    bca_mean,
    bootstrap_settings,
    controls_root,
    fmt,
    ite_trials,
    main_scores,
    paired_bca,
    score_control_rows,
    transition_counts,
)
from experiments.runner import (
    RAW_FIELDS as MAIN_RAW_FIELDS,
    _ProgressDisplay,
    raw_predictions_path as main_raw_predictions_path,
)
from models.evaluators.base import build_prompt
from models.registry import evaluator_names, get_evaluator

CONDITION = "ITE_FM"
CONTROL_VERSION = "ite_frame_matched_v1"

SAMPLING_FIELDS = (
    "target_id", "source_id", "sequence_index",
    "requested_target_local_timestamp_sec", "requested_source_timestamp_sec",
    "native_frame_index", "native_frame_timestamp_sec", "target_duration_sec",
    "matched_ctx1_count", "effective_sampling_fps", "qwen_processor_frame_count",
    "qwen_input_fps",
)

RAW_FIELDS = (
    "model", "model_id", "model_revision", "trial_id", "target_id", "source_id",
    "condition", "frame_count", "effective_sampling_fps", "model_input_fps", "prompt_id",
    "raw_response", "parsed_choice", "valid_parse", "runtime_success", "error_type",
    "error_message", "preprocess_time_sec", "inference_time_sec", "total_time_sec",
    "peak_vram_mb", "completed_at",
)

REPLAY_FIELDS = (
    "model", "model_id", "model_revision", "target_id", "trial_id", "source_id",
    "frame_count", "sampling_fps", "frozen_raw_response", "replay_raw_response",
    "frozen_parsed_choice", "replay_parsed_choice", "frozen_valid_parse", "replay_valid_parse",
    "raw_response_match", "parsed_choice_match", "valid_parse_match", "exact_match",
    "runtime_success", "error_type", "error_message", "completed_at",
)


def frame_matched_root(config: Mapping[str, Any]) -> Path:
    path = controls_root(config) / "frame_matched"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sampling_path(config: Mapping[str, Any]) -> Path:
    return frame_matched_root(config) / "sampling.csv"


def raw_predictions_path(config: Mapping[str, Any]) -> Path:
    return frame_matched_root(config) / "raw_predictions.csv"


def scores_path(config: Mapping[str, Any]) -> Path:
    return frame_matched_root(config) / "scores.csv"


def ite_replay_path(config: Mapping[str, Any]) -> Path:
    return frame_matched_root(config) / "ite_replay_check.csv"


def _ceil_decimal(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def _target_native_indices(
    *, target: Mapping[str, str], source: Mapping[str, str], requested_count: int,
) -> list[tuple[float, float, int, float]]:
    """Return deterministic unique in-target samples at equal-bin centers.

    Each tuple is (target-local request, source-time request, native index, native timestamp).
    The initial preference is the project's nearest-native/tie-later rule. Bounds are then
    applied only as needed to guarantee strictly chronological unique frames within [ts, te).
    """
    if requested_count <= 0:
        raise TCEError(f"Frame-matched count must be positive for {target['target_id']}")
    start = Decimal(target["start_sec"])
    end = Decimal(target["end_sec"])
    duration = end - start
    if duration <= 0:
        raise TCEError(f"Invalid target duration for {target['target_id']}")
    fps = Decimal(source["fps"])
    if fps <= 0:
        raise TCEError(f"Invalid source FPS for {target['source_id']}")
    frame_count = max(1, int(round(float(Decimal(source["duration_sec"]) * fps))))

    first_valid = max(0, _ceil_decimal(start * fps))
    # i/fps < end  <=> i < end*fps, so ceil(end*fps)-1 is the last valid index.
    last_valid = min(frame_count - 1, _ceil_decimal(end * fps) - 1)
    available = last_valid - first_valid + 1
    if available < requested_count:
        raise TCEError(
            f"Cannot choose {requested_count} unique native frames inside target {target['target_id']}: "
            f"only {available} are available at source fps={source['fps']}"
        )

    chosen: list[tuple[float, float, int, float]] = []
    previous = first_valid - 1
    n_dec = Decimal(requested_count)
    for sequence_index in range(requested_count):
        local = duration * (Decimal(sequence_index) + Decimal("0.5")) / n_dec
        requested_source = start + local
        preferred, _ = nearest_native_frame(float(requested_source), float(fps), frame_count)

        remaining_after = requested_count - sequence_index - 1
        lower = max(first_valid, previous + 1)
        upper = last_valid - remaining_after
        if lower > upper:
            raise TCEError(f"Unique chronological frame assignment failed for {target['target_id']}")
        native_index = min(max(preferred, lower), upper)
        native_ts = Decimal(native_index) / fps
        if not (start <= native_ts < end):
            raise TCEError(
                f"Frame-matched selection escaped target interval for {target['target_id']}: "
                f"native_ts={native_ts}, target=[{start},{end})"
            )
        chosen.append((float(local), float(requested_source), native_index, float(native_ts)))
        previous = native_index
    return chosen


def nearest_preference_duplicate_audit(config: Mapping[str, Any]) -> dict[str, int]:
    """Audit raw equal-bin nearest-frame preferences before uniqueness resolution.

    A collision means two requested timestamps initially prefer the same native frame. The
    production sampler never drops such requests: it deterministically shifts within the target
    interval when possible. These counts make that behavior explicit for supervisor review.
    """
    targets = load_targets(config)
    sources = source_index(config)
    main_sampling = load_frame_sampling(config)
    counts = Counter((row["target_id"], row["condition"]) for row in main_sampling)
    duplicate_targets = 0
    duplicate_selections = 0
    adjusted_targets = 0
    adjusted_positions = 0

    for target in targets:
        target_id = target["target_id"]
        requested_count = counts[(target_id, "CTX1")]
        source = sources[target["source_id"]]
        start = Decimal(target["start_sec"])
        end = Decimal(target["end_sec"])
        duration = end - start
        fps = Decimal(source["fps"])
        frame_count = max(1, int(round(float(Decimal(source["duration_sec"]) * fps))))
        preferred: list[int] = []
        for sequence_index in range(requested_count):
            local = duration * (Decimal(sequence_index) + Decimal("0.5")) / Decimal(requested_count)
            requested_source = start + local
            native_index, _ = nearest_native_frame(float(requested_source), float(fps), frame_count)
            preferred.append(native_index)

        collisions = len(preferred) - len(set(preferred))
        if collisions:
            duplicate_targets += 1
            duplicate_selections += collisions

        selected = _target_native_indices(
            target=target, source=source, requested_count=requested_count,
        )
        selected_indices = [item[2] for item in selected]
        changed = sum(a != b for a, b in zip(preferred, selected_indices))
        if changed:
            adjusted_targets += 1
            adjusted_positions += changed

    return {
        "nearest_preference_duplicate_targets": duplicate_targets,
        "nearest_preference_duplicate_selections": duplicate_selections,
        "uniqueness_adjusted_targets": adjusted_targets,
        "uniqueness_adjusted_positions": adjusted_positions,
    }


def construct_frame_matched_trials(config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Construct isolated control task rows while preserving frozen ITE task content exactly."""
    rows: list[dict[str, str]] = []
    for target_id, ite in ite_trials(config).items():
        rows.append({
            "trial_id": stable_id("ctl", ite["trial_id"], CONDITION, CONTROL_VERSION),
            "target_id": target_id,
            "source_id": ite["source_id"],
            "condition": CONDITION,
            "visible_start_sec": ite["visible_start_sec"],
            "visible_end_sec": ite["visible_end_sec"],
            "target_start_in_input_sec": ite["target_start_in_input_sec"],
            "target_end_in_input_sec": ite["target_end_in_input_sec"],
            "option_a": ite["option_a"],
            "option_b": ite["option_b"],
            "option_c": ite["option_c"],
            "correct_option": ite["correct_option"],
            "option_seed": ite["option_seed"],
            "prompt_id": ite["prompt_id"],
        })
    rows.sort(key=lambda row: row["target_id"])
    return rows


def prepare_frame_matched(config: Mapping[str, Any]) -> Path:
    targets = load_targets(config)
    sources = source_index(config)
    main_sampling = load_frame_sampling(config)
    counts = Counter((row["target_id"], row["condition"]) for row in main_sampling)
    rows: list[dict[str, str]] = []

    for target in targets:
        target_id = target["target_id"]
        matched_count = counts[(target_id, "CTX1")]
        ite_count = counts[(target_id, "ITE")]
        if matched_count <= 0:
            raise TCEError(f"Frozen CTX1 sampling is missing for {target_id}")
        if matched_count != ite_count + 8:
            raise TCEError(
                f"Unexpected frozen frame-count relationship for {target_id}: "
                f"ITE={ite_count}, CTX1={matched_count}; expected CTX1=ITE+8"
            )
        source = sources[target["source_id"]]
        selected = _target_native_indices(target=target, source=source, requested_count=matched_count)
        duration = float(target["duration_sec"])
        effective_fps = matched_count / duration
        processor_count = matched_count + (matched_count % 2)
        # Qwen pads odd videos by duplicating the final canonical frame for temporal patching.
        # Use the processor frame count here so total_num_frames / fps still equals target duration.
        qwen_input_fps = processor_count / duration
        for sequence_index, (local_ts, source_ts, native_index, native_ts) in enumerate(selected):
            rows.append({
                "target_id": target_id,
                "source_id": target["source_id"],
                "sequence_index": str(sequence_index),
                "requested_target_local_timestamp_sec": format_float(local_ts),
                "requested_source_timestamp_sec": format_float(source_ts),
                "native_frame_index": str(native_index),
                "native_frame_timestamp_sec": format_float(native_ts),
                "target_duration_sec": target["duration_sec"],
                "matched_ctx1_count": str(matched_count),
                "effective_sampling_fps": format_float(effective_fps),
                "qwen_processor_frame_count": str(processor_count),
                "qwen_input_fps": format_float(qwen_input_fps),
            })

    rows.sort(key=lambda row: (row["target_id"], int(row["sequence_index"])))
    path = sampling_path(config)
    write_csv_atomic(path, SAMPLING_FIELDS, rows)
    print(f"frame-matched sampling: {len(targets)} targets, {len(rows)} frames -> {path}")
    return path


def load_sampling(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = sampling_path(config)
    if not path.is_file():
        raise TCEError(
            f"Frame-matched sampling is missing: {path}. Run `tce experiments frame-matched-controls prepare`."
        )
    return read_csv_rows(path, SAMPLING_FIELDS)


def validate_frame_matched(config: Mapping[str, Any]) -> dict[str, int]:
    targets = load_targets(config)
    target_by_id = {row["target_id"]: row for row in targets}
    source_by_id = source_index(config)
    main_sampling = load_frame_sampling(config)
    main_counts = Counter((row["target_id"], row["condition"]) for row in main_sampling)
    ite_by_target = ite_trials(config)
    control_trials = {row["target_id"]: row for row in construct_frame_matched_trials(config)}
    rows = load_sampling(config)
    by_target: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_target.setdefault(row["target_id"], []).append(row)

    if set(by_target) != set(target_by_id):
        missing = sorted(set(target_by_id) - set(by_target))
        extra = sorted(set(by_target) - set(target_by_id))
        raise TCEError(f"Frame-matched target set mismatch: missing={missing[:3]} extra={extra[:3]}")

    for target_id, target in target_by_id.items():
        group = sorted(by_target[target_id], key=lambda row: int(row["sequence_index"]))
        expected = main_counts[(target_id, "CTX1")]
        if len(group) != expected:
            raise TCEError(f"Frame-matched count mismatch for {target_id}: {len(group)} != CTX1 {expected}")
        if [int(row["sequence_index"]) for row in group] != list(range(expected)):
            raise TCEError(f"Non-contiguous frame-matched sequence indices for {target_id}")
        if any(row["source_id"] != target["source_id"] for row in group):
            raise TCEError(f"Frame-matched source mismatch for {target_id}")
        start = float(target["start_sec"])
        end = float(target["end_sec"])
        native_indices = [int(row["native_frame_index"]) for row in group]
        native_ts = [float(row["native_frame_timestamp_sec"]) for row in group]
        request_ts = [float(row["requested_source_timestamp_sec"]) for row in group]
        if len(native_indices) != len(set(native_indices)):
            raise TCEError(f"Duplicate native frame in frame-matched sampling for {target_id}")
        if native_indices != sorted(native_indices):
            raise TCEError(f"Non-chronological native frames for {target_id}")
        if request_ts != sorted(request_ts):
            raise TCEError(f"Non-chronological requested timestamps for {target_id}")
        if any(not (start <= ts < end) for ts in request_ts + native_ts):
            raise TCEError(f"Frame-matched timestamp outside target interval for {target_id}")
        duration = float(target["duration_sec"])
        effective = expected / duration
        processor_count = expected + (expected % 2)
        qwen_input = processor_count / duration
        for row in group:
            if int(row["matched_ctx1_count"]) != expected:
                raise TCEError(f"Matched-count metadata mismatch for {target_id}")
            if abs(float(row["effective_sampling_fps"]) - effective) > 1e-5:
                raise TCEError(f"Effective FPS metadata mismatch for {target_id}")
            if int(row["qwen_processor_frame_count"]) != processor_count:
                raise TCEError(f"Qwen processor frame-count metadata mismatch for {target_id}")
            if abs(float(row["qwen_input_fps"]) - qwen_input) > 1e-5:
                raise TCEError(f"Qwen input FPS metadata mismatch for {target_id}")
        # The control runner intentionally reuses the frozen ITE trial object, so task/options/prompt are exact.
        ite = ite_by_target[target_id]
        control_trial = control_trials[target_id]
        if ite["source_id"] != target["source_id"] or ite["condition"] != "ITE":
            raise TCEError(f"Frozen ITE trial mismatch for frame-matched target {target_id}")
        for field in (
            "target_id", "source_id", "visible_start_sec", "visible_end_sec",
            "target_start_in_input_sec", "target_end_in_input_sec", "option_a", "option_b",
            "option_c", "correct_option", "option_seed", "prompt_id",
        ):
            if control_trial[field] != ite[field]:
                raise TCEError(f"Frame-matched task field {field} differs from frozen ITE for {target_id}")
        if build_prompt(control_trial) != build_prompt(ite):
            raise TCEError(f"Frame-matched prompt differs from frozen ITE prompt for {target_id}")
        if target["source_id"] not in source_by_id:
            raise TCEError(f"Unknown source for {target_id}")

    audit = nearest_preference_duplicate_audit(config)
    print(
        f"frame-matched validation: OK ({len(targets)} targets, {len(rows)} unique in-target frames); "
        f"raw nearest-frame collisions affect {audit['nearest_preference_duplicate_targets']} targets "
        f"({audit['nearest_preference_duplicate_selections']} duplicate selections); "
        f"uniqueness resolution adjusted {audit['uniqueness_adjusted_targets']} targets "
        f"({audit['uniqueness_adjusted_positions']} positions)"
    )
    return {"targets": len(targets), "frames": len(rows), **audit}


def _sampling_by_target(config: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for row in load_sampling(config):
        result.setdefault(row["target_id"], []).append(row)
    for rows in result.values():
        rows.sort(key=lambda row: int(row["sequence_index"]))
    return result


def _decode_frames(config: Mapping[str, Any], target_id: str, rows: Sequence[Mapping[str, str]]) -> list[Any]:
    try:
        import cv2
    except ImportError as exc:
        raise TCEError("OpenCV is required for frame-matched decoding") from exc
    sources = source_index(config)
    source_id = rows[0]["source_id"] if rows else ""
    source = sources.get(source_id)
    if source is None:
        raise TCEError(f"Unknown source for frame-matched target {target_id}: {source_id}")
    path = video_path_for_source(source)
    if not path.is_file():
        raise TCEError(f"Missing source video for frame-matched target {target_id}: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise TCEError(f"Could not open source video: {path}")
    frames: list[Any] = []
    try:
        for row in rows:
            index = int(row["native_frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise TCEError(f"Failed to decode frame-matched native frame {index} from {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != len(rows):
        raise TCEError("Frame-matched decoded frame count differs from sampling metadata")
    return frames


def _read_existing(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = raw_predictions_path(config)
    return read_csv_rows(path, RAW_FIELDS) if path.is_file() else []


def _persist(config: Mapping[str, Any], rows: Sequence[Mapping[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: (str(row.get("model", "")), str(row.get("target_id", ""))))
    write_csv_atomic(raw_predictions_path(config), RAW_FIELDS, ordered)


def _selected_target_ids(
    config: Mapping[str, Any], *, target_id: str | None = None, limit: int | None = None,
) -> list[str]:
    ids = sorted(row["target_id"] for row in load_targets(config))
    if target_id:
        if target_id not in set(ids):
            raise TCEError(f"Unknown target_id: {target_id}")
        ids = [target_id]
    if limit is not None:
        if limit <= 0:
            raise TCEError("--limit must be positive")
        ids = ids[:limit]
    return ids


def run_frame_matched(
    config: Mapping[str, Any], *, model_name: str, target_id: str | None = None,
    limit: int | None = None, force: bool = False,
) -> dict[str, int]:
    if model_name not in evaluator_names():
        raise TCEError(f"Unknown evaluator {model_name!r}")
    validate_frame_matched(config)
    selected = _selected_target_ids(config, target_id=target_id, limit=limit)
    samples = _sampling_by_target(config)
    control_by_target = {row["target_id"]: row for row in construct_frame_matched_trials(config)}
    existing = _read_existing(config)
    by_key = {(row["model"], row["trial_id"]): row for row in existing}

    evaluator = get_evaluator(model_name, config=config)
    evaluator.load()
    completed = skipped = 0
    progress = _ProgressDisplay(len(selected))
    try:
        for index, tid in enumerate(selected, start=1):
            control_trial = control_by_target[tid]
            frame_rows = samples[tid]
            trial_id = control_trial["trial_id"]
            key = (model_name, trial_id)
            prior = by_key.get(key)
            if prior and str(prior.get("runtime_success", "")).lower() == "true" and not force:
                skipped += 1
                progress.update(index=index)
                continue
            effective_fps = float(frame_rows[0]["effective_sampling_fps"])
            if model_name == "qwen3":
                model_input_fps = float(frame_rows[0]["qwen_input_fps"])
                evaluator_fps = model_input_fps
            else:
                # InternVL's existing adapter ignores sampling_fps and receives only ordered numbered frames.
                model_input_fps = None
                evaluator_fps = float(SAMPLING_FPS)
            base = {
                "model": model_name,
                "model_id": evaluator.model_id,
                "model_revision": evaluator.revision,
                "trial_id": trial_id,
                "target_id": tid,
                "source_id": control_trial["source_id"],
                "condition": CONDITION,
                "frame_count": str(len(frame_rows)),
                "effective_sampling_fps": format_float(effective_fps),
                "model_input_fps": "" if model_input_fps is None else format_float(model_input_fps),
                "prompt_id": control_trial["prompt_id"],
            }
            try:
                frames = _decode_frames(config, tid, frame_rows)
                prompt = build_prompt(control_trial)
                result = evaluator.evaluate(frames, prompt, sampling_fps=evaluator_fps)
                row = {
                    **base,
                    "raw_response": result["raw_response"],
                    "parsed_choice": result["parsed_choice"],
                    "valid_parse": str(bool(result["valid_parse"])).lower(),
                    "runtime_success": "true",
                    "error_type": "",
                    "error_message": "",
                    "preprocess_time_sec": format_float(result["preprocess_time_sec"]),
                    "inference_time_sec": format_float(result["inference_time_sec"]),
                    "total_time_sec": format_float(result["total_time_sec"]),
                    "peak_vram_mb": "" if result["peak_vram_mb"] is None else format_float(result["peak_vram_mb"]),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:
                row = {
                    **base,
                    "raw_response": "", "parsed_choice": "", "valid_parse": "false", "runtime_success": "false",
                    "error_type": type(exc).__name__, "error_message": str(exc),
                    "preprocess_time_sec": "", "inference_time_sec": "", "total_time_sec": "",
                    "peak_vram_mb": "", "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                by_key[key] = row
                _persist(config, list(by_key.values()))
                raise TCEError(f"{model_name} frame-matched control failed on {tid}: {exc}") from exc
            by_key[key] = row
            _persist(config, list(by_key.values()))
            completed += 1
            progress.update(index=index)
    finally:
        progress.finish()
        evaluator.unload()
    return {"selected": len(selected), "completed": completed, "skipped": skipped}


def _ite_sampling_by_target(config: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for row in load_frame_sampling(config):
        if row["condition"] == "ITE" and row["sampling_fps"] == str(SAMPLING_FPS):
            result.setdefault(row["target_id"], []).append(row)
    for rows in result.values():
        rows.sort(key=lambda row: int(row["sequence_index"]))
    return result


def _read_ite_replay(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = ite_replay_path(config)
    return read_csv_rows(path, REPLAY_FIELDS) if path.is_file() else []


def _persist_ite_replay(config: Mapping[str, Any], rows: Sequence[Mapping[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: (str(row.get("model", "")), str(row.get("target_id", ""))))
    write_csv_atomic(ite_replay_path(config), REPLAY_FIELDS, ordered)


def run_ite_replay_check(
    config: Mapping[str, Any], *, model_name: str, target_id: str | None = None,
    limit: int | None = None, force: bool = False,
) -> dict[str, int]:
    """Replay frozen ITE inputs through the control execution path and require exact answers.

    This is a GPU preflight only. It never writes to the frozen main raw-prediction file.
    """
    if model_name not in evaluator_names():
        raise TCEError(f"Unknown evaluator {model_name!r}")
    selected = _selected_target_ids(config, target_id=target_id, limit=limit)
    trials = ite_trials(config)
    samples = _ite_sampling_by_target(config)
    if any(tid not in samples for tid in selected):
        missing = [tid for tid in selected if tid not in samples]
        raise TCEError(f"Frozen ITE sampling is missing for replay targets: {missing[:3]}")

    main_raw_path = main_raw_predictions_path(config)
    if not main_raw_path.is_file():
        raise TCEError(f"Frozen main raw predictions are missing: {main_raw_path}")
    main_raw = read_csv_rows(main_raw_path, MAIN_RAW_FIELDS)
    frozen_lookup = {
        (row["model"], row["target_id"]): row
        for row in main_raw
        if row["condition"] == "ITE"
    }
    existing = _read_ite_replay(config)
    by_key = {(row["model"], row["target_id"]): row for row in existing}

    evaluator = get_evaluator(model_name, config=config)
    evaluator.load()
    completed = skipped = mismatches = 0
    progress = _ProgressDisplay(len(selected))
    try:
        for index, tid in enumerate(selected, start=1):
            key = (model_name, tid)
            prior = by_key.get(key)
            if (
                prior
                and prior.get("runtime_success", "").lower() == "true"
                and prior.get("exact_match", "").lower() == "true"
                and not force
            ):
                skipped += 1
                progress.update(index=index)
                continue

            frozen = frozen_lookup.get(key)
            if frozen is None:
                raise TCEError(f"Frozen ITE prediction is missing for {model_name}/{tid}")
            if frozen.get("runtime_success", "").lower() != "true":
                raise TCEError(f"Frozen ITE prediction was not runtime-successful for {model_name}/{tid}")
            if frozen["model_id"] != evaluator.model_id or frozen["model_revision"] != evaluator.revision:
                raise TCEError(
                    f"Evaluator identity differs from frozen ITE for {model_name}/{tid}: "
                    f"frozen={frozen['model_id']}@{frozen['model_revision']} "
                    f"current={evaluator.model_id}@{evaluator.revision}"
                )

            trial = trials[tid]
            frame_rows = samples[tid]
            base = {
                "model": model_name, "model_id": evaluator.model_id, "model_revision": evaluator.revision,
                "target_id": tid, "trial_id": trial["trial_id"], "source_id": trial["source_id"],
                "frame_count": str(len(frame_rows)), "sampling_fps": str(SAMPLING_FPS),
                "frozen_raw_response": frozen["raw_response"],
                "frozen_parsed_choice": frozen["parsed_choice"],
                "frozen_valid_parse": frozen["valid_parse"],
            }
            try:
                frames = _decode_frames(config, tid, frame_rows)
                prompt = build_prompt(trial)
                result = evaluator.evaluate(frames, prompt, sampling_fps=SAMPLING_FPS)
                raw_match = result["raw_response"] == frozen["raw_response"]
                choice_match = result["parsed_choice"] == frozen["parsed_choice"]
                valid_match = str(bool(result["valid_parse"])).lower() == frozen["valid_parse"].lower()
                exact = raw_match and choice_match and valid_match
                row = {
                    **base,
                    "replay_raw_response": result["raw_response"],
                    "replay_parsed_choice": result["parsed_choice"],
                    "replay_valid_parse": str(bool(result["valid_parse"])).lower(),
                    "raw_response_match": str(raw_match).lower(),
                    "parsed_choice_match": str(choice_match).lower(),
                    "valid_parse_match": str(valid_match).lower(),
                    "exact_match": str(exact).lower(),
                    "runtime_success": "true", "error_type": "", "error_message": "",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                if not exact:
                    mismatches += 1
            except Exception as exc:
                row = {
                    **base,
                    "replay_raw_response": "", "replay_parsed_choice": "", "replay_valid_parse": "false",
                    "raw_response_match": "false", "parsed_choice_match": "false",
                    "valid_parse_match": "false", "exact_match": "false",
                    "runtime_success": "false", "error_type": type(exc).__name__,
                    "error_message": str(exc), "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                by_key[key] = row
                _persist_ite_replay(config, list(by_key.values()))
                raise TCEError(f"{model_name} ITE replay failed on {tid}: {exc}") from exc

            by_key[key] = row
            _persist_ite_replay(config, list(by_key.values()))
            completed += 1
            progress.update(index=index)
    finally:
        progress.finish()
        evaluator.unload()

    print(
        f"ITE replay check ({model_name}): selected={len(selected)} completed={completed} "
        f"skipped={skipped} exact mismatches={mismatches} -> {ite_replay_path(config)}"
    )
    if mismatches:
        raise TCEError(
            f"ITE replay produced {mismatches} deterministic mismatch(es) for {model_name}; "
            f"inspect {ite_replay_path(config)} before running the frame-matched control"
        )
    return {"selected": len(selected), "completed": completed, "skipped": skipped, "mismatches": mismatches}


def score_frame_matched(config: Mapping[str, Any]) -> Path:
    path = raw_predictions_path(config)
    if not path.is_file():
        raise TCEError(f"No frame-matched raw predictions found: {path}")
    raw = read_csv_rows(path, RAW_FIELDS)
    out = score_control_rows(config, raw, output_path=scores_path(config))
    print(f"frame-matched scores: {len(raw)} rows -> {out}")
    return out


def _complete_models(config: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> list[str]:
    target_ids = {row["target_id"] for row in load_targets(config)}
    complete: list[str] = []
    for model in evaluator_names():
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_ids]
        if (
            len(group) == len(target_ids)
            and {row["target_id"] for row in group} == target_ids
            and all(row["runtime_success"].lower() == "true" and row["correct"] != "" for row in group)
        ):
            complete.append(model)
    return complete


def analyze_frame_matched(config: Mapping[str, Any], *, require_all: bool = False) -> dict[str, Path] | None:
    score_path = scores_path(config)
    if not score_path.is_file():
        score_frame_matched(config)
    control_rows = read_csv_rows(score_path, CONTROL_SCORE_FIELDS)
    complete = _complete_models(config, control_rows)
    if require_all and set(complete) != set(evaluator_names()):
        missing = sorted(set(evaluator_names()) - set(complete))
        raise TCEError(f"Frame-matched analysis requires complete successful predictions for both evaluators; missing={missing}")
    if not complete:
        print("frame-matched statistics: deferred until at least one evaluator has all targets complete")
        return None

    main = main_scores(config)
    target_ids = [row["target_id"] for row in load_targets(config)]
    main_lookup = {(row["model"], row["target_id"], row["condition"]): row for row in main}
    fm_lookup = {(row["model"], row["target_id"]): row for row in control_rows}
    resamples, confidence, seed = bootstrap_settings(config)
    payload: dict[str, Any] = {
        "control": CONDITION,
        "ci_method": CONTROL_CI_METHOD,
        "bootstrap": {
            "resamples": resamples,
            "confidence_level": confidence,
            "seed": seed,
            "resampling_unit": "target/source_video",
            "pairing": "paired target-level vectors",
        },
        "models": {},
    }
    lines = [
        "# Frame-matched ITE control",
        "",
        "Target-only sequences use exactly each target's frozen CTX1 canonical frame count, sampled only inside the original target interval.",
        "",
        "| Model | ITE | Frame-matched ITE | CTX1 | FM-ITE (95% BCa CI) | CTX1-FM (95% BCa CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    table_rows: list[str] = []
    note_lines: list[str] = []

    for model in complete:
        ite = np.asarray([int(main_lookup[(model, tid, "ITE")]["correct"]) for tid in target_ids], dtype=float)
        fm = np.asarray([int(fm_lookup[(model, tid)]["correct"]) for tid in target_ids], dtype=float)
        ctx1 = np.asarray([int(main_lookup[(model, tid, "CTX1")]["correct"]) for tid in target_ids], dtype=float)
        ite_ci = bca_mean(ite, config)
        fm_ci = bca_mean(fm, config)
        ctx1_ci = bca_mean(ctx1, config)
        fm_delta, fm_low, fm_high = paired_bca(fm, ite, config)
        ctx_delta, ctx_low, ctx_high = paired_bca(ctx1, fm, config)
        ite_to_fm = transition_counts(ite, fm)
        fm_to_ctx1 = transition_counts(fm, ctx1)
        validity = {}
        for condition, lookup in (
            ("ITE", main_lookup), (CONDITION, fm_lookup), ("CTX1", main_lookup),
        ):
            if condition == CONDITION:
                group = [fm_lookup[(model, tid)] for tid in target_ids]
            else:
                group = [main_lookup[(model, tid, condition)] for tid in target_ids]
            valid = sum(row["valid_parse"].lower() == "true" for row in group)
            validity[condition] = {"valid": valid, "nonconforming": len(group) - valid}
        payload["models"][model] = {
            "n": len(target_ids),
            "conditions": {
                "ITE": {"accuracy": float(ite.mean()), "ci_lower": ite_ci[0], "ci_upper": ite_ci[1]},
                CONDITION: {"accuracy": float(fm.mean()), "ci_lower": fm_ci[0], "ci_upper": fm_ci[1]},
                "CTX1": {"accuracy": float(ctx1.mean()), "ci_lower": ctx1_ci[0], "ci_upper": ctx1_ci[1]},
            },
            "comparisons": {
                "ITE_FM_minus_ITE": {
                    "difference": fm_delta, "ci_lower": fm_low, "ci_upper": fm_high,
                    "wrong_to_right": ite_to_fm[0], "right_to_wrong": ite_to_fm[1],
                },
                "CTX1_minus_ITE_FM": {
                    "difference": ctx_delta, "ci_lower": ctx_low, "ci_upper": ctx_high,
                    "wrong_to_right": fm_to_ctx1[0], "right_to_wrong": fm_to_ctx1[1],
                },
            },
            "response_validity": validity,
        }
        table_rows.append(
            f"| {model} | {100*ite.mean():.2f}% | {100*fm.mean():.2f}% | {100*ctx1.mean():.2f}% | "
            f"{100*fm_delta:+.2f} pp [{100*fm_low:+.2f}, {100*fm_high:+.2f}] | "
            f"{100*ctx_delta:+.2f} pp [{100*ctx_low:+.2f}, {100*ctx_high:+.2f}] |"
        )
        note_lines += [
            "",
            f"- {model}: ITE→frame-matched wrong→right={ite_to_fm[0]}, right→wrong={ite_to_fm[1]}; "
            f"frame-matched→CTX1 wrong→right={fm_to_ctx1[0]}, right→wrong={fm_to_ctx1[1]}.",
            f"- {model}: valid/nonconforming — ITE {validity['ITE']['valid']}/{validity['ITE']['nonconforming']}, "
            f"frame-matched {validity[CONDITION]['valid']}/{validity[CONDITION]['nonconforming']}, "
            f"CTX1 {validity['CTX1']['valid']}/{validity['CTX1']['nonconforming']}.",
        ]

    lines += table_rows + [""] + note_lines

    root = frame_matched_root(config)
    stats_path = root / "statistics.json"
    summary_path = root / "summary.md"
    stats_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"frame-matched statistics -> {stats_path}")
    return {"statistics": stats_path, "summary": summary_path}
