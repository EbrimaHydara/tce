"""Canonical frame sampling for fixed TO/RTC/ITC scientific inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contexts import CONTEXT_FIELDS
from .dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    format_float,
    load_config,
    probe_video,
    read_csv_rows,
    resolve_repo_path,
    serialize_bool,
)
from .targets import TARGET_FIELDS
from .trials import CONDITIONS, TRIAL_FIELDS

FRAME_FIELDS = (
    "trial_id",
    "segment",
    "frame_order",
    "source_clip_path",
    "frame_index",
    "timestamp_sec",
    "source_timestamp_sec",
    "sampling_method",
    "requested_frames",
    "repeated",
)
SEGMENT_ORDER = {"before": 0, "target": 1, "after": 2}


@dataclass(frozen=True, slots=True)
class FrameBuildResult:
    trial_count: int
    row_count: int
    changed: bool
    output_path: str


def uniform_center_indices(total_frames: int, requested_frames: int) -> list[int]:
    if total_frames <= 0:
        raise DatasetError("Cannot sample from a clip with zero frames")
    if requested_frames <= 0:
        raise DatasetError("requested_frames must be positive")
    indices: list[int] = []
    for order in range(requested_frames):
        index = int(((order + 0.5) * total_frames) // requested_frames)
        indices.append(min(max(index, 0), total_frames - 1))
    return indices


def _sample_clip(
    clip_path: str,
    requested: int,
    *,
    method: str,
    source_start_sec: float | None,
) -> list[dict[str, str]]:
    if method != "uniform_centers":
        raise DatasetError(f"Unsupported frame sampling method: {method}")
    path = resolve_repo_path(clip_path)
    props = probe_video(path, decode_check=True, count_frames=True)
    if not props.decodable or props.fps <= 0 or props.duration_sec <= 0:
        raise DatasetError(f"Cannot sample invalid clip {path}: {props.error}")
    total_frames = props.frame_count or max(1, int(round(props.duration_sec * props.fps)))
    indices = uniform_center_indices(total_frames, requested)
    counts = Counter(indices)
    rows: list[dict[str, str]] = []
    for order, index in enumerate(indices):
        timestamp = min((index + 0.5) / props.fps, props.duration_sec)
        source_timestamp = "" if source_start_sec is None else format_float(source_start_sec + timestamp)
        rows.append(
            {
                "frame_order": str(order),
                "source_clip_path": clip_path,
                "frame_index": str(index),
                "timestamp_sec": format_float(timestamp),
                "source_timestamp_sec": source_timestamp,
                "sampling_method": method,
                "requested_frames": str(requested),
                "repeated": serialize_bool(counts[index] > 1),
            }
        )
    return rows


def build_frame_sampling(
    *,
    config_path: str | Path = "configs/tce.yaml",
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> FrameBuildResult:
    config = load_config(config_path)
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    trials = read_csv_rows(metadata_root / "trials.csv", TRIAL_FIELDS)
    targets = {row["target_id"]: row for row in read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)}
    contexts = {row["context_id"]: row for row in read_csv_rows(metadata_root / "contexts.csv", CONTEXT_FIELDS)}
    if not trials:
        raise DatasetError("trials.csv is empty; build trials before frame sampling")

    # Phase-9 frame construction assumes the complete model-independent exam:
    # exactly one TO, RTC and ITC row per retained target.
    trial_counts = Counter((row["target_id"], row["condition"]) for row in trials)
    target_ids = sorted({row["target_id"] for row in trials})
    for target_id in target_ids:
        conditions = {row["condition"] for row in trials if row["target_id"] == target_id}
        if conditions != set(CONDITIONS):
            raise DatasetError(
                f"Target {target_id} does not have exactly TO/RTC/ITC trials: {sorted(conditions)}"
            )
        for condition in CONDITIONS:
            if trial_counts[(target_id, condition)] != 1:
                raise DatasetError(
                    f"Target {target_id} has {trial_counts[(target_id, condition)]} {condition} trials"
                )

    frames_cfg = config.get("frames", {}) if isinstance(config.get("frames", {}), Mapping) else {}
    method = str(frames_cfg.get("sampling_method", "uniform_centers"))
    target_budget = int(frames_cfg.get("target_frames", 16))
    before_budget = int(frames_cfg.get("before_frames", 8))
    after_budget = int(frames_cfg.get("after_frames", 8))
    if bool(frames_cfg.get("persist_images", False)):
        raise DatasetError("TCE frame contract requires frames.persist_images=false")
    if not bool(frames_cfg.get("persist_sampling_metadata", True)):
        raise DatasetError("TCE frame contract requires frames.persist_sampling_metadata=true")
    if min(target_budget, before_budget, after_budget) <= 0:
        raise DatasetError("All configured frame budgets must be positive")

    # Compute the target sampling once per target, then copy those exact rows to
    # every condition. This makes equality an implementation invariant rather
    # than merely a post-hoc check.
    target_sampling: dict[str, list[dict[str, str]]] = {}
    for target_id in sorted({trial["target_id"] for trial in trials}):
        target = targets.get(target_id)
        if target is None:
            raise DatasetError(f"Trial target is missing from targets.csv: {target_id}")
        target_sampling[target_id] = _sample_clip(
            target["target_clip_path"],
            target_budget,
            method=method,
            source_start_sec=float(target["start_sec"]),
        )

    output_rows: list[dict[str, str]] = []
    for trial in sorted(trials, key=lambda row: (row["target_id"], CONDITIONS.index(row["condition"]))):
        target_id = trial["target_id"]
        trial_id = trial["trial_id"]
        condition = trial["condition"]
        if condition != "TO":
            context = contexts.get(trial["context_id"])
            if context is None:
                raise DatasetError(f"Missing context {trial['context_id']} for trial {trial_id}")
            for segment, clip_field, start_field, budget in (
                ("before", "before_clip_path", "before_start_sec", before_budget),
                ("after", "after_clip_path", "after_start_sec", after_budget),
            ):
                sampled = _sample_clip(
                    context[clip_field],
                    budget,
                    method=method,
                    source_start_sec=float(context[start_field]),
                )
                for row in sampled:
                    output_rows.append({"trial_id": trial_id, "segment": segment, **row})

        for row in target_sampling[target_id]:
            output_rows.append({"trial_id": trial_id, "segment": "target", **row})
        if verbose:
            print(f"  frames: {trial_id} ({condition})")

    output_rows.sort(
        key=lambda row: (row["trial_id"], SEGMENT_ORDER[row["segment"]], int(row["frame_order"]))
    )
    expected_rows = len(target_ids) * (3 * target_budget + 2 * before_budget + 2 * after_budget)
    if len(output_rows) != expected_rows:
        raise DatasetError(
            f"Frame builder produced {len(output_rows)} rows; expected {expected_rows}"
        )
    output = metadata_root / "frame_sampling.csv"
    changed = atomic_write_csv(output, FRAME_FIELDS, output_rows, dry_run=dry_run, force=force)
    return FrameBuildResult(
        trial_count=len(trials), row_count=len(output_rows), changed=changed, output_path=str(output)
    )


def load_trial_frames(
    trial_id: str,
    *,
    config_path: str | Path = "configs/tce.yaml",
) -> dict[str, list[Any]]:
    """Decode the exact persisted frame indices for one trial at model runtime."""

    config = load_config(config_path)
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    rows = [
        row
        for row in read_csv_rows(metadata_root / "frame_sampling.csv", FRAME_FIELDS)
        if row["trial_id"] == trial_id
    ]
    if not rows:
        raise DatasetError(f"No frame-sampling records for trial {trial_id}")
    try:
        import cv2
    except ImportError as exc:
        raise DatasetError("OpenCV is required to decode canonical trial frames") from exc

    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["source_clip_path"]].append(row)
    decoded: dict[tuple[str, int], Any] = {}
    for clip_path, clip_rows in grouped.items():
        cap = cv2.VideoCapture(str(resolve_repo_path(clip_path)))
        if not cap.isOpened():
            raise DatasetError(f"Unable to open canonical frame clip: {clip_path}")
        try:
            for frame_index in sorted({int(row["frame_index"]) for row in clip_rows}):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise DatasetError(f"Unable to decode frame {frame_index} from {clip_path}")
                decoded[(clip_path, frame_index)] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    result: dict[str, list[Any]] = {"before": [], "target": [], "after": []}
    for row in sorted(rows, key=lambda r: (SEGMENT_ORDER[r["segment"]], int(r["frame_order"]))):
        result[row["segment"]].append(decoded[(row["source_clip_path"], int(row["frame_index"]))])
    return result


__all__ = ["FRAME_FIELDS", "uniform_center_indices", "build_frame_sampling", "load_trial_frames"]
