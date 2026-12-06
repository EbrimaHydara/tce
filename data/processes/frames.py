"""Canonical global-grid frame sampling and exact frame decoding."""
from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import CONDITIONS, TCEError, format_float, metadata_root, read_csv_rows, write_csv_atomic
from .sources import source_index, video_path_for_source
from .targets import load_ablation_targets, load_targets
from .contexts import construct_contexts

FRAME_FIELDS = (
    "target_id", "source_id", "condition", "sampling_fps", "grid_index", "grid_timestamp_sec",
    "native_frame_index", "native_frame_timestamp_sec", "is_target_interval", "sequence_index",
    "duplicate_grid_indices",
)


def master_grid_indices(start_sec: float | str, end_sec: float | str, sampling_fps: int) -> list[int]:
    if sampling_fps not in {4, 8}:
        raise TCEError("sampling_fps must be 4 or 8")
    a = Decimal(str(start_sec)); b = Decimal(str(end_sec)); master = Decimal(8)
    if b <= a:
        raise TCEError(f"Invalid half-open interval [{a}, {b})")
    first = int((a * master).to_integral_value(rounding=ROUND_CEILING))
    stop = int((b * master).to_integral_value(rounding=ROUND_CEILING))
    indices = list(range(max(0, first), max(0, stop)))
    if sampling_fps == 4:
        indices = [k for k in indices if k % 2 == 0]
    return indices


def nearest_native_frame(grid_timestamp_sec: float, native_fps: float, frame_count: int) -> tuple[int, float]:
    if native_fps <= 0 or frame_count <= 0:
        raise TCEError("native_fps and frame_count must be positive")
    # Deterministic nearest-index mapping; exact half-frame ties choose the later index.
    raw = grid_timestamp_sec * native_fps
    index = int(math.floor(raw + 0.5))
    index = min(max(index, 0), frame_count - 1)
    return index, index / native_fps


def _probe_capture(path: Path):
    try:
        import cv2
    except ImportError as exc:
        raise TCEError("OpenCV is required for video frame sampling") from exc
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); raise TCEError(f"Could not open source video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); frame_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
    if fps <= 0 or frame_count <= 0:
        cap.release(); raise TCEError(f"Invalid FPS/frame count for {path}: fps={fps}, frames={frame_count}")
    return cap, fps, frame_count


def _verify_decodable(cap, indices: Iterable[int], *, path: Path) -> None:
    import cv2
    for index in sorted(set(indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise TCEError(f"Native frame {index} is not decodable in {path}")


def sample_target_rows(
    *, target: Mapping[str, str], contexts: Mapping[tuple[str, str], Mapping[str, str]],
    sampling_fps: int, native_fps: float, frame_count: int,
) -> list[dict[str, str]]:
    target_start = float(target["start_sec"]); target_end = float(target["end_sec"])
    all_rows: list[dict[str, str]] = []
    for condition in CONDITIONS:
        ctx = contexts[(target["target_id"], condition)]
        requested: list[tuple[int, float, int, float]] = []
        for k in master_grid_indices(ctx["visible_start_sec"], ctx["visible_end_sec"], sampling_fps):
            grid_ts = k / 8.0
            native_index, native_ts = nearest_native_frame(grid_ts, native_fps, frame_count)
            requested.append((k, grid_ts, native_index, native_ts))
        grouped: dict[int, list[tuple[int, float, int, float]]] = {}
        order: list[int] = []
        for item in requested:
            native_index = item[2]
            if native_index not in grouped:
                grouped[native_index] = []; order.append(native_index)
            grouped[native_index].append(item)
        for seq, native_index in enumerate(order):
            items = grouped[native_index]; first = items[0]
            duplicate = ";".join(str(item[0]) for item in items[1:])
            all_rows.append({
                "target_id": target["target_id"], "source_id": target["source_id"], "condition": condition,
                "sampling_fps": str(sampling_fps), "grid_index": str(first[0]),
                "grid_timestamp_sec": format_float(first[1]), "native_frame_index": str(native_index),
                "native_frame_timestamp_sec": format_float(first[3]),
                "is_target_interval": "true" if target_start <= first[1] < target_end else "false",
                "sequence_index": str(seq), "duplicate_grid_indices": duplicate,
            })
    return all_rows


def build_all_frame_sampling(config: Mapping[str, Any]) -> Path:
    """Build the complete canonical frame table required by TCE in one pass.

    The output always contains full 4 fps sampling for every retained target and
    8 fps sampling for exactly the deterministic 235-target ablation subset.
    Both densities are generated from the same probed native video in the same
    preparation pass, then written atomically as one table.
    """
    targets = load_targets(config)
    ablation_ids = {row["target_id"] for row in load_ablation_targets(config)}
    sources = source_index(config)
    contexts = {(row["target_id"], row["condition"]): row for row in construct_contexts(config)}
    generated: list[dict[str, str]] = []

    for index, target in enumerate(targets, start=1):
        source = sources[target["source_id"]]
        path = video_path_for_source(source)
        if not path.is_file():
            raise TCEError(
                f"Missing source video for {target['target_id']}: {path}. "
                "Link/place the UCF-Crime Videos directory as documented in README.md before running `tce data prepare`."
            )

        cap, actual_fps, frame_count = _probe_capture(path)
        try:
            target_rows: list[dict[str, str]] = []
            target_rows.extend(
                sample_target_rows(
                    target=target, contexts=contexts, sampling_fps=4,
                    native_fps=actual_fps, frame_count=frame_count,
                )
            )
            if target["target_id"] in ablation_ids:
                target_rows.extend(
                    sample_target_rows(
                        target=target, contexts=contexts, sampling_fps=8,
                        native_fps=actual_fps, frame_count=frame_count,
                    )
                )
            _verify_decodable(
                cap,
                [int(row["native_frame_index"]) for row in target_rows],
                path=path,
            )
        finally:
            cap.release()

        generated.extend(target_rows)
        if index == 1 or index % 50 == 0 or index == len(targets):
            print(
                f"frames: {index}/{len(targets)} targets "
                f"(4fps=all; 8fps={len(ablation_ids)}-target ablation subset)"
            )

    generated.sort(
        key=lambda r: (
            r["target_id"], int(r["sampling_fps"]),
            CONDITIONS.index(r["condition"]), int(r["sequence_index"]),
        )
    )
    output = metadata_root(config) / "frame_sampling.csv"
    write_csv_atomic(output, FRAME_FIELDS, generated)
    return output


def load_frame_sampling(config: Mapping[str, Any]) -> list[dict[str, str]]:
    return read_csv_rows(metadata_root(config) / "frame_sampling.csv", FRAME_FIELDS)


def trial_frame_rows(config: Mapping[str, Any], trial: Mapping[str, str]) -> list[dict[str, str]]:
    fps = str(trial["sampling_fps"]); key = (trial["target_id"], trial["condition"], fps)
    rows = [row for row in load_frame_sampling(config) if (row["target_id"], row["condition"], row["sampling_fps"]) == key]
    rows.sort(key=lambda r: int(r["sequence_index"]))
    if not rows:
        raise TCEError(f"No canonical frame rows for target={key[0]} condition={key[1]} fps={key[2]}")
    return rows


def decode_trial_frames(config: Mapping[str, Any], trial: Mapping[str, str]) -> list[Any]:
    try:
        import cv2
    except ImportError as exc:
        raise TCEError("OpenCV is required for frame decoding") from exc
    sources = source_index(config); source = sources[trial["source_id"]]; path = video_path_for_source(source)
    rows = trial_frame_rows(config, trial)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); raise TCEError(f"Could not open source video: {path}")
    frames: list[Any] = []
    try:
        for row in rows:
            index = int(row["native_frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise TCEError(f"Failed to decode canonical frame {index} from {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != len(rows):
        raise TCEError("Decoded frame count differs from canonical frame metadata")
    return frames
