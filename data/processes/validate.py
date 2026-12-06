"""Concise deterministic validation for the active 4-fps TCE study."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from .common import CONDITIONS, TCEError, metadata_root, read_csv_rows
from .contexts import CONTEXT_FIELDS, construct_contexts
from .frames import load_frame_sampling
from .targets import load_targets
from .trials import DISTRACTOR_FIELDS, SAMPLING_FPS, construct_trials, load_main_trials


def _assert_equal_rows(label: str, observed: list[dict[str, str]], expected: list[dict[str, str]]) -> None:
    if observed != expected:
        raise TCEError(f"{label} does not match deterministic construction; rerun `tce data prepare`")


def validate_metadata(config: Mapping[str, Any]) -> dict[str, int]:
    targets = load_targets(config)
    distractors = {row["target_id"]: row for row in read_csv_rows(metadata_root(config) / "distractors.csv", DISTRACTOR_FIELDS)}
    review_fields = ("target_id", "review_status", "original", "final_distractor_1", "final_distractor_2")
    reviews = read_csv_rows(metadata_root(config) / "human_review.csv", review_fields)
    if len(reviews) != len(targets) or {row["target_id"] for row in reviews} != {row["target_id"] for row in targets}:
        raise TCEError("human_review.csv must contain exactly one row for every retained target")
    status_counts = {status: sum(row["review_status"] == status for row in reviews) for status in ("accepted_as_generated", "human_edited")}
    if status_counts != {"accepted_as_generated": 431, "human_edited": 38}:
        raise TCEError(f"Unexpected human-review counts: {status_counts}")
    for review in reviews:
        d = distractors.get(review["target_id"])
        if d is None or (review["original"], review["final_distractor_1"], review["final_distractor_2"]) != (d["original"], d["final_distractor_1"], d["final_distractor_2"]):
            raise TCEError(f"human_review.csv disagrees with distractors.csv for {review['target_id']}")

    contexts = read_csv_rows(metadata_root(config) / "contexts.csv", CONTEXT_FIELDS)
    _assert_equal_rows("contexts.csv", contexts, construct_contexts(config))
    trials = load_main_trials(config)
    _assert_equal_rows("trials.csv", trials, construct_trials(config))

    by_target: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in trials:
        by_target[row["target_id"]].append(row)
    for tid, rows in by_target.items():
        if {row["condition"] for row in rows} != set(CONDITIONS):
            raise TCEError(f"Target {tid} does not have exactly the four conditions")
        signatures = {(row["option_a"], row["option_b"], row["option_c"], row["correct_option"], row["option_seed"]) for row in rows}
        if len(signatures) != 1:
            raise TCEError(f"Option text/order varies across conditions for {tid}")
    return {"targets": len(targets), "contexts": len(contexts), "trials": len(trials)}


def validate_frame_sampling(config: Mapping[str, Any]) -> dict[str, int]:
    """Validate complete canonical 4 fps sampling and cumulative frame nesting."""
    rows = load_frame_sampling(config)
    if not rows:
        raise TCEError("frame_sampling.csv is empty; run `tce data prepare` after linking the source videos")

    configured_fps = int(config.get("frames", {}).get("sampling_fps", SAMPLING_FPS))
    if configured_fps != SAMPLING_FPS:
        raise TCEError(f"TCE requires fixed {SAMPLING_FPS} fps sampling")

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    target_ids = {row["target_id"] for row in load_targets(config)}

    for row in rows:
        if row["sampling_fps"] != str(SAMPLING_FPS):
            raise TCEError(f"Unexpected sampling_fps={row['sampling_fps']}; expected {SAMPLING_FPS}")
        if row["target_id"] not in target_ids:
            raise TCEError(f"Frame sampling contains unknown target_id={row['target_id']}")
        if row["condition"] not in CONDITIONS:
            raise TCEError(f"Frame sampling contains unknown condition={row['condition']}")
        grouped[(row["target_id"], row["condition"])].append(row)

    sampled_targets = {tid for tid, _ in grouped}
    if sampled_targets != target_ids:
        missing = sorted(target_ids - sampled_targets)
        extra = sorted(sampled_targets - target_ids)
        raise TCEError(f"4 fps sampling must cover exactly all retained targets; missing={missing[:5]} extra={extra[:5]}")

    for tid in sorted(target_ids):
        observed = {condition for target_id, condition in grouped if target_id == tid}
        if observed != set(CONDITIONS):
            raise TCEError(f"4 fps sampling is missing a condition for {tid}")
        for condition in CONDITIONS:
            group = grouped[(tid, condition)]
            group.sort(key=lambda r: int(r["sequence_index"]))
            seq = [int(r["sequence_index"]) for r in group]
            if seq != list(range(len(group))):
                raise TCEError(f"Noncontiguous sequence_index for {tid}/{condition}")
            grid_indices = [int(r["grid_index"]) for r in group]
            grid_times = [float(r["grid_timestamp_sec"]) for r in group]
            native = [int(r["native_frame_index"]) for r in group]
            if any(b <= a for a, b in zip(grid_indices, grid_indices[1:])):
                raise TCEError(f"Grid indices are not strictly increasing for {tid}/{condition}")
            if any(abs(ts - (idx / SAMPLING_FPS)) > 1e-6 for idx, ts in zip(grid_indices, grid_times)):
                raise TCEError(f"Grid timestamp/index mismatch for {tid}/{condition}")
            if any(b <= a for a, b in zip(native, native[1:])):
                raise TCEError(f"Canonical native frames are not strictly increasing for {tid}/{condition}")
            if condition == "ITE" and not all(str(r["is_target_interval"]).lower() == "true" for r in group):
                raise TCEError(f"ITE contains a non-target grid frame for {tid}")

        frame_sets = {
            c: {int(r["native_frame_index"]) for r in grouped[(tid, c)]}
            for c in CONDITIONS
        }
        target_sets = {
            c: {
                int(r["native_frame_index"])
                for r in grouped[(tid, c)]
                if str(r["is_target_interval"]).lower() == "true"
            }
            for c in CONDITIONS
        }
        if not (frame_sets["ITE"] <= frame_sets["CTX1"] <= frame_sets["CTX2"] <= frame_sets["CTX3"]):
            raise TCEError(f"Context frame nesting failed for {tid} at {SAMPLING_FPS} fps")
        if not all(target_sets["ITE"] <= target_sets[c] for c in CONDITIONS[1:]):
            raise TCEError(f"ITE target-frame preservation failed for {tid} at {SAMPLING_FPS} fps")

    return {"frame_rows": len(rows), "fps4_targets": len(sampled_targets)}


def validate_all(config: Mapping[str, Any]) -> dict[str, int]:
    result = validate_metadata(config)
    result.update(validate_frame_sampling(config))
    return result
