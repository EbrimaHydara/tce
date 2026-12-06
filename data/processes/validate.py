"""Concise deterministic validation for the active TCE study."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from .common import CONDITIONS, TCEError, metadata_root, read_csv_rows
from .contexts import CONTEXT_FIELDS, construct_contexts
from .frames import FRAME_FIELDS, load_frame_sampling
from .targets import ABLATION_FIELDS, load_ablation_targets, load_targets
from .trials import DISTRACTOR_FIELDS, TRIAL_FIELDS, construct_trials, load_main_trials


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
    ablation = load_ablation_targets(config)
    trials = load_main_trials(config)
    _assert_equal_rows("trials.csv", trials, construct_trials(config, sampling_fps=4, ablation_only=False))

    by_target: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in trials: by_target[row["target_id"]].append(row)
    for tid, rows in by_target.items():
        if {row["condition"] for row in rows} != set(CONDITIONS):
            raise TCEError(f"Target {tid} does not have exactly the four main conditions")
        signatures = {(row["option_a"], row["option_b"], row["option_c"], row["correct_option"], row["option_seed"]) for row in rows}
        if len(signatures) != 1:
            raise TCEError(f"Option text/order varies across conditions for {tid}")
    return {"targets": len(targets), "contexts": len(contexts), "trials": len(trials), "ablation_targets": len(ablation)}


def validate_frame_sampling(config: Mapping[str, Any]) -> dict[str, int]:
    """Validate the complete required 4 fps + 8 fps canonical frame table."""
    rows = load_frame_sampling(config)
    if not rows:
        raise TCEError("frame_sampling.csv is empty; run `tce data prepare` after linking the source videos")

    grouped: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    target_ids = {row["target_id"] for row in load_targets(config)}
    expected8 = {row["target_id"] for row in load_ablation_targets(config)}

    for row in rows:
        fps = int(row["sampling_fps"])
        if fps not in {4, 8}:
            raise TCEError(f"Unexpected sampling_fps={fps}")
        if row["target_id"] not in target_ids:
            raise TCEError(f"Frame sampling contains unknown target_id={row['target_id']}")
        if row["condition"] not in CONDITIONS:
            raise TCEError(f"Frame sampling contains unknown condition={row['condition']}")
        if fps == 8 and row["target_id"] not in expected8:
            raise TCEError(f"8 fps sampling contains non-ablation target {row['target_id']}")
        if fps == 4 and int(row["grid_index"]) % 2 != 0:
            raise TCEError(f"4 fps row uses odd 8 fps master-grid index for {row['target_id']}/{row['condition']}")
        grouped[(row["target_id"], fps, row["condition"])].append(row)

    for key, group in grouped.items():
        group.sort(key=lambda r: int(r["sequence_index"]))
        seq = [int(r["sequence_index"]) for r in group]
        if seq != list(range(len(group))):
            raise TCEError(f"Noncontiguous sequence_index for {key}")
        grid = [float(r["grid_timestamp_sec"]) for r in group]
        native = [int(r["native_frame_index"]) for r in group]
        if any(b <= a for a, b in zip(grid, grid[1:])):
            raise TCEError(f"Grid timestamps are not strictly increasing for {key}")
        if any(b <= a for a, b in zip(native, native[1:])):
            raise TCEError(f"Canonical native frames are not strictly increasing for {key}")
        if key[2] == "ITE" and not all(str(r["is_target_interval"]).lower() == "true" for r in group):
            raise TCEError(f"ITE contains a non-target grid frame for {key[0]} at {key[1]} fps")

    fps4_targets = {tid for tid, fps, _ in grouped if fps == 4}
    fps8_targets = {tid for tid, fps, _ in grouped if fps == 8}
    if fps4_targets != target_ids:
        missing = sorted(target_ids - fps4_targets)
        extra = sorted(fps4_targets - target_ids)
        raise TCEError(f"4 fps sampling must cover exactly all retained targets; missing={missing[:5]} extra={extra[:5]}")
    if fps8_targets != expected8:
        missing = sorted(expected8 - fps8_targets)
        extra = sorted(fps8_targets - expected8)
        raise TCEError(f"8 fps sampling must cover exactly the predefined ablation subset; missing={missing[:5]} extra={extra[:5]}")

    for tid in sorted(target_ids):
        observed = {(t, c) for (t, fps, c) in grouped if t == tid and fps == 4}
        expected = {(tid, c) for c in CONDITIONS}
        if observed != expected:
            raise TCEError(f"4 fps sampling is missing a condition for {tid}")
    for tid in sorted(expected8):
        observed = {(t, c) for (t, fps, c) in grouped if t == tid and fps == 8}
        expected = {(tid, c) for c in CONDITIONS}
        if observed != expected:
            raise TCEError(f"8 fps sampling is missing a condition for {tid}")

    for fps, tids in ((4, target_ids), (8, expected8)):
        for tid in sorted(tids):
            frame_sets = {
                c: {int(r["native_frame_index"]) for r in grouped[(tid, fps, c)]}
                for c in CONDITIONS
            }
            target_sets = {
                c: {
                    int(r["native_frame_index"])
                    for r in grouped[(tid, fps, c)]
                    if str(r["is_target_interval"]).lower() == "true"
                }
                for c in CONDITIONS
            }
            if not (frame_sets["CTX1"] <= frame_sets["CTX2"] <= frame_sets["CTX3"]):
                raise TCEError(f"Context frame nesting failed for {tid} at {fps} fps")
            if not all(target_sets["ITE"] <= target_sets[c] for c in CONDITIONS[1:]):
                raise TCEError(f"ITE target-frame preservation failed for {tid} at {fps} fps")

    for tid in sorted(expected8):
        for condition in CONDITIONS:
            rows4 = grouped[(tid, 4, condition)]
            rows8 = grouped[(tid, 8, condition)]
            grid4 = {int(r["grid_index"]) for r in rows4}
            grid8 = {int(r["grid_index"]) for r in rows8}
            if not grid4 <= grid8:
                raise TCEError(f"4 fps master-grid indices are not a subset of 8 fps for {tid}/{condition}")
            native4 = {int(r["native_frame_index"]) for r in rows4}
            native8 = {int(r["native_frame_index"]) for r in rows8}
            if not native4 <= native8:
                raise TCEError(f"4 fps native frames are not a subset of 8 fps for {tid}/{condition}")

    return {
        "frame_rows": len(rows),
        "fps4_targets": len(fps4_targets),
        "fps8_targets": len(fps8_targets),
    }


def validate_all(config: Mapping[str, Any]) -> dict[str, int]:
    result = validate_metadata(config)
    result.update(validate_frame_sampling(config))
    return result
