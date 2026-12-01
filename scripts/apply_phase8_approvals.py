#!/usr/bin/env python3
"""Finalize TCE Phase 8 after researcher visual review.

This script:
1. marks every selected target as crime_event_confirmed=true and validation_status=approved;
2. verifies every selected target has an approved/edited final distractor pair;
3. appends deterministic human validation events in one batch;
4. verifies the TCE human-review gate is complete.

It does not regenerate distractors or overwrite raw generated distractor text.
"""

from __future__ import annotations

from pathlib import Path

from data.processes.dataset import (
    atomic_write_csv,
    load_config,
    parse_bool,
    read_csv_rows,
    serialize_bool,
    stable_id,
)
from data.processes.distractors import DISTRACTOR_FIELDS
from data.processes.targets import TARGET_FIELDS
from data.processes.validation import (
    VALIDATION_FIELDS,
    _merge_events,
    _now,
    human_review_state,
)


CONFIG_PATH = "configs/tce.yaml"


def main() -> None:
    config = load_config(CONFIG_PATH)
    metadata_root = Path(config.get("paths", {}).get("metadata_root", "data/metadata"))

    targets_path = metadata_root / "targets.csv"
    distractors_path = metadata_root / "distractors.csv"
    validation_path = metadata_root / "validation.csv"

    targets = read_csv_rows(targets_path, TARGET_FIELDS)
    distractors = read_csv_rows(distractors_path, DISTRACTOR_FIELDS)
    distractor_by_id = {row["target_id"]: row for row in distractors}

    selected = [row for row in targets if parse_bool(row["selected"])]
    if len(selected) != 469:
        raise RuntimeError(
            f"Expected 469 selected targets for this Phase 8 approval package; got {len(selected)}"
        )

    selected_ids = {row["target_id"] for row in selected}
    if set(distractor_by_id) != selected_ids:
        missing = sorted(selected_ids - set(distractor_by_id))
        extra = sorted(set(distractor_by_id) - selected_ids)
        raise RuntimeError(
            "Distractor/selected-target mismatch. "
            f"Missing distractors={missing[:10]} extra distractors={extra[:10]}"
        )

    # Researcher explicitly confirmed all selected video targets are correct.
    for row in targets:
        if parse_bool(row["selected"]):
            row["crime_event_confirmed"] = serialize_bool(True)
            row["validation_status"] = "approved"
            row["exclusion_reason"] = ""

    atomic_write_csv(targets_path, TARGET_FIELDS, targets, force=True)

    # Verify final distractor state before recording human events.
    for target_id in sorted(selected_ids):
        row = distractor_by_id[target_id]
        if row["human_status"] not in {"approved", "edited"}:
            raise RuntimeError(
                f"{target_id}: unresolved distractor human_status={row['human_status']!r}"
            )
        if not row["final_distractor_1"].strip() or not row["final_distractor_2"].strip():
            raise RuntimeError(f"{target_id}: final distractor text missing")
        if row["final_distractor_1"].strip() == row["original"].strip():
            raise RuntimeError(f"{target_id}: final_distractor_1 equals original")
        if row["final_distractor_2"].strip() == row["original"].strip():
            raise RuntimeError(f"{target_id}: final_distractor_2 equals original")
        if row["final_distractor_1"].strip() == row["final_distractor_2"].strip():
            raise RuntimeError(f"{target_id}: final distractors are identical")

    now = _now()
    events = []

    for target_id in sorted(selected_ids):
        target = next(row for row in selected if row["target_id"] == target_id)
        events.append({
            "validation_id": stable_id(
                "val",
                "target",
                target_id,
                "crime_event_visibility_and_annotation_match",
                "human",
                "approved",
                "researcher_video_review_complete",
                "",
                "true",
            ),
            "entity_type": "target",
            "entity_id": target_id,
            "validation_type": "crime_event_visibility_and_annotation_match",
            "validator": "human",
            "status": "approved",
            "reason": "researcher_video_review_complete",
            "original_value": "",
            "corrected_value": "true",
            "validated_at": now,
            "notes": (
                "Researcher reviewed the target video and confirmed the crime event, "
                "visual suitability, and annotation."
            ),
        })

        d = distractor_by_id[target_id]
        event_status = "edited" if d["human_status"] == "edited" else "approved"
        corrected = ""
        if event_status == "edited":
            corrected = (
                f"distractor_1={d['final_distractor_1']}; "
                f"distractor_2={d['final_distractor_2']}"
            )

        events.append({
            "validation_id": stable_id(
                "val",
                "distractor",
                target_id,
                "two_distractor_human_review",
                "human",
                event_status,
                "phase8_text_and_visual_review_complete",
                "generated distractor_1/distractor_2",
                corrected,
            ),
            "entity_type": "distractor",
            "entity_id": target_id,
            "validation_type": "two_distractor_human_review",
            "validator": "human",
            "status": event_status,
            "reason": "phase8_text_and_visual_review_complete",
            "original_value": "generated distractor_1/distractor_2",
            "corrected_value": corrected,
            "validated_at": now,
            "notes": (
                "Text review completed and researcher visually reviewed the video. "
                "Final distractor pair accepted for the benchmark."
            ),
        })

    _merge_events(validation_path, events)

    state = human_review_state(config_path=CONFIG_PATH)
    print("Selected targets       :", state.selected_targets)
    print("Pending targets        :", len(state.pending_targets))
    print("Rejected targets       :", len(state.rejected_targets))
    print("Pending distractors    :", len(state.pending_distractors))
    print("Rejected distractors   :", len(state.rejected_distractors))
    print("Human review complete  :", state.complete)

    if not state.complete:
        raise RuntimeError("Phase 8 human-review gate is not complete")

    approved = sum(
        1 for row in distractors if row["human_status"] == "approved"
    )
    edited = sum(
        1 for row in distractors if row["human_status"] == "edited"
    )
    print("Distractors approved   :", approved)
    print("Distractors edited     :", edited)
    print("Phase 8                : PASS")


if __name__ == "__main__":
    main()
