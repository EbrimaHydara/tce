"""Automated/human quality-control audit log and pre-freeze validation gates."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .contexts import CONTEXT_FIELDS
from .dataset import (
    DatasetError,
    SOURCE_FIELDS,
    atomic_write_csv,
    configured_path,
    load_config,
    parse_bool,
    probe_video,
    read_csv_rows,
    resolve_repo_path,
    stable_id,
)
from .distractors import DISTRACTOR_FIELDS
from .frames import FRAME_FIELDS
from .targets import TARGET_FIELDS
from .trials import CONDITIONS, TRIAL_FIELDS

VALIDATION_FIELDS = (
    "validation_id",
    "entity_type",
    "entity_id",
    "validation_type",
    "validator",
    "status",
    "reason",
    "original_value",
    "corrected_value",
    "validated_at",
    "notes",
)
VALID_STATUSES = {"approved", "rejected", "warning", "edited"}


@dataclass(frozen=True, slots=True)
class ValidationResult:
    passed: bool
    event_count: int
    approved: int
    rejected: int
    warnings: int
    output_path: str
    events: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class HumanReviewState:
    selected_targets: int
    pending_targets: tuple[str, ...]
    rejected_targets: tuple[str, ...]
    pending_distractors: tuple[str, ...]
    rejected_distractors: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.selected_targets > 0 and not any(
            (
                self.pending_targets,
                self.rejected_targets,
                self.pending_distractors,
                self.rejected_distractors,
            )
        )


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _metadata_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "metadata_root", "data/metadata")


def _auto_event(
    entity_type: str,
    entity_id: str,
    validation_type: str,
    status: str,
    *,
    reason: str = "",
    notes: str = "",
) -> dict[str, str]:
    if status not in VALID_STATUSES:
        raise DatasetError(f"Invalid validation status: {status}")
    return {
        "validation_id": stable_id("val", entity_type, entity_id, validation_type, "tce_auto_v1"),
        "entity_type": entity_type,
        "entity_id": entity_id,
        "validation_type": validation_type,
        "validator": "tce_auto_v1",
        "status": status,
        "reason": reason,
        "original_value": "",
        "corrected_value": "",
        "validated_at": _now(),
        "notes": notes,
    }


def _merge_events(
    path: Path,
    new_events: Iterable[dict[str, str]],
    *,
    dry_run: bool = False,
) -> bool:
    existing = read_csv_rows(path, VALIDATION_FIELDS)
    by_id = {row["validation_id"]: row for row in existing}
    for event in new_events:
        old = by_id.get(event["validation_id"])
        if old:
            # Preserve timestamp when the validation finding is unchanged.
            compare_fields = [f for f in VALIDATION_FIELDS if f not in {"validated_at"}]
            if all(old.get(field, "") == event.get(field, "") for field in compare_fields):
                event = dict(event)
                event["validated_at"] = old["validated_at"]
        by_id[event["validation_id"]] = dict(event)
    rows = sorted(by_id.values(), key=lambda row: (row["entity_type"], row["entity_id"], row["validation_type"], row["validated_at"], row["validation_id"]))
    return atomic_write_csv(path, VALIDATION_FIELDS, rows, dry_run=dry_run)


def record_validation_event(
    *,
    entity_type: str,
    entity_id: str,
    validation_type: str,
    validator: str,
    status: str,
    reason: str = "",
    original_value: str = "",
    corrected_value: str = "",
    notes: str = "",
    config_path: str | Path = "configs/tce.yaml",
) -> str:
    """Append a human/authorized audit event while retaining prior distinct edits."""

    if status not in VALID_STATUSES:
        raise DatasetError(f"Invalid validation status: {status}")
    config = load_config(config_path)
    path = _metadata_root(config) / "validation.csv"
    event_id = stable_id(
        "val",
        entity_type,
        entity_id,
        validation_type,
        validator,
        status,
        reason,
        original_value,
        corrected_value,
    )
    event = {
        "validation_id": event_id,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "validation_type": validation_type,
        "validator": validator,
        "status": status,
        "reason": reason,
        "original_value": original_value,
        "corrected_value": corrected_value,
        "validated_at": _now(),
        "notes": notes,
    }
    _merge_events(path, [event])
    return event_id


def human_review_state(*, config_path: str | Path = "configs/tce.yaml") -> HumanReviewState:
    config = load_config(config_path)
    root = _metadata_root(config)
    selected = [row for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS) if parse_bool(row["selected"])]
    distractors = {row["target_id"]: row for row in read_csv_rows(root / "distractors.csv", DISTRACTOR_FIELDS)}
    pending_targets: list[str] = []
    rejected_targets: list[str] = []
    pending_distractors: list[str] = []
    rejected_distractors: list[str] = []
    for target in selected:
        target_id = target["target_id"]
        if target["validation_status"] == "rejected" or not parse_bool(target["crime_event_confirmed"]):
            if target["validation_status"] == "rejected":
                rejected_targets.append(target_id)
            else:
                pending_targets.append(target_id)
        elif target["validation_status"] != "approved":
            pending_targets.append(target_id)
        distractor = distractors.get(target_id)
        if distractor is None:
            pending_distractors.append(target_id)
        elif distractor["human_status"] == "rejected":
            rejected_distractors.append(target_id)
        elif (
            distractor["original"] != target["annotation"]
            or distractor["human_status"] not in {"approved", "edited"}
            or not distractor["final_distractor_1"]
            or not distractor["final_distractor_2"]
        ):
            pending_distractors.append(target_id)
    return HumanReviewState(
        selected_targets=len(selected),
        pending_targets=tuple(sorted(pending_targets)),
        rejected_targets=tuple(sorted(rejected_targets)),
        pending_distractors=tuple(sorted(pending_distractors)),
        rejected_distractors=tuple(sorted(rejected_distractors)),
    )


def validate_sources(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    events: list[dict[str, str]] = []
    rows = read_csv_rows(root / "sources.csv", SOURCE_FIELDS)
    seen: set[str] = set()
    for row in rows:
        status = "approved"
        reason = ""
        if not row["source_id"] or row["source_id"] in seen:
            status, reason = "rejected", "duplicate_or_empty_source_id"
        seen.add(row["source_id"])
        if not parse_bool(row["eligible"]):
            status, reason = "warning", row["exclusion_reason"] or "source_excluded"
        events.append(_auto_event("source", row["source_id"], "source_manifest_and_eligibility", status, reason=reason))
    if not rows:
        events.append(_auto_event("source", "sources.csv", "source_manifest_and_eligibility", "rejected", reason="empty_sources_manifest"))
    return events


def validate_targets(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    rows = read_csv_rows(root / "targets.csv", TARGET_FIELDS)
    selected = [row for row in rows if parse_bool(row["selected"])]
    counts = Counter(row["source_id"] for row in selected)
    events: list[dict[str, str]] = []
    for row in selected:
        reasons: list[str] = []
        if counts[row["source_id"]] != 1:
            reasons.append("multiple_selected_targets_per_source")
        if row["validation_status"] != "approved":
            reasons.append("target_not_human_approved")
        if not parse_bool(row["crime_event_confirmed"]):
            reasons.append("crime_event_not_confirmed")
        if float(row["end_sec"]) <= float(row["start_sec"]):
            reasons.append("invalid_target_interval")
        path = resolve_repo_path(row["target_clip_path"]) if row["target_clip_path"] else None
        if path is None or not path.is_file():
            reasons.append("target_clip_missing")
        else:
            props = probe_video(path, decode_check=True)
            if not props.decodable:
                reasons.append("target_clip_decode_failed")
        events.append(
            _auto_event(
                "target",
                row["target_id"],
                "target_timestamp_clip_annotation_and_human_review",
                "approved" if not reasons else "rejected",
                reason=";".join(reasons),
            )
        )
    if not selected:
        events.append(_auto_event("target", "selected-targets", "target_timestamp_clip_annotation_and_human_review", "rejected", reason="no_selected_targets"))
    return events


def validate_contexts(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    target_rows = [row for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS) if parse_bool(row["selected"])]
    target_sources = {row["target_id"]: row["source_id"] for row in target_rows}
    contexts = read_csv_rows(root / "contexts.csv", CONTEXT_FIELDS)
    events: list[dict[str, str]] = []
    counts = Counter((row["target_id"], row["condition"]) for row in contexts)
    for row in contexts:
        reasons: list[str] = []
        target_source = target_sources.get(row["target_id"])
        if target_source is None:
            reasons.append("context_target_not_selected")
        if counts[(row["target_id"], row["condition"])] != 1:
            reasons.append("duplicate_context_condition")
        if row["condition"] == "RTC":
            if row["donor_target_id"] != row["target_id"] or row["donor_source_id"] != target_source:
                reasons.append("rtc_donor_mismatch")
        elif row["condition"] == "ITC":
            if row["donor_source_id"] == target_source:
                reasons.append("itc_donor_source_equals_target")
        else:
            reasons.append("invalid_context_condition")
        if not parse_bool(row["validated"]):
            reasons.append("context_builder_validation_failed")
        for field in ("before_clip_path", "after_clip_path"):
            path = resolve_repo_path(row[field])
            if not path.is_file() or not probe_video(path, decode_check=True).decodable:
                reasons.append(f"{field}_decode_failed")
        events.append(
            _auto_event(
                "context",
                row["context_id"],
                "context_decode_and_donor_separation",
                "approved" if not reasons else "rejected",
                reason=";".join(reasons),
            )
        )
    for target_id in target_sources:
        for condition in ("RTC", "ITC"):
            if counts[(target_id, condition)] != 1:
                events.append(
                    _auto_event(
                        "target",
                        target_id,
                        f"required_{condition.lower()}_context",
                        "rejected",
                        reason=f"expected_one_{condition.lower()}_context",
                    )
                )
    return events


def validate_distractors(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    targets = [row for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS) if parse_bool(row["selected"])]
    distractors = {row["target_id"]: row for row in read_csv_rows(root / "distractors.csv", DISTRACTOR_FIELDS)}
    events: list[dict[str, str]] = []
    for target in targets:
        target_id = target["target_id"]
        row = distractors.get(target_id)
        reasons: list[str] = []
        if row is None:
            reasons.append("distractor_record_missing")
        else:
            if row["original"] != target["annotation"]:
                reasons.append("original_annotation_changed")
            if row["human_status"] not in {"approved", "edited"}:
                reasons.append("distractors_not_human_approved")
            if not row["final_distractor_1"] or not row["final_distractor_2"]:
                reasons.append("final_distractors_missing")
            if row["final_distractor_1"] == row["original"] or row["final_distractor_2"] == row["original"]:
                reasons.append("final_distractor_equals_original")
            if row["final_distractor_1"] == row["final_distractor_2"]:
                reasons.append("final_distractors_identical")
        events.append(
            _auto_event(
                "distractor",
                target_id,
                "controlled_alternative_accuracy",
                "approved" if not reasons else "rejected",
                reason=";".join(reasons),
            )
        )
    return events


def validate_trials(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    rows = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_target[row["target_id"]].append(row)
    events: list[dict[str, str]] = []
    for target_id, target_rows in by_target.items():
        baseline = target_rows[0] if target_rows else None
        target_reasons: list[str] = []
        if {row["condition"] for row in target_rows} != set(CONDITIONS) or len(target_rows) != 3:
            target_reasons.append("target_does_not_have_exactly_three_conditions")
        if baseline:
            option_signature = tuple(baseline[key] for key in ("option_a", "option_b", "option_c", "correct_option", "distractor_1_option", "distractor_2_option"))
            for row in target_rows:
                if tuple(row[key] for key in ("option_a", "option_b", "option_c", "correct_option", "distractor_1_option", "distractor_2_option")) != option_signature:
                    target_reasons.append("option_order_differs_across_conditions")
                letters = {row["correct_option"], row["distractor_1_option"], row["distractor_2_option"]}
                if letters != {"A", "B", "C"}:
                    target_reasons.append("invalid_option_letter_assignment")
                if row["correct_answer_type"] != "original":
                    target_reasons.append("correct_answer_type_not_original")
                if row["condition"] == "TO" and (row["context_id"] or row["before_clip_path"] or row["after_clip_path"]):
                    target_reasons.append("to_contains_context")
                if row["condition"] != "TO" and (not row["context_id"] or not row["before_clip_path"] or not row["after_clip_path"]):
                    target_reasons.append("context_condition_missing_context_paths")
        status = "approved" if not target_reasons else "rejected"
        reason = ";".join(sorted(set(target_reasons)))
        for row in target_rows:
            events.append(_auto_event("trial", row["trial_id"], "trial_completeness_and_option_consistency", status, reason=reason))
    if not rows:
        events.append(_auto_event("trial", "trials.csv", "trial_completeness_and_option_consistency", "rejected", reason="empty_trials_manifest"))
    return events


def validate_frames(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    root = _metadata_root(config)
    trials = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
    frame_rows = read_csv_rows(root / "frame_sampling.csv", FRAME_FIELDS)
    by_trial_segment: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in frame_rows:
        by_trial_segment[(row["trial_id"], row["segment"])].append(row)
    trial_map = {row["trial_id"]: row for row in trials}
    frames_cfg = config.get("frames", {}) if isinstance(config.get("frames", {}), Mapping) else {}
    target_budget = int(frames_cfg.get("target_frames", 16))
    before_budget = int(frames_cfg.get("before_frames", 8))
    after_budget = int(frames_cfg.get("after_frames", 8))
    events: list[dict[str, str]] = []

    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for trial in trials:
        by_target[trial["target_id"]].append(trial)
    for target_id, target_trials in by_target.items():
        reasons: list[str] = []
        target_signatures: list[tuple[tuple[str, str, str], ...]] = []
        for trial in target_trials:
            target_rows = sorted(by_trial_segment[(trial["trial_id"], "target")], key=lambda row: int(row["frame_order"]))
            if len(target_rows) != target_budget:
                reasons.append(f"{trial['condition']}_target_frame_count")
            target_signatures.append(
                tuple((row["frame_index"], row["timestamp_sec"], row["source_clip_path"]) for row in target_rows)
            )
            if trial["condition"] == "TO":
                if by_trial_segment[(trial["trial_id"], "before")] or by_trial_segment[(trial["trial_id"], "after")]:
                    reasons.append("to_has_context_frames")
            else:
                if len(by_trial_segment[(trial["trial_id"], "before")]) != before_budget:
                    reasons.append(f"{trial['condition']}_before_frame_count")
                if len(by_trial_segment[(trial["trial_id"], "after")]) != after_budget:
                    reasons.append(f"{trial['condition']}_after_frame_count")
        if target_signatures and len(set(target_signatures)) != 1:
            reasons.append("target_frames_not_identical_across_conditions")
        events.append(
            _auto_event(
                "target",
                target_id,
                "canonical_frame_equality_and_budgets",
                "approved" if not reasons else "rejected",
                reason=";".join(sorted(set(reasons))),
            )
        )
    if not frame_rows:
        events.append(_auto_event("trial", "frame_sampling.csv", "canonical_frame_equality_and_budgets", "rejected", reason="empty_frame_sampling_manifest"))
    return events


def validate_all(
    *,
    config_path: str | Path = "configs/tce.yaml",
    dry_run: bool = False,
    verbose: bool = False,
) -> ValidationResult:
    config = load_config(config_path)
    root = _metadata_root(config)
    events: list[dict[str, str]] = []
    for validator in (
        validate_sources,
        validate_targets,
        validate_contexts,
        validate_distractors,
        validate_trials,
        validate_frames,
    ):
        batch = validator(config=config)
        events.extend(batch)
        if verbose:
            print(f"  {validator.__name__}: {len(batch):,} checks")
    _merge_events(root / "validation.csv", events, dry_run=dry_run)
    rejected = sum(event["status"] == "rejected" for event in events)
    warnings = sum(event["status"] == "warning" for event in events)
    approved = sum(event["status"] in {"approved", "edited"} for event in events)
    return ValidationResult(
        passed=rejected == 0,
        event_count=len(events),
        approved=approved,
        rejected=rejected,
        warnings=warnings,
        output_path=str(root / "validation.csv"),
        events=tuple(events),
    )


__all__ = [
    "VALIDATION_FIELDS",
    "ValidationResult",
    "HumanReviewState",
    "record_validation_event",
    "human_review_state",
    "validate_sources",
    "validate_targets",
    "validate_contexts",
    "validate_distractors",
    "validate_trials",
    "validate_frames",
    "validate_all",
]
