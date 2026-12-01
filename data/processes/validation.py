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
    dataset_version,
    derive_seed,
    load_config,
    parse_bool,
    probe_video,
    project_seed,
    read_csv_rows,
    resolve_repo_path,
    stable_id,
)
from .distractors import DISTRACTOR_FIELDS
from .frames import FRAME_FIELDS
from .targets import TARGET_FIELDS
from .trials import CONDITIONS, PROMPT_VERSION, TRIAL_FIELDS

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
    """Validate the complete model-independent three-condition exam manifest."""

    root = _metadata_root(config)
    rows = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
    targets = {
        row["target_id"]: row
        for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS)
        if parse_bool(row["selected"])
        and row["validation_status"] == "approved"
        and parse_bool(row["crime_event_confirmed"])
    }
    distractors = {
        row["target_id"]: row
        for row in read_csv_rows(root / "distractors.csv", DISTRACTOR_FIELDS)
        if row["human_status"] in {"approved", "edited"}
    }
    contexts = {
        (row["target_id"], row["condition"]): row
        for row in read_csv_rows(root / "contexts.csv", CONTEXT_FIELDS)
        if row["condition"] in {"RTC", "ITC"}
    }

    events: list[dict[str, str]] = []
    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    trial_id_counts = Counter(row["trial_id"] for row in rows)
    for row in rows:
        by_target[row["target_id"]].append(row)

    expected_targets = set(targets)
    observed_targets = set(by_target)
    global_reasons: list[str] = []
    if observed_targets != expected_targets:
        missing = sorted(expected_targets - observed_targets)
        extra = sorted(observed_targets - expected_targets)
        if missing:
            global_reasons.append(f"missing_trial_targets={','.join(missing[:10])}")
        if extra:
            global_reasons.append(f"unknown_trial_targets={','.join(extra[:10])}")
    if len(rows) != 3 * len(expected_targets):
        global_reasons.append(
            f"trial_row_count={len(rows)} expected={3 * len(expected_targets)}"
        )
    duplicate_trial_ids = sorted(tid for tid, count in trial_id_counts.items() if count != 1)
    if duplicate_trial_ids:
        global_reasons.append(
            f"duplicate_trial_ids={','.join(duplicate_trial_ids[:10])}"
        )

    correct_counts = Counter()
    version = dataset_version(config)
    seed = project_seed(config)

    for target_id in sorted(expected_targets | observed_targets):
        target_rows = by_target.get(target_id, [])
        target = targets.get(target_id)
        distractor = distractors.get(target_id)
        reasons: list[str] = []

        if target is None:
            reasons.append("trial_target_not_retained")
        if distractor is None:
            reasons.append("approved_distractor_record_missing")
        conditions = [row["condition"] for row in target_rows]
        if len(target_rows) != 3 or set(conditions) != set(CONDITIONS):
            reasons.append("target_does_not_have_exactly_three_conditions")
        if any(conditions.count(condition) != 1 for condition in CONDITIONS):
            reasons.append("duplicate_or_missing_trial_condition")

        baseline_signature: tuple[str, ...] | None = None
        for row in target_rows:
            condition = row["condition"]
            if condition not in CONDITIONS:
                reasons.append("invalid_trial_condition")
                continue

            expected_id = stable_id("trl", target_id, condition, version)
            if row["trial_id"] != expected_id:
                reasons.append("unstable_or_wrong_trial_id")
            if trial_id_counts[row["trial_id"]] != 1:
                reasons.append("duplicate_trial_id")
            if row["dataset_version"] != version:
                reasons.append("dataset_version_mismatch")
            if row["prompt_version"] != PROMPT_VERSION:
                reasons.append("prompt_version_mismatch")
            if row["correct_answer_type"] != "original":
                reasons.append("correct_answer_type_not_original")
            if row["frozen"].strip().lower() not in {"true", "false"}:
                reasons.append("invalid_frozen_boolean")

            expected_option_seed = str(derive_seed(seed, target_id, "options"))
            if row["option_seed"] != expected_option_seed:
                reasons.append("option_seed_mismatch")

            option_signature = tuple(
                row[key]
                for key in (
                    "option_a",
                    "option_b",
                    "option_c",
                    "correct_option",
                    "distractor_1_option",
                    "distractor_2_option",
                    "option_seed",
                )
            )
            if baseline_signature is None:
                baseline_signature = option_signature
            elif option_signature != baseline_signature:
                reasons.append("option_order_differs_across_conditions")

            letters = {
                row["correct_option"],
                row["distractor_1_option"],
                row["distractor_2_option"],
            }
            if letters != {"A", "B", "C"}:
                reasons.append("invalid_option_letter_assignment")
            else:
                correct_counts[row["correct_option"]] += 1

            options = {
                "A": row["option_a"],
                "B": row["option_b"],
                "C": row["option_c"],
            }
            if target is not None:
                if row["target_clip_path"] != target["target_clip_path"]:
                    reasons.append("target_clip_path_mismatch")
                if options.get(row["correct_option"]) != target["annotation"]:
                    reasons.append("correct_option_does_not_point_to_original")
            if distractor is not None:
                if options.get(row["distractor_1_option"]) != distractor["final_distractor_1"]:
                    reasons.append("distractor_1_option_text_mismatch")
                if options.get(row["distractor_2_option"]) != distractor["final_distractor_2"]:
                    reasons.append("distractor_2_option_text_mismatch")
                expected_texts = {
                    distractor["original"],
                    distractor["final_distractor_1"],
                    distractor["final_distractor_2"],
                }
                if set(options.values()) != expected_texts or len(set(options.values())) != 3:
                    reasons.append("trial_options_do_not_match_final_answer_set")

            if condition == "TO":
                if row["context_id"] or row["before_clip_path"] or row["after_clip_path"]:
                    reasons.append("to_contains_context")
            else:
                context = contexts.get((target_id, condition))
                if context is None:
                    reasons.append(f"{condition.lower()}_context_missing")
                else:
                    if row["context_id"] != context["context_id"]:
                        reasons.append("context_id_mismatch")
                    if row["before_clip_path"] != context["before_clip_path"]:
                        reasons.append("before_clip_path_mismatch")
                    if row["after_clip_path"] != context["after_clip_path"]:
                        reasons.append("after_clip_path_mismatch")

        status = "approved" if not reasons else "rejected"
        reason = ";".join(sorted(set(reasons)))
        entity_id = target_id if target_id else "<empty-target-id>"
        events.append(
            _auto_event(
                "target",
                entity_id,
                "trial_completeness_and_option_consistency",
                status,
                reason=reason,
            )
        )

    # The deterministic round-robin assignment must differ by no more than one
    # target per answer letter. Count one condition per target, not all three.
    per_target_correct = Counter()
    for target_id, target_rows in by_target.items():
        if target_rows:
            letters = {row["correct_option"] for row in target_rows}
            if len(letters) == 1:
                per_target_correct[next(iter(letters))] += 1
    counts = [per_target_correct.get(letter, 0) for letter in ("A", "B", "C")]
    if expected_targets and (sum(counts) != len(expected_targets) or max(counts) - min(counts) > 1):
        global_reasons.append(
            f"unbalanced_correct_positions=A:{counts[0]},B:{counts[1]},C:{counts[2]}"
        )

    events.append(
        _auto_event(
            "trial",
            "trials.csv",
            "trial_manifest_coverage_and_answer_balance",
            "approved" if not global_reasons else "rejected",
            reason=";".join(global_reasons),
            notes=(
                f"targets={len(expected_targets)}; trials={len(rows)}; "
                f"correct_positions=A:{counts[0]},B:{counts[1]},C:{counts[2]}"
            ),
        )
    )
    if not rows:
        events.append(
            _auto_event(
                "trial",
                "trials.csv",
                "trial_completeness_and_option_consistency",
                "rejected",
                reason="empty_trials_manifest",
            )
        )
    return events


def validate_frames(*, config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Validate canonical frame budgets, provenance and paired target identity."""

    root = _metadata_root(config)
    trials = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
    frame_rows = read_csv_rows(root / "frame_sampling.csv", FRAME_FIELDS)
    trial_map = {row["trial_id"]: row for row in trials}
    by_trial_segment: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    composite_counts = Counter()
    for row in frame_rows:
        by_trial_segment[(row["trial_id"], row["segment"])].append(row)
        composite_counts[(row["trial_id"], row["segment"], row["frame_order"])] += 1

    frames_cfg = config.get("frames", {}) if isinstance(config.get("frames", {}), Mapping) else {}
    method = str(frames_cfg.get("sampling_method", "uniform_centers"))
    target_budget = int(frames_cfg.get("target_frames", 16))
    before_budget = int(frames_cfg.get("before_frames", 8))
    after_budget = int(frames_cfg.get("after_frames", 8))
    events: list[dict[str, str]] = []

    global_reasons: list[str] = []
    unknown_trial_ids = sorted({row["trial_id"] for row in frame_rows} - set(trial_map))
    if unknown_trial_ids:
        global_reasons.append(f"unknown_trial_ids={','.join(unknown_trial_ids[:10])}")
    duplicate_keys = [key for key, count in composite_counts.items() if count != 1]
    if duplicate_keys:
        global_reasons.append(f"duplicate_frame_keys={len(duplicate_keys)}")

    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for trial in trials:
        by_target[trial["target_id"]].append(trial)

    expected_rows = 0
    for trial in trials:
        expected_rows += target_budget
        if trial["condition"] != "TO":
            expected_rows += before_budget + after_budget
    if len(frame_rows) != expected_rows:
        global_reasons.append(f"frame_row_count={len(frame_rows)} expected={expected_rows}")

    for target_id, target_trials in sorted(by_target.items()):
        reasons: list[str] = []
        target_signatures: list[tuple[tuple[str, str, str, str], ...]] = []
        if len(target_trials) != 3 or {row["condition"] for row in target_trials} != set(CONDITIONS):
            reasons.append("target_trial_conditions_incomplete")

        for trial in target_trials:
            trial_id = trial["trial_id"]
            condition = trial["condition"]
            expected_segments = {"target"} if condition == "TO" else {"before", "target", "after"}
            observed_segments = {
                segment
                for (tid, segment), rows_for_segment in by_trial_segment.items()
                if tid == trial_id and rows_for_segment
            }
            if observed_segments != expected_segments:
                reasons.append(f"{condition}_segment_set_mismatch")

            for segment, budget, expected_path in (
                ("target", target_budget, trial["target_clip_path"]),
                ("before", before_budget, trial["before_clip_path"]),
                ("after", after_budget, trial["after_clip_path"]),
            ):
                segment_rows = sorted(
                    by_trial_segment[(trial_id, segment)],
                    key=lambda row: int(row["frame_order"]),
                )
                if segment not in expected_segments:
                    if segment_rows:
                        reasons.append(f"{condition}_{segment}_unexpected")
                    continue
                if len(segment_rows) != budget:
                    reasons.append(f"{condition}_{segment}_frame_count")
                    continue
                orders = [int(row["frame_order"]) for row in segment_rows]
                if orders != list(range(budget)):
                    reasons.append(f"{condition}_{segment}_frame_order")

                index_counts = Counter(row["frame_index"] for row in segment_rows)
                for row in segment_rows:
                    if row["segment"] != segment:
                        reasons.append("segment_label_mismatch")
                    if row["source_clip_path"] != expected_path:
                        reasons.append(f"{condition}_{segment}_source_clip_mismatch")
                    if row["sampling_method"] != method:
                        reasons.append("sampling_method_mismatch")
                    if row["requested_frames"] != str(budget):
                        reasons.append("requested_frames_mismatch")
                    try:
                        frame_index = int(row["frame_index"])
                        timestamp = float(row["timestamp_sec"])
                    except ValueError:
                        reasons.append("invalid_frame_index_or_timestamp")
                    else:
                        if frame_index < 0 or timestamp < 0:
                            reasons.append("negative_frame_index_or_timestamp")
                    expected_repeated = index_counts[row["frame_index"]] > 1
                    if parse_bool(row["repeated"]) != expected_repeated:
                        reasons.append("repeated_flag_mismatch")

                if segment == "target":
                    target_signatures.append(
                        tuple(
                            (
                                row["frame_index"],
                                row["timestamp_sec"],
                                row["source_timestamp_sec"],
                                row["source_clip_path"],
                            )
                            for row in segment_rows
                        )
                    )

        if target_signatures and len(target_signatures) == 3 and len(set(target_signatures)) != 1:
            reasons.append("target_frames_not_identical_across_conditions")
        elif len(target_signatures) != 3:
            reasons.append("target_frame_signature_count")

        events.append(
            _auto_event(
                "target",
                target_id,
                "canonical_frame_equality_and_budgets",
                "approved" if not reasons else "rejected",
                reason=";".join(sorted(set(reasons))),
            )
        )

    events.append(
        _auto_event(
            "trial",
            "frame_sampling.csv",
            "frame_manifest_coverage",
            "approved" if not global_reasons and frame_rows else "rejected",
            reason=";".join(global_reasons) if frame_rows else "empty_frame_sampling_manifest",
            notes=f"rows={len(frame_rows)}; expected={expected_rows}",
        )
    )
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
