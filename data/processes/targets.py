"""Target-event candidate enumeration, deterministic selection, review, and clips."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    dataset_version,
    extract_clip,
    format_float,
    load_annotations,
    load_config,
    parse_bool,
    read_csv_rows,
    repo_relative,
    resolve_repo_path,
    serialize_bool,
    stable_id,
)

TARGET_FIELDS = (
    "target_id",
    "source_id",
    "annotation_index",
    "start_sec",
    "end_sec",
    "duration_sec",
    "annotation",
    "target_clip_path",
    "selection_rule",
    "selected",
    "selection_seed",
    "crime_event_confirmed",
    "validation_status",
    "exclusion_reason",
)
SELECTION_RULE = "earliest_eligible_annotation_v1"
VALIDATION_STATUSES = {"pending", "approved", "rejected"}


@dataclass(frozen=True, slots=True)
class TargetBuildResult:
    candidate_rows: int
    selected_rows: int
    approved_selected_rows: int
    changed: bool
    clips_extracted: int
    output_path: str


def _paths(config: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    clips_root = configured_path(config, "clips_root", "data/clips")
    dataset_root = configured_path(config, "dataset_root", "data/dataset/uca")
    return metadata_root, clips_root, dataset_root


def _eligible_sources(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    metadata_root, _, _ = _paths(config)
    rows = read_csv_rows(metadata_root / "sources.csv")
    if not rows:
        raise DatasetError("sources.csv is empty; run the dataset/source stage first")
    return {row["uca_video_id"]: row for row in rows if parse_bool(row.get("eligible"))}


def _existing_target_map(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv_rows(path, TARGET_FIELDS)
    return {row["target_id"]: row for row in rows}


def find_candidates(*, config_path: str | Path = "configs/tce.yaml") -> list[dict[str, str]]:
    """Enumerate every UCA event from eligible anomalous sources with rule outcomes.

    All events are retained in ``targets.csv`` for auditability.  Events that
    fail duration/context-margin rules receive an exclusion reason and can
    never be selected unless the scientific configuration changes.
    """

    config = load_config(config_path)
    metadata_root, _, dataset_root = _paths(config)
    sources = _eligible_sources(config)
    events = load_annotations(dataset_root, anomalous_only=True, strict=True)

    target_cfg = config.get("target", {}) if isinstance(config.get("target", {}), Mapping) else {}
    context_cfg = config.get("context", {}) if isinstance(config.get("context", {}), Mapping) else {}
    min_duration = float(target_cfg.get("min_duration_sec", 1.5))
    max_duration = float(target_cfg.get("max_duration_sec", 4.0))
    require_before = bool(target_cfg.get("require_context_before", True))
    require_after = bool(target_cfg.get("require_context_after", True))
    before_sec = float(context_cfg.get("before_sec", 3.0))
    after_sec = float(context_cfg.get("after_sec", 3.0))

    rows: list[dict[str, str]] = []
    for event in events:
        source = sources.get(event.video_id)
        if source is None:
            continue
        source_duration = float(source["duration_sec"])
        reasons: list[str] = []
        if event.duration_sec < min_duration:
            reasons.append("duration_below_min")
        if event.duration_sec > max_duration:
            reasons.append("duration_above_max")
        if require_before and event.start_sec + 1e-9 < before_sec:
            reasons.append("insufficient_before_context")
        if event.end_sec > source_duration + 1e-6:
            reasons.append("annotation_exceeds_video_duration")
        elif require_after and event.end_sec + after_sec > source_duration + 1e-6:
            reasons.append("insufficient_after_context")

        target_id = stable_id(
            "tgt",
            source["source_id"],
            event.annotation_index,
            format_float(event.start_sec),
            format_float(event.end_sec),
        )
        rows.append(
            {
                "target_id": target_id,
                "source_id": source["source_id"],
                "annotation_index": str(event.annotation_index),
                "start_sec": format_float(event.start_sec),
                "end_sec": format_float(event.end_sec),
                "duration_sec": format_float(event.duration_sec),
                "annotation": event.annotation,
                "target_clip_path": "",
                "selection_rule": SELECTION_RULE,
                "selected": "false",
                "selection_seed": "",
                "crime_event_confirmed": "",
                "validation_status": "pending",
                "exclusion_reason": ";".join(reasons),
            }
        )

    rows.sort(
        key=lambda row: (
            row["source_id"],
            float(row["start_sec"]),
            int(row["annotation_index"]),
            row["target_id"],
        )
    )
    return rows


def select_targets(
    candidates: list[dict[str, str]],
    *,
    existing: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Select at most one target per source while preserving human decisions."""

    existing = existing or {}
    by_source: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        previous = existing.get(row["target_id"])
        if previous:
            # Human fields are authoritative across deterministic reruns.
            status = previous.get("validation_status", "pending")
            if status in VALIDATION_STATUSES:
                row["validation_status"] = status
            row["crime_event_confirmed"] = previous.get("crime_event_confirmed", "")
        by_source.setdefault(row["source_id"], []).append(row)

    for source_id, rows in by_source.items():
        valid = [row for row in rows if not row["exclusion_reason"]]
        approved_existing = [
            row
            for row in valid
            if existing.get(row["target_id"], {}).get("validation_status") == "approved"
            and parse_bool(existing.get(row["target_id"], {}).get("crime_event_confirmed"))
        ]
        if len(approved_existing) > 1:
            raise DatasetError(f"Multiple human-approved targets exist for source {source_id}")
        if approved_existing:
            chosen = approved_existing[0]
        else:
            non_rejected = [
                row
                for row in valid
                if existing.get(row["target_id"], {}).get("validation_status") != "rejected"
            ]
            chosen = non_rejected[0] if non_rejected else None

        for row in rows:
            row["selected"] = serialize_bool(chosen is not None and row["target_id"] == chosen["target_id"])
            if chosen is not None and row["target_id"] == chosen["target_id"]:
                row["exclusion_reason"] = ""
            elif not row["exclusion_reason"]:
                previous = existing.get(row["target_id"], {})
                if previous.get("validation_status") == "rejected":
                    reason = previous.get("exclusion_reason", "human_rejected")
                    row["exclusion_reason"] = reason or "human_rejected"
                else:
                    row["exclusion_reason"] = "not_selected_by_earliest_rule"
    return candidates


def extract_targets(
    rows: list[dict[str, str]],
    *,
    config: Mapping[str, Any],
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> int:
    metadata_root, clips_root, _ = _paths(config)
    sources = {row["source_id"]: row for row in read_csv_rows(metadata_root / "sources.csv")}
    extracted = 0
    for row in rows:
        if not parse_bool(row["selected"]):
            row["target_clip_path"] = ""
            continue
        source = sources.get(row["source_id"])
        if source is None:
            raise DatasetError(f"Target references missing source {row['source_id']}")
        output = clips_root / "target" / f"{row['target_id']}.mp4"
        existed = output.is_file()
        clip_path, _duration = extract_clip(
            source["video_path"],
            float(row["start_sec"]),
            float(row["end_sec"]),
            output,
            force=force,
            dry_run=dry_run,
        )
        row["target_clip_path"] = clip_path
        if not existed or force:
            extracted += 1
            if verbose:
                print(f"  target clip: {row['target_id']} -> {clip_path}")
    return extracted


def build_targets(
    *,
    config_path: str | Path = "configs/tce.yaml",
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> TargetBuildResult:
    config = load_config(config_path)
    metadata_root, _, _ = _paths(config)
    output = metadata_root / "targets.csv"
    existing = _existing_target_map(output)
    rows = select_targets(find_candidates(config_path=config_path), existing=existing)
    clips_extracted = extract_targets(rows, config=config, force=force, dry_run=dry_run, verbose=verbose)
    changed = atomic_write_csv(output, TARGET_FIELDS, rows, dry_run=dry_run, force=force)
    selected = [row for row in rows if parse_bool(row["selected"])]
    approved = [
        row
        for row in selected
        if row["validation_status"] == "approved" and parse_bool(row["crime_event_confirmed"])
    ]
    return TargetBuildResult(
        candidate_rows=len(rows),
        selected_rows=len(selected),
        approved_selected_rows=len(approved),
        changed=changed,
        clips_extracted=clips_extracted,
        output_path=str(output),
    )


def apply_target_review(
    target_id: str,
    *,
    approved: bool,
    crime_event_confirmed: bool,
    reason: str = "",
    notes: str = "",
    config_path: str | Path = "configs/tce.yaml",
) -> None:
    """Persist one human target decision and append a validation audit event."""

    config = load_config(config_path)
    metadata_root, _, _ = _paths(config)
    path = metadata_root / "targets.csv"
    rows = read_csv_rows(path, TARGET_FIELDS)
    found = False
    for row in rows:
        if row["target_id"] != target_id:
            continue
        found = True
        row["validation_status"] = "approved" if approved else "rejected"
        row["crime_event_confirmed"] = serialize_bool(crime_event_confirmed)
        if approved and not crime_event_confirmed:
            raise DatasetError("An approved target must have crime_event_confirmed=true")
        if approved:
            row["exclusion_reason"] = ""
        else:
            row["selected"] = "false"
            row["exclusion_reason"] = "human_rejected" + (f":{reason}" if reason else "")
        break
    if not found:
        raise DatasetError(f"Unknown target_id: {target_id}")
    atomic_write_csv(path, TARGET_FIELDS, rows, force=True)

    # Delayed import avoids a module cycle during normal stage construction.
    from .validation import record_validation_event

    record_validation_event(
        entity_type="target",
        entity_id=target_id,
        validation_type="crime_event_visibility_and_annotation_match",
        validator="human",
        status="approved" if approved else "rejected",
        reason=reason,
        corrected_value=serialize_bool(crime_event_confirmed),
        notes=notes,
        config_path=config_path,
    )


def selected_targets(*, config_path: str | Path = "configs/tce.yaml", approved_only: bool = False) -> list[dict[str, str]]:
    config = load_config(config_path)
    metadata_root, _, _ = _paths(config)
    rows = read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)
    selected = [row for row in rows if parse_bool(row["selected"])]
    if approved_only:
        selected = [
            row
            for row in selected
            if row["validation_status"] == "approved" and parse_bool(row["crime_event_confirmed"])
        ]
    return selected


__all__ = [
    "TARGET_FIELDS",
    "SELECTION_RULE",
    "find_candidates",
    "select_targets",
    "extract_targets",
    "build_targets",
    "apply_target_review",
    "selected_targets",
]
