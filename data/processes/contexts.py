"""Relevant and irrelevant temporal-context construction for TCE."""

from __future__ import annotations

import hashlib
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
    load_config,
    parse_bool,
    project_seed,
    read_csv_rows,
    serialize_bool,
    stable_id,
)
from .targets import TARGET_FIELDS, selected_targets

CONTEXT_FIELDS = (
    "context_id",
    "target_id",
    "condition",
    "donor_target_id",
    "donor_source_id",
    "before_start_sec",
    "before_end_sec",
    "after_start_sec",
    "after_end_sec",
    "before_clip_path",
    "after_clip_path",
    "before_duration_sec",
    "after_duration_sec",
    "assignment_method",
    "assignment_seed",
    "validated",
)


@dataclass(frozen=True, slots=True)
class ContextBuildResult:
    row_count: int
    rtc_count: int
    itc_count: int
    validated_count: int
    changed: bool
    output_path: str


def _paths(config: Mapping[str, Any]) -> tuple[Path, Path]:
    return (
        configured_path(config, "metadata_root", "data/metadata"),
        configured_path(config, "clips_root", "data/clips"),
    )


def _seeded_order(targets: list[dict[str, str]], seed: int) -> list[dict[str, str]]:
    """Stable seeded permutation independent of Python's PRNG implementation."""

    return sorted(
        targets,
        key=lambda row: hashlib.sha256(f"{seed}:{row['target_id']}".encode("utf-8")).hexdigest(),
    )


def _context_windows(target: Mapping[str, str], before_sec: float, after_sec: float) -> tuple[float, float, float, float]:
    start = float(target["start_sec"])
    end = float(target["end_sec"])
    return start - before_sec, start, end, end + after_sec


def _extract_pair(
    *,
    source_path: str,
    before_start: float,
    before_end: float,
    after_start: float,
    after_end: float,
    before_output: Path,
    after_output: Path,
    force: bool,
    dry_run: bool,
) -> tuple[str, str, float, float]:
    before_path, before_duration = extract_clip(
        source_path, before_start, before_end, before_output, force=force, dry_run=dry_run
    )
    after_path, after_duration = extract_clip(
        source_path, after_start, after_end, after_output, force=force, dry_run=dry_run
    )
    return before_path, after_path, before_duration, after_duration


def build_contexts(
    *,
    config_path: str | Path = "configs/tce.yaml",
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> ContextBuildResult:
    config = load_config(config_path)
    metadata_root, clips_root = _paths(config)
    sources = {row["source_id"]: row for row in read_csv_rows(metadata_root / "sources.csv")}
    targets = selected_targets(config_path=config_path, approved_only=False)
    if len(targets) < 2:
        raise DatasetError("At least two selected targets are required to build ITC donor assignments")

    context_cfg = config.get("context", {}) if isinstance(config.get("context", {}), Mapping) else {}
    before_sec = float(context_cfg.get("before_sec", 3.0))
    after_sec = float(context_cfg.get("after_sec", 3.0))
    method = str(context_cfg.get("itc_method", "seeded_cyclic_shift"))
    if method != "seeded_cyclic_shift":
        raise DatasetError(f"Unsupported ITC assignment method: {method}")
    seed = project_seed(config)
    version = dataset_version(config)

    ordered = _seeded_order(targets, seed)
    donor_for: dict[str, dict[str, str]] = {}
    for index, target in enumerate(ordered):
        donor = ordered[(index + 1) % len(ordered)]
        if donor["source_id"] == target["source_id"]:
            raise DatasetError(f"ITC donor collision for {target['target_id']}")
        donor_for[target["target_id"]] = donor

    rows: list[dict[str, str]] = []
    for target in sorted(targets, key=lambda row: row["target_id"]):
        source = sources.get(target["source_id"])
        if source is None:
            raise DatasetError(f"Missing source for target {target['target_id']}")

        # RTC: true temporal neighborhood from the same source/target.
        b0, b1, a0, a1 = _context_windows(target, before_sec, after_sec)
        rtc_before = clips_root / "rtc" / "before" / f"{target['target_id']}.mp4"
        rtc_after = clips_root / "rtc" / "after" / f"{target['target_id']}.mp4"
        before_path, after_path, before_duration, after_duration = _extract_pair(
            source_path=source["video_path"],
            before_start=b0,
            before_end=b1,
            after_start=a0,
            after_end=a1,
            before_output=rtc_before,
            after_output=rtc_after,
            force=force,
            dry_run=dry_run,
        )
        rtc_valid = abs(before_duration - before_sec) <= 0.20 and abs(after_duration - after_sec) <= 0.20
        rows.append(
            {
                "context_id": stable_id("ctx", target["target_id"], "RTC", version),
                "target_id": target["target_id"],
                "condition": "RTC",
                "donor_target_id": target["target_id"],
                "donor_source_id": target["source_id"],
                "before_start_sec": format_float(b0),
                "before_end_sec": format_float(b1),
                "after_start_sec": format_float(a0),
                "after_end_sec": format_float(a1),
                "before_clip_path": before_path,
                "after_clip_path": after_path,
                "before_duration_sec": format_float(before_duration),
                "after_duration_sec": format_float(after_duration),
                "assignment_method": "self",
                "assignment_seed": "",
                "validated": serialize_bool(rtc_valid),
            }
        )

        # ITC: donor target's true surroundings imported around the fixed target A.
        donor = donor_for[target["target_id"]]
        donor_source = sources.get(donor["source_id"])
        if donor_source is None:
            raise DatasetError(f"Missing ITC donor source {donor['source_id']}")
        db0, db1, da0, da1 = _context_windows(donor, before_sec, after_sec)
        itc_before = clips_root / "itc" / "before" / f"{target['target_id']}__{donor['target_id']}.mp4"
        itc_after = clips_root / "itc" / "after" / f"{target['target_id']}__{donor['target_id']}.mp4"
        before_path, after_path, before_duration, after_duration = _extract_pair(
            source_path=donor_source["video_path"],
            before_start=db0,
            before_end=db1,
            after_start=da0,
            after_end=da1,
            before_output=itc_before,
            after_output=itc_after,
            force=force,
            dry_run=dry_run,
        )
        itc_valid = (
            donor["source_id"] != target["source_id"]
            and abs(before_duration - before_sec) <= 0.20
            and abs(after_duration - after_sec) <= 0.20
        )
        rows.append(
            {
                "context_id": stable_id("ctx", target["target_id"], "ITC", version),
                "target_id": target["target_id"],
                "condition": "ITC",
                "donor_target_id": donor["target_id"],
                "donor_source_id": donor["source_id"],
                "before_start_sec": format_float(db0),
                "before_end_sec": format_float(db1),
                "after_start_sec": format_float(da0),
                "after_end_sec": format_float(da1),
                "before_clip_path": before_path,
                "after_clip_path": after_path,
                "before_duration_sec": format_float(before_duration),
                "after_duration_sec": format_float(after_duration),
                "assignment_method": "seeded_cyclic_shift",
                "assignment_seed": str(seed),
                "validated": serialize_bool(itc_valid),
            }
        )
        if verbose:
            print(f"  contexts: {target['target_id']} RTC + ITC donor {donor['target_id']}")

    rows.sort(key=lambda row: (row["target_id"], row["condition"]))
    changed = atomic_write_csv(metadata_root / "contexts.csv", CONTEXT_FIELDS, rows, dry_run=dry_run, force=force)
    return ContextBuildResult(
        row_count=len(rows),
        rtc_count=sum(row["condition"] == "RTC" for row in rows),
        itc_count=sum(row["condition"] == "ITC" for row in rows),
        validated_count=sum(parse_bool(row["validated"]) for row in rows),
        changed=changed,
        output_path=str(metadata_root / "contexts.csv"),
    )


def build_rtc(**kwargs: Any) -> ContextBuildResult:
    """Compatibility entry point: the canonical builder creates both conditions."""
    return build_contexts(**kwargs)


def assign_itc(*, config_path: str | Path = "configs/tce.yaml") -> dict[str, str]:
    config = load_config(config_path)
    targets = selected_targets(config_path=config_path, approved_only=False)
    seed = project_seed(config)
    ordered = _seeded_order(targets, seed)
    if len(ordered) < 2:
        raise DatasetError("At least two targets are required for ITC")
    return {
        target["target_id"]: ordered[(index + 1) % len(ordered)]["target_id"]
        for index, target in enumerate(ordered)
    }


def build_itc(**kwargs: Any) -> ContextBuildResult:
    return build_contexts(**kwargs)


__all__ = ["CONTEXT_FIELDS", "build_contexts", "build_rtc", "assign_itc", "build_itc"]
