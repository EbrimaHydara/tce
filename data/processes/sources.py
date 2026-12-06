"""Prepared UCA/UCF-Crime source inventory helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import TCEError, load_config, metadata_root, read_csv_rows, resolve_repo_path

SOURCE_FIELDS = (
    "source_id", "uca_video_id", "uca_split", "crime_category", "video_path", "annotation_path",
    "duration_sec", "fps", "width", "height", "annotation_count",
)


def load_sources(config: Mapping[str, Any]) -> list[dict[str, str]]:
    rows = read_csv_rows(metadata_root(config) / "sources.csv", SOURCE_FIELDS)
    ids = [row["source_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise TCEError("sources.csv contains duplicate source_id values")
    expected = int(config.get("data", {}).get("expected_source_count", 944))
    if len(rows) != expected:
        raise TCEError(f"Expected {expected} prepared sources, found {len(rows)}")
    for row in rows:
        if float(row["duration_sec"]) <= 0 or float(row["fps"]) <= 0:
            raise TCEError(f"Invalid duration/fps for source {row['source_id']}")
    return rows


def source_index(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    return {row["source_id"]: row for row in load_sources(config)}


def video_path_for_source(source: Mapping[str, str]) -> Path:
    return resolve_repo_path(source["video_path"])
