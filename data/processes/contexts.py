"""Cumulative continuous same-video context construction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import CONDITIONS, CONTEXT_SECONDS, TCEError, format_float, metadata_root, stable_id, write_csv_atomic
from .sources import source_index
from .targets import load_targets

CONTEXT_FIELDS = (
    "context_id", "target_id", "source_id", "condition", "context_seconds", "visible_start_sec",
    "visible_end_sec", "target_start_in_input_sec", "target_end_in_input_sec",
)


def construct_contexts(config: Mapping[str, Any]) -> list[dict[str, str]]:
    targets = load_targets(config); sources = source_index(config)
    configured = config.get("experiment", {}).get("context_seconds", CONTEXT_SECONDS)
    rows: list[dict[str, str]] = []
    for target in targets:
        start = float(target["start_sec"]); end = float(target["end_sec"]); duration = end - start
        source_duration = float(sources[target["source_id"]]["duration_sec"])
        for condition in CONDITIONS:
            seconds = float(configured.get(condition, CONTEXT_SECONDS[condition]))
            if abs(seconds - CONTEXT_SECONDS[condition]) > 1e-12:
                raise TCEError(f"{condition} must use {CONTEXT_SECONDS[condition]:g}s of context")
            visible_start = start - seconds; visible_end = end + seconds
            if visible_start < -1e-9 or visible_end > source_duration + 1e-6:
                raise TCEError(f"Context {condition} for {target['target_id']} exceeds source boundaries")
            rows.append({
                "context_id": stable_id("ctx", target["target_id"], condition),
                "target_id": target["target_id"], "source_id": target["source_id"], "condition": condition,
                "context_seconds": format_float(seconds),
                "visible_start_sec": format_float(visible_start), "visible_end_sec": format_float(visible_end),
                "target_start_in_input_sec": format_float(seconds),
                "target_end_in_input_sec": format_float(seconds + duration),
            })
    return rows


def build_contexts(config: Mapping[str, Any]) -> Path:
    output = metadata_root(config) / "contexts.csv"
    write_csv_atomic(output, CONTEXT_FIELDS, construct_contexts(config))
    return output
