"""Human-approved target validation and deterministic ablation selection."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from .common import TCEError, format_float, load_config, metadata_root, parse_bool, project_seed, read_csv_rows, write_csv_atomic
from .sources import source_index

TARGET_FIELDS = (
    "target_id", "source_id", "crime_category", "annotation_index", "start_sec", "end_sec",
    "duration_sec", "annotation", "human_validated",
)
ABLATION_FIELDS = ("target_id", "source_id", "crime_category", "category_rank", "category_allocation", "seed")


def load_targets(config: Mapping[str, Any]) -> list[dict[str, str]]:
    rows = read_csv_rows(metadata_root(config) / "targets.csv", TARGET_FIELDS)
    ids = [row["target_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise TCEError("targets.csv contains duplicate target_id values")
    expected = int(config.get("data", {}).get("expected_target_count", 469))
    if len(rows) != expected:
        raise TCEError(f"Expected {expected} approved targets, found {len(rows)}")
    sources = source_index(config)
    seen_sources: set[str] = set()
    tcfg = config.get("target", {})
    min_d = float(tcfg.get("min_duration_sec", 1.5)); max_d = float(tcfg.get("max_duration_sec", 4.0))
    before = float(tcfg.get("required_before_sec", 3.0)); after = float(tcfg.get("required_after_sec", 3.0))
    for row in rows:
        tid = row["target_id"]; sid = row["source_id"]
        if sid not in sources:
            raise TCEError(f"Target {tid} refers to unknown source {sid}")
        if sid in seen_sources:
            raise TCEError(f"More than one retained target uses source {sid}")
        seen_sources.add(sid)
        if not parse_bool(row["human_validated"]):
            raise TCEError(f"Target {tid} is not human validated")
        start = float(row["start_sec"]); end = float(row["end_sec"]); duration = end - start
        if abs(duration - float(row["duration_sec"])) > 1e-5:
            raise TCEError(f"Target {tid} has inconsistent duration")
        if duration < min_d - 1e-9 or duration > max_d + 1e-9:
            raise TCEError(f"Target {tid} duration {duration:.3f}s is out of range")
        source_duration = float(sources[sid]["duration_sec"])
        if start < before - 1e-9 or source_duration - end < after - 1e-6:
            raise TCEError(f"Target {tid} lacks the required bidirectional context")
        if row["crime_category"] != sources[sid]["crime_category"]:
            raise TCEError(f"Target {tid} category does not match source {sid}")
        if not row["annotation"].strip():
            raise TCEError(f"Target {tid} has an empty human annotation")
    category_count = len({row["crime_category"] for row in rows})
    if category_count != 13:
        raise TCEError(f"Expected 13 represented anomalous/crime categories, found {category_count}")
    return sorted(rows, key=lambda r: r["target_id"])


def select_ablation_targets(config: Mapping[str, Any]) -> list[dict[str, str]]:
    targets = load_targets(config)
    cfg = config.get("ablation", {})
    target_count = int(cfg.get("target_count", 235)); seed = int(cfg.get("seed", project_seed(config)))
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in targets:
        by_category[row["crime_category"]].append(row)
    n = len(targets)
    quotas = {cat: len(rows) * target_count / n for cat, rows in by_category.items()}
    allocations = {cat: math.floor(value) for cat, value in quotas.items()}
    remaining = target_count - sum(allocations.values())
    ordered_remainders = sorted(
        by_category,
        key=lambda cat: (-(quotas[cat] - math.floor(quotas[cat])), cat),
    )
    for cat in ordered_remainders[:remaining]:
        allocations[cat] += 1

    rng = random.Random(seed)
    selected: list[dict[str, str]] = []
    for cat in sorted(by_category):
        rows = sorted(by_category[cat], key=lambda r: r["target_id"])
        rng.shuffle(rows)
        for rank, row in enumerate(rows[: allocations[cat]], start=1):
            selected.append({
                "target_id": row["target_id"],
                "source_id": row["source_id"],
                "crime_category": cat,
                "category_rank": str(rank),
                "category_allocation": str(allocations[cat]),
                "seed": str(seed),
            })
    selected.sort(key=lambda r: r["target_id"])
    if len(selected) != target_count:
        raise TCEError(f"Ablation selection produced {len(selected)} targets, expected {target_count}")
    return selected


def write_ablation_targets(config: Mapping[str, Any]) -> Path:
    output = metadata_root(config) / "ablation_targets.csv"
    write_csv_atomic(output, ABLATION_FIELDS, select_ablation_targets(config))
    return output


def load_ablation_targets(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = metadata_root(config) / "ablation_targets.csv"
    rows = read_csv_rows(path, ABLATION_FIELDS)
    expected = int(config.get("ablation", {}).get("target_count", 235))
    if len(rows) != expected:
        raise TCEError(f"Expected {expected} ablation targets, found {len(rows)}")
    expected_rows = select_ablation_targets(config)
    if rows != expected_rows:
        raise TCEError("ablation_targets.csv does not match the deterministic seed-42 stratified selection")
    return rows
