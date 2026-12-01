"""Relaxed distractor generation, human review, and persistence."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from models.registry import get_generator

from .dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    derive_seed,
    load_config,
    project_seed,
)
from .targets import selected_targets

DISTRACTOR_FIELDS = (
    "target_id",
    "original",
    "distractor_1",
    "distractor_2",
    "generator_model",
    "generator_revision",
    "generation_prompt_version",
    "generation_seed",
    "generated_at",
    "human_status",
    "human_distractor_1",
    "human_distractor_2",
    "final_distractor_1",
    "final_distractor_2",
)
HUMAN_STATUSES = {"pending", "approved", "rejected", "edited"}

LEGACY_INSERTION_OMISSION_FIELDS = (
    "target_id",
    "original",
    "insertion",
    "insertion_change",
    "omission",
    "omission_change",
    "generator_model",
    "generator_revision",
    "generation_prompt_version",
    "generation_seed",
    "generated_at",
    "human_status",
    "human_insertion",
    "human_omission",
    "final_insertion",
    "final_omission",
)

LEGACY_SUBSTITUTION_FIELDS = (
    "target_id",
    "original",
    "substitution_1",
    "substitution_1_original_span",
    "substitution_1_replacement",
    "substitution_2",
    "substitution_2_original_span",
    "substitution_2_replacement",
    "generator_model",
    "generator_revision",
    "generation_prompt_version",
    "generation_seed",
    "generated_at",
    "human_status",
    "human_substitution_1",
    "human_substitution_2",
    "final_substitution_1",
    "final_substitution_2",
)


@dataclass(frozen=True, slots=True)
class DistractorBuildResult:
    target_count: int
    generated_count: int
    preserved_human_count: int
    pending_human_count: int
    changed: bool
    output_path: str


def _metadata_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "metadata_root", "data/metadata")


def _generator_name(config: Mapping[str, Any]) -> str:
    exam = config.get("exam", {}) if isinstance(config.get("exam", {}), Mapping) else {}
    distractors = exam.get("distractors", {}) if isinstance(exam.get("distractors", {}), Mapping) else {}
    return str(distractors.get("generator", "mistral"))


def _read_existing(path: Path) -> list[dict[str, str]]:
    """Read current schema and tolerate only empty pre-generation legacy files."""

    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        rows = [dict(row) for row in reader]

    if fields == DISTRACTOR_FIELDS:
        return rows

    legacy_headers = {
        LEGACY_INSERTION_OMISSION_FIELDS,
        LEGACY_SUBSTITUTION_FIELDS,
    }
    if fields in legacy_headers and not rows:
        return []
    if fields in legacy_headers:
        raise DatasetError(
            "distractors.csv contains rows from an earlier distractor schema. "
            "Archive that file explicitly before rebuilding the relaxed "
            "controlled-alternative benchmark; generated or human-reviewed "
            "material is never migrated silently."
        )
    raise DatasetError(
        f"Unsupported distractors.csv header in {path}: {fields}"
    )


def generate_distractors(
    *,
    config_path: str | Path = "configs/tce.yaml",
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> DistractorBuildResult:
    config = load_config(config_path)
    metadata_root = _metadata_root(config)
    output = metadata_root / "distractors.csv"
    targets = selected_targets(config_path=config_path, approved_only=False)
    existing_rows = _read_existing(output)
    existing = {row["target_id"]: row for row in existing_rows}
    generator_name = _generator_name(config)
    base_seed = project_seed(config)

    needs_generation: list[dict[str, str]] = []
    preserved = 0
    for target in targets:
        old = existing.get(target["target_id"])
        if old and old.get("human_status") in {"approved", "edited"}:
            preserved += 1
            continue
        if old and old.get("human_status") == "pending" and not force:
            if not old.get("distractor_1") or not old.get("distractor_2"):
                needs_generation.append(target)
            continue
        needs_generation.append(target)

    if dry_run:
        pending = sum(
            1
            for target in targets
            if existing.get(target["target_id"], {}).get("human_status")
            not in {"approved", "edited"}
        )
        return DistractorBuildResult(
            target_count=len(targets),
            generated_count=len(needs_generation),
            preserved_human_count=preserved,
            pending_human_count=pending,
            changed=bool(needs_generation),
            output_path=str(output),
        )

    generator = None
    rows: list[dict[str, str]] = []
    generated_count = 0
    try:
        for index, target in enumerate(
            sorted(targets, key=lambda row: row["target_id"]), start=1
        ):
            target_id = target["target_id"]
            old = existing.get(target_id)

            if old and old.get("human_status") in {"approved", "edited"}:
                rows.append(dict(old))
                continue

            regenerate = force or old is None or old.get("human_status") == "rejected"
            if (
                old
                and old.get("human_status") == "pending"
                and old.get("distractor_1")
                and old.get("distractor_2")
            ):
                regenerate = False

            if not regenerate:
                rows.append(dict(old))
                continue

            if generator is None:
                generator = get_generator(
                    generator_name,
                    config=config,
                    config_path=config_path,
                )
                _ = generator.revision
                generator.load()

            seed = derive_seed(base_seed, target_id, "distractor")
            generated = generator.generate(target["annotation"], seed=seed)
            now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            rows.append(
                {
                    "target_id": target_id,
                    "original": target["annotation"],
                    "distractor_1": generated["distractor_1"],
                    "distractor_2": generated["distractor_2"],
                    "generator_model": generator.model_id,
                    "generator_revision": generator.revision,
                    "generation_prompt_version": generator.prompt_version,
                    "generation_seed": str(seed),
                    "generated_at": now,
                    "human_status": "pending",
                    "human_distractor_1": "",
                    "human_distractor_2": "",
                    "final_distractor_1": "",
                    "final_distractor_2": "",
                }
            )
            generated_count += 1
            if verbose:
                print(f"  distractors {index:,}/{len(targets):,}: {target_id}")
    finally:
        if generator is not None:
            generator.unload()

    rows.sort(key=lambda row: row["target_id"])
    changed = atomic_write_csv(output, DISTRACTOR_FIELDS, rows, force=False)
    pending = sum(row["human_status"] not in {"approved", "edited"} for row in rows)
    return DistractorBuildResult(
        target_count=len(targets),
        generated_count=generated_count,
        preserved_human_count=preserved,
        pending_human_count=pending,
        changed=changed,
        output_path=str(output),
    )


def apply_human_review(
    target_id: str,
    *,
    status: str,
    human_distractor_1: str = "",
    human_distractor_2: str = "",
    reason: str = "",
    notes: str = "",
    config_path: str | Path = "configs/tce.yaml",
) -> None:
    """Approve, reject, or edit one answer set without losing raw text."""

    normalized = status.strip().lower()
    if normalized not in {"approved", "rejected", "edited"}:
        raise DatasetError(
            "Distractor human status must be approved, rejected, or edited"
        )
    config = load_config(config_path)
    output = _metadata_root(config) / "distractors.csv"
    rows = _read_existing(output)
    found = False
    for row in rows:
        if row["target_id"] != target_id:
            continue
        found = True
        row["human_status"] = normalized
        if normalized == "approved":
            row["human_distractor_1"] = ""
            row["human_distractor_2"] = ""
            row["final_distractor_1"] = row["distractor_1"]
            row["final_distractor_2"] = row["distractor_2"]
        elif normalized == "edited":
            if not human_distractor_1.strip() or not human_distractor_2.strip():
                raise DatasetError(
                    "Edited review requires both human_distractor_1 and "
                    "human_distractor_2"
                )
            row["human_distractor_1"] = human_distractor_1.strip()
            row["human_distractor_2"] = human_distractor_2.strip()
            row["final_distractor_1"] = human_distractor_1.strip()
            row["final_distractor_2"] = human_distractor_2.strip()
        else:
            row["human_distractor_1"] = human_distractor_1.strip()
            row["human_distractor_2"] = human_distractor_2.strip()
            row["final_distractor_1"] = ""
            row["final_distractor_2"] = ""
        break
    if not found:
        raise DatasetError(f"Unknown distractor target_id: {target_id}")
    atomic_write_csv(output, DISTRACTOR_FIELDS, rows, force=True)

    from .validation import record_validation_event

    record_validation_event(
        entity_type="distractor",
        entity_id=target_id,
        validation_type="two_distractor_human_review",
        validator="human",
        status=normalized,
        reason=reason,
        original_value="generated distractor_1/distractor_2",
        corrected_value=(
            f"distractor_1={human_distractor_1}; "
            f"distractor_2={human_distractor_2}"
            if normalized == "edited"
            else ""
        ),
        notes=notes,
        config_path=config_path,
    )


def finalize_distractors(
    *,
    config_path: str | Path = "configs/tce.yaml",
) -> dict[str, int]:
    config = load_config(config_path)
    rows = _read_existing(_metadata_root(config) / "distractors.csv")
    approved = 0
    pending = 0
    rejected = 0
    for row in rows:
        status = row["human_status"]
        if (
            status in {"approved", "edited"}
            and row["final_distractor_1"]
            and row["final_distractor_2"]
        ):
            approved += 1
        elif status == "rejected":
            rejected += 1
        else:
            pending += 1
    return {
        "rows": len(rows),
        "approved": approved,
        "pending": pending,
        "rejected": rejected,
    }


__all__ = [
    "DISTRACTOR_FIELDS",
    "generate_distractors",
    "apply_human_review",
    "finalize_distractors",
]
