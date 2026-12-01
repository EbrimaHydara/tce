"""Model-independent TCE exam manifest construction and freeze support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contexts import CONTEXT_FIELDS
from .dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    dataset_version,
    derive_seed,
    load_config,
    parse_bool,
    project_seed,
    read_csv_rows,
    serialize_bool,
    stable_id,
)
from .distractors import DISTRACTOR_FIELDS
from .targets import TARGET_FIELDS

TRIAL_FIELDS = (
    "trial_id",
    "target_id",
    "condition",
    "target_clip_path",
    "context_id",
    "before_clip_path",
    "after_clip_path",
    "option_a",
    "option_b",
    "option_c",
    "correct_option",
    "correct_answer_type",
    "distractor_1_option",
    "distractor_2_option",
    "option_seed",
    "prompt_version",
    "dataset_version",
    "frozen",
)
CONDITIONS = ("TO", "RTC", "ITC")
PROMPT_VERSION = "tce_exam_v2"


@dataclass(frozen=True, slots=True)
class TrialBuildResult:
    target_count: int
    trial_count: int
    frozen_count: int
    changed: bool
    output_path: str


def _metadata_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "metadata_root", "data/metadata")


def _retained_inputs(
    config: Mapping[str, Any],
) -> tuple[
    list[dict[str, str]],
    dict[str, dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
]:
    """Load the exact human-approved inputs allowed to define the exam."""

    root = _metadata_root(config)
    target_rows = read_csv_rows(root / "targets.csv", TARGET_FIELDS)
    targets = [
        row
        for row in target_rows
        if parse_bool(row["selected"])
        and row["validation_status"] == "approved"
        and parse_bool(row["crime_event_confirmed"])
        and row["target_clip_path"]
    ]
    target_ids = [row["target_id"] for row in targets]
    if len(target_ids) != len(set(target_ids)):
        raise DatasetError("Selected approved targets contain duplicate target_id values")

    distractor_rows = read_csv_rows(root / "distractors.csv", DISTRACTOR_FIELDS)
    distractors: dict[str, dict[str, str]] = {}
    for row in distractor_rows:
        target_id = row["target_id"]
        if target_id in distractors:
            raise DatasetError(f"Duplicate distractor record for target {target_id}")
        if (
            row["human_status"] in {"approved", "edited"}
            and row["final_distractor_1"]
            and row["final_distractor_2"]
        ):
            distractors[target_id] = row

    context_rows = read_csv_rows(root / "contexts.csv", CONTEXT_FIELDS)
    contexts: dict[tuple[str, str], dict[str, str]] = {}
    for row in context_rows:
        if row["condition"] not in {"RTC", "ITC"} or not parse_bool(row["validated"]):
            continue
        key = (row["target_id"], row["condition"])
        if key in contexts:
            raise DatasetError(
                f"Duplicate validated {row['condition']} context for target {row['target_id']}"
            )
        contexts[key] = row

    selected_ids = set(target_ids)
    missing_distractors = sorted(selected_ids - set(distractors))
    if missing_distractors:
        raise DatasetError(
            "Human-approved targets are missing final distractors: "
            + ", ".join(missing_distractors[:10])
        )
    missing_contexts = [
        f"{target_id}:{condition}"
        for target_id in sorted(selected_ids)
        for condition in ("RTC", "ITC")
        if (target_id, condition) not in contexts
    ]
    if missing_contexts:
        raise DatasetError(
            "Human-approved targets are missing validated contexts: "
            + ", ".join(missing_contexts[:10])
        )
    return targets, distractors, contexts


def assign_options(
    targets: list[dict[str, str]],
    distractors: Mapping[str, Mapping[str, str]],
    *,
    seed: int,
) -> dict[str, dict[str, str]]:
    """Balance correct A/B/C positions and fix both distractor positions per target."""

    letters = ("A", "B", "C")
    ordered = sorted(targets, key=lambda row: row["target_id"])
    offset = seed % 3
    assignments: dict[str, dict[str, str]] = {}
    for index, target in enumerate(ordered):
        target_id = target["target_id"]
        distractor = distractors.get(target_id)
        if distractor is None:
            raise DatasetError(f"Target {target_id} lacks an approved final distractor set")
        correct = letters[(index + offset) % 3]
        remaining = [letter for letter in letters if letter != correct]
        option_seed = derive_seed(seed, target_id, "options")
        if option_seed % 2:
            distractor_1_letter, distractor_2_letter = remaining[1], remaining[0]
        else:
            distractor_1_letter, distractor_2_letter = remaining[0], remaining[1]
        values = {
            correct: distractor["original"],
            distractor_1_letter: distractor["final_distractor_1"],
            distractor_2_letter: distractor["final_distractor_2"],
        }
        assignments[target_id] = {
            "option_a": values["A"],
            "option_b": values["B"],
            "option_c": values["C"],
            "correct_option": correct,
            "distractor_1_option": distractor_1_letter,
            "distractor_2_option": distractor_2_letter,
            "option_seed": str(option_seed),
        }
    return assignments


def build_trials(
    *,
    config_path: str | Path = "configs/tce.yaml",
    force: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> TrialBuildResult:
    config = load_config(config_path)
    root = _metadata_root(config)
    output = root / "trials.csv"
    exam_cfg = config.get("exam", {}) if isinstance(config.get("exam", {}), Mapping) else {}
    if int(exam_cfg.get("option_count", 3)) != 3:
        raise DatasetError("TCE Phase 9 requires exam.option_count=3")
    if str(exam_cfg.get("correct_source", "uca_annotation")) != "uca_annotation":
        raise DatasetError("TCE Phase 9 requires exam.correct_source=uca_annotation")
    targets, distractors, contexts = _retained_inputs(config)
    if not targets:
        raise DatasetError("No human-approved retained targets are available for trial construction")
    assignments = assign_options(targets, distractors, seed=project_seed(config))
    version = dataset_version(config)
    existing_rows: list[dict[str, str]] = []
    if output.is_file():
        import csv
        with output.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = tuple(reader.fieldnames or ())
            raw_rows = [dict(row) for row in reader]
        insertion_omission_fields = tuple(
            "insertion_option" if field == "distractor_1_option" else
            "omission_option" if field == "distractor_2_option" else field
            for field in TRIAL_FIELDS
        )
        substitution_fields = tuple(
            "substitution_1_option" if field == "distractor_1_option" else
            "substitution_2_option" if field == "distractor_2_option" else field
            for field in TRIAL_FIELDS
        )
        if fields == TRIAL_FIELDS:
            existing_rows = raw_rows
        elif fields in {insertion_omission_fields, substitution_fields} and not raw_rows:
            existing_rows = []
        elif fields in {insertion_omission_fields, substitution_fields}:
            raise DatasetError(
                "trials.csv contains rows from an earlier distractor schema. "
                "Archive them before rebuilding the relaxed benchmark."
            )
        else:
            raise DatasetError(f"Unsupported trials.csv header in {output}: {fields}")
    existing = {row["trial_id"]: row for row in existing_rows}
    rows: list[dict[str, str]] = []

    for target in sorted(targets, key=lambda row: row["target_id"]):
        target_id = target["target_id"]
        options = assignments[target_id]
        for condition in CONDITIONS:
            context = None if condition == "TO" else contexts.get((target_id, condition))
            if condition != "TO" and context is None:
                raise DatasetError(f"Missing validated {condition} context for target {target_id}")
            trial_id = stable_id("trl", target_id, condition, version)
            desired = {
                "trial_id": trial_id,
                "target_id": target_id,
                "condition": condition,
                "target_clip_path": target["target_clip_path"],
                "context_id": "" if context is None else context["context_id"],
                "before_clip_path": "" if context is None else context["before_clip_path"],
                "after_clip_path": "" if context is None else context["after_clip_path"],
                **options,
                "correct_answer_type": "original",
                "prompt_version": PROMPT_VERSION,
                "dataset_version": version,
                "frozen": "false",
            }
            previous = existing.get(trial_id)
            if previous and parse_bool(previous.get("frozen")):
                defining = {key: value for key, value in desired.items() if key != "frozen"}
                previous_defining = {key: previous.get(key, "") for key in defining}
                if defining != previous_defining and not force:
                    raise DatasetError(
                        f"Frozen trial {trial_id} would change. Use a new benchmark version or explicit --force."
                    )
                if defining == previous_defining:
                    desired["frozen"] = "true"
            rows.append(desired)
            if verbose:
                print(f"  trial: {trial_id} {condition}")

    rows.sort(key=lambda row: (row["target_id"], CONDITIONS.index(row["condition"])))
    changed = atomic_write_csv(output, TRIAL_FIELDS, rows, dry_run=dry_run, force=False)
    return TrialBuildResult(
        target_count=len(targets),
        trial_count=len(rows),
        frozen_count=sum(parse_bool(row["frozen"]) for row in rows),
        changed=changed,
        output_path=str(output),
    )


def freeze_trials(
    *,
    config_path: str | Path = "configs/tce.yaml",
    dry_run: bool = False,
) -> TrialBuildResult:
    config = load_config(config_path)
    output = _metadata_root(config) / "trials.csv"
    rows = read_csv_rows(output, TRIAL_FIELDS)
    if not rows:
        raise DatasetError("Cannot freeze an empty trials.csv")
    for row in rows:
        row["frozen"] = "true"
    changed = atomic_write_csv(output, TRIAL_FIELDS, rows, dry_run=dry_run, force=False)
    return TrialBuildResult(
        target_count=len({row["target_id"] for row in rows}),
        trial_count=len(rows),
        frozen_count=len(rows),
        changed=changed,
        output_path=str(output),
    )


__all__ = ["TRIAL_FIELDS", "CONDITIONS", "PROMPT_VERSION", "assign_options", "build_trials", "freeze_trials"]
