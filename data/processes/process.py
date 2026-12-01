"""Dependency-aware TCE data workflow for Phases 4-10."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .contexts import CONTEXT_FIELDS, build_contexts
from .dataset import (
    DatasetError,
    SOURCE_FIELDS,
    build_sources,
    configured_path,
    load_config,
    parse_bool,
    read_csv_rows,
    repository_root,
    resolve_repo_path,
    validate_sources_csv,
)
from .distractors import DISTRACTOR_FIELDS, generate_distractors
from .frames import FRAME_FIELDS, build_frame_sampling
from .freeze import freeze_manifest_path, freeze_scientific_configuration, verify_scientific_freeze
from .targets import TARGET_FIELDS, build_targets
from .trials import TRIAL_FIELDS, build_trials, freeze_trials
from .validation import (
    VALIDATION_FIELDS,
    human_review_state,
    validate_all,
    validate_frames,
    validate_trials,
)

STAGES = (
    "dataset",
    "targets",
    "contexts",
    "distractors",
    "human-validation",
    "trials",
    "frames",
    "validation",
    "freeze",
)
STATE_FILENAME = ".tce-process-state.json"
SCIENTIFICALLY_DEFINING_STAGES = (
    "dataset",
    "targets",
    "contexts",
    "distractors",
    "human-validation",
    "trials",
    "frames",
)


@dataclass(frozen=True, slots=True)
class StageAction:
    stage: str
    action: str
    reason: str


@dataclass(frozen=True, slots=True)
class ProcessResult:
    completed: bool
    stopped_at: str | None
    actions: tuple[StageAction, ...]


def _metadata_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "metadata_root", "data/metadata")


def _state_path(config: Mapping[str, Any]) -> Path:
    return _metadata_root(config) / STATE_FILENAME


def _load_state(config: Mapping[str, Any]) -> dict[str, Any]:
    path = _state_path(config)
    if not path.is_file():
        return {"version": 1, "stages": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "stages": {}}
    if not isinstance(payload, dict) or not isinstance(payload.get("stages"), dict):
        return {"version": 1, "stages": {}}
    return payload


def _write_state(config: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    path = _state_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_file(path: str | Path) -> str:
    value = resolve_repo_path(path)
    if not value.is_file():
        return "<missing>"
    digest = hashlib.sha256()
    with value.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return _hash_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))


def _csv_projection_hash(path: Path, fields: Sequence[str]) -> str:
    if not path.is_file():
        return "<missing>"
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{field: row.get(field, "") for field in fields} for row in reader]
    rows.sort(key=lambda row: tuple(row.get(field, "") for field in fields))
    return _hash_json(rows)


def _source_dataset_fingerprint(config: Mapping[str, Any]) -> str:
    root = configured_path(config, "dataset_root", "data/dataset/uca")
    small_files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".json", ".txt"}
    )
    small = [(path.relative_to(root).as_posix(), _hash_file(path)) for path in small_files]
    video_root = root / "UCF_Crimes" / "UCF_Crimes" / "Videos"
    inventory = []
    if video_root.is_dir():
        for path in sorted(video_root.rglob("*.mp4")):
            stat = path.stat()
            inventory.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    relevant_config = {
        "project": config.get("project", {}),
        "data": config.get("data", {}),
        "paths.dataset_root": str(root),
    }
    return _hash_json({"small": small, "videos": inventory, "config": relevant_config})


def _input_fingerprint(stage: str, config: Mapping[str, Any]) -> str:
    root = _metadata_root(config)
    if stage == "dataset":
        return _source_dataset_fingerprint(config)
    if stage == "targets":
        dataset_root = configured_path(config, "dataset_root", "data/dataset/uca")
        annotation_hashes = {
            name: _hash_file(dataset_root / name)
            for name in ("UCFCrime_Train.json", "UCFCrime_Val.json", "UCFCrime_Test.json")
        }
        return _hash_json(
            {
                "sources": _hash_file(root / "sources.csv"),
                "annotations": annotation_hashes,
                "target": config.get("target", {}),
                "context": config.get("context", {}),
            }
        )
    if stage == "contexts":
        target_projection = _csv_projection_hash(
            root / "targets.csv",
            ("target_id", "source_id", "start_sec", "end_sec", "target_clip_path", "selected"),
        )
        return _hash_json({"targets": target_projection, "context": config.get("context", {}), "seed": config.get("project", {}).get("seed")})
    if stage == "distractors":
        target_projection = _csv_projection_hash(
            root / "targets.csv", ("target_id", "annotation", "selected")
        )
        checkpoint = repository_root() / "models" / "generators" / "mistral" / "checkpoint.json"
        return _hash_json(
            {
                "targets": target_projection,
                "checkpoint": _hash_file(checkpoint),
                "exam": config.get("exam", {}),
                "generator": config.get("models", {}).get("generators", {}).get("mistral", {}),
            }
        )
    if stage == "human-validation":
        return _hash_json({"targets": _hash_file(root / "targets.csv"), "distractors": _hash_file(root / "distractors.csv")})
    if stage == "trials":
        return _hash_json(
            {
                "targets": _hash_file(root / "targets.csv"),
                "contexts": _hash_file(root / "contexts.csv"),
                "distractors": _hash_file(root / "distractors.csv"),
                "exam": config.get("exam", {}),
                "project": config.get("project", {}),
            }
        )
    if stage == "frames":
        trial_projection = _csv_projection_hash(
            root / "trials.csv", tuple(field for field in TRIAL_FIELDS if field != "frozen")
        )
        return _hash_json(
            {
                "trials": trial_projection,
                "targets": _csv_projection_hash(root / "targets.csv", ("target_id", "start_sec", "target_clip_path")),
                "contexts": _hash_file(root / "contexts.csv"),
                "frames": config.get("frames", {}),
            }
        )
    if stage == "validation":
        trial_projection = _csv_projection_hash(
            root / "trials.csv", tuple(field for field in TRIAL_FIELDS if field != "frozen")
        )
        return _hash_json(
            {
                "sources": _hash_file(root / "sources.csv"),
                "targets": _hash_file(root / "targets.csv"),
                "contexts": _hash_file(root / "contexts.csv"),
                "distractors": _hash_file(root / "distractors.csv"),
                "trials": trial_projection,
                "frames": _hash_file(root / "frame_sampling.csv"),
                "config": config,
            }
        )
    if stage == "freeze":
        trial_projection = _csv_projection_hash(
            root / "trials.csv", tuple(field for field in TRIAL_FIELDS if field != "frozen")
        )
        benchmark_root = configured_path(config, "results_root", "experiments/results") / "benchmarks"
        checkpoint_hashes = {
            "mistral": _hash_file(repository_root() / "models/generators/mistral/checkpoint.json"),
            "qwen": _hash_file(repository_root() / "models/evaluators/qwen/checkpoint.json"),
            "internvl": _hash_file(repository_root() / "models/evaluators/internvl/checkpoint.json"),
            "llava": _hash_file(repository_root() / "models/evaluators/llava/checkpoint.json"),
        }
        return _hash_json(
            {
                "validation": _hash_file(root / "validation.csv"),
                "trials": trial_projection,
                "targets": _hash_file(root / "targets.csv"),
                "frames": _hash_file(root / "frame_sampling.csv"),
                "config": config,
                "benchmark": _hash_file(benchmark_root / "benchmark.csv"),
                "benchmark_summary": _hash_file(benchmark_root / "benchmark_summary.csv"),
                "checkpoints": checkpoint_hashes,
            }
        )
    raise DatasetError(f"Unknown process stage: {stage}")


def _output_fingerprint(stage: str, config: Mapping[str, Any]) -> str:
    root = _metadata_root(config)
    if stage == "dataset":
        return _hash_file(root / "sources.csv")
    if stage == "targets":
        # Human review fields do not invalidate target extraction. Selection,
        # timing and clip identity do.
        return _csv_projection_hash(
            root / "targets.csv",
            ("target_id", "source_id", "annotation_index", "start_sec", "end_sec", "duration_sec", "annotation", "target_clip_path", "selection_rule", "selected", "exclusion_reason"),
        )
    if stage == "contexts":
        return _hash_file(root / "contexts.csv")
    if stage == "distractors":
        return _csv_projection_hash(
            root / "distractors.csv",
            ("target_id", "original", "distractor_1", "distractor_2", "generator_model", "generator_revision", "generation_prompt_version", "generation_seed", "generated_at"),
        )
    if stage == "human-validation":
        return _hash_json({"targets": _hash_file(root / "targets.csv"), "distractors": _hash_file(root / "distractors.csv")})
    if stage == "trials":
        return _csv_projection_hash(root / "trials.csv", tuple(field for field in TRIAL_FIELDS if field != "frozen"))
    if stage == "frames":
        return _hash_file(root / "frame_sampling.csv")
    if stage == "validation":
        return _hash_file(root / "validation.csv")
    if stage == "freeze":
        manifest = freeze_manifest_path(config)
        return _hash_json({"trials": _hash_file(root / "trials.csv"), "scientific_freeze": _hash_file(manifest)})
    raise DatasetError(f"Unknown process stage: {stage}")


def _validation_manifest_complete(config: Mapping[str, Any]) -> bool:
    """Check that Phase-10 automated validation coverage exists and is passing."""

    root = _metadata_root(config)
    rows = read_csv_rows(root / "validation.csv", VALIDATION_FIELDS)
    auto = [row for row in rows if row["validator"] == "tce_auto_v1"]
    if not auto or any(row["status"] == "rejected" for row in auto):
        return False

    selected_ids = {
        row["target_id"]
        for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS)
        if parse_bool(row["selected"])
    }
    context_ids = {row["context_id"] for row in read_csv_rows(root / "contexts.csv", CONTEXT_FIELDS)}
    trial_ids = {row["trial_id"] for row in read_csv_rows(root / "trials.csv", TRIAL_FIELDS)}

    def entities(validation_type: str, entity_type: str) -> set[str]:
        return {
            row["entity_id"]
            for row in auto
            if row["validation_type"] == validation_type
            and row["entity_type"] == entity_type
            and row["status"] in {"approved", "warning", "edited"}
        }

    if not selected_ids:
        return False
    if entities("target_timestamp_clip_annotation_and_human_review", "target") != selected_ids:
        return False
    if entities("context_decode_and_donor_separation", "context") != context_ids:
        return False
    if entities("controlled_alternative_accuracy", "distractor") != selected_ids:
        return False
    if entities("trial_completeness_and_option_consistency", "target") != selected_ids:
        return False
    if entities("canonical_frame_equality_and_budgets", "target") != selected_ids:
        return False
    if "trials.csv" not in entities("trial_manifest_coverage_and_answer_balance", "trial"):
        return False
    if "frame_sampling.csv" not in entities("frame_manifest_coverage", "trial"):
        return False
    return trial_ids != set()


def _stage_valid(stage: str, config: Mapping[str, Any], config_path: str = "configs/tce.yaml") -> bool:
    root = _metadata_root(config)
    try:
        if stage == "dataset":
            return validate_sources_csv(config_path=config_path)["rows"] > 0
        if stage == "targets":
            rows = read_csv_rows(root / "targets.csv", TARGET_FIELDS)
            selected = [row for row in rows if parse_bool(row["selected"])]
            return bool(selected) and all(row["target_clip_path"] and resolve_repo_path(row["target_clip_path"]).is_file() for row in selected)
        if stage == "contexts":
            rows = read_csv_rows(root / "contexts.csv", CONTEXT_FIELDS)
            selected = [row for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS) if parse_bool(row["selected"])]
            return len(rows) == 2 * len(selected) and all(
                row["before_clip_path"] and row["after_clip_path"]
                and resolve_repo_path(row["before_clip_path"]).is_file()
                and resolve_repo_path(row["after_clip_path"]).is_file()
                for row in rows
            )
        if stage == "distractors":
            selected_ids = {row["target_id"] for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS) if parse_bool(row["selected"])}
            rows = {row["target_id"]: row for row in read_csv_rows(root / "distractors.csv", DISTRACTOR_FIELDS)}
            return bool(selected_ids) and all(
                tid in rows
                and rows[tid]["distractor_1"]
                and rows[tid]["distractor_2"]
                and rows[tid]["human_status"] != "rejected"
                for tid in selected_ids
            )
        if stage == "human-validation":
            return human_review_state(config_path=config_path).complete
        if stage == "trials":
            rows = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
            approved = [
                row
                for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS)
                if parse_bool(row["selected"])
                and row["validation_status"] == "approved"
                and parse_bool(row["crime_event_confirmed"])
            ]
            if not approved or len(rows) != 3 * len(approved):
                return False
            return not any(
                event["status"] == "rejected"
                for event in validate_trials(config=config)
            )
        if stage == "frames":
            rows = read_csv_rows(root / "frame_sampling.csv", FRAME_FIELDS)
            if not rows:
                return False
            return not any(
                event["status"] == "rejected"
                for event in validate_frames(config=config)
            )
        if stage == "validation":
            return _validation_manifest_complete(config)
        if stage == "freeze":
            rows = read_csv_rows(root / "trials.csv", TRIAL_FIELDS)
            approved = [
                row
                for row in read_csv_rows(root / "targets.csv", TARGET_FIELDS)
                if parse_bool(row["selected"])
                and row["validation_status"] == "approved"
                and parse_bool(row["crime_event_confirmed"])
            ]
            scientific = verify_scientific_freeze(config_path=config_path, raise_on_error=False)
            return (
                bool(approved)
                and len(rows) == 3 * len(approved)
                and all(parse_bool(row["frozen"]) for row in rows)
                and _validation_manifest_complete(config)
                and bool(scientific["passed"])
            )
    except Exception:
        return False
    return False


def _invalidate_downstream(state: dict[str, Any], stage: str) -> None:
    index = STAGES.index(stage)
    for downstream in STAGES[index + 1 :]:
        state.get("stages", {}).pop(downstream, None)


def _run_stage(
    stage: str,
    *,
    config_path: str,
    force: bool,
    verbose: bool,
) -> tuple[bool, str]:
    if stage == "dataset":
        result = build_sources(config_path=config_path, workers=8, force=force, verbose=verbose)
        return result.changed, f"{result.source_count} sources ({result.eligible_count} eligible, {result.excluded_count} excluded)"
    if stage == "targets":
        result = build_targets(config_path=config_path, force=force, verbose=verbose)
        return result.changed, f"{result.selected_rows} selected from {result.candidate_rows} UCA event rows"
    if stage == "contexts":
        result = build_contexts(config_path=config_path, force=force, verbose=verbose)
        return result.changed, f"{result.rtc_count} RTC + {result.itc_count} ITC contexts"
    if stage == "distractors":
        result = generate_distractors(config_path=config_path, force=force, verbose=verbose)
        return result.changed, f"{result.generated_count} generated; {result.pending_human_count} pending human review"
    if stage == "human-validation":
        review = human_review_state(config_path=config_path)
        if not review.complete:
            summary = (
                f"human review required: {len(review.pending_targets)} target(s) pending, "
                f"{len(review.rejected_targets)} target(s) rejected, "
                f"{len(review.pending_distractors)} distractor set(s) pending, "
                f"{len(review.rejected_distractors)} distractor set(s) rejected"
            )
            return False, summary
        return False, f"human review complete for {review.selected_targets} selected targets"
    if stage == "trials":
        result = build_trials(config_path=config_path, force=force, verbose=verbose)
        return result.changed, f"{result.trial_count} trials for {result.target_count} targets"
    if stage == "frames":
        result = build_frame_sampling(config_path=config_path, force=force, verbose=verbose)
        return result.changed, f"{result.row_count} canonical frame rows"
    if stage == "validation":
        result = validate_all(config_path=config_path, verbose=verbose)
        if not result.passed:
            raise DatasetError(f"Pre-freeze validation failed with {result.rejected} rejected checks")
        return True, f"{result.event_count} checks; {result.warnings} warning(s)"
    if stage == "freeze":
        # Re-run validation immediately before binding the Phase-13 scientific freeze.
        validation = validate_all(config_path=config_path, verbose=False)
        if not validation.passed:
            raise DatasetError("Cannot freeze the scientific configuration because validation does not pass")
        trials = freeze_trials(config_path=config_path)
        scientific = freeze_scientific_configuration(config_path=config_path)
        changed = trials.changed or scientific.changed
        return (
            changed,
            f"{scientific.target_count} targets / {scientific.trial_count} trials frozen; "
            f"scientific manifest {scientific.freeze_id}",
        )
    raise DatasetError(f"Unknown stage: {stage}")


def _stage_range(from_stage: str | None, until_stage: str | None) -> tuple[str, ...]:
    start = 0 if from_stage is None else STAGES.index(from_stage)
    end = len(STAGES) - 1 if until_stage is None else STAGES.index(until_stage)
    if start > end:
        raise DatasetError("--from-stage must not occur after --until-stage")
    return STAGES[start : end + 1]


def _dry_run_plan(
    *,
    config: Mapping[str, Any],
    state: Mapping[str, Any],
    selected_stages: Sequence[str],
    force: bool,
    from_stage: str | None,
    config_path: str,
) -> ProcessResult:
    actions: list[StageAction] = []
    blocked = False
    upstream_would_run = False
    for stage in selected_stages:
        input_fp = _input_fingerprint(stage, config)
        output_fp = _output_fingerprint(stage, config)
        saved = state.get("stages", {}).get(stage, {})
        explicit_start = from_stage == stage
        valid = _stage_valid(stage, config, config_path)
        if force or explicit_start:
            should_run, reason = True, "forced" if force else "explicit --from-stage"
        elif upstream_would_run:
            should_run, reason = True, "upstream stage would invalidate downstream state"
        elif saved.get("input") != input_fp:
            should_run, reason = True, "input fingerprint changed or stage not yet recorded"
        elif saved.get("output") != output_fp:
            should_run, reason = True, "stage output changed/missing"
        elif not valid:
            should_run, reason = True, "stage output failed validity check"
        else:
            should_run, reason = False, "up-to-date"
        actions.append(StageAction(stage, "would-run" if should_run else "would-skip", reason))
        if should_run:
            upstream_would_run = True
        if stage == "human-validation" and should_run:
            review = human_review_state(config_path=config_path)
            if not review.complete:
                blocked = True
                actions.append(StageAction(stage, "would-stop", "human approval/edit is required before trials"))
                break
    return ProcessResult(completed=not blocked, stopped_at="human-validation" if blocked else None, actions=tuple(actions))


def process_data(
    force: bool = False,
    dry_run: bool = False,
    from_stage: str | None = None,
    until_stage: str | None = None,
    config_path: str = "configs/tce.yaml",
    verbose: bool = False,
) -> ProcessResult:
    if from_stage is not None and from_stage not in STAGES:
        raise DatasetError(f"Unknown --from-stage: {from_stage}")
    if until_stage is not None and until_stage not in STAGES:
        raise DatasetError(f"Unknown --until-stage: {until_stage}")
    config = load_config(config_path)
    selected_stages = _stage_range(from_stage, until_stage)
    state = _load_state(config)

    if dry_run:
        result = _dry_run_plan(
            config=config,
            state=state,
            selected_stages=selected_stages,
            force=force,
            from_stage=from_stage,
            config_path=config_path,
        )
        for action in result.actions:
            print(f"[{action.action:10s}] {action.stage:18s} {action.reason}")
        return result

    if force:
        state = {"version": 1, "stages": {}}
    elif from_stage is not None:
        # Explicit restart invalidates the requested stage and only its downstream state.
        state.get("stages", {}).pop(from_stage, None)
        _invalidate_downstream(state, from_stage)

    actions: list[StageAction] = []
    for stage in selected_stages:
        input_fp = _input_fingerprint(stage, config)
        output_fp_before = _output_fingerprint(stage, config)
        saved = state.get("stages", {}).get(stage, {})
        valid = _stage_valid(stage, config, config_path)
        should_run = (
            force
            or saved.get("input") != input_fp
            or saved.get("output") != output_fp_before
            or not valid
        )
        if not should_run:
            action = StageAction(stage, "skip", "up-to-date")
            actions.append(action)
            if verbose:
                print(f"[skip] {stage}: up-to-date")
            continue

        manifest = freeze_manifest_path(config)
        if manifest.is_file() and stage in SCIENTIFICALLY_DEFINING_STAGES:
            raise DatasetError(
                f"Phase-13 scientific freeze is active ({manifest}). Refusing to rerun scientific stage "
                f"{stage!r}. To change the dataset/exam, first define a new project.benchmark_version "
                "and a new freeze.manifest_path, then benchmark that candidate configuration before freezing it."
            )

        if verbose:
            print(f"[run] {stage}")
        previous_output_fp = saved.get("output")
        changed, detail = _run_stage(stage, config_path=config_path, force=force, verbose=verbose)
        output_fp_after = _output_fingerprint(stage, config)
        valid_after = _stage_valid(stage, config, config_path)
        artifact_changed = previous_output_fp != output_fp_after
        if artifact_changed:
            _invalidate_downstream(state, stage)

        if stage == "human-validation" and not valid_after:
            actions.append(StageAction(stage, "stop", detail))
            state.setdefault("stages", {})[stage] = {
                "input": _input_fingerprint(stage, config),
                "output": output_fp_after,
                "valid": False,
            }
            _write_state(config, state)
            print(f"TCE data workflow stopped at human-validation: {detail}")
            print("Review selected targets and generated distractors, record approvals/edits, then rerun `tce data process`.")
            return ProcessResult(completed=False, stopped_at=stage, actions=tuple(actions))

        if not valid_after:
            raise DatasetError(f"Stage '{stage}' ran but did not produce a valid output: {detail}")

        state.setdefault("stages", {})[stage] = {
            "input": _input_fingerprint(stage, config),
            "output": output_fp_after,
            "valid": True,
        }
        _write_state(config, state)
        actions.append(StageAction(stage, "run", detail + ("; changed" if changed else "; unchanged")))
        if verbose:
            print(f"[done] {stage}: {detail}")

    return ProcessResult(completed=True, stopped_at=None, actions=tuple(actions))


__all__ = [
    "STAGES",
    "SCIENTIFICALLY_DEFINING_STAGES",
    "StageAction",
    "ProcessResult",
    "process_data",
]
