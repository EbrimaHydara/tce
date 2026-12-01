"""Phase-15 full frozen TCE experiment runner.

The runner executes the Phase-13 frozen model-independent exam one evaluator at
a time.  Raw outputs are the durable source record: each model × trial result is
written atomically to ``experiments/results/raw/predictions.csv`` immediately
after the trial finishes.  A deterministic run ID derived from the scientific
freeze allows interrupted invocations and per-model invocations to resume into
the same experiment without changing the exam.
"""

from __future__ import annotations

import importlib.metadata
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

from data.processes.dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    load_config,
    parse_bool,
    read_csv_rows,
    serialize_bool,
    stable_id,
)
from data.processes.freeze import verify_scientific_freeze
from data.processes.frames import load_trial_frames
from data.processes.targets import TARGET_FIELDS
from data.processes.trials import CONDITIONS, TRIAL_FIELDS
from experiments.scoring import PREDICTION_FIELDS
from models.evaluators.base import build_exam_prompt
from models.registry import evaluator_names, get_evaluator

RUNNER_VERSION = "tce_full_experiment_v1"
EXPECTED_MODELS = ("qwen", "internvl", "llava")


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    run_id: str
    models: tuple[str, ...]
    target_count: int
    trial_count: int
    expected_rows: int
    existing_rows: int
    planned_rows: int
    newly_recorded_rows: int
    success_rows: int
    failure_rows: int
    invalid_rows: int
    raw_rows_for_run: int
    selected_complete: bool
    full_complete: bool
    scored_rows: int
    analysis_generated: bool
    raw_path: str
    dry_run: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"


def _manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    freeze_cfg = config.get("freeze", {})
    if not isinstance(freeze_cfg, Mapping):
        raise DatasetError("configs/tce.yaml freeze section must be a mapping")
    path = Path(str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json")))
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.is_file():
        raise DatasetError(f"Scientific freeze manifest is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Unable to read scientific freeze manifest {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("status") != "frozen":
        raise DatasetError(f"Scientific freeze manifest is not frozen: {path}")
    return payload


def experiment_run_id(manifest: Mapping[str, Any]) -> str:
    """Return the deterministic Phase-15 run ID for one scientific freeze."""

    freeze_id = str(manifest.get("freeze_id", "")).strip()
    benchmark_version = str(manifest.get("benchmark_version", "")).strip()
    if not freeze_id or not benchmark_version:
        raise DatasetError("Scientific freeze manifest is missing freeze_id/benchmark_version")
    return stable_id("run", RUNNER_VERSION, benchmark_version, freeze_id)


def _validate_runtime_environment(manifest: Mapping[str, Any]) -> None:
    expected = manifest.get("runtime_at_freeze", {})
    if not isinstance(expected, Mapping):
        raise DatasetError("Scientific freeze manifest runtime_at_freeze must be a mapping")

    def package_version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "<not-installed>"

    observed = {
        "torch": package_version("torch"),
        "transformers": package_version("transformers"),
        "flash_attn": package_version("flash-attn"),
        "cuda": "<unavailable>",
    }
    try:
        import torch

        observed["cuda"] = str(torch.version.cuda or "<none>")
        if not torch.cuda.is_available():
            raise DatasetError("Frozen experiment requires CUDA, but torch.cuda.is_available() is false")
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Unable to inspect frozen CUDA runtime: {exc}") from exc

    mismatches = []
    for key in ("torch", "cuda", "transformers", "flash_attn"):
        expected_value = str(expected.get(key, "")).strip()
        if not expected_value:
            raise DatasetError(f"Scientific freeze manifest has no runtime value for {key}")
        if observed[key] != expected_value:
            mismatches.append(f"{key}: expected {expected_value!r}, observed {observed[key]!r}")
    if mismatches:
        raise DatasetError("Frozen Phase-15 runtime mismatch: " + "; ".join(mismatches))


def _load_frozen_trials(
    config: Mapping[str, Any], manifest: Mapping[str, Any]
) -> tuple[list[dict[str, str]], int]:
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    trials = read_csv_rows(metadata_root / "trials.csv", TRIAL_FIELDS)
    if not trials:
        raise DatasetError("trials.csv is empty; the frozen exam is unavailable")
    if not all(parse_bool(row["frozen"]) for row in trials):
        raise DatasetError("Full inference requires every trial to be frozen")

    expected_trials = int(manifest.get("decision", {}).get("frozen_trial_count", 0))
    expected_targets = int(manifest.get("decision", {}).get("final_target_count", 0))
    if len(trials) != expected_trials:
        raise DatasetError(
            f"Frozen trial count mismatch: trials.csv={len(trials)} manifest={expected_trials}"
        )

    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in trials:
        by_target[row["target_id"]].append(row)
    if len(by_target) != expected_targets:
        raise DatasetError(
            f"Frozen target count mismatch: trials.csv={len(by_target)} manifest={expected_targets}"
        )
    for target_id, rows in by_target.items():
        counts = Counter(row["condition"] for row in rows)
        if counts != Counter({condition: 1 for condition in CONDITIONS}):
            raise DatasetError(f"Target {target_id} does not contain exactly one TO/RTC/ITC trial")
        prompt_versions = {row["prompt_version"] for row in rows}
        if prompt_versions != {"tce_exam_v2"}:
            raise DatasetError(f"Target {target_id} has unexpected prompt versions: {prompt_versions}")

    rank = {condition: index for index, condition in enumerate(CONDITIONS)}
    trials.sort(key=lambda row: (row["target_id"], rank[row["condition"]], row["trial_id"]))
    return trials, len(by_target)


def _target_durations(config: Mapping[str, Any]) -> dict[str, float]:
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    rows = read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)
    selected = {
        row["target_id"]: float(row["duration_sec"])
        for row in rows
        if parse_bool(row["selected"])
    }
    if not selected:
        raise DatasetError("No selected targets found in targets.csv")
    return selected


def _models_from_manifest(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    models = manifest.get("models", {})
    if not isinstance(models, Mapping):
        raise DatasetError("Scientific freeze manifest models section must be a mapping")
    frozen = tuple(name for name in EXPECTED_MODELS if isinstance(models.get(name), Mapping))
    if frozen != EXPECTED_MODELS:
        raise DatasetError(
            f"Scientific freeze evaluator set must be exactly {EXPECTED_MODELS}, got {frozen}"
        )
    registered = evaluator_names()
    missing = [name for name in frozen if name not in registered]
    if missing:
        raise DatasetError("Frozen evaluators are not registered: " + ", ".join(missing))
    return frozen


def _prediction_path(config: Mapping[str, Any]) -> Path:
    root = configured_path(config, "results_root", "experiments/results")
    return root / "raw" / "predictions.csv"


def _error_type(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    if "outofmemory" in name or "out of memory" in message or "cuda oom" in message:
        return "OOM"
    if "context window insufficient" in message or "context length" in message:
        return "context_window"
    if "decode" in message or ("frame" in message and "open" in message):
        return "frame_decode"
    return "runtime"


def _release_cuda_after_error() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _validate_existing_run_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    run_id: str,
    trials_by_id: Mapping[str, Mapping[str, str]],
    manifest: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, str]]:
    models = manifest.get("models", {})
    seen: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("run_id") != run_id:
            continue
        model_id = str(row.get("model_id", ""))
        trial_id = str(row.get("trial_id", ""))
        key = (model_id, trial_id)
        if key in seen:
            raise DatasetError(
                f"Duplicate raw prediction row for {run_id} / {model_id} / {trial_id}; "
                "resolve the duplicate before resuming"
            )
        if model_id not in EXPECTED_MODELS or not isinstance(models.get(model_id), Mapping):
            raise DatasetError(f"Run {run_id} contains non-frozen evaluator {model_id!r}")
        trial = trials_by_id.get(trial_id)
        if trial is None:
            raise DatasetError(f"Run {run_id} contains unknown trial_id {trial_id!r}")
        if row.get("target_id") != trial.get("target_id"):
            raise DatasetError(f"Existing row target mismatch for {model_id} × {trial_id}")
        if row.get("condition") != trial.get("condition"):
            raise DatasetError(f"Existing row condition mismatch for {model_id} × {trial_id}")
        if row.get("prompt_version") != trial.get("prompt_version"):
            raise DatasetError(f"Existing row prompt-version mismatch for {model_id} × {trial_id}")
        expected_revision = str(models[model_id].get("revision", ""))
        if row.get("model_revision") != expected_revision:
            raise DatasetError(
                f"Existing row revision mismatch for {model_id} × {trial_id}: "
                f"{row.get('model_revision')!r} != {expected_revision!r}. "
                "Use --force for that evaluator only after confirming invalidation is intended."
            )
        if row.get("parse_status") not in {"valid", "invalid", "empty"}:
            raise DatasetError(
                f"Existing row has invalid parse_status for {model_id} × {trial_id}: "
                f"{row.get('parse_status')!r}"
            )
        # A row is a durable completed attempt whether it is successful, an
        # invalid parse, or an explicit runtime/model-load failure.  Retrying it
        # requires --force so failures are never silently overwritten.
        seen[key] = dict(row)
    return seen


def _run_completeness(
    rows: Sequence[Mapping[str, str]],
    *,
    run_id: str,
    trial_ids: set[str],
    models: Sequence[str],
) -> dict[str, int | bool]:
    selected = [row for row in rows if row.get("run_id") == run_id]
    keys = {(row["model_id"], row["trial_id"]) for row in selected}
    expected = {(model_id, trial_id) for model_id in models for trial_id in trial_ids}
    success = sum(parse_bool(row.get("success")) for row in selected if row["model_id"] in models)
    invalid = sum(
        str(row.get("parse_status", "")).lower() != "valid"
        for row in selected
        if row["model_id"] in models
    )
    return {
        "rows": len(keys & expected),
        "expected": len(expected),
        "success": success,
        "failure": len([row for row in selected if row["model_id"] in models]) - success,
        "invalid": invalid,
        "complete": expected <= keys,
    }


def _all_present_models_complete(
    rows: Sequence[Mapping[str, str]], *, run_id: str, trial_ids: set[str]
) -> bool:
    current = [row for row in rows if row.get("run_id") == run_id]
    present = sorted({row["model_id"] for row in current})
    if not present:
        return False
    keys = {(row["model_id"], row["trial_id"]) for row in current}
    return all(all((model_id, trial_id) in keys for trial_id in trial_ids) for model_id in present)


def _persist(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    atomic_write_csv(path, PREDICTION_FIELDS, rows, force=True)


def run_experiment(
    *,
    model: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    config_path: str | Path = "configs/tce.yaml",
    verbose: bool = False,
) -> ExperimentResult:
    """Run or resume the full Phase-13 frozen experiment."""

    verify_scientific_freeze(config_path=config_path)
    config = load_config(config_path)
    manifest = _manifest(config)
    frozen_models = _models_from_manifest(manifest)
    trials, target_count = _load_frozen_trials(config, manifest)
    trial_ids = {row["trial_id"] for row in trials}
    trials_by_id = {row["trial_id"]: row for row in trials}
    target_durations = _target_durations(config)
    missing_durations = sorted({row["target_id"] for row in trials} - set(target_durations))
    if missing_durations:
        raise DatasetError(f"Frozen trials reference selected targets without durations: {missing_durations[:5]}")

    experiment_cfg = config.get("experiment", {})
    if not isinstance(experiment_cfg, Mapping):
        raise DatasetError("configs/tce.yaml experiment section must be a mapping")
    configured_conditions = tuple(experiment_cfg.get("conditions", CONDITIONS))
    if configured_conditions != CONDITIONS:
        raise DatasetError(f"Experiment conditions must be exactly {CONDITIONS}, got {configured_conditions}")
    if not bool(experiment_cfg.get("resume", True)):
        raise DatasetError("Frozen Phase-15 experiment requires experiment.resume=true")
    if not bool(experiment_cfg.get("save_raw_responses", True)):
        raise DatasetError("Frozen Phase-15 experiment requires save_raw_responses=true")
    if not bool(experiment_cfg.get("save_runtime_metrics", True)):
        raise DatasetError("Frozen Phase-15 experiment requires save_runtime_metrics=true")

    if model is None:
        selected_models = frozen_models
    else:
        key = str(model).strip().lower()
        if key not in frozen_models:
            raise DatasetError(f"Unknown/frozen evaluator {model!r}; available: {frozen_models}")
        selected_models = (key,)

    run_id = experiment_run_id(manifest)
    raw_path = _prediction_path(config)
    all_rows = read_csv_rows(raw_path, PREDICTION_FIELDS)

    # --force invalidates only the selected evaluator(s) for this deterministic
    # run ID.  Other evaluator rows and unrelated run IDs are preserved.
    if force:
        selected_set = set(selected_models)
        working_rows = [
            row
            for row in all_rows
            if not (row.get("run_id") == run_id and row.get("model_id") in selected_set)
        ]
    else:
        working_rows = list(all_rows)

    completed = _validate_existing_run_rows(
        working_rows,
        run_id=run_id,
        trials_by_id=trials_by_id,
        manifest=manifest,
    )
    existing_selected = sum(
        (model_id, trial_id) in completed
        for model_id in selected_models
        for trial_id in trial_ids
    )
    planned = [
        (model_id, trial)
        for model_id in selected_models
        for trial in trials
        if (model_id, trial["trial_id"]) not in completed
    ]

    expected_selected = len(selected_models) * len(trials)
    expected_full = len(frozen_models) * len(trials)
    # Always print the compact execution plan.  Long real runs should be
    # understandable without enabling --verbose (which intentionally emits one
    # line per trial).
    print(f"run_id              : {run_id}")
    print(f"freeze_id           : {manifest['freeze_id']}")
    print(f"frozen targets      : {target_count}")
    print(f"trials/model        : {len(trials)}")
    print(f"models              : {', '.join(selected_models)}")
    print(f"expected rows       : {expected_selected}")
    print(f"existing rows       : {existing_selected}")
    print(f"planned rows        : {len(planned)}")
    if model is None:
        print(f"full experiment rows: {expected_full}")

    if dry_run:
        current = _run_completeness(
            working_rows,
            run_id=run_id,
            trial_ids=trial_ids,
            models=selected_models,
        )
        full = _run_completeness(
            working_rows,
            run_id=run_id,
            trial_ids=trial_ids,
            models=frozen_models,
        )
        return ExperimentResult(
            run_id=run_id,
            models=tuple(selected_models),
            target_count=target_count,
            trial_count=len(trials),
            expected_rows=expected_selected,
            existing_rows=existing_selected,
            planned_rows=len(planned),
            newly_recorded_rows=0,
            success_rows=int(current["success"]),
            failure_rows=int(current["failure"]),
            invalid_rows=int(current["invalid"]),
            raw_rows_for_run=int(current["rows"]),
            selected_complete=bool(current["complete"]),
            full_complete=bool(full["complete"]),
            scored_rows=0,
            analysis_generated=False,
            raw_path=str(raw_path),
            dry_run=True,
        )

    _validate_runtime_environment(manifest)

    # Preflight selected checkpoints before invalidating any existing rows.
    # This protects a forced rerun from deleting valid prior results merely
    # because a local checkpoint directory is temporarily unavailable.
    evaluators: dict[str, Any] = {}
    frozen_model_map = manifest["models"]
    for model_id in selected_models:
        evaluator = get_evaluator(model_id, config=config, config_path=config_path)
        expected_revision = str(frozen_model_map[model_id]["revision"])
        if evaluator.model_revision != expected_revision:
            raise DatasetError(
                f"Evaluator revision mismatch for {model_id}: "
                f"{evaluator.model_revision!r} != {expected_revision!r}"
            )
        evaluator.require_checkpoint()
        evaluators[model_id] = evaluator

    if force and working_rows != all_rows:
        _persist(raw_path, working_rows)
    elif not raw_path.is_file():
        _persist(raw_path, working_rows)

    context_cfg = config.get("context", {})
    context_before_sec = (
        float(context_cfg.get("before_sec", 3.0)) if isinstance(context_cfg, Mapping) else 3.0
    )
    rows = list(working_rows)
    newly_recorded = 0

    for model_id in selected_models:
        evaluator = evaluators[model_id]
        pending = [trial for trial in trials if (model_id, trial["trial_id"]) not in completed]
        if not pending:
            print(f"[skip] {model_id}: all {len(trials)} frozen trials already recorded")
            continue

        print(f"[load] {model_id}: {evaluator.model_id} @ {evaluator.model_revision}")
        try:
            evaluator.load()
        except Exception as exc:
            error = _error_type(exc)
            error_type = "model_load" if error == "runtime" else error
            now = _utc_now()
            message = str(exc)[:1000]
            for trial in pending:
                rows.append(
                    {
                        "run_id": run_id,
                        "trial_id": trial["trial_id"],
                        "target_id": trial["target_id"],
                        "model_id": model_id,
                        "model_revision": evaluator.model_revision,
                        "condition": trial["condition"],
                        "prediction": "",
                        "raw_response": "",
                        "inference_time_sec": "0",
                        "preprocess_time_sec": "0",
                        "total_time_sec": "0",
                        "peak_vram_mb": "",
                        "success": "false",
                        "parse_status": "empty",
                        "error_type": error_type,
                        "error_message": message,
                        "prompt_version": trial["prompt_version"],
                        "started_at": now,
                        "completed_at": now,
                    }
                )
            newly_recorded += len(pending)
            _persist(raw_path, rows)
            print(f"[fail] {model_id}: model load failed; recorded {len(pending)} explicit failures: {exc}")
            evaluator.unload()
            continue

        model_new = 0
        model_failures = 0
        model_invalid = 0
        model_times: list[float] = []
        try:
            for index, trial in enumerate(pending, start=1):
                started_at = _utc_now()
                outer_start = perf_counter()
                inference_time = 0.0
                preprocess_time = 0.0
                peak_vram: float | None = None
                raw_response = ""
                prediction = ""
                parse_status = "empty"
                success = False
                error_type = ""
                error_message = ""

                try:
                    decode_start = perf_counter()
                    frames = load_trial_frames(trial["trial_id"], config_path=config_path)
                    decode_time = perf_counter() - decode_start
                    prompt = build_exam_prompt(
                        trial,
                        target_duration_sec=target_durations[trial["target_id"]],
                        context_before_sec=context_before_sec,
                    )
                    result = evaluator.evaluate(frames, prompt)
                    inference_time = float(result.get("inference_time_sec", 0.0))
                    preprocess_time = decode_time + float(result.get("preprocess_time_sec", 0.0))
                    peak_value = result.get("peak_vram_mb")
                    peak_vram = None if peak_value is None else float(peak_value)
                    raw_response = str(result.get("raw_response", ""))
                    prediction = str(result.get("prediction", "")).strip().upper()
                    parse_status = str(result.get("parse_status", "invalid")).strip().lower()
                    if parse_status not in {"valid", "invalid", "empty"}:
                        raise DatasetError(
                            f"Evaluator {model_id} returned unsupported parse_status {parse_status!r}"
                        )
                    success = True  # runtime success is distinct from parse validity
                    if parse_status != "valid":
                        error_type = "parse"
                        error_message = f"{parse_status} response: {raw_response[:500]}"
                        model_invalid += 1
                except Exception as exc:
                    error_type = _error_type(exc)
                    error_message = str(exc)[:1000]
                    parse_status = "empty"
                    prediction = ""
                    raw_response = raw_response or ""
                    model_failures += 1
                    _release_cuda_after_error()

                total_time = perf_counter() - outer_start
                completed_at = _utc_now()
                model_times.append(total_time)
                row = {
                    "run_id": run_id,
                    "trial_id": trial["trial_id"],
                    "target_id": trial["target_id"],
                    "model_id": model_id,
                    "model_revision": evaluator.model_revision,
                    "condition": trial["condition"],
                    "prediction": prediction if parse_status == "valid" else "",
                    "raw_response": raw_response,
                    "inference_time_sec": _fmt(inference_time),
                    "preprocess_time_sec": _fmt(preprocess_time),
                    "total_time_sec": _fmt(total_time),
                    "peak_vram_mb": _fmt(peak_vram),
                    "success": serialize_bool(success),
                    "parse_status": parse_status,
                    "error_type": error_type,
                    "error_message": error_message,
                    "prompt_version": trial["prompt_version"],
                    "started_at": started_at,
                    "completed_at": completed_at,
                }
                rows.append(row)
                model_new += 1
                newly_recorded += 1
                completed[(model_id, trial["trial_id"])] = row
                _persist(raw_path, rows)

                if verbose:
                    status = "ok" if success and parse_status == "valid" else (
                        f"invalid:{parse_status}" if success else f"fail:{error_type}"
                    )
                    print(
                        f"  {model_id} {trial['condition']} {trial['trial_id']} "
                        f"{status} total={total_time:.3f}s"
                    )
                elif index == 1 or index % 50 == 0 or index == len(pending):
                    print(
                        f"[progress] {model_id}: {index}/{len(pending)} new trials; "
                        f"runtime_failures={model_failures}; invalid={model_invalid}"
                    )
        finally:
            evaluator.unload()

        mean_time = statistics.fmean(model_times) if model_times else 0.0
        print(
            f"[done] {model_id}: {model_new} new rows; runtime_failures={model_failures}; "
            f"invalid={model_invalid}; mean_total={mean_time:.3f}s"
        )

    # Re-read the durable source file rather than trusting in-memory state.
    final_rows = read_csv_rows(raw_path, PREDICTION_FIELDS)
    _validate_existing_run_rows(
        final_rows,
        run_id=run_id,
        trials_by_id=trials_by_id,
        manifest=manifest,
    )
    selected_state = _run_completeness(
        final_rows,
        run_id=run_id,
        trial_ids=trial_ids,
        models=selected_models,
    )
    full_state = _run_completeness(
        final_rows,
        run_id=run_id,
        trial_ids=trial_ids,
        models=frozen_models,
    )
    if not bool(selected_state["complete"]):
        raise DatasetError(
            f"Phase-15 selected-model gate failed for {run_id}: "
            f"{selected_state['rows']}/{selected_state['expected']} raw rows"
        )

    analysis_generated = False
    scored_rows = 0
    # The analysis layer requires every present model to have a complete paired
    # TO/RTC/ITC exam.  This is true after normal per-model or full runs.  If a
    # different evaluator was previously interrupted, preserve raw data and
    # defer analysis until that evaluator is resumed.
    if _all_present_models_complete(final_rows, run_id=run_id, trial_ids=trial_ids):
        from experiments.reporting import generate_reports

        report = generate_reports(run_id=run_id, config_path=config_path, verbose=verbose)
        scored_rows = int(report.scored_rows)
        raw_run_rows = [row for row in final_rows if row["run_id"] == run_id]
        if scored_rows != len(raw_run_rows):
            raise DatasetError(
                f"Phase-16 scoring gate failed for {run_id}: "
                f"scored={scored_rows} raw={len(raw_run_rows)}"
            )
        analysis_generated = True
        print(
            f"[analysis] {run_id}: {scored_rows} scored rows; "
            f"reports/tables/statistics regenerated"
        )
    else:
        print(
            f"[analysis] {run_id}: deferred because another evaluator has an incomplete "
            "resumable partial run"
        )

    run_rows = [row for row in final_rows if row["run_id"] == run_id]
    full_complete = bool(full_state["complete"])
    if full_complete and len(run_rows) != expected_full:
        raise DatasetError(
            f"Full experiment row-count mismatch: expected {expected_full}, found {len(run_rows)}"
        )

    return ExperimentResult(
        run_id=run_id,
        models=tuple(selected_models),
        target_count=target_count,
        trial_count=len(trials),
        expected_rows=expected_selected,
        existing_rows=existing_selected,
        planned_rows=len(planned),
        newly_recorded_rows=newly_recorded,
        success_rows=int(selected_state["success"]),
        failure_rows=int(selected_state["failure"]),
        invalid_rows=int(selected_state["invalid"]),
        raw_rows_for_run=len(run_rows),
        selected_complete=bool(selected_state["complete"]),
        full_complete=full_complete,
        scored_rows=scored_rows,
        analysis_generated=analysis_generated,
        raw_path=str(raw_path),
        dry_run=False,
    )


__all__ = [
    "RUNNER_VERSION",
    "EXPECTED_MODELS",
    "ExperimentResult",
    "experiment_run_id",
    "run_experiment",
]
