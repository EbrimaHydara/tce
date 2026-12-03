"""Deterministic runtime/VRAM benchmark for TCE evaluator adapters."""

from __future__ import annotations

import csv
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

from data.processes.dataset import (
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
from data.processes.frames import load_trial_frames
from data.processes.targets import TARGET_FIELDS
from data.processes.trials import CONDITIONS, TRIAL_FIELDS
from models.evaluators.base import build_exam_prompt
from models.registry import evaluator_names, get_evaluator

LEGACY_BENCHMARK_FIELDS = (
    "benchmark_id",
    "model_id",
    "trial_id",
    "condition",
    "inference_time_sec",
    "preprocess_time_sec",
    "total_time_sec",
    "peak_vram_mb",
    "success",
    "error_type",
    "error_message",
    "model_revision",
    "created_at",
)

BENCHMARK_FIELDS = (
    "benchmark_id",
    "model_id",
    "trial_id",
    "condition",
    "prediction",
    "parse_status",
    "raw_response",
    "inference_time_sec",
    "preprocess_time_sec",
    "total_time_sec",
    "peak_vram_mb",
    "success",
    "error_type",
    "error_message",
    "model_revision",
    "created_at",
)

BENCHMARK_SUMMARY_FIELDS = (
    "benchmark_id",
    "model_id",
    "condition",
    "n",
    "success_count",
    "failure_count",
    "mean_total_time_sec",
    "median_total_time_sec",
    "p95_total_time_sec",
    "mean_inference_time_sec",
    "peak_vram_mb",
    "projected_100_targets_hours",
    "projected_300_targets_hours",
    "projected_all_eligible_hours",
)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    benchmark_id: str
    target_sample_count: int
    trial_sample_count: int
    models: tuple[str, ...]
    attempted_rows: int
    success_rows: int
    failure_rows: int
    raw_path: str
    summary_path: str
    dry_run: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _fmt(value: float | int | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"


def _percentile95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[index]


def _benchmark_paths(config: Mapping[str, Any]) -> tuple[Path, Path]:
    root = configured_path(config, "results_root", "experiments/results") / "benchmarks"
    return root / "benchmark.csv", root / "benchmark_summary.csv"


def _read_benchmark_rows(path: Path) -> list[dict[str, str]]:
    """Read current benchmark schema or migrate the benchmark legacy schema in memory."""

    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        rows = [dict(row) for row in reader]
    if header == BENCHMARK_FIELDS:
        return rows
    if header == LEGACY_BENCHMARK_FIELDS:
        migrated = []
        for row in rows:
            migrated.append(
                {
                    "benchmark_id": row.get("benchmark_id", ""),
                    "model_id": row.get("model_id", ""),
                    "trial_id": row.get("trial_id", ""),
                    "condition": row.get("condition", ""),
                    "prediction": "",
                    "parse_status": "",
                    "raw_response": "",
                    "inference_time_sec": row.get("inference_time_sec", ""),
                    "preprocess_time_sec": row.get("preprocess_time_sec", ""),
                    "total_time_sec": row.get("total_time_sec", ""),
                    "peak_vram_mb": row.get("peak_vram_mb", ""),
                    "success": row.get("success", ""),
                    "error_type": row.get("error_type", ""),
                    "error_message": row.get("error_message", ""),
                    "model_revision": row.get("model_revision", ""),
                    "created_at": row.get("created_at", ""),
                }
            )
        return migrated
    raise DatasetError(
        f"CSV header mismatch in {path}: expected current {BENCHMARK_FIELDS} "
        f"or legacy {LEGACY_BENCHMARK_FIELDS}, got {header}"
    )


def _load_frozen_trials(config: Mapping[str, Any]) -> list[dict[str, str]]:
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    rows = read_csv_rows(metadata_root / "trials.csv", TRIAL_FIELDS)
    if not rows:
        raise DatasetError("trials.csv is empty; complete Phases 9–10 before benchmarking")
    if not all(parse_bool(row["frozen"]) for row in rows):
        raise DatasetError("Benchmarking requires all trials to be frozen")
    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_target[row["target_id"]].append(row)
    for target_id, target_rows in by_target.items():
        counts = Counter(row["condition"] for row in target_rows)
        if counts != Counter({condition: 1 for condition in CONDITIONS}):
            raise DatasetError(f"Target {target_id} does not have exactly one TO/RTC/ITC frozen trial")
    return rows


def select_benchmark_trials(
    trials: Sequence[Mapping[str, str]],
    *,
    target_samples: int,
    seed: int,
) -> tuple[list[str], list[dict[str, str]]]:
    """Select target IDs reproducibly, then include all three conditions."""

    if target_samples <= 0:
        raise DatasetError("benchmark sample count must be positive")
    by_target: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in trials:
        by_target[str(row["target_id"])].append(dict(row))
    target_ids = sorted(by_target)
    if target_samples > len(target_ids):
        raise DatasetError(
            f"Requested {target_samples} benchmark targets but only {len(target_ids)} are frozen"
        )
    rng = random.Random(derive_seed(seed, "benchmark-target-sample", target_samples))
    shuffled = target_ids[:]
    rng.shuffle(shuffled)
    selected_ids = shuffled[:target_samples]
    selected_rank = {target_id: index for index, target_id in enumerate(selected_ids)}
    selected_rows = [
        row
        for target_id in selected_ids
        for row in by_target[target_id]
    ]
    selected_rows.sort(
        key=lambda row: (selected_rank[row["target_id"]], CONDITIONS.index(row["condition"]))
    )
    return selected_ids, selected_rows


def _target_durations(config: Mapping[str, Any]) -> dict[str, float]:
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    targets = read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)
    result: dict[str, float] = {}
    for row in targets:
        if parse_bool(row["selected"]):
            result[row["target_id"]] = float(row["duration_sec"])
    return result


def _error_type(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    if "outofmemory" in name or "out of memory" in message or "cuda oom" in message:
        return "OOM"
    if "context window insufficient" in message or "context length" in message:
        return "context_window"
    if "decode" in message or "frame" in message and "open" in message:
        return "frame_decode"
    return "runtime"


def _release_cuda_after_error() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _summary_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    benchmark_id: str,
    all_target_count: int,
) -> list[dict[str, str]]:
    current = [row for row in rows if row["benchmark_id"] == benchmark_id]
    grouped: defaultdict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in current:
        grouped[(row["model_id"], row["condition"])].append(row)

    per_model_condition_mean: dict[tuple[str, str], float] = {}
    for key, items in grouped.items():
        successful = [item for item in items if parse_bool(item["success"])]
        if successful:
            per_model_condition_mean[key] = statistics.fmean(
                float(item["total_time_sec"]) for item in successful
            )

    output: list[dict[str, str]] = []
    for model_id in sorted({key[0] for key in grouped}):
        model_means = [per_model_condition_mean.get((model_id, condition)) for condition in CONDITIONS]
        projected_seconds_per_target = None
        if all(value is not None for value in model_means):
            projected_seconds_per_target = sum(float(value) for value in model_means if value is not None)

        def projected_hours(targets: int) -> str:
            if projected_seconds_per_target is None:
                return ""
            return _fmt(projected_seconds_per_target * targets / 3600.0)

        for condition in CONDITIONS:
            items = grouped.get((model_id, condition), [])
            if not items:
                continue
            successful = [item for item in items if parse_bool(item["success"])]
            totals = [float(item["total_time_sec"]) for item in successful]
            inference = [float(item["inference_time_sec"]) for item in successful]
            vrams = [float(item["peak_vram_mb"]) for item in successful if item["peak_vram_mb"]]
            output.append(
                {
                    "benchmark_id": benchmark_id,
                    "model_id": model_id,
                    "condition": condition,
                    "n": str(len(items)),
                    "success_count": str(len(successful)),
                    "failure_count": str(len(items) - len(successful)),
                    "mean_total_time_sec": _fmt(statistics.fmean(totals) if totals else None),
                    "median_total_time_sec": _fmt(statistics.median(totals) if totals else None),
                    "p95_total_time_sec": _fmt(_percentile95(totals)),
                    "mean_inference_time_sec": _fmt(statistics.fmean(inference) if inference else None),
                    "peak_vram_mb": _fmt(max(vrams) if vrams else None),
                    "projected_100_targets_hours": projected_hours(100),
                    "projected_300_targets_hours": projected_hours(300),
                    "projected_all_eligible_hours": projected_hours(all_target_count),
                }
            )
    return output


def run_benchmark(
    *,
    samples: int | None = None,
    model: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    config_path: str | Path = "configs/tce.yaml",
    verbose: bool = False,
) -> BenchmarkResult:
    config = load_config(config_path)
    benchmark_cfg = config.get("benchmark", {})
    if not isinstance(benchmark_cfg, Mapping):
        benchmark_cfg = {}
    target_samples = int(samples if samples is not None else benchmark_cfg.get("sample_size", 20))
    configured_conditions = tuple(benchmark_cfg.get("conditions", CONDITIONS))
    if configured_conditions != CONDITIONS:
        raise DatasetError(f"Benchmark conditions must be exactly {CONDITIONS}, got {configured_conditions}")

    trials = _load_frozen_trials(config)
    all_target_count = len({row["target_id"] for row in trials})
    selected_ids, selected_trials = select_benchmark_trials(
        trials,
        target_samples=target_samples,
        seed=project_seed(config),
    )
    available = evaluator_names()
    if model is None:
        models = available
    else:
        key = model.lower().strip()
        if key not in available:
            raise DatasetError(f"Unknown evaluator {model!r}; available: {available}")
        models = (key,)

    benchmark_id = stable_id(
        "bench",
        dataset_version(config),
        project_seed(config),
        target_samples,
        *selected_ids,
    )
    raw_path, summary_path = _benchmark_paths(config)
    existing = _read_benchmark_rows(raw_path)

    if force:
        selected_model_set = set(models)
        existing = [
            row
            for row in existing
            if not (row["benchmark_id"] == benchmark_id and row["model_id"] in selected_model_set)
        ]

    existing_keys = {
        (row["benchmark_id"], row["model_id"], row["trial_id"])
        for row in existing
    }
    planned = [
        (model_name, trial)
        for model_name in models
        for trial in selected_trials
        if (benchmark_id, model_name, trial["trial_id"]) not in existing_keys
    ]

    if verbose or dry_run:
        print(f"benchmark_id        : {benchmark_id}")
        print(f"target samples      : {target_samples}")
        print(f"trial samples/model : {len(selected_trials)}")
        print(f"models              : {', '.join(models)}")
        print(f"planned rows        : {len(planned)}")
        if dry_run:
            print("selected targets    : " + ", ".join(selected_ids))

    if dry_run:
        return BenchmarkResult(
            benchmark_id=benchmark_id,
            target_sample_count=target_samples,
            trial_sample_count=len(selected_trials),
            models=tuple(models),
            attempted_rows=0,
            success_rows=0,
            failure_rows=0,
            raw_path=str(raw_path),
            summary_path=str(summary_path),
            dry_run=True,
        )

    target_durations = _target_durations(config)
    context_cfg = config.get("context", {})
    before_sec = float(context_cfg.get("before_sec", 3.0)) if isinstance(context_cfg, Mapping) else 3.0
    rows = list(existing)

    # Preflight every selected checkpoint before writing benchmark data.
    evaluators = {}
    for model_name in models:
        evaluator = get_evaluator(model_name, config=config, config_path=config_path)
        evaluator.require_checkpoint()
        evaluators[model_name] = evaluator

    for model_name in models:
        evaluator = evaluators[model_name]
        model_trials = [
            trial
            for trial in selected_trials
            if (benchmark_id, model_name, trial["trial_id"]) not in existing_keys
        ]
        if not model_trials:
            if verbose:
                print(f"[skip] {model_name}: all {len(selected_trials)} benchmark trials already recorded")
            continue

        if verbose:
            print(f"[load] {model_name}: {evaluator.model_id} @ {evaluator.model_revision}")
        try:
            evaluator.load()
        except Exception as exc:
            # Checkpoint provenance was valid, so a load failure is meaningful benchmark evidence.
            now = _utc_now()
            error = _error_type(exc)
            for trial in model_trials:
                rows.append(
                    {
                        "benchmark_id": benchmark_id,
                        "model_id": model_name,
                        "trial_id": trial["trial_id"],
                        "condition": trial["condition"],
                        "prediction": "",
                        "parse_status": "",
                        "raw_response": "",
                        "inference_time_sec": "0",
                        "preprocess_time_sec": "0",
                        "total_time_sec": "0",
                        "peak_vram_mb": "",
                        "success": "false",
                        "error_type": "model_load" if error == "runtime" else error,
                        "error_message": str(exc)[:1000],
                        "model_revision": evaluator.model_revision,
                        "created_at": now,
                    }
                )
            atomic_write_csv(raw_path, BENCHMARK_FIELDS, rows, force=True)
            if verbose:
                print(f"[fail] {model_name}: model load failed: {exc}")
            evaluator.unload()
            continue

        try:
            for trial in model_trials:
                created_at = _utc_now()
                outer_start = perf_counter()
                inference_time = 0.0
                preprocess_time = 0.0
                peak_vram = None
                success = False
                error_type = ""
                error_message = ""
                prediction = ""
                parse_status = ""
                raw_response = ""
                try:
                    decode_start = perf_counter()
                    frames = load_trial_frames(trial["trial_id"], config_path=config_path)
                    decode_time = perf_counter() - decode_start
                    target_duration = target_durations.get(trial["target_id"])
                    if target_duration is None:
                        raise DatasetError(f"Missing selected target duration for {trial['target_id']}")
                    prompt = build_exam_prompt(
                        trial,
                        target_duration_sec=target_duration,
                        context_before_sec=before_sec,
                    )
                    result = evaluator.evaluate(frames, prompt)
                    inference_time = float(result.get("inference_time_sec", 0.0))
                    preprocess_time = decode_time + float(result.get("preprocess_time_sec", 0.0))
                    peak_vram_value = result.get("peak_vram_mb")
                    peak_vram = None if peak_vram_value is None else float(peak_vram_value)
                    prediction = str(result.get("prediction", ""))
                    parse_status = str(result.get("parse_status", "invalid"))
                    raw_response = str(result.get("raw_response", ""))
                    if parse_status == "valid":
                        success = True
                    else:
                        error_type = "parse"
                        error_message = f"{parse_status} response: {raw_response[:500]}"
                except Exception as exc:
                    error_type = _error_type(exc)
                    error_message = str(exc)[:1000]
                    _release_cuda_after_error()

                total_time = perf_counter() - outer_start
                row = {
                    "benchmark_id": benchmark_id,
                    "model_id": model_name,
                    "trial_id": trial["trial_id"],
                    "condition": trial["condition"],
                    "prediction": prediction,
                    "parse_status": parse_status,
                    "raw_response": raw_response,
                    "inference_time_sec": _fmt(inference_time),
                    "preprocess_time_sec": _fmt(preprocess_time),
                    "total_time_sec": _fmt(total_time),
                    "peak_vram_mb": _fmt(peak_vram),
                    "success": serialize_bool(success),
                    "error_type": error_type,
                    "error_message": error_message,
                    "model_revision": evaluator.model_revision,
                    "created_at": created_at,
                }
                rows.append(row)
                atomic_write_csv(raw_path, BENCHMARK_FIELDS, rows, force=True)
                if verbose:
                    status = "ok" if success else f"fail:{error_type}"
                    print(
                        f"  {model_name} {trial['condition']} {trial['trial_id']} "
                        f"{status} total={total_time:.3f}s"
                    )
        finally:
            evaluator.unload()

    summaries = _summary_rows(rows, benchmark_id=benchmark_id, all_target_count=all_target_count)
    # Preserve summaries from other benchmark IDs while replacing this benchmark ID.
    existing_summaries = read_csv_rows(summary_path, BENCHMARK_SUMMARY_FIELDS)
    merged_summaries = [row for row in existing_summaries if row["benchmark_id"] != benchmark_id]
    merged_summaries.extend(summaries)
    atomic_write_csv(summary_path, BENCHMARK_SUMMARY_FIELDS, merged_summaries, force=True)

    current_rows = [row for row in rows if row["benchmark_id"] == benchmark_id and row["model_id"] in models]
    successes = sum(parse_bool(row["success"]) for row in current_rows)
    failures = len(current_rows) - successes
    return BenchmarkResult(
        benchmark_id=benchmark_id,
        target_sample_count=target_samples,
        trial_sample_count=len(selected_trials),
        models=tuple(models),
        attempted_rows=len(current_rows),
        success_rows=successes,
        failure_rows=failures,
        raw_path=str(raw_path),
        summary_path=str(summary_path),
        dry_run=False,
    )


__all__ = [
    "BENCHMARK_FIELDS",
    "LEGACY_BENCHMARK_FIELDS",
    "BENCHMARK_SUMMARY_FIELDS",
    "BenchmarkResult",
    "select_benchmark_trials",
    "run_benchmark",
]
