"""Phase-13 scientific-configuration freeze for TCE.

The Phase-10 ``frozen`` flag protects the model-independent trial manifest.  This
module adds the broader Phase-13 research freeze required by the system guide:
it binds the final target set, canonical frame metadata, configuration, model
revisions, and the successful Phase-12 benchmark evidence into one immutable
manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import tempfile
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contexts import CONTEXT_FIELDS
from .dataset import (
    DatasetError,
    configured_path,
    load_config,
    parse_bool,
    read_csv_rows,
    repository_root,
    resolve_repo_path,
)
from .distractors import DISTRACTOR_FIELDS
from .frames import FRAME_FIELDS
from .targets import TARGET_FIELDS
from .trials import CONDITIONS, TRIAL_FIELDS
from experiments.benchmark import BENCHMARK_FIELDS, BENCHMARK_SUMMARY_FIELDS

FREEZE_SCHEMA_VERSION = 1
EXPECTED_EVALUATORS = ("qwen", "internvl", "llava")
SCIENTIFIC_METADATA_FILES = (
    "sources.csv",
    "targets.csv",
    "contexts.csv",
    "distractors.csv",
    "trials.csv",
    "frame_sampling.csv",
)


@dataclass(frozen=True, slots=True)
class ScientificFreezeResult:
    freeze_id: str
    benchmark_version: str
    benchmark_id: str
    target_count: int
    trial_count: int
    evaluator_trial_count: int
    changed: bool
    manifest_path: str


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise DatasetError(f"Required freeze artifact is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json_hash(value: Any) -> str:
    return _sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DatasetError(f"Required JSON file is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Unable to read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"Expected JSON object in {path}")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(
        "wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temp = Path(handle.name)
        handle.write(rendered)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _freeze_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("freeze", {})
    if not isinstance(value, Mapping):
        raise DatasetError("configs/tce.yaml freeze section must be a mapping")
    return value


def freeze_manifest_path(config: Mapping[str, Any]) -> Path:
    freeze_cfg = _freeze_config(config)
    value = str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json"))
    return resolve_repo_path(value)


def _checkpoint_paths() -> dict[str, Path]:
    root = repository_root()
    return {
        "mistral": root / "models/generators/mistral/checkpoint.json",
        "qwen": root / "models/evaluators/qwen/checkpoint.json",
        "internvl": root / "models/evaluators/internvl/checkpoint.json",
        "llava": root / "models/evaluators/llava/checkpoint.json",
    }


def _runtime_snapshot() -> dict[str, str]:
    def package_version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "<not-installed>"

    result = {
        "python": platform.python_version(),
        "torch": package_version("torch"),
        "transformers": package_version("transformers"),
        "flash_attn": package_version("flash-attn"),
        "cuda_runtime": "<unavailable>",
        "gpu": "<unavailable>",
    }
    try:
        import torch

        result["cuda_runtime"] = str(torch.version.cuda or "<none>")
        if torch.cuda.is_available():
            result["gpu"] = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return result


def _configured_runtime(config: Mapping[str, Any]) -> dict[str, str]:
    freeze_cfg = _freeze_config(config)
    runtime = freeze_cfg.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise DatasetError("freeze.runtime must be a mapping")
    required = ("torch", "cuda", "transformers", "flash_attn")
    missing = [key for key in required if not str(runtime.get(key, "")).strip()]
    if missing:
        raise DatasetError("freeze.runtime is missing: " + ", ".join(missing))
    return {key: str(runtime[key]) for key in required}


def _validate_runtime_environment(config: Mapping[str, Any]) -> dict[str, str]:
    expected = _configured_runtime(config)
    observed = _runtime_snapshot()
    comparisons = {
        "torch": observed["torch"],
        "cuda": observed["cuda_runtime"],
        "transformers": observed["transformers"],
        "flash_attn": observed["flash_attn"],
    }
    mismatches = [
        f"{key}: expected {expected[key]!r}, observed {comparisons[key]!r}"
        for key in expected
        if comparisons[key] != expected[key]
    ]
    if mismatches:
        raise DatasetError("Frozen Phase-13 runtime mismatch: " + "; ".join(mismatches))
    return observed


def _load_csv_exact(path: Path, fields: Sequence[str]) -> list[dict[str, str]]:
    return read_csv_rows(path, fields)


def _benchmark_subset_hash(rows: Sequence[Mapping[str, str]]) -> str:
    canonical = [dict(row) for row in rows]
    canonical.sort(key=lambda row: (row["model_id"], row["trial_id"], row["condition"]))
    return _stable_json_hash(canonical)


def _summary_subset_hash(rows: Sequence[Mapping[str, str]]) -> str:
    canonical = [dict(row) for row in rows]
    canonical.sort(key=lambda row: (row["model_id"], row["condition"]))
    return _stable_json_hash(canonical)


def _model_snapshot(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    models_cfg = config.get("models", {})
    if not isinstance(models_cfg, Mapping):
        raise DatasetError("configs/tce.yaml models section must be a mapping")
    evaluator_cfg = models_cfg.get("evaluators", {})
    generator_cfg = models_cfg.get("generators", {})
    if not isinstance(evaluator_cfg, Mapping) or not isinstance(generator_cfg, Mapping):
        raise DatasetError("configs/tce.yaml model generator/evaluator sections must be mappings")

    result: dict[str, dict[str, Any]] = {}
    for name, path in _checkpoint_paths().items():
        checkpoint = _read_json(path)
        if not parse_bool(checkpoint.get("downloaded")):
            raise DatasetError(f"Checkpoint provenance is not marked downloaded: {path}")
        cfg = generator_cfg.get(name, {}) if name == "mistral" else evaluator_cfg.get(name, {})
        if not isinstance(cfg, Mapping):
            raise DatasetError(f"Missing model config for {name}")
        configured_id = str(cfg.get("model_id", ""))
        configured_quant = str(cfg.get("quantization", ""))
        if configured_id != str(checkpoint.get("model_id", "")):
            raise DatasetError(
                f"Model ID mismatch for {name}: config={configured_id!r} checkpoint={checkpoint.get('model_id')!r}"
            )
        if configured_quant != str(checkpoint.get("quantization", "")):
            raise DatasetError(
                f"Quantization mismatch for {name}: config={configured_quant!r} checkpoint={checkpoint.get('quantization')!r}"
            )
        result[name] = {
            "model_id": str(checkpoint.get("model_id", "")),
            "revision": str(checkpoint.get("revision", "")),
            "quantization": str(checkpoint.get("quantization", "")),
            "precision": str(checkpoint.get("precision", "")),
            "checkpoint_metadata_sha256": _sha256_file(path),
        }
        if not result[name]["revision"]:
            raise DatasetError(f"Checkpoint revision is missing for {name}")
    return result


def _validate_scientific_settings(config: Mapping[str, Any], *, target_count: int) -> dict[str, Any]:
    freeze_cfg = _freeze_config(config)
    expected_target_count = int(freeze_cfg.get("final_target_count", 0))
    if expected_target_count <= 0:
        raise DatasetError("freeze.final_target_count must be a positive integer")
    if target_count != expected_target_count:
        raise DatasetError(
            f"Selected target count {target_count} does not match frozen decision {expected_target_count}"
        )

    target_cfg = config.get("target", {})
    context_cfg = config.get("context", {})
    frame_cfg = config.get("frames", {})
    project_cfg = config.get("project", {})
    stats_cfg = config.get("statistics", {})
    inference_cfg = config.get("inference", {})
    for name, value in (
        ("target", target_cfg),
        ("context", context_cfg),
        ("frames", frame_cfg),
        ("project", project_cfg),
        ("statistics", stats_cfg),
        ("inference", inference_cfg),
    ):
        if not isinstance(value, Mapping):
            raise DatasetError(f"configs/tce.yaml {name} section must be a mapping")

    expected_conditions = tuple(config.get("experiment", {}).get("conditions", ()))
    if expected_conditions != CONDITIONS:
        raise DatasetError(f"Experiment conditions must remain exactly {CONDITIONS}, got {expected_conditions}")

    comparisons = tuple(stats_cfg.get("comparisons", ()))
    if comparisons != ("RTC_vs_TO", "RTC_vs_ITC", "TO_vs_ITC"):
        raise DatasetError(f"Unexpected frozen statistical comparisons: {comparisons}")

    bootstrap = stats_cfg.get("bootstrap", {})
    if not isinstance(bootstrap, Mapping):
        raise DatasetError("statistics.bootstrap must be a mapping")

    return {
        "project_seed": int(project_cfg.get("seed", 42)),
        "target": {
            "min_duration_sec": float(target_cfg.get("min_duration_sec")),
            "max_duration_sec": float(target_cfg.get("max_duration_sec")),
            "selection_method": str(target_cfg.get("selection_method")),
        },
        "context": {
            "before_sec": float(context_cfg.get("before_sec")),
            "after_sec": float(context_cfg.get("after_sec")),
            "itc_method": str(context_cfg.get("itc_method")),
            "donor_must_differ_from_target": bool(context_cfg.get("donor_must_differ_from_target")),
        },
        "frames": {
            "sampling_method": str(frame_cfg.get("sampling_method")),
            "target_frames": int(frame_cfg.get("target_frames")),
            "before_frames": int(frame_cfg.get("before_frames")),
            "after_frames": int(frame_cfg.get("after_frames")),
            "persist_images": bool(frame_cfg.get("persist_images")),
            "persist_sampling_metadata": bool(frame_cfg.get("persist_sampling_metadata")),
        },
        "inference": {
            "deterministic": bool(inference_cfg.get("deterministic")),
            "do_sample": bool(inference_cfg.get("do_sample")),
            "max_new_tokens": int(inference_cfg.get("max_new_tokens")),
        },
        "statistics": {
            "primary_metric": str(stats_cfg.get("primary_metric")),
            "comparisons": list(comparisons),
            "cochran_q": bool(stats_cfg.get("cochran_q")),
            "mcnemar": bool(stats_cfg.get("mcnemar")),
            "p_adjustment": str(stats_cfg.get("p_adjustment")),
            "bootstrap": {
                "enabled": bool(bootstrap.get("enabled")),
                "resamples": int(bootstrap.get("resamples")),
                "confidence_level": float(bootstrap.get("confidence_level")),
            },
        },
    }


def build_scientific_freeze_payload(
    *, config_path: str | Path = "configs/tce.yaml", include_created_at: bool = True
) -> dict[str, Any]:
    config = load_config(config_path)
    freeze_cfg = _freeze_config(config)
    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    results_root = configured_path(config, "results_root", "experiments/results")

    targets = _load_csv_exact(metadata_root / "targets.csv", TARGET_FIELDS)
    contexts = _load_csv_exact(metadata_root / "contexts.csv", CONTEXT_FIELDS)
    distractors = _load_csv_exact(metadata_root / "distractors.csv", DISTRACTOR_FIELDS)
    trials = _load_csv_exact(metadata_root / "trials.csv", TRIAL_FIELDS)
    frames = _load_csv_exact(metadata_root / "frame_sampling.csv", FRAME_FIELDS)

    selected = [
        row
        for row in targets
        if parse_bool(row["selected"])
        and row["validation_status"] == "approved"
        and parse_bool(row["crime_event_confirmed"])
    ]
    target_ids = {row["target_id"] for row in selected}
    if len(target_ids) != len(selected):
        raise DatasetError("Selected target IDs are not unique")
    if not target_ids:
        raise DatasetError("No approved selected targets are available to freeze")

    if len(contexts) != 2 * len(target_ids):
        raise DatasetError(f"Expected {2 * len(target_ids)} context rows, got {len(contexts)}")
    if len(distractors) != len(target_ids):
        raise DatasetError(f"Expected {len(target_ids)} distractor rows, got {len(distractors)}")
    if len(trials) != 3 * len(target_ids):
        raise DatasetError(f"Expected {3 * len(target_ids)} trial rows, got {len(trials)}")
    if not all(parse_bool(row["frozen"]) for row in trials):
        raise DatasetError("Every trial must already be frozen before the scientific freeze")

    trial_target_ids = {row["target_id"] for row in trials}
    if trial_target_ids != target_ids:
        raise DatasetError("Frozen trials do not cover exactly the approved selected target set")
    for target_id in target_ids:
        conditions = [row["condition"] for row in trials if row["target_id"] == target_id]
        if sorted(conditions) != sorted(CONDITIONS):
            raise DatasetError(f"Target {target_id} does not have exactly TO/RTC/ITC")

    settings = _validate_scientific_settings(config, target_count=len(target_ids))
    expected_frame_rows = len(target_ids) * (
        settings["frames"]["target_frames"] * 3
        + (settings["frames"]["before_frames"] + settings["frames"]["after_frames"]) * 2
    )
    if len(frames) != expected_frame_rows:
        raise DatasetError(f"Expected {expected_frame_rows} canonical frame rows, got {len(frames)}")

    benchmark_id = str(freeze_cfg.get("benchmark_id", "")).strip()
    if not benchmark_id:
        raise DatasetError("freeze.benchmark_id is required")
    benchmark_sample_size = int(freeze_cfg.get("benchmark_sample_size", 0))
    if benchmark_sample_size <= 0:
        raise DatasetError("freeze.benchmark_sample_size must be positive")

    benchmark_path = results_root / "benchmarks" / "benchmark.csv"
    summary_path = results_root / "benchmarks" / "benchmark_summary.csv"
    benchmark_rows = [
        row for row in _load_csv_exact(benchmark_path, BENCHMARK_FIELDS) if row["benchmark_id"] == benchmark_id
    ]
    summary_rows = [
        row
        for row in _load_csv_exact(summary_path, BENCHMARK_SUMMARY_FIELDS)
        if row["benchmark_id"] == benchmark_id
    ]

    expected_benchmark_rows = benchmark_sample_size * len(CONDITIONS) * len(EXPECTED_EVALUATORS)
    if len(benchmark_rows) != expected_benchmark_rows:
        raise DatasetError(
            f"Benchmark {benchmark_id} has {len(benchmark_rows)} rows; expected {expected_benchmark_rows}"
        )
    if any(not parse_bool(row["success"]) for row in benchmark_rows):
        raise DatasetError(f"Benchmark {benchmark_id} contains failed rows")
    if any(row["parse_status"] != "valid" for row in benchmark_rows):
        raise DatasetError(f"Benchmark {benchmark_id} contains non-valid parses")

    trial_by_id = {row["trial_id"]: row for row in trials}
    benchmark_target_ids = {
        trial_by_id[row["trial_id"]]["target_id"]
        for row in benchmark_rows
        if row["trial_id"] in trial_by_id
    }
    if len(benchmark_target_ids) != benchmark_sample_size:
        raise DatasetError(
            f"Benchmark {benchmark_id} covers {len(benchmark_target_ids)} targets; expected {benchmark_sample_size}"
        )
    if any(row["trial_id"] not in trial_by_id for row in benchmark_rows):
        raise DatasetError("Benchmark contains trial IDs not present in the frozen trial manifest")

    model_snapshot = _model_snapshot(config)
    for model_name in EXPECTED_EVALUATORS:
        model_rows = [row for row in benchmark_rows if row["model_id"] == model_name]
        if len(model_rows) != benchmark_sample_size * len(CONDITIONS):
            raise DatasetError(f"Benchmark row count mismatch for evaluator {model_name}")
        for condition in CONDITIONS:
            condition_rows = [row for row in model_rows if row["condition"] == condition]
            if len(condition_rows) != benchmark_sample_size:
                raise DatasetError(f"Benchmark {model_name}/{condition} does not contain {benchmark_sample_size} rows")
        revisions = {row["model_revision"] for row in model_rows}
        expected_revision = model_snapshot[model_name]["revision"]
        if revisions != {expected_revision}:
            raise DatasetError(
                f"Benchmark revision mismatch for {model_name}: observed={sorted(revisions)} expected={expected_revision}"
            )

    if len(summary_rows) != len(EXPECTED_EVALUATORS) * len(CONDITIONS):
        raise DatasetError(f"Benchmark summary {benchmark_id} must contain exactly 9 model-condition rows")
    for row in summary_rows:
        if int(row["n"]) != benchmark_sample_size:
            raise DatasetError(f"Benchmark summary n mismatch for {row['model_id']}/{row['condition']}")
        if int(row["success_count"]) != benchmark_sample_size or int(row["failure_count"]) != 0:
            raise DatasetError(f"Benchmark summary failure for {row['model_id']}/{row['condition']}")

    project_cfg = config.get("project", {})
    if not isinstance(project_cfg, Mapping):
        raise DatasetError("project config must be a mapping")
    benchmark_version = str(project_cfg.get("benchmark_version", "")).strip()
    if not benchmark_version:
        raise DatasetError("project.benchmark_version is required")

    config_file = resolve_repo_path(config_path)
    artifact_hashes = {
        name: {
            "sha256": _sha256_file(metadata_root / name),
            "rows": sum(1 for _ in csv.DictReader((metadata_root / name).open("r", encoding="utf-8", newline=""))),
        }
        for name in SCIENTIFIC_METADATA_FILES
    }

    source_material = {
        "benchmark_version": benchmark_version,
        "benchmark_id": benchmark_id,
        "config_sha256": _sha256_file(config_file),
        "artifacts": artifact_hashes,
        "benchmark_rows_sha256": _benchmark_subset_hash(benchmark_rows),
        "benchmark_summary_sha256": _summary_subset_hash(summary_rows),
        "models": model_snapshot,
    }
    freeze_id = "freeze_" + _stable_json_hash(source_material)[:16]

    payload: dict[str, Any] = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "freeze_id": freeze_id,
        "status": "frozen",
        "benchmark_version": benchmark_version,
        "git_tag": str(freeze_cfg.get("git_tag", f"tce-benchmark-{benchmark_version}")),
        "decision": {
            "final_target_count": len(target_ids),
            "frozen_trial_count": len(trials),
            "total_evaluator_trials": len(trials) * len(EXPECTED_EVALUATORS),
            "rationale": str(
                freeze_cfg.get(
                    "decision_rationale",
                    "Retain all approved targets because the Phase-12 three-model benchmark completed without runtime, OOM, or parse failures within the available GPU budget.",
                )
            ),
        },
        "benchmark_evidence": {
            "benchmark_id": benchmark_id,
            "sample_targets": benchmark_sample_size,
            "rows": len(benchmark_rows),
            "success_rows": sum(parse_bool(row["success"]) for row in benchmark_rows),
            "failure_rows": sum(not parse_bool(row["success"]) for row in benchmark_rows),
            "valid_parse_rows": sum(row["parse_status"] == "valid" for row in benchmark_rows),
            "rows_sha256": _benchmark_subset_hash(benchmark_rows),
            "summary_sha256": _summary_subset_hash(summary_rows),
            "per_model_peak_vram_mb": {
                model: max(float(row["peak_vram_mb"]) for row in benchmark_rows if row["model_id"] == model)
                for model in EXPECTED_EVALUATORS
            },
        },
        "scientific_settings": settings,
        "models": model_snapshot,
        "runtime_at_freeze": _configured_runtime(config),
        "frozen_artifacts": artifact_hashes,
        "config": {
            "path": str(Path(config_path).as_posix()),
            "sha256": _sha256_file(config_file),
        },
    }
    if include_created_at:
        payload["created_at"] = _utc_now()
    return payload


def _semantic_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("created_at", None)
    return result


def verify_scientific_freeze(
    *, config_path: str | Path = "configs/tce.yaml", raise_on_error: bool = True
) -> dict[str, Any]:
    config = load_config(config_path)
    path = freeze_manifest_path(config)
    errors: list[str] = []
    if not path.is_file():
        errors.append(f"freeze manifest missing: {path}")
        current: dict[str, Any] | None = None
    else:
        current = _read_json(path)

    expected: dict[str, Any] | None = None
    try:
        expected = build_scientific_freeze_payload(config_path=config_path, include_created_at=False)
    except Exception as exc:
        errors.append(str(exc))

    if current is not None and expected is not None:
        observed = _semantic_payload(current)
        if observed != expected:
            errors.append("scientific freeze manifest does not match current frozen artifacts/config/benchmark evidence")

    result = {
        "passed": not errors,
        "manifest_path": str(path),
        "freeze_id": "" if current is None else str(current.get("freeze_id", "")),
        "errors": errors,
    }
    if errors and raise_on_error:
        raise DatasetError("Phase-13 scientific freeze verification failed: " + "; ".join(errors))
    return result


def freeze_scientific_configuration(
    *, config_path: str | Path = "configs/tce.yaml", dry_run: bool = False
) -> ScientificFreezeResult:
    config = load_config(config_path)
    _validate_runtime_environment(config)
    path = freeze_manifest_path(config)
    expected = build_scientific_freeze_payload(config_path=config_path, include_created_at=False)

    if path.is_file():
        current = _read_json(path)
        if _semantic_payload(current) != expected:
            raise DatasetError(
                "A Phase-13 freeze manifest already exists but the current scientific state differs. "
                "Do not overwrite a frozen benchmark version; create a new benchmark version and manifest path."
            )
        payload = current
        changed = False
    else:
        payload = dict(expected)
        payload["created_at"] = _utc_now()
        changed = True
        if not dry_run:
            _write_json_atomic(path, payload)

    decision = payload["decision"]
    evidence = payload["benchmark_evidence"]
    return ScientificFreezeResult(
        freeze_id=str(payload["freeze_id"]),
        benchmark_version=str(payload["benchmark_version"]),
        benchmark_id=str(evidence["benchmark_id"]),
        target_count=int(decision["final_target_count"]),
        trial_count=int(decision["frozen_trial_count"]),
        evaluator_trial_count=int(decision["total_evaluator_trials"]),
        changed=changed,
        manifest_path=str(path),
    )


def _main() -> int:
    parser = argparse.ArgumentParser(description="Create or verify the TCE Phase-13 scientific freeze manifest.")
    parser.add_argument("--config", default="configs/tce.yaml")
    parser.add_argument("--verify", action="store_true", help="Verify an existing freeze instead of creating it.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.verify:
        result = verify_scientific_freeze(config_path=args.config, raise_on_error=False)
        print("=" * 80)
        print("TCE PHASE 13 SCIENTIFIC FREEZE VERIFICATION")
        print("=" * 80)
        print("manifest :", result["manifest_path"])
        print("freeze_id:", result["freeze_id"] or "<missing>")
        if result["errors"]:
            for error in result["errors"]:
                print("ERROR    :", error)
            print("\nPHASE 13 SCIENTIFIC FREEZE: FAIL")
            return 1
        print("\nPHASE 13 SCIENTIFIC FREEZE: PASS")
        return 0

    result = freeze_scientific_configuration(config_path=args.config, dry_run=args.dry_run)
    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}freeze_id              : {result.freeze_id}")
    print(f"{prefix}benchmark_version      : {result.benchmark_version}")
    print(f"{prefix}benchmark_id           : {result.benchmark_id}")
    print(f"{prefix}final targets          : {result.target_count}")
    print(f"{prefix}frozen trials          : {result.trial_count}")
    print(f"{prefix}total evaluator trials : {result.evaluator_trial_count}")
    print(f"{prefix}manifest               : {result.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "FREEZE_SCHEMA_VERSION",
    "ScientificFreezeResult",
    "build_scientific_freeze_payload",
    "freeze_manifest_path",
    "freeze_scientific_configuration",
    "verify_scientific_freeze",
]
