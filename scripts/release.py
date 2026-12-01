#!/usr/bin/env python3
"""Phase-18 reproducibility/release preparation and verification for TCE.

The release workflow deliberately does not change the Phase-13 scientific
configuration.  It regenerates derived reports/diagrams, exports the active
software/hardware environment, and writes a hash manifest covering the frozen
metadata, source provenance, model provenance, raw/scored/statistical outputs,
and paper methodology diagram.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.processes.dataset import DatasetError, load_config, parse_bool
from data.processes.freeze import verify_scientific_freeze
from designer.designer import build_tce_method_diagram
from experiments.reporting import generate_reports
from experiments.runner import EXPECTED_MODELS, experiment_run_id
from experiments.scoring import PREDICTION_FIELDS, SCORE_FIELDS

ENV_ROOT = ROOT / "docs" / "env"
RELEASE_MANIFEST_PATH = ENV_ROOT / "release-manifest.json"
RELEASE_TAG = "tce-release-v1"

METADATA_FILES = (
    "data/metadata/sources.csv",
    "data/metadata/targets.csv",
    "data/metadata/contexts.csv",
    "data/metadata/distractors.csv",
    "data/metadata/trials.csv",
    "data/metadata/frame_sampling.csv",
    "data/metadata/validation.csv",
)

SOURCE_PROVENANCE_FILES = (
    "data/dataset/uca/UCFCrime_Train.json",
    "data/dataset/uca/UCFCrime_Train.txt",
    "data/dataset/uca/UCFCrime_Val.json",
    "data/dataset/uca/UCFCrime_Val.txt",
    "data/dataset/uca/UCFCrime_Test.json",
    "data/dataset/uca/UCFCrime_Test.txt",
)

MODEL_PROVENANCE_FILES = (
    "models/generators/mistral/checkpoint.json",
    "models/evaluators/qwen/checkpoint.json",
    "models/evaluators/internvl/checkpoint.json",
    "models/evaluators/llava/checkpoint.json",
)

RESULT_FILES = (
    "experiments/results/benchmarks/benchmark.csv",
    "experiments/results/benchmarks/benchmark_summary.csv",
    "experiments/results/raw/predictions.csv",
    "experiments/results/scored/scores.csv",
    "experiments/results/statistics/condition_accuracy.csv",
    "experiments/results/statistics/paired_tests.csv",
    "experiments/results/statistics/confidence_intervals.csv",
    "experiments/results/statistics/category_results.csv",
    "experiments/results/tables/table_dataset_models.csv",
    "experiments/results/tables/table_main_results.csv",
    "experiments/results/tables/table_significance.csv",
    "experiments/results/reports/benchmark.md",
    "experiments/results/reports/experiment-summary.md",
    "experiments/results/reports/error-summary.md",
)

CORE_FILES = (
    "configs/tce.yaml",
    "data/metadata/scientific_freeze_v1.json",
    "docs/TCE-Research.md",
    "docs/TCE-System.md",
    ".gitignore",
    "pyproject.toml",
)

ENV_FILES = (
    "docs/env/conda-environment.yml",
    "docs/env/pip-freeze.txt",
    "docs/env/hardware.json",
)

DIAGRAM_FILES = ("designer/diagrams/tce-method.pdf",)

REQUIRED_GITIGNORE_SNIPPETS = (
    "data/clips/",
    "models/**/checkpoint/*",
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.gguf",
    "!docs/env/",
    "!docs/env/**",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _repo(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def _file_record(path_string: str, *, csv_rows: bool = False) -> dict[str, Any]:
    path = _repo(path_string)
    if not path.is_file():
        raise DatasetError(f"Required release artifact is missing: {path_string}")
    record: dict[str, Any] = {
        "path": path_string,
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }
    if csv_rows:
        record["rows"] = _csv_rows(path)
    return record


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Unable to read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"JSON object expected in {path}")
    return payload


def _freeze_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    freeze_cfg = config.get("freeze", {})
    if not isinstance(freeze_cfg, Mapping):
        raise DatasetError("configs/tce.yaml freeze section must be a mapping")
    path = _repo(str(freeze_cfg.get("manifest_path", "data/metadata/scientific_freeze_v1.json")))
    payload = _read_json(path)
    if payload.get("status") != "frozen":
        raise DatasetError(f"Scientific freeze manifest is not frozen: {path}")
    return payload


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise DatasetError(f"Required CSV is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_completed_run(config: Mapping[str, Any], freeze: Mapping[str, Any]) -> dict[str, Any]:
    run_id = experiment_run_id(freeze)
    expected_targets = int(freeze.get("decision", {}).get("final_target_count", 0))
    expected_trials = int(freeze.get("decision", {}).get("frozen_trial_count", 0))
    expected_rows = int(freeze.get("decision", {}).get("total_evaluator_trials", 0))
    if expected_rows != expected_trials * len(EXPECTED_MODELS):
        raise DatasetError("Scientific freeze evaluator-trial count is inconsistent")

    raw_path = ROOT / "experiments/results/raw/predictions.csv"
    score_path = ROOT / "experiments/results/scored/scores.csv"
    raw = [row for row in _read_csv_dicts(raw_path) if row.get("run_id") == run_id]
    scores = [row for row in _read_csv_dicts(score_path) if row.get("run_id") == run_id]

    if len(raw) != expected_rows:
        raise DatasetError(f"Release requires {expected_rows} raw rows for {run_id}, found {len(raw)}")
    if len(scores) != expected_rows:
        raise DatasetError(f"Release requires {expected_rows} scored rows for {run_id}, found {len(scores)}")

    raw_keys = {(row.get("model_id", ""), row.get("trial_id", "")) for row in raw}
    score_keys = {(row.get("model_id", ""), row.get("trial_id", "")) for row in scores}
    if len(raw_keys) != expected_rows or raw_keys != score_keys:
        raise DatasetError("Raw/scored release rows are duplicated or do not cover identical model x trial pairs")

    model_counts = Counter(row.get("model_id", "") for row in raw)
    expected_model_counts = Counter({name: expected_trials for name in EXPECTED_MODELS})
    if model_counts != expected_model_counts:
        raise DatasetError(f"Release model counts mismatch: {dict(model_counts)}")

    runtime_failures = sum(not parse_bool(row.get("success", "false")) for row in raw)
    invalid = sum(row.get("parse_status") != "valid" for row in raw)
    if runtime_failures:
        raise DatasetError(f"Release gate requires zero runtime failures; found {runtime_failures}")

    by_model_condition = Counter((row.get("model_id", ""), row.get("condition", "")) for row in raw)
    for model in EXPECTED_MODELS:
        for condition in ("TO", "RTC", "ITC"):
            if by_model_condition[(model, condition)] != expected_targets:
                raise DatasetError(
                    f"Release gate expected {expected_targets} {model}/{condition} rows, "
                    f"found {by_model_condition[(model, condition)]}"
                )

    return {
        "run_id": run_id,
        "targets": expected_targets,
        "trials_per_model": expected_trials,
        "rows": expected_rows,
        "runtime_failures": runtime_failures,
        "invalid_or_empty": invalid,
        "valid_parses": expected_rows - invalid,
    }


def _validate_gitignore() -> None:
    path = ROOT / ".gitignore"
    text = path.read_text(encoding="utf-8")
    missing = [snippet for snippet in REQUIRED_GITIGNORE_SNIPPETS if snippet not in text]
    if missing:
        raise DatasetError(".gitignore is missing release protections: " + ", ".join(missing))
    if "models/**/checkpoint-4k-rejected/*" not in text:
        raise DatasetError(".gitignore must protect rejected/archive checkpoint contents")


def _run_command(command: list[str], *, required: bool = True) -> str:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        if required:
            raise DatasetError(f"Unable to execute {' '.join(command)}: {exc}") from exc
        return f"unavailable: {exc}\n"
    if completed.returncode != 0 and required:
        raise DatasetError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n{completed.stdout.strip()}"
        )
    return completed.stdout


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _export_environment() -> None:
    ENV_ROOT.mkdir(parents=True, exist_ok=True)

    pip_freeze = _run_command([sys.executable, "-m", "pip", "freeze"])
    _write_text(ENV_ROOT / "pip-freeze.txt", pip_freeze)

    conda = shutil.which("conda")
    if conda:
        conda_export = _run_command([conda, "env", "export", "--no-builds"])
        # The absolute prefix is machine-local and reduces portability.
        conda_export = "\n".join(
            line for line in conda_export.splitlines() if not line.startswith("prefix:")
        )
    else:
        packages = [line for line in pip_freeze.splitlines() if line.strip()]
        env_name = os.environ.get("CONDA_DEFAULT_ENV", "tce_env")
        conda_export = "\n".join(
            [
                f"name: {env_name}",
                "dependencies:",
                f"  - python={sys.version_info.major}.{sys.version_info.minor}",
                "  - pip",
                "  - pip:",
                *[f"      - {line}" for line in packages],
            ]
        )
    _write_text(ENV_ROOT / "conda-environment.yml", conda_export)

    hardware: dict[str, Any] = {
        "captured_at": _utc_now(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV", ""),
        "cuda_home": os.environ.get("CUDA_HOME", ""),
        "packages": {},
        "torch": {},
        "gpus": [],
        "nvidia_smi": "",
        "nvcc": "",
    }
    for package in ("torch", "transformers", "flash-attn", "bitsandbytes", "accelerate", "reportlab"):
        try:
            hardware["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            hardware["packages"][package] = "<not-installed>"

    try:
        import torch

        hardware["torch"] = {
            "version": torch.__version__,
            "cuda_version": str(torch.version.cuda or ""),
            "cuda_available": bool(torch.cuda.is_available()),
            "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        }
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                hardware["gpus"].append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "compute_capability": f"{props.major}.{props.minor}",
                        "total_memory_bytes": int(props.total_memory),
                    }
                )
    except Exception as exc:  # pragma: no cover - environment diagnostic only
        hardware["torch"] = {"error": str(exc)}

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        hardware["nvidia_smi"] = _run_command(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            required=False,
        ).strip()
    else:
        hardware["nvidia_smi"] = "<not-found>"

    nvcc = shutil.which("nvcc")
    hardware["nvcc"] = _run_command([nvcc, "--version"], required=False).strip() if nvcc else "<not-found>"

    (ENV_ROOT / "hardware.json").write_text(
        json.dumps(hardware, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _implementation_files() -> tuple[str, ...]:
    """Return the tracked implementation/documentation files that define the release."""

    paths: set[str] = set()
    for pattern in (
        "README*.md",
        "docs/TCE-*.md",
        "cli/**/*.py",
        "data/processes/**/*.py",
        "models/**/*.py",
        "experiments/**/*.py",
        "designer/**/*.py",
        "scripts/*.py",
        "scripts/*.sh",
    ):
        for path in ROOT.glob(pattern):
            if path.is_file():
                paths.add(path.relative_to(ROOT).as_posix())
    return tuple(sorted(paths))


def _model_records() -> dict[str, Any]:
    records: dict[str, Any] = {}
    for path_string in MODEL_PROVENANCE_FILES:
        payload = _read_json(_repo(path_string))
        key = "mistral" if "generators/mistral" in path_string else Path(path_string).parts[-2]
        records[key] = {
            "model_id": payload.get("model_id", ""),
            "revision": payload.get("revision", ""),
            "quantization": payload.get("quantization", ""),
            "precision": payload.get("precision", ""),
            "checkpoint_metadata": _file_record(path_string),
        }
        if not records[key]["model_id"] or not records[key]["revision"]:
            raise DatasetError(f"Incomplete checkpoint provenance: {path_string}")
    rejected = ROOT / "models/evaluators/llava/checkpoint-4k-rejected.json"
    if rejected.is_file():
        records["llava_rejected_4k"] = {
            "provenance": _file_record("models/evaluators/llava/checkpoint-4k-rejected.json")
        }
    return records


def _git_context(*, require_clean: bool = False) -> dict[str, Any]:
    git_dir = ROOT / ".git"
    if not git_dir.exists():
        return {"available": False, "head": "", "benchmark_tag_present": False, "clean": None}

    head = _run_command(["git", "rev-parse", "HEAD"]).strip()
    status = _run_command(["git", "status", "--porcelain"]).strip()
    benchmark_tag = _run_command(
        ["git", "rev-parse", "-q", "--verify", "refs/tags/tce-benchmark-v1"], required=False
    ).strip()
    if not benchmark_tag:
        raise DatasetError("Required Phase-13 tag tce-benchmark-v1 is missing")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", "tce-benchmark-v1", "HEAD"],
        cwd=ROOT,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode
    if ancestor != 0:
        raise DatasetError("tce-benchmark-v1 is not an ancestor of the current release HEAD")
    if require_clean and status:
        raise DatasetError("Release verification requires a clean Git worktree; commit the prepared release first")
    return {
        "available": True,
        "head": head,
        "benchmark_tag_present": True,
        "benchmark_tag_commit": benchmark_tag,
        "clean": not bool(status),
    }


def _build_release_payload(*, config: Mapping[str, Any], freeze: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": _utc_now(),
        "benchmark_version": freeze.get("benchmark_version"),
        "freeze_id": freeze.get("freeze_id"),
        "run": dict(run),
        "release_tag": RELEASE_TAG,
        "benchmark_tag": freeze.get("git_tag", "tce-benchmark-v1"),
        "scientific_freeze_sha256": _sha256(ROOT / "data/metadata/scientific_freeze_v1.json"),
        "core": [_file_record(path) for path in CORE_FILES],
        "implementation": [_file_record(path) for path in _implementation_files()],
        "metadata": [_file_record(path, csv_rows=True) for path in METADATA_FILES],
        "source_provenance": [_file_record(path) for path in SOURCE_PROVENANCE_FILES],
        "models": _model_records(),
        "results": [
            _file_record(path, csv_rows=path.endswith(".csv"))
            for path in RESULT_FILES
        ],
        "diagrams": [_file_record(path) for path in DIAGRAM_FILES],
        "environment": [_file_record(path) for path in ENV_FILES],
        "git_at_prepare": _git_context(require_clean=False),
    }


def _artifact_records(payload: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    for key in ("core", "implementation", "metadata", "source_provenance", "results", "diagrams", "environment"):
        value = payload.get(key, [])
        if isinstance(value, list):
            yield from (item for item in value if isinstance(item, Mapping))
    models = payload.get("models", {})
    if isinstance(models, Mapping):
        for value in models.values():
            if not isinstance(value, Mapping):
                continue
            checkpoint = value.get("checkpoint_metadata")
            if isinstance(checkpoint, Mapping):
                yield checkpoint
            provenance = value.get("provenance")
            if isinstance(provenance, Mapping):
                yield provenance


def _verify_release_manifest(*, require_clean: bool = False) -> dict[str, Any]:
    if not RELEASE_MANIFEST_PATH.is_file():
        raise DatasetError(
            "Release manifest is missing. Run `python scripts/release.py --prepare` first."
        )
    payload = _read_json(RELEASE_MANIFEST_PATH)
    if payload.get("schema_version") != 1:
        raise DatasetError("Unsupported release manifest schema")

    for record in _artifact_records(payload):
        path_string = str(record.get("path", ""))
        path = _repo(path_string)
        if not path.is_file():
            raise DatasetError(f"Release artifact is missing after prepare: {path_string}")
        observed = _sha256(path)
        if observed != str(record.get("sha256", "")):
            raise DatasetError(
                f"Release artifact changed after prepare: {path_string}\n"
                f"expected {record.get('sha256')}\nobserved {observed}"
            )
        if "rows" in record and _csv_rows(path) != int(record["rows"]):
            raise DatasetError(f"Release CSV row count changed after prepare: {path_string}")

    config = load_config(ROOT / "configs/tce.yaml")
    freeze = _freeze_manifest(config)
    verify_scientific_freeze(config_path=Path("configs/tce.yaml"))
    run = _validate_completed_run(config, freeze)
    if payload.get("freeze_id") != freeze.get("freeze_id"):
        raise DatasetError("Release manifest freeze_id no longer matches scientific freeze")
    if payload.get("run", {}).get("run_id") != run["run_id"]:
        raise DatasetError("Release manifest run_id no longer matches frozen experiment")

    _validate_gitignore()
    git = _git_context(require_clean=require_clean)
    return {"payload": payload, "run": run, "git": git}


def prepare_release(*, config_path: str | Path = "configs/tce.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    verify_scientific_freeze(config_path=config_path)
    freeze = _freeze_manifest(config)
    run = _validate_completed_run(config, freeze)
    _validate_gitignore()

    # Regenerate derived artifacts from the durable raw experiment before hashing.
    generated = generate_reports(run_id=run["run_id"], config_path=config_path, verbose=False)
    if generated.scored_rows != run["rows"]:
        raise DatasetError(
            f"Report regeneration scored {generated.scored_rows} rows; expected {run['rows']}"
        )
    build_tce_method_diagram(config_path=config_path)
    _export_environment()

    payload = _build_release_payload(config=config, freeze=freeze, run=run)
    ENV_ROOT.mkdir(parents=True, exist_ok=True)
    RELEASE_MANIFEST_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _verify_release_manifest(require_clean=False)
    return payload


def dry_run(*, config_path: str | Path = "configs/tce.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    verify_scientific_freeze(config_path=config_path)
    freeze = _freeze_manifest(config)
    run = _validate_completed_run(config, freeze)
    _validate_gitignore()
    for path in (*METADATA_FILES, *SOURCE_PROVENANCE_FILES, *MODEL_PROVENANCE_FILES, *RESULT_FILES, *CORE_FILES):
        if not _repo(path).is_file():
            raise DatasetError(f"Required Phase-18 input is missing: {path}")
    return {"freeze": freeze, "run": run, "git": _git_context(require_clean=False)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify the TCE Phase-18 reproducibility release.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Read-only release preflight.")
    mode.add_argument("--prepare", action="store_true", help="Regenerate derived outputs and write release exports/manifest.")
    mode.add_argument("--verify", action="store_true", help="Verify the prepared release manifest and all hashed artifacts.")
    parser.add_argument("--require-clean", action="store_true", help="With --verify, require a clean Git worktree.")
    parser.add_argument("--config", type=Path, default=Path("configs/tce.yaml"))
    args = parser.parse_args(argv)

    if args.require_clean and not args.verify:
        parser.error("--require-clean is valid only with --verify")

    if args.dry_run:
        result = dry_run(config_path=args.config)
        run = result["run"]
        print("PHASE 18 RELEASE DRY-RUN: PASS")
        print(f"  freeze_id           : {result['freeze']['freeze_id']}")
        print(f"  run_id              : {run['run_id']}")
        print(f"  targets             : {run['targets']}")
        print(f"  raw/scored rows     : {run['rows']} / {run['rows']}")
        print(f"  invalid/empty       : {run['invalid_or_empty']}")
        print(f"  intended release tag: {RELEASE_TAG}")
        return 0

    if args.prepare:
        payload = prepare_release(config_path=args.config)
        run = payload["run"]
        print("PHASE 17 DIAGRAM: PASS")
        print("PHASE 18 RELEASE PREPARE: PASS")
        print(f"  run_id          : {run['run_id']}")
        print(f"  raw/scored rows : {run['rows']} / {run['rows']}")
        print(f"  release manifest: {RELEASE_MANIFEST_PATH.relative_to(ROOT)}")
        print(f"  method diagram  : {DIAGRAM_FILES[0]}")
        return 0

    result = _verify_release_manifest(require_clean=args.require_clean)
    run = result["run"]
    print("PHASE 17 DIAGRAM: PASS")
    print("PHASE 18 REPRODUCIBILITY/RELEASE FREEZE: PASS")
    print(f"  freeze_id       : {result['payload']['freeze_id']}")
    print(f"  run_id          : {run['run_id']}")
    print(f"  artifacts hashed: {sum(1 for _ in _artifact_records(result['payload']))}")
    print(f"  runtime failures: {run['runtime_failures']}")
    print(f"  invalid/empty   : {run['invalid_or_empty']}")
    if result["git"]["available"]:
        print(f"  git clean       : {str(result['git']['clean']).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
