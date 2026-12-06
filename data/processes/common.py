"""Shared deterministic utilities for the revised TCE study."""
from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

CONDITIONS: tuple[str, ...] = ("ITE", "CTX1", "CTX2", "CTX3")
CONTEXT_SECONDS: dict[str, float] = {"ITE": 0.0, "CTX1": 1.0, "CTX2": 2.0, "CTX3": 3.0}
PROMPT_ID = "tce_target_mcq_v1"


class TCEError(RuntimeError):
    """Base error for deterministic TCE data/experiment failures."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else repository_root() / p


def repo_relative(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return str(p)


def load_config(config_path: str | Path = "configs/tce.yaml") -> dict[str, Any]:
    path = resolve_repo_path(config_path)
    if not path.is_file():
        raise TCEError(f"Missing configuration file: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TCEError(f"Configuration must be a YAML mapping: {path}")
    return payload


def configured_path(config: Mapping[str, Any], key: str, fallback: str) -> Path:
    paths = config.get("paths", {})
    value = paths.get(key, fallback) if isinstance(paths, Mapping) else fallback
    return resolve_repo_path(str(value))


def metadata_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "metadata_root", "data/metadata")


def project_seed(config: Mapping[str, Any]) -> int:
    project = config.get("project", {})
    return int(project.get("seed", 42)) if isinstance(project, Mapping) else 42


def stable_id(prefix: str, *parts: object, length: int = 12) -> str:
    material = "\x1f".join(str(part) for part in parts)
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def derive_seed(base_seed: int, *parts: object) -> int:
    material = "\x1f".join([str(base_seed), *(str(part) for part in parts)])
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:8], 16)


def format_float(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def parse_bool(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def read_csv_rows(path: str | Path, expected_fields: Sequence[str] | None = None) -> list[dict[str, str]]:
    p = resolve_repo_path(path)
    if not p.is_file():
        raise TCEError(f"Missing CSV file: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        if expected_fields is not None and fields != tuple(expected_fields):
            raise TCEError(f"Unexpected CSV header in {p}: {fields}; expected {tuple(expected_fields)}")
        return [dict(row) for row in reader]


def write_csv_atomic(path: str | Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    p = resolve_repo_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n", extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def require_keys(row: Mapping[str, str], keys: Sequence[str], *, label: str) -> None:
    missing = [key for key in keys if key not in row]
    if missing:
        raise TCEError(f"{label} is missing fields: {missing}")
