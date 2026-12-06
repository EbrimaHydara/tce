"""Pinned Hugging Face checkpoint download helpers for TCE."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.common import TCEError, load_config, resolve_repo_path

REQUIRED_EVALUATORS = ("qwen3", "internvl35")
REQUIRED_GENERATOR = "mistral"


def _snapshot_download(*, model_id: str, revision: str, checkpoint_path: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise TCEError("huggingface_hub is required for checkpoint downloads") from exc
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    print(f"downloading {model_id} @ {revision}")
    try:
        snapshot_download(repo_id=model_id, revision=revision, local_dir=checkpoint_path)
    except Exception as exc:
        raise TCEError(f"Failed to download {model_id} @ {revision}: {exc}") from exc
    print(f"ready: {checkpoint_path}")


def _model_policy(config: Mapping[str, Any], group: str, name: str) -> Mapping[str, Any]:
    models = config.get("models", {})
    group_cfg = models.get(group, {}) if isinstance(models, Mapping) else {}
    cfg = group_cfg.get(name, {}) if isinstance(group_cfg, Mapping) else {}
    if not isinstance(cfg, Mapping):
        raise TCEError(f"Missing config policy for models.{group}.{name}")
    for key in ("model_id", "revision", "checkpoint_path"):
        if not str(cfg.get(key, "")).strip():
            raise TCEError(f"models.{group}.{name}.{key} must be configured")
    return cfg


def _download_policy(config: Mapping[str, Any], group: str, name: str) -> Path:
    cfg = _model_policy(config, group, name)
    path = resolve_repo_path(str(cfg["checkpoint_path"]))
    _snapshot_download(
        model_id=str(cfg["model_id"]),
        revision=str(cfg["revision"]),
        checkpoint_path=path,
    )
    return path


def download_generator(*, config_path: str | Path = "configs/tce.yaml") -> list[Path]:
    config = load_config(config_path)
    return [_download_policy(config, "generators", REQUIRED_GENERATOR)]


def download_evaluators(*, config_path: str | Path = "configs/tce.yaml") -> list[Path]:
    config = load_config(config_path)
    evaluators = config.get("models", {}).get("evaluators", {})
    if not isinstance(evaluators, Mapping) or set(evaluators) != set(REQUIRED_EVALUATORS):
        raise TCEError(
            "Evaluator policy must contain exactly qwen3 and internvl35 before downloading"
        )
    return [_download_policy(config, "evaluators", name) for name in REQUIRED_EVALUATORS]
