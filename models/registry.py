"""Central model registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.dataset import DatasetError, load_config
from models.generators.mistral.model import MistralDistractorGenerator

GENERATORS = {"mistral": MistralDistractorGenerator}
EVALUATORS: dict[str, type] = {}  # populated in Phase 11


def get_generator(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/tce.yaml",
):
    key = name.lower().strip()
    if key not in GENERATORS:
        raise DatasetError(f"Unknown generator: {name}. Available: {sorted(GENERATORS)}")
    return GENERATORS[key](config or load_config(config_path))


def get_evaluator(name: str, **_kwargs):
    raise NotImplementedError(
        f"Evaluator '{name}' adapters are implemented in Phase 11; generator registry is active."
    )
