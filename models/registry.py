"""Central model registry for TCE generators and evaluators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.dataset import DatasetError, load_config
from models.evaluators.internvl.model import InternVLEvaluator
from models.evaluators.llava.model import LlavaEvaluator
from models.evaluators.qwen.model import QwenEvaluator
from models.generators.mistral.model import MistralDistractorGenerator

GENERATORS = {"mistral": MistralDistractorGenerator}
EVALUATORS = {
    "qwen": QwenEvaluator,
    "internvl": InternVLEvaluator,
    "llava": LlavaEvaluator,
}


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


def get_evaluator(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/tce.yaml",
):
    key = name.lower().strip()
    if key not in EVALUATORS:
        raise DatasetError(f"Unknown evaluator: {name}. Available: {sorted(EVALUATORS)}")
    return EVALUATORS[key](config or load_config(config_path), config_path=config_path)


def evaluator_names() -> tuple[str, ...]:
    return tuple(EVALUATORS)


__all__ = [
    "GENERATORS",
    "EVALUATORS",
    "get_generator",
    "get_evaluator",
    "evaluator_names",
]
