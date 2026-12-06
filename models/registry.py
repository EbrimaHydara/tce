"""Active TCE model registry: exactly two evaluators; generator loaded only on demand."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping

from data.processes.common import TCEError, load_config
from models.evaluators.qwen3 import Qwen3Evaluator
from models.evaluators.internvl35 import InternVL35Evaluator

EVALUATORS = {"qwen3": Qwen3Evaluator, "internvl35": InternVL35Evaluator}
GENERATOR_NAMES = ("mistral",)


def evaluator_names() -> tuple[str, ...]:
    return tuple(EVALUATORS)


def get_evaluator(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/tce.yaml",
):
    key = str(name).strip().lower()
    if key not in EVALUATORS:
        raise TCEError(f"Unknown evaluator {name!r}; choose from {sorted(EVALUATORS)}")
    return EVALUATORS[key](config or load_config(config_path), config_path=config_path)


def get_generator(
    name: str,
    *,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path = "configs/tce.yaml",
):
    key = str(name).strip().lower()
    if key not in GENERATOR_NAMES:
        raise TCEError(f"Unknown generator {name!r}; choose from {list(GENERATOR_NAMES)}")
    from models.generators.mistral import MistralDistractorGenerator
    return MistralDistractorGenerator(config or load_config(config_path))
