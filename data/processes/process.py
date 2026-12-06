"""High-level deterministic metadata and canonical frame preparation."""
from __future__ import annotations
from typing import Any, Mapping

from .contexts import build_contexts
from .frames import build_all_frame_sampling
from .targets import write_ablation_targets
from .trials import build_main_trials
from .validate import validate_all


def prepare_data(config: Mapping[str, Any]) -> dict[str, int]:
    """Rebuild every machine-generated study artifact required before inference.

    Human-approved targets/answer sets remain fixed study inputs. Preparation
    deterministically rebuilds their dependent contexts, ablation selection,
    main trials, and *both* canonical sampling densities:

    - 4 fps for all 469 retained targets and all four conditions;
    - 8 fps for the predefined 235-target ablation subset and all four conditions.

    There is intentionally no per-density preparation option in the public CLI.
    """
    build_contexts(config)
    write_ablation_targets(config)
    build_main_trials(config)
    build_all_frame_sampling(config)
    return validate_all(config)
