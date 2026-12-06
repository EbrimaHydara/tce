"""High-level deterministic metadata and canonical frame preparation."""
from __future__ import annotations
from typing import Any, Mapping

from .contexts import build_contexts
from .frames import build_all_frame_sampling
from .trials import build_main_trials
from .validate import validate_all


def prepare_data(config: Mapping[str, Any]) -> dict[str, int]:
    """Rebuild all machine-generated study inputs required before inference.

    Human-approved targets and answer sets remain fixed study inputs. Preparation
    deterministically rebuilds cumulative contexts, fixed-option trials, and the
    canonical 4 fps frame table for all 469 targets under all four conditions.
    """
    build_contexts(config)
    build_main_trials(config)
    build_all_frame_sampling(config)
    return validate_all(config)
