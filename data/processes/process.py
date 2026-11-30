"""Dependency-aware TCE data workflow entry point.

The orchestration implementation is intentionally deferred to Phase 10.
This Phase 1/2 scaffold only freezes the public signature and stage vocabulary.
"""

from __future__ import annotations

STAGES = (
    "dataset",
    "targets",
    "contexts",
    "distractors",
    "human-validation",
    "trials",
    "frames",
    "validation",
    "freeze",
)


def process_data(
    force: bool = False,
    dry_run: bool = False,
    from_stage: str | None = None,
    until_stage: str | None = None,
    config_path: str = "configs/tce.yaml",
    verbose: bool = False,
) -> None:
    del force, dry_run, from_stage, until_stage, config_path, verbose
    raise NotImplementedError(
        "Data orchestration is implemented in Phase 10. "
        "Complete Phases 3-9 first; use `tce data --help` to inspect the shell."
    )
