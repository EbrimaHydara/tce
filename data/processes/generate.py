"""Optional distractor regeneration utility isolated from active TCE preparation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from data.processes.common import (
    TCEError,
    configured_path,
    derive_seed,
    load_config,
    project_seed,
    read_csv_rows,
    write_csv_atomic,
)
from data.processes.targets import load_targets
from models.registry import get_generator

GENERATED_FIELDS = (
    "target_id",
    "original",
    "generated_distractor_1",
    "generated_distractor_2",
    "generator_model",
    "generator_revision",
    "generation_prompt_version",
    "generation_seed",
)


def generated_root(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "generated_root", "data/generated")


def generated_distractor_path(config: Mapping[str, Any]) -> Path:
    return generated_root(config) / "distractors.csv"


def _load_existing(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = generated_distractor_path(config)
    if not path.is_file():
        return []
    return read_csv_rows(path, GENERATED_FIELDS)


def generate_distractors(
    *,
    config_path: str | Path = "configs/tce.yaml",
    limit: int | None = None,
    force: bool = False,
) -> dict[str, int | str]:
    """Regenerate Mistral drafts into ``data/generated`` only.

    This function never reads or writes the authoritative final distractor fields
    in ``data/metadata/distractors.csv`` and is never called by ``data prepare``.
    Existing generated rows are resumed by target_id unless ``force`` is used.
    """
    config = load_config(config_path)
    targets = load_targets(config)
    if limit is not None and limit <= 0:
        raise TCEError("--limit must be a positive integer")

    output = generated_distractor_path(config)
    existing_rows = [] if force else _load_existing(config)
    existing = {row["target_id"]: row for row in existing_rows}
    pending = [row for row in targets if row["target_id"] not in existing]
    if limit is not None:
        pending = pending[:limit]

    if not pending:
        return {
            "targets": len(targets),
            "generated_now": 0,
            "stored_rows": len(existing_rows),
            "output": str(output),
        }

    generator = get_generator("mistral", config=config, config_path=config_path)
    rows = list(existing_rows)
    base_seed = project_seed(config)
    generated_now = 0
    try:
        generator.load()
        for index, target in enumerate(pending, start=1):
            target_id = target["target_id"]
            seed = derive_seed(base_seed, target_id, "distractor")
            pair = generator.generate(target["annotation"], seed=seed)
            rows.append(
                {
                    "target_id": target_id,
                    "original": target["annotation"],
                    "generated_distractor_1": pair["distractor_1"],
                    "generated_distractor_2": pair["distractor_2"],
                    "generator_model": generator.model_id,
                    "generator_revision": generator.revision,
                    "generation_prompt_version": generator.prompt_version,
                    "generation_seed": str(seed),
                }
            )
            rows.sort(key=lambda r: r["target_id"])
            write_csv_atomic(output, GENERATED_FIELDS, rows)
            generated_now += 1
            print(f"generate: {index}/{len(pending)} {target_id}")
    finally:
        generator.unload()

    return {
        "targets": len(targets),
        "generated_now": generated_now,
        "stored_rows": len(rows),
        "output": str(output),
    }
