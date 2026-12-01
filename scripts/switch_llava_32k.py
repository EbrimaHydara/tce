"""Switch the TCE LLaVA evaluator from the rejected 4K checkpoint to pinned 32K.

The Phase-12 smoke benchmark established that the original
lmms-lab/LLaVA-NeXT-Video-7B checkpoint cannot represent the frozen 32-frame
RTC/ITC sequence within its 4096-token context window. This utility archives
that checkpoint's provenance and downloads the pinned same-family 32K
replacement used for the pre-freeze feasibility benchmark.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "lmms-lab/LLaVA-NeXT-Video-7B-32K"
REVISION = "c57a4c3d929968c32e0883cbfece239bdd0246bc"
MIN_FREE_GIB_WITH_ARCHIVE = 18.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drop-rejected-weights",
        action="store_true",
        help=(
            "Archive only the rejected 4K checkpoint metadata and delete its weight "
            "directory before downloading 32K. Use this when disk space is limited."
        ),
    )
    args = parser.parse_args()

    root = _repo_root()
    llava_root = root / "models" / "evaluators" / "llava"
    checkpoint = llava_root / "checkpoint"
    rejected_checkpoint = llava_root / "checkpoint-4k-rejected"
    metadata_path = llava_root / "checkpoint.json"
    rejected_metadata = llava_root / "checkpoint-4k-rejected.json"

    current = _read_json(metadata_path)
    if (
        current.get("model_id") == MODEL_ID
        and current.get("revision") == REVISION
        and bool(current.get("downloaded"))
        and checkpoint.is_dir()
        and any(path.is_file() for path in checkpoint.rglob("*"))
    ):
        print(f"[skip] {MODEL_ID} @ {REVISION} is already installed")
        return 0

    if current:
        _write_json(rejected_metadata, current)
        print(f"[archive] provenance -> {rejected_metadata.relative_to(root)}")

    if checkpoint.exists():
        if rejected_checkpoint.exists():
            raise RuntimeError(
                f"Refusing to overwrite existing rejected checkpoint archive: {rejected_checkpoint}"
            )
        checkpoint.rename(rejected_checkpoint)
        print(f"[archive] weights -> {rejected_checkpoint.relative_to(root)}")

    if args.drop_rejected_weights and rejected_checkpoint.exists():
        shutil.rmtree(rejected_checkpoint)
        print("[cleanup] rejected 4K weights removed; provenance JSON retained")

    free_gib = shutil.disk_usage(root).free / (1024 ** 3)
    print(f"[disk] free: {free_gib:.1f} GiB")
    if not args.drop_rejected_weights and free_gib < MIN_FREE_GIB_WITH_ARCHIVE:
        raise RuntimeError(
            f"Only {free_gib:.1f} GiB free. Re-run with --drop-rejected-weights "
            "or free disk space before downloading the 32K checkpoint."
        )

    checkpoint.mkdir(parents=True, exist_ok=True)
    print(f"[download] {MODEL_ID} @ {REVISION}")
    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=str(checkpoint),
    )

    metadata = {
        "name": "LLaVA-NeXT-Video-7B-32K",
        "model_id": MODEL_ID,
        "role": "evaluator",
        "family": "llava",
        "revision": REVISION,
        "local_path": "models/evaluators/llava/checkpoint",
        "quantization": "bnb_4bit",
        "precision": "float16",
        "downloaded": True,
        "selection_note": (
            "Phase-12 feasibility replacement for the rejected 4096-token "
            "lmms-lab/LLaVA-NeXT-Video-7B checkpoint; 32 canonical context "
            "frames require approximately 4608 pooled visual tokens before text."
        ),
    }
    _write_json(metadata_path, metadata)

    print(f"[done] checkpoint -> {checkpoint.relative_to(root)}")
    print(f"[done] revision   -> {REVISION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
