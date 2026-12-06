"""Incremental deterministic inference runner for the fixed-4-fps TCE study."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from data.processes.common import CONDITIONS, TCEError, configured_path, format_float, write_csv_atomic
from data.processes.frames import decode_trial_frames, load_frame_sampling
from data.processes.targets import load_targets
from data.processes.trials import SAMPLING_FPS, load_main_trials
from data.processes.validate import validate_all
from models.evaluators.base import build_prompt
from models.registry import get_evaluator

RAW_FIELDS = (
    "model", "model_id", "model_revision", "trial_id", "target_id", "source_id", "condition",
    "sampling_fps", "prompt_id", "raw_response", "parsed_choice", "valid_parse", "runtime_success",
    "error_type", "error_message", "preprocess_time_sec", "inference_time_sec", "total_time_sec",
    "peak_vram_mb", "completed_at",
)


class _ProgressDisplay:
    BAR_WIDTH = 32

    def __init__(self, total: int) -> None:
        self.total = max(1, total)
        self.dynamic = sys.stdout.isatty()
        self.drawn = False
        self.last_logged_percent = -1

    def update(self, *, index: int) -> None:
        percent = 100.0 * index / self.total
        filled = min(
            self.BAR_WIDTH,
            int(self.BAR_WIDTH * index / self.total),
        )
        bar = "█" * filled + "░" * (self.BAR_WIDTH - filled)
        line = f"  [{bar}]  {index:,}/{self.total:,}  {percent:5.1f}%"

        if self.dynamic:
            sys.stdout.write("\r\x1b[2K" + line)
            sys.stdout.flush()
            self.drawn = True
            return

        whole_percent = int(percent)
        if (
            index == 1
            or index == self.total
            or whole_percent > self.last_logged_percent
        ):
            print(line)
            self.last_logged_percent = whole_percent

    def finish(self) -> None:
        if self.dynamic and self.drawn:
            print()
            self.drawn = False

def _results_root(config: Mapping[str, Any]) -> Path:
    path = configured_path(config, "results_root", "experiments/results")
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_predictions_path(config: Mapping[str, Any]) -> Path:
    return _results_root(config) / "raw_predictions.csv"


def _read_existing(config: Mapping[str, Any]) -> list[dict[str, str]]:
    from data.processes.common import read_csv_rows
    path = raw_predictions_path(config)
    return read_csv_rows(path, RAW_FIELDS) if path.is_file() else []


def _persist(config: Mapping[str, Any], rows: Sequence[Mapping[str, object]]) -> None:
    ordered = sorted(
        rows,
        key=lambda r: (
            str(r.get("model", "")),
            str(r.get("target_id", "")),
            CONDITIONS.index(str(r.get("condition", "ITE"))),
        ),
    )
    write_csv_atomic(raw_predictions_path(config), RAW_FIELDS, ordered)


def select_trials(
    config: Mapping[str, Any], *, target_id: str | None = None,
    conditions: Sequence[str] | None = None, limit: int | None = None,
) -> list[dict[str, str]]:
    rows = load_main_trials(config)
    if target_id:
        rows = [row for row in rows if row["target_id"] == target_id]
        if not rows:
            raise TCEError(f"Unknown target_id: {target_id}")
    if conditions:
        unknown = set(conditions) - set(CONDITIONS)
        if unknown:
            raise TCEError(f"Unknown conditions: {sorted(unknown)}")
        wanted = set(conditions)
        rows = [row for row in rows if row["condition"] in wanted]
    if limit is not None:
        if limit <= 0:
            raise TCEError("--limit must be positive")
        target_ids = sorted({row["target_id"] for row in rows})[:limit]
        allowed = set(target_ids)
        rows = [row for row in rows if row["target_id"] in allowed]
    rows.sort(key=lambda r: (r["target_id"], CONDITIONS.index(r["condition"])))
    return rows


def _sampling_available(config: Mapping[str, Any], trials: Sequence[Mapping[str, str]]) -> None:
    sampling = load_frame_sampling(config)
    available = {(row["target_id"], row["condition"], row["sampling_fps"]) for row in sampling}
    missing = [
        row for row in trials
        if (row["target_id"], row["condition"], row["sampling_fps"]) not in available
    ]
    if missing:
        sample = missing[0]
        raise TCEError(
            f"Canonical frame sampling is missing for {sample['target_id']}/{sample['condition']}/{sample['sampling_fps']}fps. "
            "Run `tce data prepare` after linking the source videos, then `tce data validate`."
        )


def run_trials(
    config: Mapping[str, Any], *, model_name: str,
    trials: Sequence[dict[str, str]], force: bool = False,
) -> dict[str, int]:
    if not trials:
        raise TCEError("No trials selected")
    validate_all(config)
    _sampling_available(config, trials)
    existing = _read_existing(config)
    by_key = {(row["model"], row["trial_id"]): row for row in existing}
    evaluator = get_evaluator(model_name, config=config)
    evaluator.load()
    completed = skipped = 0
    progress = _ProgressDisplay(len(trials))
    try:
        for index, trial in enumerate(trials, start=1):
            key = (model_name, trial["trial_id"])
            prior = by_key.get(key)
            if prior and str(prior.get("runtime_success", "")).lower() == "true" and not force:
                skipped += 1
                progress.update(index=index)
                continue
            base = {
                "model": model_name, "model_id": evaluator.model_id, "model_revision": evaluator.revision,
                "trial_id": trial["trial_id"], "target_id": trial["target_id"], "source_id": trial["source_id"],
                "condition": trial["condition"], "sampling_fps": trial["sampling_fps"], "prompt_id": trial["prompt_id"],
            }
            try:
                frames = decode_trial_frames(config, trial)
                prompt = build_prompt(trial)
                result = evaluator.evaluate(frames, prompt, sampling_fps=SAMPLING_FPS)
                row = {
                    **base,
                    "raw_response": result["raw_response"], "parsed_choice": result["parsed_choice"],
                    "valid_parse": str(bool(result["valid_parse"])).lower(), "runtime_success": "true",
                    "error_type": "", "error_message": "",
                    "preprocess_time_sec": format_float(result["preprocess_time_sec"]),
                    "inference_time_sec": format_float(result["inference_time_sec"]),
                    "total_time_sec": format_float(result["total_time_sec"]),
                    "peak_vram_mb": "" if result["peak_vram_mb"] is None else format_float(result["peak_vram_mb"]),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:
                row = {
                    **base, "raw_response": "", "parsed_choice": "", "valid_parse": "false",
                    "runtime_success": "false", "error_type": type(exc).__name__, "error_message": str(exc),
                    "preprocess_time_sec": "", "inference_time_sec": "", "total_time_sec": "",
                    "peak_vram_mb": "", "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                by_key[key] = row
                _persist(config, list(by_key.values()))
                raise TCEError(f"{model_name} failed on {trial['target_id']}/{trial['condition']}: {exc}") from exc
            by_key[key] = row
            _persist(config, list(by_key.values()))
            completed += 1
            progress.update(index=index)
    finally:
        progress.finish()
        evaluator.unload()
    return {"selected": len(trials), "completed": completed, "skipped": skipped}


def representative_target(config: Mapping[str, Any]) -> str:
    targets = load_targets(config)
    return min(targets, key=lambda r: (abs(float(r["duration_sec"]) - 3.0), r["target_id"]))["target_id"]


def feasibility_target(config: Mapping[str, Any], *, condition: str = "CTX3") -> tuple[str, int]:
    if condition not in CONDITIONS:
        raise TCEError(f"Unknown condition: {condition}")
    counts: dict[str, int] = {}
    for row in load_frame_sampling(config):
        if row["sampling_fps"] == str(SAMPLING_FPS) and row["condition"] == condition:
            counts[row["target_id"]] = counts.get(row["target_id"], 0) + 1
    if not counts:
        raise TCEError(f"No {SAMPLING_FPS} fps {condition} sampling exists; run `tce data prepare` first")
    tid = min(counts, key=lambda t: (-counts[t], t))
    return tid, counts[tid]
