"""Answer-choice-only baseline for the two frozen TCE evaluators."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import TCEError, format_float, read_csv_rows, stable_id, write_csv_atomic
from data.processes.targets import load_targets
from experiments.controls.common import (
    CONTROL_CI_METHOD,
    CONTROL_SCORE_FIELDS,
    bca_mean,
    bootstrap_settings,
    controls_root,
    ite_trials,
    main_scores,
    paired_bca,
    score_control_rows,
    transition_counts,
)
from experiments.runner import _ProgressDisplay
from models.evaluators.base import reset_peak_vram
from models.registry import evaluator_names, get_evaluator

CONDITION = "TEXT_ONLY"
PROMPT_ID = "tce_text_only_choices_v1"
CONTROL_VERSION = "text_only_v1"

RAW_FIELDS = (
    "model", "model_id", "model_revision", "trial_id", "target_id", "source_id",
    "condition", "frame_count", "effective_sampling_fps", "model_input_fps", "prompt_id",
    "raw_response", "parsed_choice", "valid_parse", "runtime_success", "error_type",
    "error_message", "preprocess_time_sec", "inference_time_sec", "total_time_sec",
    "peak_vram_mb", "completed_at",
)


def text_only_root(config: Mapping[str, Any]) -> Path:
    path = controls_root(config) / "text_only"
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_predictions_path(config: Mapping[str, Any]) -> Path:
    return text_only_root(config) / "raw_predictions.csv"


def scores_path(config: Mapping[str, Any]) -> Path:
    return text_only_root(config) / "scores.csv"


def build_text_only_prompt(trial: Mapping[str, str]) -> str:
    return (
        "Choose the option that is most likely to be the correct target-event description using only the answer choices below. No video is provided.\n\n"
        f"A. {trial['option_a']}\n"
        f"B. {trial['option_b']}\n"
        f"C. {trial['option_c']}\n\n"
        "Respond with only A, B, or C."
    )


def construct_text_only_trials(config: Mapping[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for target_id, ite in ite_trials(config).items():
        rows.append({
            "trial_id": stable_id("ctl", ite["trial_id"], CONDITION, CONTROL_VERSION),
            "target_id": target_id,
            "source_id": ite["source_id"],
            "condition": CONDITION,
            "option_a": ite["option_a"],
            "option_b": ite["option_b"],
            "option_c": ite["option_c"],
            "correct_option": ite["correct_option"],
            "prompt_id": PROMPT_ID,
        })
    rows.sort(key=lambda row: row["target_id"])
    return rows


def validate_text_only(config: Mapping[str, Any]) -> dict[str, int]:
    targets = load_targets(config)
    ite_by_target = ite_trials(config)
    controls = construct_text_only_trials(config)
    if len(controls) != len(targets):
        raise TCEError(f"Expected {len(targets)} text-only control trials, found {len(controls)}")
    if len({row["target_id"] for row in controls}) != len(controls):
        raise TCEError("Duplicate text-only target trial")
    for row in controls:
        ite = ite_by_target[row["target_id"]]
        for field in ("option_a", "option_b", "option_c", "correct_option"):
            if row[field] != ite[field]:
                raise TCEError(f"Text-only {field} differs from frozen ITE for {row['target_id']}")
        prompt = build_text_only_prompt(row)
        expected = (
            "Choose the option that is most likely to be the correct target-event description using only the answer choices below. No video is provided.\n\n"
            f"A. {ite['option_a']}\nB. {ite['option_b']}\nC. {ite['option_c']}\n\nRespond with only A, B, or C."
        )
        if prompt != expected:
            raise TCEError(f"Text-only prompt construction drifted for {row['target_id']}")
        if "Target interval:" in prompt or "surveillance footage" in prompt:
            raise TCEError(f"Text-only prompt leaked main-video prompt metadata for {row['target_id']}")
        if row["target_id"] in prompt or row["source_id"] in prompt:
            raise TCEError(f"Text-only prompt leaked target/source identifiers for {row['target_id']}")
    print(f"text-only validation: OK ({len(controls)} trials; answer choices only, no visual input)")
    return {"trials": len(controls)}


def _qwen_text_only(evaluator, prompt: str) -> dict[str, Any]:
    if not evaluator.loaded:
        raise TCEError("Qwen3 evaluator is not loaded")
    import torch

    total_start = perf_counter()
    reset_peak_vram()
    pre_start = perf_counter()
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    rendered = evaluator.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = evaluator.processor(text=[rendered], padding=True, return_tensors="pt").to(evaluator.model.device)
    preprocess_time = perf_counter() - pre_start
    kwargs = evaluator.generation_kwargs()

    def _generate():
        with torch.inference_mode():
            return evaluator.model.generate(**inputs, **kwargs)

    generated, inference_time = evaluator.timed(_generate)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
    decoded = evaluator.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return evaluator.finalize(
        raw_response=decoded[0].strip() if decoded else "",
        preprocess_time_sec=preprocess_time,
        inference_time_sec=inference_time,
        total_time_sec=perf_counter() - total_start,
    )


def _internvl_text_only(evaluator, prompt: str) -> dict[str, Any]:
    if not evaluator.loaded:
        raise TCEError("InternVL3.5 evaluator is not loaded")
    import torch

    total_start = perf_counter()
    reset_peak_vram()
    pre_start = perf_counter()
    kwargs = evaluator.generation_kwargs()
    if evaluator.tokenizer.eos_token_id is None:
        raise TCEError("InternVL3.5 tokenizer has no EOS token ID")
    kwargs["pad_token_id"] = int(evaluator.tokenizer.eos_token_id)
    preprocess_time = perf_counter() - pre_start

    def _generate():
        with torch.inference_mode():
            # InternVL's remote-code chat API already accepts the pixel_values positional
            # argument used by the video path. Passing None invokes its supported text-only path.
            return evaluator.model.chat(
                evaluator.tokenizer, None, prompt, kwargs,
                history=None, return_history=False,
            )

    response, inference_time = evaluator.timed(_generate)
    if isinstance(response, tuple):
        response = response[0]
    return evaluator.finalize(
        raw_response=str(response).strip(),
        preprocess_time_sec=preprocess_time,
        inference_time_sec=inference_time,
        total_time_sec=perf_counter() - total_start,
    )


def _evaluate_text_only(evaluator, model_name: str, prompt: str) -> dict[str, Any]:
    if model_name == "qwen3":
        return _qwen_text_only(evaluator, prompt)
    if model_name == "internvl35":
        return _internvl_text_only(evaluator, prompt)
    raise TCEError(f"Unsupported text-only evaluator: {model_name}")


def _read_existing(config: Mapping[str, Any]) -> list[dict[str, str]]:
    path = raw_predictions_path(config)
    return read_csv_rows(path, RAW_FIELDS) if path.is_file() else []


def _persist(config: Mapping[str, Any], rows: Sequence[Mapping[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: (str(row.get("model", "")), str(row.get("target_id", ""))))
    write_csv_atomic(raw_predictions_path(config), RAW_FIELDS, ordered)


def _select_trials(
    config: Mapping[str, Any], *, target_id: str | None = None, limit: int | None = None,
) -> list[dict[str, str]]:
    rows = construct_text_only_trials(config)
    if target_id:
        rows = [row for row in rows if row["target_id"] == target_id]
        if not rows:
            raise TCEError(f"Unknown target_id: {target_id}")
    if limit is not None:
        if limit <= 0:
            raise TCEError("--limit must be positive")
        rows = rows[:limit]
    return rows


def run_text_only(
    config: Mapping[str, Any], *, model_name: str, target_id: str | None = None,
    limit: int | None = None, force: bool = False,
) -> dict[str, int]:
    if model_name not in evaluator_names():
        raise TCEError(f"Unknown evaluator {model_name!r}")
    validate_text_only(config)
    trials = _select_trials(config, target_id=target_id, limit=limit)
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
                "model": model_name,
                "model_id": evaluator.model_id,
                "model_revision": evaluator.revision,
                "trial_id": trial["trial_id"],
                "target_id": trial["target_id"],
                "source_id": trial["source_id"],
                "condition": CONDITION,
                "frame_count": "0",
                "effective_sampling_fps": "",
                "model_input_fps": "",
                "prompt_id": PROMPT_ID,
            }
            try:
                prompt = build_text_only_prompt(trial)
                result = _evaluate_text_only(evaluator, model_name, prompt)
                row = {
                    **base,
                    "raw_response": result["raw_response"],
                    "parsed_choice": result["parsed_choice"],
                    "valid_parse": str(bool(result["valid_parse"])).lower(),
                    "runtime_success": "true",
                    "error_type": "", "error_message": "",
                    "preprocess_time_sec": format_float(result["preprocess_time_sec"]),
                    "inference_time_sec": format_float(result["inference_time_sec"]),
                    "total_time_sec": format_float(result["total_time_sec"]),
                    "peak_vram_mb": "" if result["peak_vram_mb"] is None else format_float(result["peak_vram_mb"]),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:
                row = {
                    **base,
                    "raw_response": "", "parsed_choice": "", "valid_parse": "false", "runtime_success": "false",
                    "error_type": type(exc).__name__, "error_message": str(exc),
                    "preprocess_time_sec": "", "inference_time_sec": "", "total_time_sec": "",
                    "peak_vram_mb": "", "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                by_key[key] = row
                _persist(config, list(by_key.values()))
                raise TCEError(f"{model_name} text-only control failed on {trial['target_id']}: {exc}") from exc
            by_key[key] = row
            _persist(config, list(by_key.values()))
            completed += 1
            progress.update(index=index)
    finally:
        progress.finish()
        evaluator.unload()
    return {"selected": len(trials), "completed": completed, "skipped": skipped}


def score_text_only(config: Mapping[str, Any]) -> Path:
    path = raw_predictions_path(config)
    if not path.is_file():
        raise TCEError(f"No text-only raw predictions found: {path}")
    raw = read_csv_rows(path, RAW_FIELDS)
    out = score_control_rows(config, raw, output_path=scores_path(config))
    print(f"text-only scores: {len(raw)} rows -> {out}")
    return out


def analyze_text_only(config: Mapping[str, Any], *, require_all: bool = True) -> dict[str, Path]:
    score_path = scores_path(config)
    if not score_path.is_file():
        score_text_only(config)
    rows = read_csv_rows(score_path, CONTROL_SCORE_FIELDS)
    target_ids = [row["target_id"] for row in load_targets(config)]
    target_set = set(target_ids)
    complete: list[str] = []
    for model in evaluator_names():
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_set]
        if (
            len(group) == len(target_ids)
            and {row["target_id"] for row in group} == target_set
            and all(row["runtime_success"].lower() == "true" and row["correct"] != "" for row in group)
        ):
            complete.append(model)
    if require_all and set(complete) != set(evaluator_names()):
        missing = sorted(set(evaluator_names()) - set(complete))
        raise TCEError(f"Text-only analysis requires complete successful predictions for both evaluators; missing={missing}")
    if not complete:
        raise TCEError("No evaluator has a complete text-only control result")

    main = main_scores(config)
    main_lookup = {(row["model"], row["target_id"], row["condition"]): row for row in main}
    text_lookup = {(row["model"], row["target_id"]): row for row in rows}
    resamples, confidence, seed = bootstrap_settings(config)
    payload: dict[str, Any] = {
        "control": CONDITION,
        "ci_method": CONTROL_CI_METHOD,
        "bootstrap": {
            "resamples": resamples,
            "confidence_level": confidence,
            "seed": seed,
            "resampling_unit": "target/source_video",
            "pairing": "paired target-level vectors",
        },
        "models": {},
    }
    lines = [
        "# Text-only answer-choice control",
        "",
        "No frames, video/image tokens, source metadata, category labels, or target-time sentence are provided to either evaluator.",
        "",
        "| Model | Text-only accuracy (95% BCa CI) | ITE accuracy | ITE-text-only (95% BCa CI) |",
        "|---|---:|---:|---:|",
    ]
    table_rows: list[str] = []
    note_lines: list[str] = []
    for model in complete:
        text = np.asarray([int(text_lookup[(model, tid)]["correct"]) for tid in target_ids], dtype=float)
        ite = np.asarray([int(main_lookup[(model, tid, "ITE")]["correct"]) for tid in target_ids], dtype=float)
        text_low, text_high = bca_mean(text, config)
        delta, low, high = paired_bca(ite, text, config)
        wr, rw = transition_counts(text, ite)
        valid = sum(text_lookup[(model, tid)]["valid_parse"].lower() == "true" for tid in target_ids)
        correct_targets = [tid for tid in target_ids if int(text_lookup[(model, tid)]["correct"]) == 1]
        payload["models"][model] = {
            "n": len(target_ids),
            "text_only": {
                "accuracy": float(text.mean()), "ci_lower": text_low, "ci_upper": text_high,
                "valid": valid, "nonconforming": len(target_ids) - valid,
                "correct_target_ids": correct_targets,
            },
            "ite_accuracy": float(ite.mean()),
            "ITE_minus_text_only": {
                "difference": delta, "ci_lower": low, "ci_upper": high,
                "wrong_to_right": wr, "right_to_wrong": rw,
            },
        }
        table_rows.append(
            f"| {model} | {100*text.mean():.2f}% [{100*text_low:.2f}, {100*text_high:.2f}] | "
            f"{100*ite.mean():.2f}% | {100*delta:+.2f} pp [{100*low:+.2f}, {100*high:+.2f}] |"
        )
        note_lines += [
            "",
            f"- {model}: valid/nonconforming={valid}/{len(target_ids)-valid}; text-only→ITE wrong→right={wr}, right→wrong={rw}.",
            f"- {model}: target-level correctness is retained in `scores.csv` (and `statistics.json` lists the text-only-correct target IDs).",
        ]

    lines += table_rows + [""] + note_lines

    root = text_only_root(config)
    stats_path = root / "statistics.json"
    summary_path = root / "summary.md"
    stats_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"text-only analysis -> {root}")
    return {"statistics": stats_path, "summary": summary_path}
