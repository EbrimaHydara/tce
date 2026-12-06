"""Fixed-option paired trial construction for ITE/CTX1/CTX2/CTX3."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .common import CONDITIONS, PROMPT_ID, TCEError, derive_seed, metadata_root, project_seed, read_csv_rows, stable_id, write_csv_atomic
from .contexts import construct_contexts
from .targets import load_targets

SAMPLING_FPS = 4
DISTRACTOR_FIELDS = (
    "target_id", "original", "generated_distractor_1", "generated_distractor_2", "human_status",
    "human_distractor_1", "human_distractor_2", "final_distractor_1", "final_distractor_2",
    "generator_model", "generator_revision", "generation_prompt_version", "generation_seed",
)
TRIAL_FIELDS = (
    "trial_id", "target_id", "source_id", "condition", "visible_start_sec", "visible_end_sec",
    "target_start_in_input_sec", "target_end_in_input_sec", "sampling_fps", "option_a", "option_b",
    "option_c", "correct_option", "option_seed", "prompt_id",
)


def load_distractors(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    rows = read_csv_rows(metadata_root(config) / "distractors.csv", DISTRACTOR_FIELDS)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        tid = row["target_id"]
        if tid in result:
            raise TCEError(f"Duplicate distractor row for {tid}")
        if row["human_status"] not in {"approved", "edited"}:
            raise TCEError(f"Distractor set for {tid} is not human approved")
        if not row["original"].strip() or not row["final_distractor_1"].strip() or not row["final_distractor_2"].strip():
            raise TCEError(f"Distractor set for {tid} is incomplete")
        result[tid] = row
    return result


def assign_options(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    targets = load_targets(config)
    distractors = load_distractors(config)
    seed = project_seed(config)
    letters = ("A", "B", "C")
    offset = seed % 3
    assignments: dict[str, dict[str, str]] = {}
    for index, target in enumerate(targets):
        tid = target["target_id"]
        if tid not in distractors:
            raise TCEError(f"Target {tid} has no approved distractor set")
        d = distractors[tid]
        correct = letters[(index + offset) % 3]
        remaining = [letter for letter in letters if letter != correct]
        option_seed = derive_seed(seed, tid, "options")
        d1_letter, d2_letter = (remaining[1], remaining[0]) if option_seed % 2 else (remaining[0], remaining[1])
        values = {correct: d["original"], d1_letter: d["final_distractor_1"], d2_letter: d["final_distractor_2"]}
        assignments[tid] = {
            "option_a": values["A"], "option_b": values["B"], "option_c": values["C"],
            "correct_option": correct, "option_seed": str(option_seed),
        }
    counts = {letter: sum(row["correct_option"] == letter for row in assignments.values()) for letter in letters}
    if counts != {"A": 157, "B": 156, "C": 156}:
        raise TCEError(f"Correct-option balance changed unexpectedly: {counts}")
    return assignments


def construct_trials(config: Mapping[str, Any]) -> list[dict[str, str]]:
    targets = load_targets(config)
    contexts = {(row["target_id"], row["condition"]): row for row in construct_contexts(config)}
    options = assign_options(config)
    rows: list[dict[str, str]] = []
    for target in targets:
        tid = target["target_id"]
        for condition in CONDITIONS:
            ctx = contexts[(tid, condition)]
            rows.append({
                "trial_id": stable_id("trl", tid, condition, SAMPLING_FPS, PROMPT_ID),
                "target_id": tid, "source_id": target["source_id"], "condition": condition,
                "visible_start_sec": ctx["visible_start_sec"], "visible_end_sec": ctx["visible_end_sec"],
                "target_start_in_input_sec": ctx["target_start_in_input_sec"],
                "target_end_in_input_sec": ctx["target_end_in_input_sec"],
                "sampling_fps": str(SAMPLING_FPS), **options[tid], "prompt_id": PROMPT_ID,
            })
    return rows


def build_main_trials(config: Mapping[str, Any]) -> Path:
    output = metadata_root(config) / "trials.csv"
    write_csv_atomic(output, TRIAL_FIELDS, construct_trials(config))
    return output


def load_main_trials(config: Mapping[str, Any]) -> list[dict[str, str]]:
    rows = read_csv_rows(metadata_root(config) / "trials.csv", TRIAL_FIELDS)
    expected = len(load_targets(config)) * len(CONDITIONS)
    if len(rows) != expected:
        raise TCEError(f"Expected {expected} trials, found {len(rows)}")
    if any(row["sampling_fps"] != str(SAMPLING_FPS) for row in rows):
        raise TCEError(f"trials.csv must use the fixed {SAMPLING_FPS} fps sampling rate")
    return rows
