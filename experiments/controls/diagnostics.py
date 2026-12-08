"""Read-only cross-study diagnostics spanning the frozen main study and Group A controls."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import CONDITIONS, TCEError, format_float, metadata_root, read_csv_rows, write_csv_atomic
from data.processes.contexts import CONTEXT_FIELDS
from data.processes.frames import FRAME_FIELDS
from data.processes.targets import load_targets
from experiments.controls.common import (
    CONTROL_CI_METHOD,
    CONTROL_SCORE_FIELDS,
    bca_mean,
    fmt,
    main_scores,
    paired_bca,
    results_root,
    transition_counts,
)
from experiments.controls.frame_matched import (
    RAW_FIELDS as FM_RAW_FIELDS,
    raw_predictions_path as fm_raw_path,
    score_frame_matched,
    scores_path as fm_scores_path,
)
from experiments.controls.text_only import (
    RAW_FIELDS as TEXT_RAW_FIELDS,
    raw_predictions_path as text_raw_path,
    score_text_only,
    scores_path as text_scores_path,
)
from experiments.runner import RAW_FIELDS as MAIN_RAW_FIELDS, raw_predictions_path as main_raw_predictions_path
from models.registry import evaluator_names

TRANSITION_FIELDS = (
    "model", "comparison", "target_id", "from_condition", "to_condition",
    "from_correct", "to_correct", "transition",
)
MCNEMAR_FIELDS = (
    "model", "comparison", "n_targets", "wrong_to_right", "right_to_wrong",
    "net", "total_changed", "discordant", "exact_two_sided_p",
)
NONCONFORMING_FIELDS = (
    "model", "comparison", "n_targets", "wrong_to_right",
    "wrong_to_right_from_runtime_successful_nonconforming_start",
    "start_conforming_n", "start_conforming_accuracy",
    "end_conforming_n", "end_conforming_accuracy", "main_scoring_rule",
)
DURATION_FIELDS = (
    "split_name", "duration_group", "cutoff_sec", "model", "n_targets",
    "mean_target_duration_sec", "mean_ite_frames", "mean_ctx1_frames",
    "ite_accuracy", "ctx1_accuracy", "ctx1_minus_ite", "delta_ci_lower",
    "delta_ci_upper", "ci_method",
)
TABLE_V_FIELDS = (
    "model", "duration_group", "n_targets", "existing_delta_ci_lower",
    "existing_delta_ci_upper", "recomputed_delta_ci_lower", "recomputed_delta_ci_upper",
    "lower_matches_evidence", "upper_matches_evidence", "matches_evidence",
)
EXPANSION_FIELDS = (
    "condition", "mean_visible_duration_sec", "previous_condition",
    "absolute_expansion_sec", "relative_expansion_percent",
)
CONTROL_COMPARISON_FIELDS = (
    "model", "n_targets",
    "text_only_accuracy", "text_only_ci_lower", "text_only_ci_upper",
    "ite_accuracy", "ite_ci_lower", "ite_ci_upper",
    "frame_matched_accuracy", "frame_matched_ci_lower", "frame_matched_ci_upper",
    "ctx1_accuracy", "ctx1_ci_lower", "ctx1_ci_upper",
    "ite_minus_text_only", "ite_minus_text_only_ci_lower", "ite_minus_text_only_ci_upper",
    "frame_matched_minus_ite", "frame_matched_minus_ite_ci_lower", "frame_matched_minus_ite_ci_upper",
    "ctx1_minus_frame_matched", "ctx1_minus_frame_matched_ci_lower", "ctx1_minus_frame_matched_ci_upper",
    "ci_method",
)


def diagnostics_root(config: Mapping[str, Any]) -> Path:
    path = results_root(config) / "diagnostics"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _exact_mcnemar_p(wrong_to_right: int, right_to_wrong: int) -> float:
    """Two-sided exact McNemar p-value via the Binomial(n, 0.5) discordant null."""
    b = int(wrong_to_right)
    c = int(right_to_wrong)
    if b < 0 or c < 0:
        raise TCEError("McNemar discordant counts cannot be negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def _transition_label(before: int, after: int) -> str:
    if before == 0 and after == 1:
        return "wrong_to_right"
    if before == 1 and after == 0:
        return "right_to_wrong"
    if before == 1 and after == 1:
        return "unchanged_right"
    return "unchanged_wrong"


def _main_lookup(rows: Sequence[Mapping[str, str]]) -> dict[tuple[str, str, str], Mapping[str, str]]:
    return {(row["model"], row["target_id"], row["condition"]): row for row in rows}


def _validate_main_complete(config: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> None:
    target_ids = {row["target_id"] for row in load_targets(config)}
    expected = len(target_ids) * len(CONDITIONS)
    for model in evaluator_names():
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_ids]
        if len(group) != expected:
            raise TCEError(f"Diagnostics require {expected} frozen main score rows for {model}; found {len(group)}")
        if any(row["runtime_success"].lower() != "true" or row["correct"] == "" for row in group):
            raise TCEError(f"Frozen main scores contain runtime failures for {model}")


def _load_complete_control_scores(
    config: Mapping[str, Any], *, kind: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if kind == "frame_matched":
        score_path = fm_scores_path(config)
        raw_path = fm_raw_path(config)
        raw_fields = FM_RAW_FIELDS
        scorer = score_frame_matched
    elif kind == "text_only":
        score_path = text_scores_path(config)
        raw_path = text_raw_path(config)
        raw_fields = TEXT_RAW_FIELDS
        scorer = score_text_only
    else:
        raise TCEError(f"Unknown control kind: {kind}")
    if not score_path.is_file():
        if not raw_path.is_file():
            raise TCEError(f"Diagnostics require completed {kind} outputs; missing {raw_path}")
        scorer(config)
    rows = read_csv_rows(score_path, CONTROL_SCORE_FIELDS)
    raw = read_csv_rows(raw_path, raw_fields)
    target_ids = {row["target_id"] for row in load_targets(config)}
    for model in evaluator_names():
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_ids]
        if len(group) != len(target_ids) or {row["target_id"] for row in group} != target_ids:
            raise TCEError(
                f"Diagnostics require one complete {kind} score per target for {model}; found {len(group)}"
            )
        if any(row["runtime_success"].lower() != "true" or row["correct"] == "" for row in group):
            raise TCEError(f"Diagnostics cannot proceed: {kind} has runtime failures for {model}")
    return rows, raw


def _vector(
    lookup: Mapping[tuple[str, str, str], Mapping[str, str]],
    *, model: str, target_ids: Sequence[str], condition: str,
) -> np.ndarray:
    return np.asarray([int(lookup[(model, tid, condition)]["correct"]) for tid in target_ids], dtype=float)


def _control_vector(
    lookup: Mapping[tuple[str, str], Mapping[str, str]], *, model: str, target_ids: Sequence[str],
) -> np.ndarray:
    return np.asarray([int(lookup[(model, tid)]["correct"]) for tid in target_ids], dtype=float)


def _duration_rows(
    config: Mapping[str, Any], *, main_lookup: Mapping[tuple[str, str, str], Mapping[str, str]],
    target_ids: Sequence[str], target_by_id: Mapping[str, Mapping[str, str]],
    frame_counts: Counter,
) -> list[dict[str, str]]:
    actual_median = float(median([float(target_by_id[tid]["duration_sec"]) for tid in target_ids]))
    split_defs = (
        ("table_v_2s", 2.0, lambda value: "<=2.0s" if value <= 2.0 else ">2.0s"),
        (
            "median_duration",
            actual_median,
            lambda value: f"<={actual_median:g}s" if value <= actual_median else f">{actual_median:g}s",
        ),
    )
    rows: list[dict[str, str]] = []
    for split_name, cutoff, label_fn in split_defs:
        labels = [label_fn(float(target_by_id[tid]["duration_sec"])) for tid in target_ids]
        for group_name in dict.fromkeys(labels):
            group_ids = [tid for tid, label in zip(target_ids, labels) if label == group_name]
            if len(group_ids) < 2:
                raise TCEError(f"Duration split {split_name}/{group_name} has fewer than two targets")
            mean_duration = float(np.mean([float(target_by_id[tid]["duration_sec"]) for tid in group_ids]))
            mean_ite_frames = float(np.mean([frame_counts[(tid, "ITE")] for tid in group_ids]))
            mean_ctx1_frames = float(np.mean([frame_counts[(tid, "CTX1")] for tid in group_ids]))
            for model in evaluator_names():
                ite = _vector(main_lookup, model=model, target_ids=group_ids, condition="ITE")
                ctx1 = _vector(main_lookup, model=model, target_ids=group_ids, condition="CTX1")
                delta, low, high = paired_bca(ctx1, ite, config)
                rows.append({
                    "split_name": split_name,
                    "duration_group": group_name,
                    "cutoff_sec": fmt(cutoff),
                    "model": model,
                    "n_targets": str(len(group_ids)),
                    "mean_target_duration_sec": fmt(mean_duration),
                    "mean_ite_frames": fmt(mean_ite_frames),
                    "mean_ctx1_frames": fmt(mean_ctx1_frames),
                    "ite_accuracy": fmt(float(ite.mean())),
                    "ctx1_accuracy": fmt(float(ctx1.mean())),
                    "ctx1_minus_ite": fmt(delta),
                    "delta_ci_lower": fmt(low),
                    "delta_ci_upper": fmt(high),
                    "ci_method": CONTROL_CI_METHOD,
                })
    return rows


def _table_v_verification(config: Mapping[str, Any], duration_rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    existing_path = results_root(config) / "evidence" / "duration_stratified.csv"
    if not existing_path.is_file():
        raise TCEError(f"Existing Table V evidence input is missing: {existing_path}")
    existing = read_csv_rows(existing_path)
    recomputed = {
        (row["model"], row["duration_group"]): row
        for row in duration_rows if row["split_name"] == "table_v_2s"
    }
    rows: list[dict[str, str]] = []
    for old in existing:
        key = (old["model"], old["duration_group"])
        new = recomputed.get(key)
        if new is None:
            raise TCEError(f"Missing recomputed Table V stratum: {key}")
        lower_match = old["delta_ci_lower"] == new["delta_ci_lower"]
        upper_match = old["delta_ci_upper"] == new["delta_ci_upper"]
        rows.append({
            "model": old["model"],
            "duration_group": old["duration_group"],
            "n_targets": new["n_targets"],
            "existing_delta_ci_lower": old["delta_ci_lower"],
            "existing_delta_ci_upper": old["delta_ci_upper"],
            "recomputed_delta_ci_lower": new["delta_ci_lower"],
            "recomputed_delta_ci_upper": new["delta_ci_upper"],
            "lower_matches_evidence": str(lower_match).lower(),
            "upper_matches_evidence": str(upper_match).lower(),
            "matches_evidence": str(lower_match and upper_match).lower(),
        })
    return rows


def _relative_expansion(config: Mapping[str, Any]) -> list[dict[str, str]]:
    contexts = read_csv_rows(metadata_root(config) / "contexts.csv", CONTEXT_FIELDS)
    means: dict[str, float] = {}
    for condition in CONDITIONS:
        durations = [
            float(row["visible_end_sec"]) - float(row["visible_start_sec"])
            for row in contexts if row["condition"] == condition
        ]
        if not durations:
            raise TCEError(f"No frozen context durations found for {condition}")
        means[condition] = float(np.mean(durations))
    rows: list[dict[str, str]] = []
    previous = ""
    for condition in CONDITIONS:
        if not previous:
            absolute = 0.0
            percent = 0.0
        else:
            absolute = means[condition] - means[previous]
            percent = 100.0 * absolute / means[previous]
        rows.append({
            "condition": condition,
            "mean_visible_duration_sec": fmt(means[condition]),
            "previous_condition": previous,
            "absolute_expansion_sec": fmt(absolute),
            "relative_expansion_percent": fmt(percent),
        })
        previous = condition
    return rows


def _timing_note(config: Mapping[str, Any], fm_rows: Sequence[Mapping[str, str]]) -> str:
    qwen_fps = [float(row["model_input_fps"]) for row in fm_rows if row["model"] == "qwen3" and row["model_input_fps"]]
    qwen_range = "not yet recorded"
    if qwen_fps:
        qwen_range = f"{min(qwen_fps):.4f}–{max(qwen_fps):.4f} fps across completed targets"
    return "\n".join([
        "# Timing / input-semantics audit",
        "",
        "- **Qwen3-VL, frozen main study:** the evaluator receives the ordered canonical video frames with `sample_fps=4` and `raw_fps=4`. No explicit per-frame timestamps are supplied. The text prompt supplies only the target interval in input-relative seconds.",
        "- **InternVL3.5, frozen main study:** the evaluator receives one image patch per canonical frame as ordered labels `Frame1`, `Frame2`, … followed by the same text prompt. The adapter does not pass FPS or per-frame timestamps to `model.chat`; its `sampling_fps` argument is not used to construct model input.",
        "- **Qwen3-VL, frame-matched control:** the canonical target-only density is `matched_CTX1_count / target_duration`. Because Qwen temporal patching duplicates the final frame when the canonical count is odd, the control passes `qwen_processor_frame_count / target_duration` as the video FPS so the processor-level frame sequence still spans the target duration rather than an artificially longer clip. No per-frame timestamps are supplied. Recorded model-input FPS range: " + qwen_range + ".",
        "- **InternVL3.5, frame-matched control:** it receives only the denser ordered target-only numbered frames. The control does not add FPS, timestamps, or other timing metadata that InternVL did not receive in the main study.",
        "- **Text-only control:** neither evaluator receives image/video content or timing metadata.",
        "",
        "These statements describe the implemented adapter/control paths and do not alter the frozen main-study input semantics.",
        "",
    ])


def generate_diagnostics(config: Mapping[str, Any]) -> dict[str, Path]:
    root = diagnostics_root(config)
    main = main_scores(config)
    _validate_main_complete(config, main)
    main_raw_path = main_raw_predictions_path(config)
    if not main_raw_path.is_file():
        raise TCEError(f"Frozen main raw predictions are missing: {main_raw_path}")
    main_raw = read_csv_rows(main_raw_path, MAIN_RAW_FIELDS)
    fm, fm_raw = _load_complete_control_scores(config, kind="frame_matched")
    text_rows, text_raw = _load_complete_control_scores(config, kind="text_only")
    # Explicitly consume all raw-output layers as part of the diagnostic verification contract.
    if not main_raw or not fm_raw or not text_raw:
        raise TCEError("Diagnostics require non-empty frozen-main, frame-matched, and text-only raw predictions")

    targets = load_targets(config)
    target_ids = [row["target_id"] for row in targets]
    target_by_id = {row["target_id"]: row for row in targets}
    main_lookup = _main_lookup(main)
    main_raw_lookup = {(row["model"], row["target_id"], row["condition"]): row for row in main_raw}
    fm_lookup = {(row["model"], row["target_id"]): row for row in fm}
    text_lookup = {(row["model"], row["target_id"]): row for row in text_rows}

    # Target-level transition rows preserve inspectable target IDs.
    transition_rows: list[dict[str, str]] = []
    mcnemar_rows: list[dict[str, str]] = []
    adjacent = (("ITE", "CTX1"), ("CTX1", "CTX2"), ("CTX2", "CTX3"))
    for model in evaluator_names():
        for before_cond, after_cond in adjacent:
            before = _vector(main_lookup, model=model, target_ids=target_ids, condition=before_cond)
            after = _vector(main_lookup, model=model, target_ids=target_ids, condition=after_cond)
            wr, rw = transition_counts(before, after)
            comparison = f"{before_cond}_to_{after_cond}"
            for tid, before_value, after_value in zip(target_ids, before.astype(int), after.astype(int)):
                transition_rows.append({
                    "model": model,
                    "comparison": comparison,
                    "target_id": tid,
                    "from_condition": before_cond,
                    "to_condition": after_cond,
                    "from_correct": str(int(before_value)),
                    "to_correct": str(int(after_value)),
                    "transition": _transition_label(int(before_value), int(after_value)),
                })
            mcnemar_rows.append({
                "model": model,
                "comparison": comparison,
                "n_targets": str(len(target_ids)),
                "wrong_to_right": str(wr),
                "right_to_wrong": str(rw),
                "net": str(wr - rw),
                "total_changed": str(wr + rw),
                "discordant": str(wr + rw),
                "exact_two_sided_p": fmt(_exact_mcnemar_p(wr, rw)),
            })

    transition_path = root / "transitions.csv"
    mcnemar_path = root / "mcnemar.csv"
    write_csv_atomic(transition_path, TRANSITION_FIELDS, transition_rows)
    write_csv_atomic(mcnemar_path, MCNEMAR_FIELDS, mcnemar_rows)

    # Qwen ITE -> CTX1 nonconforming-start diagnostic.
    qwen = "qwen3"
    ite = _vector(main_lookup, model=qwen, target_ids=target_ids, condition="ITE")
    ctx1 = _vector(main_lookup, model=qwen, target_ids=target_ids, condition="CTX1")
    wr, _ = transition_counts(ite, ctx1)
    gain_ids = [tid for tid, a, b in zip(target_ids, ite.astype(int), ctx1.astype(int)) if a == 0 and b == 1]
    started_nonconforming = sum(
        main_raw_lookup[(qwen, tid, "ITE")]["runtime_success"].lower() == "true"
        and main_raw_lookup[(qwen, tid, "ITE")]["valid_parse"].lower() != "true"
        for tid in gain_ids
    )
    ite_rows = [main_lookup[(qwen, tid, "ITE")] for tid in target_ids]
    ctx_rows = [main_lookup[(qwen, tid, "CTX1")] for tid in target_ids]
    ite_conforming = [row for row in ite_rows if row["runtime_success"].lower() == "true" and row["valid_parse"].lower() == "true"]
    ctx_conforming = [row for row in ctx_rows if row["runtime_success"].lower() == "true" and row["valid_parse"].lower() == "true"]
    nonconforming_rows = [{
        "model": qwen,
        "comparison": "ITE_to_CTX1",
        "n_targets": str(len(target_ids)),
        "wrong_to_right": str(wr),
        "wrong_to_right_from_runtime_successful_nonconforming_start": str(started_nonconforming),
        "start_conforming_n": str(len(ite_conforming)),
        "start_conforming_accuracy": fmt(np.mean([int(row["correct"]) for row in ite_conforming])),
        "end_conforming_n": str(len(ctx_conforming)),
        "end_conforming_accuracy": fmt(np.mean([int(row["correct"]) for row in ctx_conforming])),
        "main_scoring_rule": "nonconforming_successful_outputs_count_as_incorrect",
    }]
    nonconforming_path = root / "nonconforming_transitions.csv"
    write_csv_atomic(nonconforming_path, NONCONFORMING_FIELDS, nonconforming_rows)

    frame_rows = read_csv_rows(metadata_root(config) / "frame_sampling.csv", FRAME_FIELDS)
    frame_counts = Counter((row["target_id"], row["condition"]) for row in frame_rows)
    duration_rows = _duration_rows(
        config, main_lookup=main_lookup, target_ids=target_ids, target_by_id=target_by_id,
        frame_counts=frame_counts,
    )
    duration_path = root / "duration_splits.csv"
    write_csv_atomic(duration_path, DURATION_FIELDS, duration_rows)

    verification_rows = _table_v_verification(config, duration_rows)
    table_v_path = root / "table_v_verification.csv"
    write_csv_atomic(table_v_path, TABLE_V_FIELDS, verification_rows)

    expansion_rows = _relative_expansion(config)
    expansion_path = root / "relative_expansion.csv"
    write_csv_atomic(expansion_path, EXPANSION_FIELDS, expansion_rows)

    # Cross-control manuscript-facing comparisons.
    comparison_rows: list[dict[str, str]] = []
    for model in evaluator_names():
        text_vec = _control_vector(text_lookup, model=model, target_ids=target_ids)
        ite_vec = _vector(main_lookup, model=model, target_ids=target_ids, condition="ITE")
        fm_vec = _control_vector(fm_lookup, model=model, target_ids=target_ids)
        ctx1_vec = _vector(main_lookup, model=model, target_ids=target_ids, condition="CTX1")
        text_ci = bca_mean(text_vec, config)
        ite_ci = bca_mean(ite_vec, config)
        fm_ci = bca_mean(fm_vec, config)
        ctx_ci = bca_mean(ctx1_vec, config)
        ite_text = paired_bca(ite_vec, text_vec, config)
        fm_ite = paired_bca(fm_vec, ite_vec, config)
        ctx_fm = paired_bca(ctx1_vec, fm_vec, config)
        comparison_rows.append({
            "model": model,
            "n_targets": str(len(target_ids)),
            "text_only_accuracy": fmt(text_vec.mean()),
            "text_only_ci_lower": fmt(text_ci[0]), "text_only_ci_upper": fmt(text_ci[1]),
            "ite_accuracy": fmt(ite_vec.mean()), "ite_ci_lower": fmt(ite_ci[0]), "ite_ci_upper": fmt(ite_ci[1]),
            "frame_matched_accuracy": fmt(fm_vec.mean()),
            "frame_matched_ci_lower": fmt(fm_ci[0]), "frame_matched_ci_upper": fmt(fm_ci[1]),
            "ctx1_accuracy": fmt(ctx1_vec.mean()), "ctx1_ci_lower": fmt(ctx_ci[0]), "ctx1_ci_upper": fmt(ctx_ci[1]),
            "ite_minus_text_only": fmt(ite_text[0]),
            "ite_minus_text_only_ci_lower": fmt(ite_text[1]), "ite_minus_text_only_ci_upper": fmt(ite_text[2]),
            "frame_matched_minus_ite": fmt(fm_ite[0]),
            "frame_matched_minus_ite_ci_lower": fmt(fm_ite[1]), "frame_matched_minus_ite_ci_upper": fmt(fm_ite[2]),
            "ctx1_minus_frame_matched": fmt(ctx_fm[0]),
            "ctx1_minus_frame_matched_ci_lower": fmt(ctx_fm[1]), "ctx1_minus_frame_matched_ci_upper": fmt(ctx_fm[2]),
            "ci_method": CONTROL_CI_METHOD,
        })
    controls_path = root / "control_comparisons.csv"
    write_csv_atomic(controls_path, CONTROL_COMPARISON_FIELDS, comparison_rows)

    timing_path = root / "timing_input_notes.md"
    timing_path.write_text(_timing_note(config, fm), encoding="utf-8")

    actual_median = float(median([float(row["duration_sec"]) for row in targets]))
    qwen_gt2 = next(
        row for row in verification_rows if row["model"] == "qwen3" and row["duration_group"] == ">2.0s"
    )
    expansion = {row["condition"]: row for row in expansion_rows}
    lines = [
        "# Cross-study diagnostics",
        "",
        "This package reads the frozen ITE/CTX1/CTX2/CTX3 study plus the two isolated Group A controls. It does not write to frozen main-study files.",
        "",
        "## Adjacent-condition transitions and exact McNemar checks",
        "",
        "| Model | Comparison | Wrong→right | Right→wrong | Net | Exact two-sided p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in mcnemar_rows:
        lines.append(
            f"| {row['model']} | {row['comparison']} | {row['wrong_to_right']} | {row['right_to_wrong']} | "
            f"{int(row['net']):+d} | {float(row['exact_two_sided_p']):.6f} |"
        )
    nc = nonconforming_rows[0]
    lines += [
        "",
        "Exact McNemar values are sensitivity diagnostics; the primary paired BCa estimation analysis remains unchanged.",
        "",
        "## Qwen nonconforming-transition diagnostic",
        "",
        f"Qwen ITE→CTX1 has {nc['wrong_to_right']} wrong→right transitions; {nc['wrong_to_right_from_runtime_successful_nonconforming_start']} began from runtime-successful but nonconforming ITE outputs. "
        f"Conforming-only accuracy is {100*float(nc['start_conforming_accuracy']):.2f}% for ITE (n={nc['start_conforming_n']}) and {100*float(nc['end_conforming_accuracy']):.2f}% for CTX1 (n={nc['end_conforming_n']}). The frozen main scoring rule still counts successful nonconforming outputs as incorrect.",
        "",
        "## Table V interval verification and duration split",
        "",
        f"The actual median target duration is {actual_median:g} s. `duration_splits.csv` contains both the existing ≤2 s/>2 s split and an exploratory ≤median/>median split.",
        f"For Qwen >2 s, the independently recomputed CTX1−ITE upper BCa endpoint is {100*float(qwen_gt2['recomputed_delta_ci_upper']):+.2f} pp; existing evidence is {100*float(qwen_gt2['existing_delta_ci_upper']):+.2f} pp; match={qwen_gt2['matches_evidence']}.",
        "",
        "## Relative temporal expansion",
        "",
        f"Mean visible durations are ITE {float(expansion['ITE']['mean_visible_duration_sec']):.2f} s, CTX1 {float(expansion['CTX1']['mean_visible_duration_sec']):.2f} s "
        f"({float(expansion['CTX1']['relative_expansion_percent']):+.1f}% vs ITE), CTX2 {float(expansion['CTX2']['mean_visible_duration_sec']):.2f} s "
        f"({float(expansion['CTX2']['relative_expansion_percent']):+.1f}% vs CTX1), and CTX3 {float(expansion['CTX3']['mean_visible_duration_sec']):.2f} s "
        f"({float(expansion['CTX3']['relative_expansion_percent']):+.1f}% vs CTX2).",
        "",
        "## Cross-control comparison",
        "",
        "| Model | Text-only | ITE | Frame-matched ITE | CTX1 | ITE−text-only (95% BCa CI) | FM−ITE (95% BCa CI) | CTX1−FM (95% BCa CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        lines.append(
            f"| {row['model']} | {100*float(row['text_only_accuracy']):.2f}% | {100*float(row['ite_accuracy']):.2f}% | "
            f"{100*float(row['frame_matched_accuracy']):.2f}% | {100*float(row['ctx1_accuracy']):.2f}% | "
            f"{100*float(row['ite_minus_text_only']):+.2f} pp [{100*float(row['ite_minus_text_only_ci_lower']):+.2f}, {100*float(row['ite_minus_text_only_ci_upper']):+.2f}] | "
            f"{100*float(row['frame_matched_minus_ite']):+.2f} pp [{100*float(row['frame_matched_minus_ite_ci_lower']):+.2f}, {100*float(row['frame_matched_minus_ite_ci_upper']):+.2f}] | "
            f"{100*float(row['ctx1_minus_frame_matched']):+.2f} pp [{100*float(row['ctx1_minus_frame_matched_ci_lower']):+.2f}, {100*float(row['ctx1_minus_frame_matched_ci_upper']):+.2f}] |"
        )
    lines += [
        "",
        "See `timing_input_notes.md` for the model-specific timing/input-semantics audit and `transitions.csv` for target-level transition IDs.",
    ]
    summary_path = root / "summary.md"
    summary_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    print(f"diagnostics -> {root}")
    return {
        "transitions": transition_path,
        "mcnemar": mcnemar_path,
        "nonconforming_transitions": nonconforming_path,
        "duration_splits": duration_path,
        "table_v_verification": table_v_path,
        "relative_expansion": expansion_path,
        "control_comparisons": controls_path,
        "timing_input_notes": timing_path,
        "summary": summary_path,
    }
