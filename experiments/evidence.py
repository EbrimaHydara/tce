"""Reviewer-facing V1 evidence derived only from finalized TCE metadata/results."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import CONDITIONS, TCEError, configured_path, format_float, metadata_root, read_csv_rows, write_csv_atomic
from data.processes.targets import load_targets
from data.processes.trials import TRIAL_FIELDS
from experiments.figures import generate_accuracy_figure
from experiments.scoring import SCORE_FIELDS
from experiments.statistics import _bootstrap_indices, bca_interval

DURATION_CUTOFF_SEC = 2.0
FRAME_FIELDS = (
    "target_id", "source_id", "condition", "sampling_fps", "grid_index",
    "grid_timestamp_sec", "native_frame_index", "native_frame_timestamp_sec",
    "is_target_interval", "sequence_index", "duplicate_grid_indices",
)
DURATION_FIELDS = (
    "model", "duration_group", "cutoff_sec", "n_targets", "mean_target_duration_sec",
    "mean_ite_frames", "mean_ctx1_frames", "ite_accuracy", "ite_ci_lower", "ite_ci_upper",
    "ctx1_accuracy", "ctx1_ci_lower", "ctx1_ci_upper", "ctx1_minus_ite",
    "delta_ci_lower", "delta_ci_upper", "gain", "loss", "ci_method",
)
DISCORDANT_FIELDS = (
    "model", "comparison", "n_targets", "gain", "loss", "net_gain", "delta_accuracy",
)
NONCONFORMING_FIELDS = (
    "model", "condition", "n_trials", "nonconforming", "rate",
)
INCREMENT_FIELDS = (
    "model", "comparison", "n_targets", "difference", "ci_lower", "ci_upper", "ci_method",
)
QUALITATIVE_FIELDS = (
    "pattern", "target_id", "crime_category", "duration_sec", "correct_option",
    "option_a", "option_b", "option_c", "internvl35_ite", "internvl35_ctx1",
    "qwen3_ite", "qwen3_ctx1",
)


def _fmt(value: float) -> str:
    return format_float(float(value))


def _score_matrix(
    rows: Sequence[Mapping[str, str]],
    *,
    model: str,
    target_ids: Sequence[str],
) -> np.ndarray:
    mapping = {(row["target_id"], row["condition"]): row for row in rows if row["model"] == model}
    matrix = np.zeros((len(target_ids), len(CONDITIONS)), dtype=np.float64)
    for i, target_id in enumerate(target_ids):
        for j, condition in enumerate(CONDITIONS):
            row = mapping.get((target_id, condition))
            if row is None:
                raise TCEError(f"Missing score for evidence analysis: {model}/{target_id}/{condition}")
            if row["runtime_success"].lower() != "true" or row["correct"] == "":
                raise TCEError(f"Runtime failure blocks evidence analysis: {model}/{target_id}/{condition}")
            matrix[i, j] = int(row["correct"])
    return matrix


def _bca_mean(values: np.ndarray, indices: np.ndarray, confidence: float) -> tuple[float, float]:
    boot = values[indices].mean(axis=1, dtype=np.float64)
    return bca_interval(values, boot, confidence=confidence)


def _duration_group(duration: float) -> str:
    return "<=2.0s" if duration <= DURATION_CUTOFF_SEC else ">2.0s"


def generate_evidence(config: Mapping[str, Any]) -> dict[str, Path]:
    """Generate the V1-only audit/evidence package requested for manuscript revision.

    This function reads finalized metadata and scores only. It does not import or
    invoke evaluator adapters and therefore cannot trigger model inference.
    """
    results_root = configured_path(config, "results_root", "experiments/results")
    evidence_root = results_root / "evidence"
    evidence_root.mkdir(parents=True, exist_ok=True)

    score_rows = read_csv_rows(results_root / "scores.csv", SCORE_FIELDS)
    targets = load_targets(config)
    target_by_id = {row["target_id"]: row for row in targets}
    target_ids = [row["target_id"] for row in targets]
    target_set = set(target_ids)
    models = sorted({row["model"] for row in score_rows})
    if not models:
        raise TCEError("No scored evaluator rows are available for evidence analysis")

    expected = len(target_ids) * len(CONDITIONS)
    for model in models:
        n = sum(row["model"] == model and row["target_id"] in target_set for row in score_rows)
        if n != expected:
            raise TCEError(f"Evidence analysis requires {expected} complete rows for {model}, found {n}")

    bcfg = config.get("statistics", {}).get("bootstrap", {})
    resamples = int(bcfg.get("resamples", 10000))
    confidence = float(bcfg.get("confidence_level", 0.95))
    seed = int(bcfg.get("seed", 42))

    # Frame counts come from the authoritative canonical frame-selection metadata.
    frame_rows = read_csv_rows(metadata_root(config) / "frame_sampling.csv", FRAME_FIELDS)
    frame_counts = Counter((row["target_id"], row["condition"]) for row in frame_rows)

    duration_rows: list[dict[str, str]] = []
    for group in ("<=2.0s", ">2.0s"):
        group_ids = [
            target_id for target_id in target_ids
            if _duration_group(float(target_by_id[target_id]["duration_sec"])) == group
        ]
        if len(group_ids) < 2:
            raise TCEError(f"Duration group {group} is too small for BCa analysis")
        mean_duration = float(np.mean([float(target_by_id[tid]["duration_sec"]) for tid in group_ids]))
        mean_ite_frames = float(np.mean([frame_counts[(tid, "ITE")] for tid in group_ids]))
        mean_ctx1_frames = float(np.mean([frame_counts[(tid, "CTX1")] for tid in group_ids]))
        indices = _bootstrap_indices(n=len(group_ids), resamples=resamples, seed=seed)

        for model in models:
            matrix = _score_matrix(score_rows, model=model, target_ids=group_ids)
            ite = matrix[:, CONDITIONS.index("ITE")]
            ctx1 = matrix[:, CONDITIONS.index("CTX1")]
            delta = ctx1 - ite
            ite_low, ite_high = _bca_mean(ite, indices, confidence)
            ctx1_low, ctx1_high = _bca_mean(ctx1, indices, confidence)
            delta_low, delta_high = _bca_mean(delta, indices, confidence)
            gain = int(np.sum((ite == 0) & (ctx1 == 1)))
            loss = int(np.sum((ite == 1) & (ctx1 == 0)))
            duration_rows.append({
                "model": model,
                "duration_group": group,
                "cutoff_sec": _fmt(DURATION_CUTOFF_SEC),
                "n_targets": str(len(group_ids)),
                "mean_target_duration_sec": _fmt(mean_duration),
                "mean_ite_frames": _fmt(mean_ite_frames),
                "mean_ctx1_frames": _fmt(mean_ctx1_frames),
                "ite_accuracy": _fmt(float(ite.mean())),
                "ite_ci_lower": _fmt(ite_low),
                "ite_ci_upper": _fmt(ite_high),
                "ctx1_accuracy": _fmt(float(ctx1.mean())),
                "ctx1_ci_lower": _fmt(ctx1_low),
                "ctx1_ci_upper": _fmt(ctx1_high),
                "ctx1_minus_ite": _fmt(float(delta.mean())),
                "delta_ci_lower": _fmt(delta_low),
                "delta_ci_upper": _fmt(delta_high),
                "gain": str(gain),
                "loss": str(loss),
                "ci_method": "BCa",
            })

    duration_path = evidence_root / "duration_stratified.csv"
    write_csv_atomic(duration_path, DURATION_FIELDS, duration_rows)

    # Full-cohort ITE -> CTX1 discordant transitions.
    discordant_rows: list[dict[str, str]] = []
    for model in models:
        matrix = _score_matrix(score_rows, model=model, target_ids=target_ids)
        ite = matrix[:, CONDITIONS.index("ITE")]
        ctx1 = matrix[:, CONDITIONS.index("CTX1")]
        gain = int(np.sum((ite == 0) & (ctx1 == 1)))
        loss = int(np.sum((ite == 1) & (ctx1 == 0)))
        discordant_rows.append({
            "model": model,
            "comparison": "CTX1_vs_ITE",
            "n_targets": str(len(target_ids)),
            "gain": str(gain),
            "loss": str(loss),
            "net_gain": str(gain - loss),
            "delta_accuracy": _fmt(float((ctx1 - ite).mean())),
        })
    discordant_path = evidence_root / "discordant_pairs.csv"
    write_csv_atomic(discordant_path, DISCORDANT_FIELDS, discordant_rows)

    # Exact nonconforming-response counts: successful inference with invalid A/B/C parse.
    nonconforming_rows: list[dict[str, str]] = []
    total_trials = 0
    total_nonconforming = 0
    for model in models:
        for condition in CONDITIONS:
            group = [row for row in score_rows if row["model"] == model and row["condition"] == condition]
            n_bad = sum(
                row["runtime_success"].lower() == "true" and row["valid_parse"].lower() != "true"
                for row in group
            )
            total_trials += len(group)
            total_nonconforming += n_bad
            nonconforming_rows.append({
                "model": model,
                "condition": condition,
                "n_trials": str(len(group)),
                "nonconforming": str(n_bad),
                "rate": _fmt(n_bad / len(group) if group else 0.0),
            })
    nonconforming_rows.append({
        "model": "ALL",
        "condition": "ALL",
        "n_trials": str(total_trials),
        "nonconforming": str(total_nonconforming),
        "rate": _fmt(total_nonconforming / total_trials if total_trials else 0.0),
    })
    nonconforming_path = evidence_root / "nonconforming_summary.csv"
    write_csv_atomic(nonconforming_path, NONCONFORMING_FIELDS, nonconforming_rows)

    # Exploratory differences between the first increment and later increments.
    increment_rows: list[dict[str, str]] = []
    full_indices = _bootstrap_indices(n=len(target_ids), resamples=resamples, seed=seed)
    for model in models:
        matrix = _score_matrix(score_rows, model=model, target_ids=target_ids)
        inc1 = matrix[:, 1] - matrix[:, 0]
        inc2 = matrix[:, 2] - matrix[:, 1]
        inc3 = matrix[:, 3] - matrix[:, 2]
        contrasts = (
            ("(CTX2-CTX1)-(CTX1-ITE)", inc2 - inc1),
            ("(CTX3-CTX2)-(CTX1-ITE)", inc3 - inc1),
            ("mean_later_increment-(CTX1-ITE)", ((inc2 + inc3) / 2.0) - inc1),
        )
        for name, values in contrasts:
            low, high = _bca_mean(values, full_indices, confidence)
            increment_rows.append({
                "model": model,
                "comparison": name,
                "n_targets": str(len(target_ids)),
                "difference": _fmt(float(values.mean())),
                "ci_lower": _fmt(low),
                "ci_upper": _fmt(high),
                "ci_method": "BCa",
            })
    increment_path = evidence_root / "increment_contrasts.csv"
    write_csv_atomic(increment_path, INCREMENT_FIELDS, increment_rows)

    # Deterministic candidate list for balanced qualitative inspection; no video interpretation is automated.
    trial_rows = read_csv_rows(metadata_root(config) / "trials.csv", TRIAL_FIELDS)
    ite_trials = {row["target_id"]: row for row in trial_rows if row["condition"] == "ITE"}
    score_lookup = {
        (row["model"], row["target_id"], row["condition"]): int(row["correct"])
        for row in score_rows if row["correct"] != ""
    }
    qualitative_rows: list[dict[str, str]] = []
    required_models = {"internvl35", "qwen3"}
    if required_models.issubset(models):
        for target_id in target_ids:
            values = {
                model: (
                    score_lookup[(model, target_id, "ITE")],
                    score_lookup[(model, target_id, "CTX1")],
                )
                for model in required_models
            }
            pattern = ""
            if all(pair == (0, 1) for pair in values.values()):
                pattern = "shared_gain"
            elif all(pair == (1, 0) for pair in values.values()):
                pattern = "shared_loss"
            if not pattern:
                continue
            target = target_by_id[target_id]
            trial = ite_trials[target_id]
            qualitative_rows.append({
                "pattern": pattern,
                "target_id": target_id,
                "crime_category": target["crime_category"],
                "duration_sec": target["duration_sec"],
                "correct_option": trial["correct_option"],
                "option_a": trial["option_a"],
                "option_b": trial["option_b"],
                "option_c": trial["option_c"],
                "internvl35_ite": str(values["internvl35"][0]),
                "internvl35_ctx1": str(values["internvl35"][1]),
                "qwen3_ite": str(values["qwen3"][0]),
                "qwen3_ctx1": str(values["qwen3"][1]),
            })
    qualitative_path = evidence_root / "qualitative_candidates.csv"
    write_csv_atomic(qualitative_path, QUALITATIVE_FIELDS, qualitative_rows)

    figures = generate_accuracy_figure(config)

    reviewer_count = int(config.get("human_review", {}).get("reviewer_count", 1))
    lines = [
        "# TCE V1 Reproducibility Evidence",
        "",
        "This package is derived only from the finalized V1 metadata and scores. It does not run either VLM and does not modify predictions.",
        "",
        f"Human review: {reviewer_count} researcher served as the sole human reviewer." if reviewer_count == 1 else f"Human review: {reviewer_count} human reviewers.",
        "",
        "## Duration / frame-count stratification",
        "",
        "The exploratory split is <=2.0 s versus >2.0 s. Fixed 4 fps sampling means context duration and frame count remain coupled; this stratification describes that relationship but does not identify a causal frame-count effect.",
        "",
        "| Model | Duration | n | Mean ITE frames | Mean CTX1 frames | ITE | CTX1 | CTX1-ITE (95% BCa CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in duration_rows:
        lines.append(
            f"| {row['model']} | {row['duration_group']} | {row['n_targets']} | "
            f"{float(row['mean_ite_frames']):.2f} | {float(row['mean_ctx1_frames']):.2f} | "
            f"{100*float(row['ite_accuracy']):.2f}% | {100*float(row['ctx1_accuracy']):.2f}% | "
            f"{100*float(row['ctx1_minus_ite']):+.2f} pp "
            f"[{100*float(row['delta_ci_lower']):+.2f}, {100*float(row['delta_ci_upper']):+.2f}] |"
        )
    lines += [
        "",
        "## ITE -> CTX1 discordant pairs",
        "",
        "| Model | Wrong->right | Right->wrong | Net gain |",
        "|---|---:|---:|---:|",
    ]
    for row in discordant_rows:
        lines.append(f"| {row['model']} | {row['gain']} | {row['loss']} | {row['net_gain']} |")
    lines += [
        "",
        "## Nonconforming responses",
        "",
        f"Successful inference produced {total_nonconforming} nonconforming responses out of {total_trials} model-trial observations ({100*total_nonconforming/total_trials:.2f}%). Such responses are retained and scored incorrect.",
        "",
        "## Exploratory increment contrasts",
        "",
        "These contrasts were added for manuscript interpretation after the main analysis and should be described as exploratory. Their 95% BCa intervals are unadjusted for multiplicity.",
        "",
        "| Model | Contrast | Difference | 95% BCa CI |",
        "|---|---|---:|---:|",
    ]
    for row in increment_rows:
        lines.append(
            f"| {row['model']} | {row['comparison']} | {100*float(row['difference']):+.2f} pp | "
            f"[{100*float(row['ci_lower']):+.2f}, {100*float(row['ci_upper']):+.2f}] pp |"
        )
    shared_gain = sum(row["pattern"] == "shared_gain" for row in qualitative_rows)
    shared_loss = sum(row["pattern"] == "shared_loss" for row in qualitative_rows)
    lines += [
        "",
        "## Qualitative inspection candidates",
        "",
        f"The deterministic candidate file contains {shared_gain} targets where both evaluators move from ITE-wrong to CTX1-right and {shared_loss} where both move from ITE-right to CTX1-wrong. Video interpretation remains a human qualitative step.",
        "",
        "## Figure 2",
        "",
        "`../figures/fig_accuracy.pdf` is the vector manuscript figure and `../figures/fig_accuracy.png` is the 300-dpi raster rendering. The canvas width is 3.45 inches, below the 3.5-inch single-column limit.",
        "",
        "All BCa intervals in this evidence package use the configured target-level paired bootstrap and are unadjusted for multiplicity.",
    ]
    report_path = evidence_root / "evidence_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    outputs = {
        "duration_stratified": duration_path,
        "discordant_pairs": discordant_path,
        "nonconforming_summary": nonconforming_path,
        "increment_contrasts": increment_path,
        "qualitative_candidates": qualitative_path,
        "evidence_report": report_path,
        "figure_pdf": figures["pdf"],
        "figure_png": figures["png"],
    }
    print(f"evidence -> {evidence_root}")
    return outputs
