"""Paired estimation-first analysis for the four-condition fixed-4-fps TCE design."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.common import CONDITIONS, TCEError, configured_path, format_float, project_seed, read_csv_rows, write_csv_atomic
from data.processes.targets import load_targets
from data.processes.trials import SAMPLING_FPS
from experiments.scoring import SCORE_FIELDS, score_results

COMPARISONS = (
    ("CTX1_vs_ITE", "CTX1", "ITE"),
    ("CTX2_vs_CTX1", "CTX2", "CTX1"),
    ("CTX3_vs_CTX2", "CTX3", "CTX2"),
    ("CTX3_vs_ITE", "CTX3", "ITE"),
)
CI_METHOD = "BCa"
CONDITION_FIELDS = (
    "model", "sampling_fps", "scope", "condition", "n", "correct", "valid", "invalid",
    "accuracy", "ci_lower", "ci_upper", "ci_method",
)
PAIRWISE_FIELDS = (
    "model", "sampling_fps", "scope", "comparison", "first", "second", "n", "delta_accuracy",
    "ci_lower", "ci_upper", "ci_method", "gain", "loss",
)


def _matrix(rows: Sequence[Mapping[str, str]], target_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    mapping = {(row["target_id"], row["condition"]): row for row in rows}
    scores = np.zeros((len(target_ids), 4), dtype=np.int8)
    valid = np.zeros_like(scores)
    for i, tid in enumerate(target_ids):
        for j, cond in enumerate(CONDITIONS):
            row = mapping.get((tid, cond))
            if row is None:
                raise TCEError(f"Missing paired score row for {tid}/{cond}")
            if row["runtime_success"].lower() != "true" or row["correct"] == "":
                raise TCEError(f"Runtime failure prevents paired statistics for {tid}/{cond}")
            scores[i, j] = int(row["correct"])
            valid[i, j] = 1 if row["valid_parse"].lower() == "true" else 0
    return scores, valid


def _bootstrap_indices(*, n: int, resamples: int, seed: int) -> np.ndarray:
    """Generate deterministic target-level resample indices."""
    if n < 2:
        raise TCEError("BCa bootstrap requires at least two paired targets")
    if resamples < 1:
        raise TCEError("Bootstrap resamples must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(resamples, n), endpoint=False)


def _bootstrap(
    scores: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> np.ndarray:
    """Return target-level paired bootstrap condition accuracies.

    The same sampled target indices are used for all four columns so each
    target's ITE/CTX1/CTX2/CTX3 vector remains intact in every resample.
    """
    if scores.ndim != 2 or scores.shape[1] != len(CONDITIONS):
        raise TCEError("Bootstrap input must be an n×4 paired condition matrix")
    idx = _bootstrap_indices(n=scores.shape[0], resamples=resamples, seed=seed)
    return scores[idx].mean(axis=1, dtype=np.float64)


def _jackknife_means(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise TCEError("BCa jackknife requires a one-dimensional statistic sample with n >= 2")
    return (float(values.sum()) - values) / float(values.size - 1)


def bca_interval(
    values: np.ndarray,
    bootstrap_estimates: np.ndarray,
    *,
    confidence: float,
) -> tuple[float, float]:
    """Compute a two-sided bias-corrected and accelerated bootstrap interval.

    ``values`` are the target-level observations for the scalar statistic; for
    this study the statistic is always their mean (condition accuracy or paired
    accuracy difference). ``bootstrap_estimates`` must contain the matching
    bootstrap estimates generated from paired target-level resamples.
    """
    values = np.asarray(values, dtype=np.float64)
    bootstrap_estimates = np.asarray(bootstrap_estimates, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise TCEError("BCa interval requires at least two target-level values")
    if bootstrap_estimates.ndim != 1 or bootstrap_estimates.size < 1:
        raise TCEError("BCa interval requires a one-dimensional bootstrap distribution")
    if not 0.0 < confidence < 1.0:
        raise TCEError("Bootstrap confidence_level must be between 0 and 1")

    estimate = float(values.mean())
    if np.all(values == values[0]) and np.all(bootstrap_estimates == bootstrap_estimates[0]):
        return estimate, estimate

    # Mid-rank percentile of the observed statistic within the bootstrap
    # distribution. This is the standard z0 bias-correction construction and
    # handles ties without arbitrarily placing all of them on one side.
    b = bootstrap_estimates.size
    percentile = (
        np.count_nonzero(bootstrap_estimates < estimate)
        + np.count_nonzero(bootstrap_estimates <= estimate)
    ) / float(2 * b)
    # Keep the inverse normal finite for extreme finite Monte-Carlo samples.
    edge = 1.0 / float(2 * b)
    percentile = min(max(percentile, edge), 1.0 - edge)

    normal = NormalDist()
    z0 = normal.inv_cdf(percentile)

    jackknife = _jackknife_means(values)
    jackknife_mean = float(jackknife.mean())
    influence = (values.size - 1) * (jackknife_mean - jackknife)
    sum_sq = float(np.square(influence).sum())
    if sum_sq <= np.finfo(np.float64).eps:
        acceleration = 0.0
    else:
        acceleration = float(
            np.power(influence, 3).sum() / (6.0 * np.power(sum_sq, 1.5))
        )

    alpha = (1.0 - confidence) / 2.0

    def adjusted_probability(probability: float) -> float:
        z = normal.inv_cdf(probability)
        numerator = z0 + z
        denominator = 1.0 - acceleration * numerator
        if abs(denominator) <= np.finfo(np.float64).eps:
            return 0.0 if numerator < 0.0 else 1.0
        adjusted = normal.cdf(z0 + numerator / denominator)
        return min(1.0, max(0.0, adjusted))

    q_low = adjusted_probability(alpha)
    q_high = adjusted_probability(1.0 - alpha)
    if q_low > q_high:
        q_low, q_high = q_high, q_low
    ci = np.quantile(bootstrap_estimates, [q_low, q_high])
    return float(ci[0]), float(ci[1])


def _fmt(value: float) -> str:
    return format_float(float(value))


def analyze_results(config: Mapping[str, Any]) -> dict[str, Path]:
    results_root = configured_path(config, "results_root", "experiments/results")
    results_root.mkdir(parents=True, exist_ok=True)
    score_path = results_root / "scores.csv"
    if not score_path.is_file():
        score_results(config)
    rows = read_csv_rows(score_path, SCORE_FIELDS)
    if any(row["sampling_fps"] != str(SAMPLING_FPS) for row in rows):
        raise TCEError(f"Scored results must use the fixed {SAMPLING_FPS} fps study design")

    target_ids = [row["target_id"] for row in load_targets(config)]
    target_set = set(target_ids)
    models = sorted({row["model"] for row in rows})
    if not models:
        raise TCEError("No scored model rows are available")

    bcfg = config.get("statistics", {}).get("bootstrap", {})
    resamples = int(bcfg.get("resamples", 10000))
    confidence = float(bcfg.get("confidence_level", 0.95))
    seed = int(bcfg.get("seed", project_seed(config)))
    method = str(bcfg.get("method", "bca")).strip().lower()
    if method != "bca":
        raise TCEError(f"Active TCE analysis requires BCa bootstrap intervals, not {method!r}")

    condition_rows: list[dict[str, str]] = []
    pair_rows: list[dict[str, str]] = []
    stats_json: dict[str, Any] = {
        "analysis": "paired_estimation",
        "primary_metric": "accuracy",
        "bootstrap": {
            "resamples": resamples,
            "confidence_level": confidence,
            "method": CI_METHOD,
            "resampling_unit": str(bcfg.get("resampling_unit", "source_video")),
            "pairing": "complete_ITE_CTX1_CTX2_CTX3_target_vector",
            "seed": seed,
        },
        "planned_contrasts": [name for name, _, _ in COMPARISONS],
        "models": {},
    }

    for model in models:
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_set]
        if len(group) != len(target_ids) * len(CONDITIONS):
            raise TCEError(
                f"Model {model} has {len(group)} scored rows; expected {len(target_ids) * len(CONDITIONS)} for complete paired analysis"
            )
        scores, valid = _matrix(group, target_ids)
        bootstrap_indices = _bootstrap_indices(
            n=scores.shape[0], resamples=resamples, seed=seed
        )
        boot = scores[bootstrap_indices].mean(axis=1, dtype=np.float64)
        means = scores.mean(axis=0, dtype=np.float64)
        model_json: dict[str, Any] = {
            "n": len(target_ids),
            "conditions": {},
            "contrasts": {},
        }
        stats_json["models"][model] = model_json

        for j, condition in enumerate(CONDITIONS):
            ci_low, ci_high = bca_interval(
                scores[:, j], boot[:, j], confidence=confidence
            )
            condition_rows.append({
                "model": model, "sampling_fps": str(SAMPLING_FPS), "scope": "main",
                "condition": condition, "n": str(len(target_ids)), "correct": str(int(scores[:, j].sum())),
                "valid": str(int(valid[:, j].sum())), "invalid": str(int(len(target_ids) - valid[:, j].sum())),
                "accuracy": _fmt(means[j]), "ci_lower": _fmt(ci_low), "ci_upper": _fmt(ci_high),
                "ci_method": CI_METHOD,
            })
            model_json["conditions"][condition] = {
                "accuracy": float(means[j]),
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "correct": int(scores[:, j].sum()),
                "valid": int(valid[:, j].sum()),
                "invalid": int(len(target_ids) - valid[:, j].sum()),
            }

        for name, first, second in COMPARISONS:
            a = CONDITIONS.index(first)
            b = CONDITIONS.index(second)
            values = scores[:, a].astype(np.float64) - scores[:, b].astype(np.float64)
            # Bootstrap the paired target-level difference directly rather
            # than subtracting separately accumulated condition means. This
            # keeps the bootstrap statistic numerically identical to the
            # observed paired-difference statistic, which matters for BCa's
            # tie-sensitive bias-correction term on discrete accuracy data.
            bootstrap_delta = values[bootstrap_indices].mean(axis=1, dtype=np.float64)
            delta = float(values.mean())
            ci_low, ci_high = bca_interval(
                values, bootstrap_delta, confidence=confidence
            )
            gain = int(np.sum((scores[:, a] == 1) & (scores[:, b] == 0)))
            loss = int(np.sum((scores[:, a] == 0) & (scores[:, b] == 1)))
            pair_rows.append({
                "model": model, "sampling_fps": str(SAMPLING_FPS), "scope": "main",
                "comparison": name, "first": first, "second": second, "n": str(len(target_ids)),
                "delta_accuracy": _fmt(delta), "ci_lower": _fmt(ci_low), "ci_upper": _fmt(ci_high),
                "ci_method": CI_METHOD, "gain": str(gain), "loss": str(loss),
            })
            model_json["contrasts"][name] = {
                "first": first,
                "second": second,
                "delta_accuracy": delta,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "gain": gain,
                "loss": loss,
            }

    condition_path = results_root / "condition_summary.csv"
    pair_path = results_root / "pairwise_summary.csv"
    stats_path = results_root / "statistics.json"
    write_csv_atomic(condition_path, CONDITION_FIELDS, condition_rows)
    write_csv_atomic(pair_path, PAIRWISE_FIELDS, pair_rows)
    stats_path.write_text(json.dumps(stats_json, indent=2) + "\n", encoding="utf-8")
    print(f"statistics: {len(condition_rows)} condition rows, {len(pair_rows)} planned contrasts ({CI_METHOD})")
    return {
        "statistics": stats_path,
        "condition_summary": condition_path,
        "pairwise_summary": pair_path,
    }
