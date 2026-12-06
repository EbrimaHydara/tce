"""Paired statistical analysis for the four-condition fixed-4-fps TCE design."""
from __future__ import annotations

import json
import math
from pathlib import Path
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
CONDITION_FIELDS = (
    "model", "sampling_fps", "scope", "condition", "n", "correct", "valid", "invalid",
    "accuracy", "ci_lower", "ci_upper",
)
PAIRWISE_FIELDS = (
    "model", "sampling_fps", "scope", "comparison", "first", "second", "n", "delta_accuracy",
    "ci_lower", "ci_upper", "gain", "loss", "mcnemar_statistic", "p_value", "holm_p_value", "significant",
)


def cochran_q(binary: np.ndarray) -> tuple[float, float]:
    if binary.ndim != 2 or binary.shape[1] != 4:
        raise TCEError("Cochran's Q requires an n×4 paired binary matrix for ITE/CTX1/CTX2/CTX3")
    k = 4
    col = binary.sum(axis=0, dtype=np.float64)
    row = binary.sum(axis=1, dtype=np.float64)
    total = float(col.sum())
    denominator = float(k * total - np.square(row).sum())
    if denominator <= 0:
        return 0.0, 1.0
    numerator = float((k - 1) * (k * np.square(col).sum() - total * total))
    q = max(0.0, numerator / denominator)
    z = q / 2.0
    p = math.erfc(math.sqrt(z)) + (2.0 / math.sqrt(math.pi)) * math.sqrt(z) * math.exp(-z)
    return q, min(1.0, max(0.0, p))


def _binomial_cdf(k: int, n: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    numerator = sum(math.comb(n, i) for i in range(k + 1))
    return float(numerator / (2 ** n))


def mcnemar_exact(first: np.ndarray, second: np.ndarray) -> tuple[float, float, int, int]:
    if first.shape != second.shape:
        raise TCEError("McNemar inputs must have identical shape")
    loss = int(np.sum((first == 0) & (second == 1)))
    gain = int(np.sum((first == 1) & (second == 0)))
    discordant = gain + loss
    if discordant == 0:
        return 0.0, 1.0, gain, loss
    statistic = float((gain - loss) ** 2 / discordant)
    p = min(1.0, 2.0 * _binomial_cdf(min(gain, loss), discordant))
    return statistic, p, gain, loss


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (float(p_values[i]), i))
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * float(p_values[idx]))
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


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


def _bootstrap(scores: np.ndarray, *, resamples: int, confidence: float, seed: int) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    n = scores.shape[0]
    idx = rng.integers(0, n, size=(resamples, n), endpoint=False)
    acc = scores[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return acc, alpha, 1.0 - alpha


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

    condition_rows: list[dict[str, str]] = []
    pair_rows: list[dict[str, str]] = []
    stats_json: dict[str, Any] = {
        "bootstrap": {
            "resamples": resamples,
            "confidence_level": confidence,
            "method": "percentile",
            "seed": seed,
        },
        "models": {},
    }

    for model in models:
        group = [row for row in rows if row["model"] == model and row["target_id"] in target_set]
        if len(group) != len(target_ids) * len(CONDITIONS):
            raise TCEError(
                f"Model {model} has {len(group)} scored rows; expected {len(target_ids) * len(CONDITIONS)} for complete paired analysis"
            )
        scores, valid = _matrix(group, target_ids)
        boot, loq, hiq = _bootstrap(scores, resamples=resamples, confidence=confidence, seed=seed)
        q, q_p = cochran_q(scores)
        stats_json["models"][model] = {"cochran_q": q, "p_value": q_p, "n": len(target_ids)}
        means = scores.mean(axis=0)

        for j, condition in enumerate(CONDITIONS):
            ci = np.quantile(boot[:, j], [loq, hiq])
            condition_rows.append({
                "model": model, "sampling_fps": str(SAMPLING_FPS), "scope": "main",
                "condition": condition, "n": str(len(target_ids)), "correct": str(int(scores[:, j].sum())),
                "valid": str(int(valid[:, j].sum())), "invalid": str(int(len(target_ids) - valid[:, j].sum())),
                "accuracy": _fmt(means[j]), "ci_lower": _fmt(ci[0]), "ci_upper": _fmt(ci[1]),
            })

        pending: list[tuple[str, str, str, float, float, int, int, float, np.ndarray]] = []
        p_values: list[float] = []
        for name, first, second in COMPARISONS:
            a = CONDITIONS.index(first)
            b = CONDITIONS.index(second)
            statistic, p_value, gain, loss = mcnemar_exact(scores[:, a], scores[:, b])
            delta = means[a] - means[b]
            boot_delta = boot[:, a] - boot[:, b]
            ci = np.quantile(boot_delta, [loq, hiq])
            pending.append((name, first, second, statistic, p_value, gain, loss, delta, ci))
            p_values.append(p_value)

        adjusted = holm_adjust(p_values)
        for item, holm_p in zip(pending, adjusted):
            name, first, second, statistic, p_value, gain, loss, delta, ci = item
            pair_rows.append({
                "model": model, "sampling_fps": str(SAMPLING_FPS), "scope": "main",
                "comparison": name, "first": first, "second": second, "n": str(len(target_ids)),
                "delta_accuracy": _fmt(delta), "ci_lower": _fmt(ci[0]), "ci_upper": _fmt(ci[1]),
                "gain": str(gain), "loss": str(loss), "mcnemar_statistic": _fmt(statistic),
                "p_value": _fmt(p_value), "holm_p_value": _fmt(holm_p),
                "significant": str(holm_p < 0.05).lower(),
            })

    condition_path = results_root / "condition_summary.csv"
    pair_path = results_root / "pairwise_summary.csv"
    stats_path = results_root / "statistics.json"
    write_csv_atomic(condition_path, CONDITION_FIELDS, condition_rows)
    write_csv_atomic(pair_path, PAIRWISE_FIELDS, pair_rows)
    stats_path.write_text(json.dumps(stats_json, indent=2) + "\n", encoding="utf-8")
    print(f"statistics: {len(condition_rows)} condition rows, {len(pair_rows)} planned contrasts")
    return {
        "statistics": stats_path,
        "condition_summary": condition_path,
        "pairwise_summary": pair_path,
    }
