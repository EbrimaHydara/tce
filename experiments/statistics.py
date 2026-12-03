"""analysis paired statistics and source-video bootstrap analysis for TCE."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from data.processes.dataset import (
    DatasetError,
    atomic_write_csv,
    configured_path,
    derive_seed,
    load_config,
    parse_bool,
    project_seed,
    read_csv_rows,
)
from data.processes.dataset import SOURCE_FIELDS
from data.processes.targets import TARGET_FIELDS
from experiments.scoring import CONDITIONS, SCORE_FIELDS


ACCURACY_FIELDS = (
    "run_id",
    "model_id",
    "condition",
    "n",
    "correct_count",
    "invalid_count",
    "accuracy",
)
PAIRED_FIELDS = (
    "run_id",
    "model_id",
    "comparison",
    "test",
    "statistic",
    "p_value",
    "adjusted_p_value",
    "significant",
    "delta_accuracy",
)
CI_FIELDS = (
    "run_id",
    "model_id",
    "estimand",
    "estimate",
    "ci_lower",
    "ci_upper",
    "confidence_level",
    "bootstrap_resamples",
    "resampling_unit",
)
CATEGORY_FIELDS = (
    "run_id",
    "model_id",
    "crime_category",
    "condition",
    "n",
    "correct_count",
    "invalid_count",
    "accuracy",
)

DEFAULT_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("RTC_vs_TO", "RTC", "TO"),
    ("RTC_vs_ITC", "RTC", "ITC"),
    ("TO_vs_ITC", "TO", "ITC"),
)


@dataclass(frozen=True, slots=True)
class StatisticsResult:
    run_id: str
    model_count: int
    target_count: int
    condition_accuracy_path: str
    paired_tests_path: str
    confidence_intervals_path: str
    category_results_path: str


def _fmt(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.10g}"


def _results_paths(config: Mapping[str, Any]) -> tuple[Path, Path, Path, Path, Path]:
    root = configured_path(config, "results_root", "experiments/results")
    stats = root / "statistics"
    return (
        root / "scored" / "scores.csv",
        stats / "condition_accuracy.csv",
        stats / "paired_tests.csv",
        stats / "confidence_intervals.csv",
        stats / "category_results.csv",
    )


def _resolve_run_id(rows: Sequence[Mapping[str, str]], run_id: str | None) -> str:
    available = sorted({str(row.get("run_id", "")).strip() for row in rows if str(row.get("run_id", "")).strip()})
    if run_id is not None:
        value = str(run_id).strip()
        if value not in available:
            raise DatasetError(f"Run {value!r} is not present in scores.csv; available: {available}")
        return value
    if len(available) != 1:
        if not available:
            raise DatasetError("scores.csv contains no scored experiment runs")
        raise DatasetError("scores.csv contains multiple runs; specify --run-id explicitly")
    return available[0]


def _configured_comparisons(config: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    stats = config.get("statistics", {})
    names = list(stats.get("comparisons", [])) if isinstance(stats, Mapping) else []
    mapping = {name: (name, first, second) for name, first, second in DEFAULT_COMPARISONS}
    if not names:
        return DEFAULT_COMPARISONS
    unknown = [name for name in names if name not in mapping]
    if unknown:
        raise DatasetError(f"Unsupported statistics.comparisons entries: {unknown}")
    return tuple(mapping[name] for name in names)


def _matrix_by_model(
    rows: Sequence[Mapping[str, str]],
) -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    """Return model -> (target_ids, scores[n,3], valid[n,3])."""

    by_model_target: defaultdict[str, defaultdict[str, dict[str, Mapping[str, str]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        model = row["model_id"]
        target = row["target_id"]
        condition = row["condition"]
        if condition not in CONDITIONS:
            raise DatasetError(f"Unsupported condition in scores.csv: {condition!r}")
        if condition in by_model_target[model][target]:
            raise DatasetError(f"Duplicate score for {model} × {target} × {condition}")
        by_model_target[model][target][condition] = row

    result: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
    for model, targets in sorted(by_model_target.items()):
        target_ids = sorted(targets)
        scores = np.zeros((len(target_ids), len(CONDITIONS)), dtype=np.int8)
        valid = np.zeros_like(scores)
        for i, target_id in enumerate(target_ids):
            condition_rows = targets[target_id]
            if set(condition_rows) != set(CONDITIONS):
                raise DatasetError(
                    f"Paired analysis requires TO/RTC/ITC for every target; "
                    f"{model} × {target_id} has {sorted(condition_rows)}"
                )
            for j, condition in enumerate(CONDITIONS):
                row = condition_rows[condition]
                scores[i, j] = int(row["score"])
                valid[i, j] = 1 if parse_bool(row["valid_response"]) else 0
        result[model] = (target_ids, scores, valid)
    if not result:
        raise DatasetError("No scored model rows are available for analysis")
    return result


def cochran_q(binary: np.ndarray) -> tuple[float, float]:
    """Cochran's Q for the frozen three-condition paired binary design.

    With three conditions the asymptotic reference distribution has 2 df, for
    which the chi-square survival function is exactly ``exp(-Q/2)``.
    """

    if binary.ndim != 2 or binary.shape[1] != 3:
        raise DatasetError("Cochran Q requires an n×3 paired binary matrix")
    k = binary.shape[1]
    col = binary.sum(axis=0, dtype=np.float64)
    row = binary.sum(axis=1, dtype=np.float64)
    total = float(col.sum())
    denominator = float(k * total - np.square(row).sum())
    if denominator <= 0.0:
        return 0.0, 1.0
    numerator = float((k - 1) * (k * np.square(col).sum() - total * total))
    statistic = max(0.0, numerator / denominator)
    p_value = math.exp(-0.5 * statistic)  # chi-square(df=2) survival
    return statistic, min(1.0, max(0.0, p_value))


def _binomial_cdf(k: int, n: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return math.fsum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)


def mcnemar_exact(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    if first.shape != second.shape:
        raise DatasetError("McNemar inputs must have identical shape")
    b = int(np.sum((first == 1) & (second == 0)))
    c = int(np.sum((first == 0) & (second == 1)))
    discordant = b + c
    if discordant == 0:
        return 0.0, 1.0
    statistic = float((b - c) ** 2 / discordant)
    lower = min(b, c)
    p_value = min(1.0, 2.0 * _binomial_cdf(lower, discordant))
    return statistic, p_value


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    if not p_values:
        return []
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _bootstrap_rows(
    *,
    run_id: str,
    model_id: str,
    target_ids: Sequence[str],
    scores: np.ndarray,
    target_to_source: Mapping[str, str],
    comparisons: Sequence[tuple[str, str, str]],
    resamples: int,
    confidence_level: float,
    seed: int,
) -> list[dict[str, str]]:
    if resamples <= 0:
        raise DatasetError("statistics.bootstrap.resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise DatasetError("statistics.bootstrap.confidence_level must be between 0 and 1")

    source_to_rows: defaultdict[str, list[int]] = defaultdict(list)
    for index, target_id in enumerate(target_ids):
        source_id = target_to_source.get(target_id)
        if not source_id:
            raise DatasetError(f"Missing source_id mapping for target {target_id}")
        source_to_rows[source_id].append(index)
    if any(len(indices) != 1 for indices in source_to_rows.values()):
        raise DatasetError(
            "Frozen v1 source-video bootstrap expects one selected target per source video"
        )

    source_ids = sorted(source_to_rows)
    source_indices = np.asarray([source_to_rows[source_id][0] for source_id in source_ids], dtype=np.int64)
    source_scores = scores[source_indices, :].astype(np.float64, copy=False)
    rng = np.random.default_rng(seed)
    n_sources = len(source_ids)
    condition_boot = np.empty((resamples, len(CONDITIONS)), dtype=np.float64)

    # Chunk the resampling matrix to keep memory bounded while retaining exact
    # deterministic bootstrap draws from the configured RNG stream.
    offset = 0
    chunk_size = min(2048, resamples)
    while offset < resamples:
        count = min(chunk_size, resamples - offset)
        sampled = rng.integers(0, n_sources, size=(count, n_sources), endpoint=False)
        condition_boot[offset : offset + count, :] = source_scores[sampled].mean(axis=1)
        offset += count

    alpha = 1.0 - confidence_level
    lower_q = alpha / 2.0
    upper_q = 1.0 - lower_q
    rows: list[dict[str, str]] = []
    condition_index = {name: i for i, name in enumerate(CONDITIONS)}

    for condition in CONDITIONS:
        j = condition_index[condition]
        values = condition_boot[:, j]
        rows.append(
            {
                "run_id": run_id,
                "model_id": model_id,
                "estimand": f"{condition}_accuracy",
                "estimate": _fmt(float(source_scores[:, j].mean())),
                "ci_lower": _fmt(float(np.quantile(values, lower_q))),
                "ci_upper": _fmt(float(np.quantile(values, upper_q))),
                "confidence_level": _fmt(confidence_level),
                "bootstrap_resamples": str(resamples),
                "resampling_unit": "source_video",
            }
        )

    for name, first, second in comparisons:
        a = condition_index[first]
        b = condition_index[second]
        values = condition_boot[:, a] - condition_boot[:, b]
        rows.append(
            {
                "run_id": run_id,
                "model_id": model_id,
                "estimand": name,
                "estimate": _fmt(float(source_scores[:, a].mean() - source_scores[:, b].mean())),
                "ci_lower": _fmt(float(np.quantile(values, lower_q))),
                "ci_upper": _fmt(float(np.quantile(values, upper_q))),
                "confidence_level": _fmt(confidence_level),
                "bootstrap_resamples": str(resamples),
                "resampling_unit": "source_video",
            }
        )
    return rows


def _replace_run_rows(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    *,
    run_id: str,
    dry_run: bool,
) -> None:
    existing = read_csv_rows(path, fields)
    combined = [row for row in existing if row.get("run_id") != run_id] + [dict(row) for row in rows]
    atomic_write_csv(path, fields, combined, dry_run=dry_run)


def analyze_run(
    *,
    run_id: str | None = None,
    config_path: str | Path = "configs/tce.yaml",
    dry_run: bool = False,
    verbose: bool = False,
) -> StatisticsResult:
    config = load_config(config_path)
    scores_path, accuracy_path, paired_path, ci_path, category_path = _results_paths(config)
    all_scores = read_csv_rows(scores_path, SCORE_FIELDS)
    resolved_run_id = _resolve_run_id(all_scores, run_id)
    rows = [row for row in all_scores if row["run_id"] == resolved_run_id]
    matrices = _matrix_by_model(rows)
    target_sets = {model_id: set(payload[0]) for model_id, payload in matrices.items()}
    reference_model = next(iter(target_sets))
    reference_targets = target_sets[reference_model]
    for model_id, target_set in target_sets.items():
        if target_set != reference_targets:
            missing = sorted(reference_targets - target_set)[:10]
            extra = sorted(target_set - reference_targets)[:10]
            raise DatasetError(
                f"All models must cover the same paired targets; {model_id} differs from "
                f"{reference_model}: missing={missing}, extra={extra}"
            )

    metadata_root = configured_path(config, "metadata_root", "data/metadata")
    targets = read_csv_rows(metadata_root / "targets.csv", TARGET_FIELDS)
    sources = read_csv_rows(metadata_root / "sources.csv", SOURCE_FIELDS)
    selected_targets = {row["target_id"]: row for row in targets if parse_bool(row["selected"])}
    source_by_id = {row["source_id"]: row for row in sources}
    target_to_source = {target_id: row["source_id"] for target_id, row in selected_targets.items()}
    target_to_category: dict[str, str] = {}
    for target_id, target in selected_targets.items():
        source = source_by_id.get(target["source_id"])
        if source is None:
            raise DatasetError(f"Target {target_id} references unknown source {target['source_id']}")
        target_to_category[target_id] = source["crime_category"]

    stats_cfg = config.get("statistics", {})
    if not isinstance(stats_cfg, Mapping):
        stats_cfg = {}
    comparisons = _configured_comparisons(config)
    bootstrap_cfg = stats_cfg.get("bootstrap", {})
    if not isinstance(bootstrap_cfg, Mapping):
        bootstrap_cfg = {}
    bootstrap_enabled = bool(bootstrap_cfg.get("enabled", True))
    resamples = int(bootstrap_cfg.get("resamples", 10000))
    confidence_level = float(bootstrap_cfg.get("confidence_level", 0.95))
    alpha = 1.0 - confidence_level

    accuracy_rows: list[dict[str, str]] = []
    paired_rows: list[dict[str, str]] = []
    ci_rows: list[dict[str, str]] = []
    category_rows: list[dict[str, str]] = []
    condition_index = {name: i for i, name in enumerate(CONDITIONS)}

    row_lookup = {(row["model_id"], row["target_id"], row["condition"]): row for row in rows}
    for model_id, (target_ids, score_matrix, valid_matrix) in matrices.items():
        for condition in CONDITIONS:
            j = condition_index[condition]
            n = score_matrix.shape[0]
            correct = int(score_matrix[:, j].sum())
            invalid = int(n - valid_matrix[:, j].sum())
            accuracy_rows.append(
                {
                    "run_id": resolved_run_id,
                    "model_id": model_id,
                    "condition": condition,
                    "n": str(n),
                    "correct_count": str(correct),
                    "invalid_count": str(invalid),
                    "accuracy": _fmt(correct / n if n else 0.0),
                }
            )

        if bool(stats_cfg.get("cochran_q", True)):
            statistic, p_value = cochran_q(score_matrix)
            paired_rows.append(
                {
                    "run_id": resolved_run_id,
                    "model_id": model_id,
                    "comparison": "TO_vs_RTC_vs_ITC",
                    "test": "cochran_q",
                    "statistic": _fmt(statistic),
                    "p_value": _fmt(p_value),
                    "adjusted_p_value": "",
                    "significant": "true" if p_value < alpha else "false",
                    "delta_accuracy": "",
                }
            )

        if bool(stats_cfg.get("mcnemar", True)):
            pair_payload: list[tuple[str, float, float, float]] = []
            for name, first, second in comparisons:
                a = condition_index[first]
                b = condition_index[second]
                statistic, p_value = mcnemar_exact(score_matrix[:, a], score_matrix[:, b])
                delta = float(score_matrix[:, a].mean() - score_matrix[:, b].mean())
                pair_payload.append((name, statistic, p_value, delta))
            adjusted = holm_adjust([item[2] for item in pair_payload])
            for (name, statistic, p_value, delta), adjusted_p in zip(pair_payload, adjusted):
                paired_rows.append(
                    {
                        "run_id": resolved_run_id,
                        "model_id": model_id,
                        "comparison": name,
                        "test": "mcnemar",
                        "statistic": _fmt(statistic),
                        "p_value": _fmt(p_value),
                        "adjusted_p_value": _fmt(adjusted_p),
                        "significant": "true" if adjusted_p < alpha else "false",
                        "delta_accuracy": _fmt(delta),
                    }
                )

        if bootstrap_enabled:
            ci_rows.extend(
                _bootstrap_rows(
                    run_id=resolved_run_id,
                    model_id=model_id,
                    target_ids=target_ids,
                    scores=score_matrix,
                    target_to_source=target_to_source,
                    comparisons=comparisons,
                    resamples=resamples,
                    confidence_level=confidence_level,
                    seed=derive_seed(project_seed(config), "source-video-bootstrap", resolved_run_id, model_id),
                )
            )

        categories = sorted({target_to_category[target_id] for target_id in target_ids})
        for category in categories:
            category_targets = [target_id for target_id in target_ids if target_to_category[target_id] == category]
            for condition in CONDITIONS:
                category_score_rows = [row_lookup[(model_id, target_id, condition)] for target_id in category_targets]
                n = len(category_score_rows)
                correct = sum(int(row["score"]) for row in category_score_rows)
                invalid = sum(not parse_bool(row["valid_response"]) for row in category_score_rows)
                category_rows.append(
                    {
                        "run_id": resolved_run_id,
                        "model_id": model_id,
                        "crime_category": category,
                        "condition": condition,
                        "n": str(n),
                        "correct_count": str(correct),
                        "invalid_count": str(invalid),
                        "accuracy": _fmt(correct / n if n else 0.0),
                    }
                )

    _replace_run_rows(accuracy_path, ACCURACY_FIELDS, accuracy_rows, run_id=resolved_run_id, dry_run=dry_run)
    _replace_run_rows(paired_path, PAIRED_FIELDS, paired_rows, run_id=resolved_run_id, dry_run=dry_run)
    _replace_run_rows(ci_path, CI_FIELDS, ci_rows, run_id=resolved_run_id, dry_run=dry_run)
    _replace_run_rows(category_path, CATEGORY_FIELDS, category_rows, run_id=resolved_run_id, dry_run=dry_run)

    target_counts = {len(payload[0]) for payload in matrices.values()}
    if len(target_counts) != 1:
        raise DatasetError(f"Models do not cover the same target count: {sorted(target_counts)}")
    target_count = next(iter(target_counts))
    if verbose:
        print(
            f"[statistics] {resolved_run_id}: {len(matrices)} model(s) × {target_count} paired targets; "
            f"bootstrap={resamples if bootstrap_enabled else 0}"
        )
    return StatisticsResult(
        run_id=resolved_run_id,
        model_count=len(matrices),
        target_count=target_count,
        condition_accuracy_path=str(accuracy_path),
        paired_tests_path=str(paired_path),
        confidence_intervals_path=str(ci_path),
        category_results_path=str(category_path),
    )


__all__ = [
    "ACCURACY_FIELDS",
    "PAIRED_FIELDS",
    "CI_FIELDS",
    "CATEGORY_FIELDS",
    "StatisticsResult",
    "cochran_q",
    "mcnemar_exact",
    "holm_adjust",
    "analyze_run",
]
