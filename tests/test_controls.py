from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from cli.main import build_parser
from data.processes.common import load_config
from data.processes.frames import load_frame_sampling
from data.processes.targets import load_targets
from experiments.controls.common import bca_mean, paired_bca
from experiments.controls.diagnostics import _exact_mcnemar_p, diagnostics_root
from experiments.controls.frame_matched import (
    construct_frame_matched_trials,
    frame_matched_root,
    load_sampling,
    nearest_preference_duplicate_audit,
    prepare_frame_matched,
    validate_frame_matched,
)
from experiments.controls.text_only import (
    build_text_only_prompt,
    construct_text_only_trials,
    text_only_root,
    validate_text_only,
)
from experiments.controls.common import ite_trials, transition_counts
from models.evaluators.base import build_prompt, parse_choice


FROZEN_FILES = (
    "data/metadata/targets.csv",
    "data/metadata/trials.csv",
    "data/metadata/frame_sampling.csv",
    "data/metadata/contexts.csv",
    "data/metadata/distractors.csv",
    "experiments/results/raw_predictions.csv",
    "experiments/results/scores.csv",
    "experiments/results/statistics.json",
    "experiments/results/condition_summary.csv",
    "experiments/results/pairwise_summary.csv",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frame_matched_preparation_is_deterministic_complete_and_isolated():
    cfg = load_config()
    frozen_before = {name: _sha256(Path(name)) for name in FROZEN_FILES}

    first_path = prepare_frame_matched(cfg)
    first_bytes = first_path.read_bytes()
    second_path = prepare_frame_matched(cfg)
    assert second_path.read_bytes() == first_bytes
    result = validate_frame_matched(cfg)
    assert result["targets"] == 469
    assert result["nearest_preference_duplicate_targets"] == 0
    assert result["nearest_preference_duplicate_selections"] == 0
    assert result["uniqueness_adjusted_targets"] == 0
    assert result["uniqueness_adjusted_positions"] == 0
    assert nearest_preference_duplicate_audit(cfg) == {
        "nearest_preference_duplicate_targets": 0,
        "nearest_preference_duplicate_selections": 0,
        "uniqueness_adjusted_targets": 0,
        "uniqueness_adjusted_positions": 0,
    }

    targets = {row["target_id"]: row for row in load_targets(cfg)}
    main_counts = Counter((row["target_id"], row["condition"]) for row in load_frame_sampling(cfg))
    rows = load_sampling(cfg)
    by_target = {}
    for row in rows:
        by_target.setdefault(row["target_id"], []).append(row)
    assert len(by_target) == 469

    ite_by_target = ite_trials(cfg)
    control_by_target = {row["target_id"]: row for row in construct_frame_matched_trials(cfg)}
    for target_id, group in by_target.items():
        group.sort(key=lambda row: int(row["sequence_index"]))
        target = targets[target_id]
        expected = main_counts[(target_id, "CTX1")]
        assert len(group) == expected
        assert expected == main_counts[(target_id, "ITE")] + 8
        start = float(target["start_sec"])
        end = float(target["end_sec"])
        requested = [float(row["requested_source_timestamp_sec"]) for row in group]
        native_ts = [float(row["native_frame_timestamp_sec"]) for row in group]
        native_indices = [int(row["native_frame_index"]) for row in group]
        assert all(start <= value < end for value in requested)
        assert all(start <= value < end for value in native_ts)
        assert native_indices == sorted(native_indices)
        assert len(native_indices) == len(set(native_indices))

        ite = ite_by_target[target_id]
        control = control_by_target[target_id]
        for field in (
            "target_id", "source_id", "visible_start_sec", "visible_end_sec",
            "target_start_in_input_sec", "target_end_in_input_sec", "option_a", "option_b",
            "option_c", "correct_option", "option_seed", "prompt_id",
        ):
            assert control[field] == ite[field]
        assert build_prompt(control) == build_prompt(ite)

    frozen_after = {name: _sha256(Path(name)) for name in FROZEN_FILES}
    assert frozen_after == frozen_before


def test_text_only_construction_is_choices_only_and_matches_ite():
    cfg = load_config()
    result = validate_text_only(cfg)
    assert result["trials"] == 469
    controls = construct_text_only_trials(cfg)
    ite_by_target = ite_trials(cfg)
    assert len(controls) == 469
    for row in controls:
        assert "frames" not in row
        assert "crime_category" not in row
        ite = ite_by_target[row["target_id"]]
        assert (row["option_a"], row["option_b"], row["option_c"], row["correct_option"]) == (
            ite["option_a"], ite["option_b"], ite["option_c"], ite["correct_option"],
        )
        prompt = build_text_only_prompt(row)
        assert "No video is provided." in prompt
        assert "Target interval:" not in prompt
        assert row["target_id"] not in prompt
        assert row["source_id"] not in prompt
        assert parse_choice("A") == ("A", True)


def test_group_a_bca_and_transition_helpers_are_deterministic():
    cfg = load_config()
    before = np.asarray([0, 0, 1, 1, 0, 1, 0, 1], dtype=float)
    after = np.asarray([1, 0, 1, 0, 1, 1, 0, 1], dtype=float)
    a = bca_mean(after - before, cfg)
    b = bca_mean(after - before, cfg)
    assert a == b
    delta_a = paired_bca(after, before, cfg)
    delta_b = paired_bca(after, before, cfg)
    assert delta_a == delta_b
    assert transition_counts(before, after) == (2, 1)


def test_exact_mcnemar_known_fixture():
    assert _exact_mcnemar_p(0, 0) == 1.0
    assert np.isclose(_exact_mcnemar_p(3, 0), 0.25)
    assert np.isclose(_exact_mcnemar_p(2, 2), 1.0)


def test_control_cli_contract_and_output_roots_are_additive():
    parser = build_parser()
    args = parser.parse_args(["experiments", "frame-matched-controls", "replay-ite", "--model", "qwen3", "--limit", "20"])
    assert args.model == "qwen3" and args.limit == 20
    args = parser.parse_args(["experiments", "frame-matched-controls", "run", "--model", "qwen3", "--limit", "1"])
    assert args.model == "qwen3" and args.limit == 1
    args = parser.parse_args(["experiments", "text-only-controls", "analyze"])
    assert args.experiments_command == "text-only-controls"
    args = parser.parse_args(["experiments", "diagnostics"])
    assert args.experiments_command == "diagnostics"

    cfg = load_config()
    roots = {frame_matched_root(cfg), text_only_root(cfg), diagnostics_root(cfg)}
    frozen = {Path(name).resolve() for name in FROZEN_FILES}
    assert all(root.resolve().is_relative_to(Path("experiments/results").resolve()) for root in roots)
    assert not any(root.resolve() in frozen for root in roots)
