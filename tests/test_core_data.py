from collections import Counter

import pytest

from data.processes.common import CONDITIONS, load_config
from data.processes.contexts import construct_contexts
from data.processes.frames import master_grid_indices, sample_target_rows
from data.processes.targets import select_ablation_targets
from data.processes.trials import assign_options, construct_trials


def test_active_study_metadata_invariants():
    cfg = load_config()
    contexts = construct_contexts(cfg)
    assert len(contexts) == 469 * 4
    assert len(select_ablation_targets(cfg)) == 235
    options = assign_options(cfg)
    assert Counter(row["correct_option"] for row in options.values()) == {"A": 157, "B": 156, "C": 156}
    trials = construct_trials(cfg, sampling_fps=4)
    assert len(trials) == 469 * 4
    by_target = {}
    for row in trials:
        by_target.setdefault(row["target_id"], []).append(row)
    for rows in by_target.values():
        assert {row["condition"] for row in rows} == set(CONDITIONS)
        assert len({(r["option_a"], r["option_b"], r["option_c"], r["correct_option"]) for r in rows}) == 1


def test_global_grid_context_and_density_nesting():
    assert master_grid_indices("1", "2", 8) == list(range(8, 16))
    assert master_grid_indices("1", "2", 4) == [8, 10, 12, 14]
    target = {"target_id": "t", "source_id": "s", "start_sec": "3", "end_sec": "5"}
    contexts = {
        ("t", "ITE"): {"visible_start_sec": "3", "visible_end_sec": "5"},
        ("t", "CTX1"): {"visible_start_sec": "2", "visible_end_sec": "6"},
        ("t", "CTX2"): {"visible_start_sec": "1", "visible_end_sec": "7"},
        ("t", "CTX3"): {"visible_start_sec": "0", "visible_end_sec": "8"},
    }
    r4 = sample_target_rows(target=target, contexts=contexts, sampling_fps=4, native_fps=30.0, frame_count=300)
    r8 = sample_target_rows(target=target, contexts=contexts, sampling_fps=8, native_fps=30.0, frame_count=300)
    def sets(rows):
        out = {}
        for row in rows:
            out.setdefault(row["condition"], set()).add(int(row["native_frame_index"]))
        return out
    s4, s8 = sets(r4), sets(r8)
    assert s4["ITE"] <= s4["CTX1"] <= s4["CTX2"] <= s4["CTX3"]
    for condition in CONDITIONS:
        assert s4[condition] <= s8[condition]


def test_context_intervals_are_cumulative():
    cfg = load_config()
    rows = construct_contexts(cfg)
    first_id = rows[0]["target_id"]
    by_condition = {r["condition"]: r for r in rows if r["target_id"] == first_id}
    ite = by_condition["ITE"]
    for seconds, name in ((1.0, "CTX1"), (2.0, "CTX2"), (3.0, "CTX3")):
        row = by_condition[name]
        assert float(row["visible_start_sec"]) == pytest.approx(float(ite["visible_start_sec"]) - seconds)
        assert float(row["visible_end_sec"]) == pytest.approx(float(ite["visible_end_sec"]) + seconds)
