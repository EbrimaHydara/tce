import numpy as np

from experiments.statistics import _bootstrap, bca_interval
from models.evaluators.base import parse_choice


def test_conservative_choice_parser():
    assert parse_choice("A") == ("A", True)
    assert parse_choice("Option: c") == ("C", True)
    assert parse_choice("C. There is a man in black") == ("C", True)
    assert parse_choice("Answer: B - explanatory text") == ("B", True)
    assert parse_choice("A because it matches") == ("", False)
    assert parse_choice("A or B") == ("", False)
    assert parse_choice("A, B") == ("", False)


def test_paired_bca_bootstrap_is_deterministic_and_preserves_pairing():
    matrix = np.array(
        [[1, 0, 1, 1], [0, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 1]],
        dtype=np.int8,
    )
    a = _bootstrap(matrix, resamples=100, seed=42)
    b = _bootstrap(matrix, resamples=100, seed=42)
    assert np.array_equal(a, b)
    assert a.shape == (100, 4)

    # Each bootstrap contrast is obtained from the same target resamples used
    # for both conditions; it is never formed from independently resampled
    # condition columns.
    delta_boot = a[:, 3] - a[:, 0]
    values = matrix[:, 3].astype(float) - matrix[:, 0].astype(float)
    low, high = bca_interval(values, delta_boot, confidence=0.95)
    assert low <= values.mean() <= high


def test_bca_interval_known_fixture_and_degenerate_case():
    values = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    matrix = np.column_stack([values, values, values, values]).astype(np.int8)
    boot = _bootstrap(matrix, resamples=1000, seed=42)
    low, high = bca_interval(values, boot[:, 0], confidence=0.95)
    assert np.isclose(low, 0.125)
    assert np.isclose(high, 0.875)

    constant = np.ones(8, dtype=float)
    constant_boot = np.ones(100, dtype=float)
    assert bca_interval(constant, constant_boot, confidence=0.95) == (1.0, 1.0)


def test_v1_evidence_outputs_and_single_column_figure():
    import csv
    from pathlib import Path

    from PIL import Image

    from data.processes.common import load_config
    from experiments.evidence import generate_evidence
    from experiments.figures import FIGURE2_WIDTH_IN

    cfg = load_config("configs/tce.yaml")
    outputs = generate_evidence(cfg)

    assert FIGURE2_WIDTH_IN <= 3.5

    with Path(outputs["nonconforming_summary"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    total = next(row for row in rows if row["model"] == "ALL" and row["condition"] == "ALL")
    assert total["n_trials"] == "3752"
    assert total["nonconforming"] == "19"

    with Path(outputs["duration_stratified"]).open(newline="", encoding="utf-8") as handle:
        duration = list(csv.DictReader(handle))
    assert {row["duration_group"] for row in duration} == {"<=2.0s", ">2.0s"}
    assert {row["n_targets"] for row in duration if row["duration_group"] == "<=2.0s"} == {"79"}
    assert {row["n_targets"] for row in duration if row["duration_group"] == ">2.0s"} == {"390"}

    image = Image.open(outputs["figure_png"])
    width_in = image.width / float(image.info["dpi"][0])
    assert width_in <= 3.5 + 1e-3
