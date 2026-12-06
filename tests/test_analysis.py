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
