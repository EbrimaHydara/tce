import numpy as np

from experiments.statistics import _bootstrap, holm_adjust, mcnemar_exact
from models.evaluators.base import parse_choice


def test_conservative_choice_parser():
    assert parse_choice("A") == ("A", True)
    assert parse_choice("Option: c") == ("C", True)
    assert parse_choice("C. There is a man in black") == ("C", True)
    assert parse_choice("Answer: B - explanatory text") == ("B", True)
    assert parse_choice("A because it matches") == ("", False)
    assert parse_choice("A or B") == ("", False)
    assert parse_choice("A, B") == ("", False)


def test_paired_statistics_are_deterministic():
    first = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    second = np.array([0, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    _, p, gain, loss = mcnemar_exact(first, second)
    assert (gain, loss) == (2, 1) and 0 <= p <= 1
    assert holm_adjust([0.01, 0.04, 0.03, 0.2]) == [0.04, 0.09, 0.09, 0.2]
    matrix = np.array([[1, 0, 1, 1], [0, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    a = _bootstrap(matrix, resamples=100, confidence=0.95, seed=42)
    b = _bootstrap(matrix, resamples=100, confidence=0.95, seed=42)
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
