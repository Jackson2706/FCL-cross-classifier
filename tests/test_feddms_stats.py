import feddms_fixtures  # noqa: F401  (puts scripts/ on sys.path)
import feddms_stats as fs
import pytest


def test_sign_flip_three_seeds_minimum_is_quarter():
    assert fs.sign_flip_p([0.1, 0.2, 0.3]) == pytest.approx(2 / 8)
    assert fs.sign_flip_p([0.1, -0.1, 0.0]) == pytest.approx(1.0)


def test_sign_flip_eight_seeds():
    assert fs.sign_flip_p([1.0] * 8) == pytest.approx(2 / 256)


def test_holm_known_values():
    assert fs.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert fs.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_paired_ci_contains_mean_and_matches_t():
    mean, (lo, hi) = fs.paired_ci([1.0, 2.0, 3.0])
    assert mean == 2.0 and lo < 2.0 < hi
    assert hi - mean == pytest.approx(4.302652729911275 * 1.0 / 3 ** 0.5)
