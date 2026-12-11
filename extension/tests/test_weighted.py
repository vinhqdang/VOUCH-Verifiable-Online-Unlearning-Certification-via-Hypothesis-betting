"""Synthetic tests for the weighted / unweighted certificates (no results file needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from extension.experiments import analyze_weighted as aw  # noqa: E402


def _balanced(n):
    """Exactly fair +-1 pool (mean 0)."""
    return np.array([1.0] * (n // 2) + [-1.0] * (n - n // 2))


def _pool_with_mean(n, mean):
    """+-1 pool with the given mean (n * (1 + mean) / 2 entries equal to +1)."""
    k = round(n * (1.0 + mean) / 2.0)
    return np.array([1.0] * k + [-1.0] * (n - k))


def _cohorts(salt, reps, n, f, real, trap):
    T = np.empty((reps, n))
    is_real = np.empty((reps, n), dtype=bool)
    for r in range(reps):
        rng = np.random.default_rng([salt, r])
        T[r], is_real[r] = aw.draw_cohort(rng, n, f, real, trap)
    return T, is_real


def test_unweighted_issues_under_zero_mean_null():
    real = _balanced(1024)
    trap = _balanced(256)
    T, _ = _cohorts(1, reps=200, n=2048, f=1.0, real=real, trap=trap)
    issued, _ = aw.certify(T, eps=0.2, c=1.0, V=1.0, alpha=0.05)
    assert issued.mean() >= 0.90


def test_weighted_controls_level_while_unweighted_does_not():
    f = 0.25
    real = _pool_with_mean(10000, 0.3)   # Delta_o = 0.3 >= eps
    trap = _balanced(1000)               # Delta_trap = 0
    T, is_real = _cohorts(2, reps=400, n=2048, f=f, real=real, trap=trap)

    Yw = aw.weighted_terms(T, is_real, f)
    issued_w, _ = aw.certify(Yw, eps=0.2, c=1.0 / f, V=1.0 / f, alpha=0.05)
    assert issued_w.mean() <= 0.05

    # Unweighted mixture mean is f * 0.3 = 0.075 < eps, so it should issue.
    issued_u, _ = aw.certify(T, eps=0.2, c=1.0, V=1.0, alpha=0.05)
    assert issued_u.mean() >= 0.50


@pytest.mark.parametrize("f", aw.F_GRID)
@pytest.mark.parametrize("eps", aw.EPS)
def test_lambda_times_c_below_one_for_all_configs(f, eps):
    for c, V in ((1.0, 1.0), (1.0 / f, 1.0 / f)):
        lam = aw.lam_for(eps, c, V)
        assert 0.0 < lam
        assert lam * c < 1.0


def test_certify_rejects_terms_outside_c():
    with pytest.raises(AssertionError):
        aw.certify(np.array([[2.0, 0.0]]), eps=0.2, c=1.0, V=1.0)


def test_certify_never_issues_when_mean_is_above_eps():
    Y = np.ones((3, 500))                # mean 1 > eps: the upper arm cannot cross
    issued, times = aw.certify(Y, eps=0.2, c=1.0, V=1.0)
    assert not issued.any()
    assert (times == 0).all()


def test_weighted_equals_unweighted_at_f_one():
    rng = np.random.default_rng(3)
    terms, is_real = aw.draw_cohort(rng, 300, 1.0, _balanced(64), _balanced(64))
    assert is_real.all()
    assert np.array_equal(aw.weighted_terms(terms, is_real, 1.0), terms)


def test_draw_cohort_real_fraction_and_trap_weight():
    rng = np.random.default_rng(4)
    terms, is_real = aw.draw_cohort(rng, 20000, 0.25, _balanced(100), _balanced(100))
    assert abs(is_real.mean() - 0.25) < 0.01
    Yw = aw.weighted_terms(terms, is_real, 0.25)
    assert np.all(Yw[~is_real] == 0.0)
    assert np.all(np.abs(Yw[is_real]) == 4.0)
