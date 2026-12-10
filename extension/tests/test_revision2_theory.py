"""Numerical checks of the revision-2 theory (no model weights needed).

Notation: records i with organic probability q_i, canary probability p_i,
memorisation mu_i in [0,1] (expected per-pair term if trained and not
unlearned), provider skip fraction s_i in [0,1]. Canary advantage
E_P[mu s], organic advantage E_Q[mu s].
"""
import math

import numpy as np


def hideable(p, q, mu, eps):
    """B(eps) = sup_s E_Q[mu s] s.t. E_P[mu s] <= eps (fractional knapsack)."""
    cost, val = p * mu, q * mu
    ratio = np.where(cost > 0, val / np.maximum(cost, 1e-300), np.inf)
    order = np.argsort(-ratio)
    budget, out = eps, 0.0
    for i in order:
        if val[i] <= 0:
            continue
        if cost[i] <= 0:
            out += val[i]
            continue
        take = min(1.0, budget / cost[i])
        out += take * val[i]
        budget -= take * cost[i]
        if budget <= 1e-15:
            break
    return out


def c_of(p, q, mu):
    m = mu > 0
    return float(np.max(q[m] / np.maximum(p[m], 1e-300)))


def test_weighted_sharp_bound_reduces_and_dominates():
    rng = np.random.default_rng(0)
    for _ in range(300):
        k = 9
        p, q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        mu = rng.uniform(0, 1, k)
        piq = float(q @ mu)
        tv_mu = float(np.clip(q - p, 0, None) @ mu)
        for eps in (0.01, 0.05, 0.2):
            b = hideable(p, q, mu, eps)
            # T1: never above the organic total, nor eps + mu-weighted TV
            assert b <= piq + 1e-12
            assert b <= eps + tv_mu + 1e-12
            # attained by a feasible s (the knapsack solution is a profile)
        # mu = 1 recovers the unweighted Neyman-Pearson power of the paper
        b1 = hideable(p, q, np.ones(k), 0.1)
        assert b1 <= 0.1 + 0.5 * np.abs(p - q).sum() + 1e-12
    # identical distributions: nothing beyond eps can be hidden
    p = rng.dirichlet(np.ones(6)); mu = rng.uniform(0, 1, 6)
    assert abs(hideable(p, p, mu, 0.05) - min(0.05, p @ mu)) < 1e-12


def test_multiplicative_soundness_and_tightness():
    rng = np.random.default_rng(1)
    for _ in range(300):
        k = 8
        p, q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        mu = rng.uniform(0.05, 1, k)
        c = c_of(p, q, mu)
        for eps in (0.001, 0.01, 0.1):
            b = hideable(p, q, mu, eps)
            assert b <= c * eps + 1e-12          # T2
        # tight for eps below the mu-weighted canary mass of the max-ratio record
        i = int(np.argmax(q / p))
        eps = 0.5 * p[i] * mu[i]
        assert abs(hideable(p, q, mu, eps) - c * eps) < 1e-12


def test_tv_bound_is_vacuous_where_multiplicative_is_not():
    # spike-and-slab: half the cohort organic, half memorable (detectable) canaries
    k = 10
    q = np.r_[np.full(k, 1 / k), 0.0]
    d = np.r_[np.zeros(k), 1.0]
    p = 0.5 * q + 0.5 * d
    mu = np.r_[np.full(k, 0.1), 1.0]
    c = c_of(p, q, mu)
    assert abs(c - 2) < 1e-12
    tv = 0.5 * np.abs(p - q).sum()
    eps = 0.02
    assert eps + tv >= 0.5                     # TV ladder says almost nothing
    assert hideable(p, q, mu, eps) <= c * eps + 1e-12   # 0.04: meaningful


def kl_half(d):
    """KL(Bern(1/2) || Bern((1+d)/2))."""
    a = 0.5
    b = (1 + d) / 2
    return a * math.log(a / b) + a * math.log(a / (1 - b))


def test_minimax_rate_constants():
    # T3: lower bound log(1/alpha)/KL(Bern(1/2)||Bern((1+eps_o/c)/2)) ~ 2 c^2 log(1/alpha)/eps_o^2
    alpha = 0.05
    for c in (1.0, 2.0, 4.0):
        for eo in (0.05, 0.1):
            lb = math.log(1 / alpha) / kl_half(eo / c)
            approx = 2 * c ** 2 * math.log(1 / alpha) / eo ** 2
            assert 0.95 * approx <= lb <= 1.05 * approx
    # quadratic scaling in c
    r = (math.log(20) / kl_half(0.05 / 4)) / (math.log(20) / kl_half(0.05 / 2))
    assert 3.9 < r < 4.1


# ---------------------------------------------------------------------------
# Importance-weighted certificate (Theorem chi2), Monte Carlo checks.

def _weighted_run(p, w, h, eps_o, alpha, rng, nmax):
    V = float(p @ w ** 2)
    c = float(w.max())
    lam = eps_o / (V + eps_o ** 2 + c * eps_o)
    logw, thr = 0.0, math.log(1 / alpha)
    idx = rng.choice(len(p), size=nmax, p=p)
    t = np.where(rng.random(nmax) < (1 + h[idx]) / 2, 1.0, -1.0)
    y = w[idx] * t
    for n in range(nmax):
        logw += math.log1p(lam * (eps_o - y[n]))
        if logw >= thr:
            return n + 1
    return None


def _env():
    # canary law P over 4 pair types; organic law Q with w = q/p bounded
    p = np.array([0.4, 0.3, 0.2, 0.1])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    return p, q, q / p


def test_weighted_certificate_is_valid_at_least_favourable_profile():
    p, q, w = _env()
    V = float(p @ w ** 2)
    eps_o, alpha = 0.3, 0.1
    h = eps_o * w / V                       # least-favourable: E_Q h = eps_o
    assert abs(q @ h - eps_o) < 1e-12 and h.max() <= 1
    rng = np.random.default_rng(5)
    runs = 2000
    issued = sum(_weighted_run(p, w, h, eps_o, alpha, rng, 3000) is not None for _ in range(runs))
    # Ville: at most alpha (+ Monte Carlo slack)
    assert issued / runs <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / runs)


def test_weighted_certificate_time_within_bounds():
    p, q, w = _env()
    V = float(p @ w ** 2)
    c = float(w.max())
    eps_o, alpha = 0.3, 0.05
    rng = np.random.default_rng(6)
    taus = [_weighted_run(p, w, np.zeros(4), eps_o, alpha, rng, 100000) for _ in range(400)]
    assert all(t is not None for t in taus)
    mean = float(np.mean(taus))
    upper = 2 * (V + eps_o ** 2 + c * eps_o) * (math.log(1 / alpha) + math.log(2)) / eps_o ** 2
    x = eps_o * c / V
    lower = 2 * V * (1 - x ** 2) * math.log(1 / alpha) / eps_o ** 2
    se = np.std(taus, ddof=1) / math.sqrt(len(taus))
    assert lower - 4 * se <= mean <= upper + 4 * se


def test_unweighted_audit_fooled_by_two_sided_profile():
    # Corollary: with c > 1, a signed profile has zero canary advantage but positive
    # organic advantage; the weighted statistic still identifies it.
    p, q, w = _env()
    h = np.where(w > 1, 0.5, 0.0)
    h = h - (p @ h) / p[w < 1].sum() * (w < 1)   # make E_P h = 0 on the w<1 part
    assert abs(p @ h) < 1e-12 and q @ h > 0.1 and np.abs(h).max() <= 1
    assert abs(p @ (w * h) - q @ h) < 1e-12


def test_plugin_truncation_identity():
    rng = np.random.default_rng(7)
    for _ in range(200):
        k = 6
        p = rng.dirichlet(np.ones(k))
        p[0] = 0.0; p /= p.sum()                 # record 0 not covered by P
        q = rng.dirichlet(np.ones(k))
        h = rng.uniform(-1, 1, k)
        t = rng.uniform(1, 4)
        cov = p > 0
        w = np.where(cov, q / np.where(cov, p, 1), np.inf)
        wt = np.minimum(w, t)
        what = np.clip(wt + rng.normal(0, 0.2, k), 0, t) * cov
        hockey = float(q @ np.clip(1 - t / w, 0, None))
        lhs = q @ h
        rhs = float(p @ (what * h)) + float(p @ np.abs(np.where(cov, wt, 0) - what)) + hockey
        assert lhs <= rhs + 1e-12


def test_weighted_certificate_time_negative_mean_profile():
    # over-forgetting (Delta^o < 0) must not slow the certificate beyond the bound
    p, q, w = _env()
    V = float(p @ w ** 2); c = float(w.max())
    eps_o, alpha = 0.3, 0.05
    h = -0.5 * np.ones(4)
    rng = np.random.default_rng(8)
    taus = [_weighted_run(p, w, h, eps_o, alpha, rng, 100000) for _ in range(300)]
    upper = 2 * (V + eps_o ** 2 + c * eps_o) * (math.log(1 / alpha) + math.log(2)) / eps_o ** 2
    assert all(t is not None for t in taus) and np.mean(taus) <= upper


def test_weighted_certificate_tight_regime():
    # eps_o * c << V: mean stopping time close to 2 V log(1/alpha)/eps_o^2
    p = np.array([0.5, 0.5]); q = np.array([0.45, 0.55]); w = q / p
    V = float(p @ w ** 2); c = float(w.max())
    eps_o, alpha = 0.05, 1e-3
    rng = np.random.default_rng(9)
    taus = [_weighted_run(p, w, np.zeros(2), eps_o, alpha, rng, 400000) for _ in range(200)]
    lead = 2 * V * math.log(1 / alpha) / eps_o ** 2
    upper = 2 * (V + eps_o ** 2 + c * eps_o) * (math.log(1 / alpha) + math.log(2)) / eps_o ** 2
    m = float(np.mean(taus))
    assert 0.8 * lead <= m <= upper
    assert upper / lead < 1.25
