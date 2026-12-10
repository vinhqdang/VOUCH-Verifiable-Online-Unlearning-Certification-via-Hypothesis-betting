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


def test_power_frontier_and_spike_and_slab_optimality():
    rng = np.random.default_rng(2)
    for _ in range(300):
        k = 7
        q = rng.dirichlet(np.ones(k))
        mu = rng.uniform(0, 1, k)
        c = rng.uniform(1, 5)
        # random P with q/p <= c: P = q/c + (1 - 1/c) D
        D = rng.dirichlet(np.ones(k))
        p = q / c + (1 - 1 / c) * D
        assert c_of(p, q, mu) <= c + 1e-9
        bound = (q @ mu) / c + (1 - 1 / c) * mu.max()
        assert p @ mu <= bound + 1e-12        # T4 upper bound
        # spike-and-slab with the spike on argmax mu attains it
        Ds = np.zeros(k); Ds[np.argmax(mu)] = 1
        ps = q / c + (1 - 1 / c) * Ds
        assert abs(ps @ mu - bound) < 1e-12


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
