#!/usr/bin/env python3
"""Offline weighted vs. unweighted certificate analysis for the real-data canary designs.

The auditor plants a MIXTURE canary design: each canary pair is a real e-mail pair (from
real_r1) with probability f, otherwise a trap pair. The organic law Q is the real e-mail
pair law, so the density ratio is w = 1/f on real pairs and w = 0 on trap pairs; the
weighted certificate uses c = 1/f and V = 1 + chi^2 = 1/f. The unweighted certificate
ignores the pair type (c = V = 1).

For every subject, f in F, cohort size N and replicate, a seed is drawn uniformly among the
seeds that have the subject, N pair terms are drawn i.i.d. from that seed's real_r1 and trap
pools (with replacement, real with probability f), and both certificates are run on the same
cohort. A certificate is two one-sided betting arms at alpha/2 each; it ISSUES iff both arms
reach 1/(alpha/2) at some time t <= N. The output records the issuance rate and the median
issuance time (the time both arms had crossed, i.e. the later of the two crossings).

Usage:
  python3 extension/experiments/analyze_weighted.py extension/results/realdata_pythia410m.json \
      --out extension/results/realdata_weighted.json [--reps 200] [--subjects none retrain]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

F_GRID = (1.0, 0.5, 0.25, 0.1)
NS = (128, 256, 512, 1024, 2048)
EPS = (0.2, 0.1)
ALPHA = 0.05
REPS = 200
SALT = 20260611          # base entropy for the per-replicate cohort generators
TIE_SALT = 7919          # base entropy for the tie-breaking generators
DESIGN_INDEX = {"real_r1": 0, "trap": 1, "probe_r1": 2}
METHODS = ("unweighted", "weighted")

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.abspath(os.path.join(HERE, ".."))
DEFAULT_IN = os.path.join(EXT_DIR, "results", "realdata_pythia410m.json")
DEFAULT_OUT = os.path.join(EXT_DIR, "results", "realdata_weighted.json")


def lam_for(eps, c, V):
    """Betting fraction lambda = eps / (V + eps^2 + c*eps)."""
    return eps / (V + eps * eps + c * eps)


def _arm_crossing(Y, eps, lam, upper, level):
    """1-based first time the arm's wealth reaches `level`; 0 if it never does within N.

    Upper arm (certifies mean < eps): factor 1 + lam*(eps - Y).
    Lower arm (certifies mean > -eps): factor 1 + lam*(eps + Y).
    Wealth is a running product, so the crossing is taken on the cumulative sum of log-factors.
    """
    x = (eps - Y) if upper else (eps + Y)
    arg = lam * x
    assert np.all(1.0 + arg > 0.0), "wealth factors must be positive"
    logw = np.cumsum(np.log1p(arg), axis=1)
    hit = logw >= np.log(level)
    crossed = hit.any(axis=1)
    first = np.argmax(hit, axis=1) + 1
    return np.where(crossed, first, 0)


def certify(Y, eps, c, V, alpha=ALPHA):
    """Two-sided certificate over a (reps, N) array of terms Y, vectorised over replicates.

    Each of the two arms is tested at alpha/2 with threshold 1/(alpha/2), using the same
    lambda. Returns (issued, issue_time): `issued` is a boolean array of shape (reps,) that is
    True iff both arms reached the threshold at some t <= N; `issue_time` is the time both arms
    had crossed (max of the two crossings), and 0 where nothing was issued.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[None, :]
    assert eps > 0 and c > 0 and V > 0
    lam = lam_for(eps, c, V)
    assert 0.0 < lam and lam * c < 1.0, f"need 0 < lambda*c < 1, got {lam * c}"
    assert np.all(np.abs(Y) <= c + 1e-12), "terms must lie in [-c, c]"
    level = 1.0 / (alpha / 2.0)
    t_up = _arm_crossing(Y, eps, lam, True, level)
    t_lo = _arm_crossing(Y, eps, lam, False, level)
    issued = (t_up > 0) & (t_lo > 0)
    issue_time = np.where(issued, np.maximum(t_up, t_lo), 0)
    return issued, issue_time


def signed_terms(diffs, rng):
    """T = +1 if diff > 0, -1 if diff < 0; exact ties get a fair +-1 from `rng`."""
    t = np.sign(np.asarray(diffs, dtype=float))
    ties = t == 0
    if ties.any():
        t[ties] = rng.choice([-1.0, 1.0], size=int(ties.sum()))
    return t


def draw_cohort(rng, n, f, real_terms, trap_terms):
    """Draw n pair terms i.i.d.: real with prob f (from real_terms), else trap (from trap_terms).

    Both pools are sampled with replacement. Returns (terms, is_real).
    """
    real_terms = np.asarray(real_terms, dtype=float)
    trap_terms = np.asarray(trap_terms, dtype=float)
    is_real = rng.random(n) < f
    k = int(is_real.sum())
    terms = np.empty(n, dtype=float)
    if k:
        terms[is_real] = real_terms[rng.integers(real_terms.size, size=k)]
    if n - k:
        terms[~is_real] = trap_terms[rng.integers(trap_terms.size, size=n - k)]
    return terms, is_real


def weighted_terms(terms, is_real, f):
    """Y = w(type) * T with w = 1/f on real pairs and 0 on trap pairs."""
    return np.where(is_real, np.asarray(terms, dtype=float) / f, 0.0)


def build_pools(runs, subjects):
    """Per-subject pools of signed terms, one entry per seed that has the subject.

    Returns (all_names, pools). `all_names` is the sorted list of every subject in the file;
    its positions are the subject indices used to seed the generators, so a `--subjects`
    subset reproduces the same numbers as the full run.
    """
    all_names = sorted({name for run in runs for name in run["subjects"]})
    pools = {}
    for name in subjects:
        subj_idx = all_names.index(name)
        entry = {"seeds": [], "real": [], "trap": [], "probe": []}
        for run in runs:
            s = run["subjects"].get(name)
            if s is None:
                continue
            seed = int(run["seed"])
            entry["seeds"].append(seed)
            for key, design in (("real", "real_r1"), ("trap", "trap"), ("probe", "probe_r1")):
                rng = np.random.default_rng([TIE_SALT, seed, subj_idx, DESIGN_INDEX[design]])
                terms = signed_terms(s[f"{design}_raw"], rng)
                assert terms.size > 0, f"empty {design} pool for {name} seed {seed}"
                entry[key].append(terms)
        if not entry["seeds"]:
            raise ValueError(f"subject {name!r} is absent from every run")
        pools[name] = entry
    return all_names, pools


def simulate_cell(entry, subj_idx, f_idx, n_idx, f, n, reps):
    """Draw `reps` cohorts of size n. Returns (T, Y_weighted), each of shape (reps, n).

    Replicate r uses numpy Generator default_rng([SALT, subject, f, N, r]); the first draw
    picks the seed uniformly among the seeds that have the subject.
    """
    T = np.empty((reps, n), dtype=float)
    Yw = np.empty((reps, n), dtype=float)
    n_seeds = len(entry["seeds"])
    for r in range(reps):
        rng = np.random.default_rng([SALT, subj_idx, f_idx, n_idx, r])
        k = int(rng.integers(n_seeds))
        terms, is_real = draw_cohort(rng, n, f, entry["real"][k], entry["trap"][k])
        T[r] = terms
        Yw[r] = weighted_terms(terms, is_real, f)
    return T, Yw


def reference(entry, F):
    """Per-subject reference quantities, pooled over the subject's seeds."""
    real = np.concatenate(entry["real"])
    trap = np.concatenate(entry["trap"])
    probe = np.concatenate(entry["probe"])
    d_real = float(real.mean())
    d_trap = float(trap.mean())
    return {
        "seeds": list(entry["seeds"]),
        "n_pairs": {"real_r1": int(real.size), "trap": int(trap.size), "probe_r1": int(probe.size)},
        "delta_organic": d_real,
        "delta_trap": d_trap,
        "delta_probe": float(probe.mean()),
        "delta_mixture": {str(f): f * d_real + (1.0 - f) * d_trap for f in F},
    }


def run_analysis(runs, subjects, reps, F=F_GRID, ns=NS, eps_list=EPS, alpha=ALPHA):
    all_names, pools = build_pools(runs, subjects)
    refs, rows = {}, []
    for name in subjects:
        entry = pools[name]
        subj_idx = all_names.index(name)
        refs[name] = reference(entry, F)
        for fi, f in enumerate(F):
            c = 1.0 / f
            for ni, n in enumerate(ns):
                T, Yw = simulate_cell(entry, subj_idx, fi, ni, f, n, reps)
                for eps in eps_list:
                    configs = (("unweighted", T, 1.0, 1.0), ("weighted", Yw, c, c))
                    for method, Y, cc, VV in configs:
                        issued, times = certify(Y, eps, cc, VV, alpha)
                        n_issued = int(issued.sum())
                        rows.append({
                            "subject": name,
                            "f": f,
                            "N": n,
                            "eps": eps,
                            "method": method,
                            "c": cc,
                            "V": VV,
                            "reps": reps,
                            "n_issued": n_issued,
                            "issued_rate": n_issued / reps,
                            "median_time": float(np.median(times[issued])) if n_issued else None,
                        })
    config = {
        "F": list(F),
        "NS": list(ns),
        "EPS": list(eps_list),
        "R": reps,
        "alpha": alpha,
        "threshold": 1.0 / (alpha / 2.0),
        "subject_index_order": all_names,
        "rng": "numpy default_rng([SALT, subject_index, f_index, N_index, replicate])",
        "seed_choice": "uniform among the seeds that have the subject, one per replicate",
    }
    return {"config": config, "reference": refs, "rows": rows}


def print_table(out, subjects):
    cfg = out["config"]
    print(f"{'subject':<14}{'D_organic':>11}{'D_trap':>9}{'D_probe':>9}")
    for name in subjects:
        r = out["reference"][name]
        print(f"{name:<14}{r['delta_organic']:>+11.3f}{r['delta_trap']:>+9.3f}{r['delta_probe']:>+9.3f}")
    ns = cfg["NS"]
    for eps in cfg["EPS"]:
        print(f"\nissuance rate, eps={eps} (unweighted/weighted), R={cfg['R']}")
        print(f"{'subject':<14}{'f':>6} " + " ".join(f"{'N=' + str(n):>11}" for n in ns))
        for name in subjects:
            for f in cfg["F"]:
                cells = []
                for n in ns:
                    by = {r["method"]: r["issued_rate"] for r in out["rows"]
                          if r["subject"] == name and r["f"] == f and r["N"] == n and r["eps"] == eps}
                    cells.append(f"{by['unweighted']:.2f}/{by['weighted']:.2f}")
                print(f"{name:<14}{f:>6g} " + " ".join(f"{c:>11}" for c in cells))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default=DEFAULT_IN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--subjects", nargs="+", default=None,
                    help="subject names to analyse (default: all subjects in the file)")
    args = ap.parse_args(argv)

    t0 = time.time()
    with open(args.input) as fh:
        runs = json.load(fh)
    available = sorted({name for run in runs for name in run["subjects"]})
    subjects = args.subjects if args.subjects else available
    unknown = [s for s in subjects if s not in available]
    if unknown:
        ap.error(f"unknown subjects {unknown}; available: {available}")

    out = run_analysis(runs, subjects, args.reps)
    out["config"]["input"] = os.path.relpath(os.path.abspath(args.input), EXT_DIR)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print_table(out, subjects)
    print(f"\nwrote {args.out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
