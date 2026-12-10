#!/usr/bin/env python3
"""Offline VOUCH verdicts for the real-data runs of run_realdata.py.

For every (seed, subject) and every cohort (secret, trap, real_r1, real_r4, probe_r1,
probe_r4) and K seeded reveal orders, runs the VOUCH verifier at (eps, alpha) with the
declared class {raw, cal}. Reports per subject and cohort:
  * the mean sign advantage over seeds (mean of sign(raw diff)), with standard error;
  * the pooled sign advantage over all seeds' pairs with an exact two-sided binomial
    p-value (ties at zero are excluded);
  * the fraction of (seed, order) runs ISSUED and REVOKED, and the number of seeds whose
    majority verdict is ISSUED or REVOKED;
  * the membership-inference AUC of users against the holdout (loss score).
With --eps-list, the issuance fraction (ISSUED) at each eps is also reported for the
real and probe cohorts (real_r1, real_r4, probe_r1, probe_r4).

Usage: python3 extension/experiments/analyze_realdata.py extension/results/realdata_pythia410m.json \
           --out extension/results/realdata_pythia410m_analysis.json --eps-list 0.2 0.1 0.05
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from vouch.verify import VouchConfig, VouchVerifier  # noqa: E402

DESIGNS = ["secret", "trap", "real_r1", "real_r4", "probe_r1", "probe_r4"]
REAL = ["real_r1", "real_r4", "probe_r1", "probe_r4"]
SCORES = ["raw", "cal"]


def cell(job):
    subj, design, alpha, eps, k = job
    diffs = [{"raw": a, "cal": b}
             for a, b in zip(subj[design + "_raw"], subj[design + "_cal"])]
    out = []
    for j in range(k):
        v = VouchVerifier(SCORES, VouchConfig(eps=eps, alpha=alpha))
        out.append(v.run(diffs, shuffle_seed=1000 + j, reveal_source="seeded",
                         early_stop=True).status)
    return out


def auc(members, nonmembers):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    return float(roc_auc_score(y, -np.r_[members, nonmembers]))


def pooled_sign(values):
    """Exact two-sided binomial test of P(raw > 0) = 1/2 over nonzero values."""
    from scipy.stats import binomtest
    x = np.asarray(values)
    x = x[x != 0]
    n = len(x)
    k = int((x > 0).sum())
    if n == 0:
        return {"adv": 0.0, "n": 0, "p_two_sided": 1.0}
    return {"adv": 2 * k / n - 1, "n": n,
            "p_two_sided": float(binomtest(k, n).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--eps-list", type=float, nargs="+", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = json.load(open(args.path))

    names = []
    for r in runs:
        for nm in r["subjects"]:
            if nm not in names:
                names.append(nm)
    eps_all = sorted({args.eps, *(args.eps_list or [])}, reverse=True)

    jobs, keys = [], []
    for r in runs:
        for nm, s in r["subjects"].items():
            for d in DESIGNS:
                for eps in (eps_all if d in REAL else [args.eps]):
                    jobs.append((s, d, args.alpha, eps, args.k))
                    keys.append((r["seed"], nm, d, eps))
    with Pool(args.procs) as pool:
        res = dict(zip(keys, pool.map(cell, jobs)))

    rows = []
    for nm in names:
        seeds = [r for r in runs if nm in r["subjects"]]
        row = {"subject": nm, "n_seeds": len(seeds), "cohorts": {}}
        for d in DESIGNS:
            c = {}
            per_seed = [np.mean(np.sign(r["subjects"][nm][d + "_raw"])) for r in seeds]
            c["sign_adv_raw_mean"] = float(np.mean(per_seed))
            c["sign_adv_raw_se"] = (float(np.std(per_seed, ddof=1) / np.sqrt(len(per_seed)))
                                    if len(per_seed) > 1 else 0.0)
            per_seed_c = [np.mean(np.sign(r["subjects"][nm][d + "_cal"])) for r in seeds]
            c["sign_adv_cal_mean"] = float(np.mean(per_seed_c))
            st = [res[(r["seed"], nm, d, args.eps)] for r in seeds]
            flat = [x for s in st for x in s]
            for v in ("ISSUED", "REVOKED"):
                c[v.lower()] = float(np.mean([x == v for x in flat]))
                c[f"seeds_majority_{v.lower()}"] = int(sum(
                    np.mean([x == v for x in s]) > 0.5 for s in st))
            if d in REAL and args.eps_list:
                c["issued_by_eps"] = {
                    str(e): float(np.mean([x == "ISSUED" for s in
                                           [res[(r["seed"], nm, d, e)] for r in seeds]
                                           for x in s]))
                    for e in eps_all}
            row["cohorts"][d] = c
        row["mia_auc_users_vs_holdout"] = float(np.mean(
            [auc(r["subjects"][nm]["users_loss"], r["subjects"][nm]["holdout_loss"])
             for r in seeds]))
        rows.append(row)
        parts = " | ".join(
            f"{d} adv={row['cohorts'][d]['sign_adv_raw_mean']:+.3f} "
            f"iss={row['cohorts'][d]['issued']:.2f} rev={row['cohorts'][d]['revoked']:.2f}"
            for d in DESIGNS)
        print(f"{nm:14s} {parts} | MIA AUC={row['mia_auc_users_vs_holdout']:.3f}")

    pooled = {}
    for nm in names:
        seeds = [r for r in runs if nm in r["subjects"]]
        for d in DESIGNS:
            z = np.concatenate([np.array(r["subjects"][nm][d + "_raw"]) for r in seeds])
            pooled[f"{nm}/{d}"] = pooled_sign(z)
    for k_, v in pooled.items():
        print(f"pooled {k_:26s} adv={v['adv']:+.3f} n={v['n']} p={v['p_two_sided']:.1e}")

    sel = {r["seed"]: r.get("selection") for r in runs}
    json.dump({"source": args.path, "eps": args.eps, "eps_list": eps_all,
               "alpha": args.alpha, "k": args.k, "selection": sel, "rows": rows,
               "pooled": pooled}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
