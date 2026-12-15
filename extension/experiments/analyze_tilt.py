#!/usr/bin/env python3
"""Weighted certificate under a non-degenerate density ratio, on real audit terms.

The organic law Q is uniform over the 1024 real_r1 e-mail pairs of a seed. The canary law
P_beta tilts Q towards long pairs: p_i is proportional to exp(beta * z_i), where z_i is the
min-max scaled mean character length of the pair. The true density ratio is
w_i = (1/1024) / p_i, with V = sum_i p_i w_i^2 = 1 + chi^2 and wbar = max_i w_i.

For every seed and beta a logistic-regression density-ratio estimate is fitted on 2000 draws
from P_beta (label 1) and 2000 uniform draws from Q (label 0); its weights are self-normalised,
clipped at their 99th percentile over the P-sample, and give Vhat (mean of the clipped weight
squared over the P-sample).

The audit is simulated on real terms: a replicate picks a seed uniformly among the eight,
draws N pair indices i.i.d. from P_beta of that seed, turns the stored raw score differences
into signed terms (random tie-breaking) and runs three certificates on the same cohort:
unweighted (c = 1, V = 1), weighted with the true ratio (c = wbar, V = V), and weighted with the
estimated ratio (c = chat, V = Vhat). A certificate issues iff both one-sided arms cross.

Reference quantities per subject and beta (averaged over seeds): Delta_o (organic mean of the
sign terms under Q), E_P[T] (mean under P_beta), corr(z, sign), V, wbar, chi2, Vhat, chat and
the L1 error sum_i p_i |what_i - w_i|.

Usage:
  PYTHONPATH=. python3 extension/experiments/analyze_tilt.py \
      --out extension/results/realdata_tilt.json [--reps 200]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from analyze_weighted import certify, signed_terms  # noqa: E402
from realdata import load_emails, split_pools  # noqa: E402

DEFAULT_IN = os.path.join(EXT_DIR, "results", "realdata_pythia410m.json")
DEFAULT_OUT = os.path.join(EXT_DIR, "results", "realdata_tilt.json")
CACHE = os.path.join(EXT_DIR, "data", "aeslc")

SUBJECTS = ("retrain", "honest@400", "selective@400")
BETAS = (0.0, 2.0, 4.0)
NS = (256, 512, 1024, 2048)
METHODS = ("unweighted", "weighted_known", "weighted_estimated")
EPS = 0.2
ALPHA = 0.05
REPS = 200
SALT = 20261215
N_PAIRS = 1024
N_FIT = 2000
CLIP_Q = 99.0
# Pool split, identical to the defaults of run_realdata.py.
SPLIT = dict(n_keep=3000, n_users=300, n_probe_pairs_r1=384, n_probe_pairs_r4=384,
             n_real_pairs_r1=1024, n_real_pairs_r4=512, n_holdout=500, n_provider_org=1000)
FEATURES = ("z", "z^2", "digit_frac", "upper_frac", "word_count/100")


def _frac(text, pred):
    return sum(1 for ch in text if pred(ch)) / max(len(text), 1)


def seed_setup(seed, emails):
    """Features, true and estimated density ratios for every beta of one seed."""
    pools = split_pools(emails, seed, **SPLIT)
    real = pools["real"][:2 * N_PAIRS]          # pair i = (real[2i], real[2i+1])
    t0, t1 = real[0::2], real[1::2]
    length = np.array([0.5 * (len(a) + len(b)) for a, b in zip(t0, t1)])
    z = (length - length.min()) / (length.max() - length.min())
    dig = np.array([0.5 * (_frac(a, str.isdigit) + _frac(b, str.isdigit))
                    for a, b in zip(t0, t1)])
    upp = np.array([0.5 * (_frac(a, str.isupper) + _frac(b, str.isupper))
                    for a, b in zip(t0, t1)])
    wc = np.array([0.5 * (len(a.split()) + len(b.split())) / 100.0 for a, b in zip(t0, t1)])
    F = np.column_stack([z, z * z, dig, upp, wc])
    X = StandardScaler().fit_transform(F)

    q = 1.0 / N_PAIRS
    out = {}
    for bi, beta in enumerate(BETAS):
        a = beta * z - (beta * z).max()
        p = np.exp(a)
        p /= p.sum()
        w = q / p
        V = float(np.sum(p * w * w))
        assert abs(float(np.sum(q * w)) - V) < 1e-9 * max(1.0, V), "E_Q w must equal V"
        wbar = float(w.max())

        rng = np.random.default_rng((seed, bi, 99))
        i1 = rng.choice(N_PAIRS, size=N_FIT, p=p)          # P-sample, label 1
        i0 = rng.integers(N_PAIRS, size=N_FIT)             # Q-sample, label 0
        Xf = np.vstack([X[i1], X[i0]])
        yf = np.r_[np.ones(N_FIT), np.zeros(N_FIT)].astype(int)
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xf, yf)
        assert np.array_equal(clf.classes_, [0, 1])
        d = clf.decision_function(X)                       # log P(1|x) / P(0|x)
        what = np.exp(np.clip(-d, -700.0, 700.0))          # P(0|x) / P(1|x)
        what = what / what[i1].mean()                      # self-normalise on P-sample
        chat = float(np.percentile(what[i1], CLIP_Q))
        what = np.minimum(what, chat)
        Vhat = float(np.mean(what[i1] ** 2))
        L1 = float(np.sum(p * np.abs(what - w)))
        out[bi] = dict(z=z, p=p, w=w, V=V, wbar=wbar, chi2=V - 1.0,
                       what=what, chat=chat, Vhat=Vhat, L1=L1)
    return out


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _mean_sd(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None
    sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    return float(vals.mean()), sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    t_start = time.time()

    with open(args.inp) as fh:
        runs = json.load(fh)
    emails = load_emails(CACHE)
    seeds = sorted(int(r["seed"]) for r in runs)
    by_seed = {int(r["seed"]): r for r in runs}
    setups = {s: seed_setup(s, emails) for s in seeds}
    print(f"setup done for seeds {seeds} in {time.time() - t_start:.1f}s", flush=True)

    # ---- reference quantities ----
    reference = {}
    for subj in SUBJECTS:
        raws = {s: np.asarray(by_seed[s]["subjects"][subj]["real_r1_raw"], dtype=float)
                for s in seeds}
        for s in seeds:
            assert raws[s].size == N_PAIRS
        reference[subj] = {}
        for bi, beta in enumerate(BETAS):
            per = {k: [] for k in ("Delta_o", "E_P_T", "corr_z_sign", "V", "wbar", "chi2",
                                   "Vhat", "chat", "L1_what")}
            for s in seeds:
                st = setups[s][bi]
                sg = np.sign(raws[s])
                per["Delta_o"].append(float(sg.mean()))
                per["E_P_T"].append(float(np.sum(st["p"] * sg)))
                if sg.std() > 0 and st["z"].std() > 0:
                    per["corr_z_sign"].append(float(np.corrcoef(st["z"], sg)[0, 1]))
                else:
                    per["corr_z_sign"].append(float("nan"))
                for k in ("V", "wbar", "chi2", "Vhat", "chat"):
                    per[k].append(st[k])
                per["L1_what"].append(st["L1"])
            ref = {}
            for k, vals in per.items():
                m, sd = _mean_sd(vals)
                ref[k] = {"mean": _f(m) if m is not None else None,
                          "sd": _f(sd) if sd is not None else None}
            ref["per_seed"] = {"Delta_o": per["Delta_o"], "E_P_T": per["E_P_T"]}
            reference[subj][str(beta)] = ref

    # ---- issuance simulation ----
    issuance = {}
    for si, subj in enumerate(SUBJECTS):
        recs = [(s, np.asarray(by_seed[s]["subjects"][subj]["real_r1_raw"], dtype=float))
                for s in seeds]
        issuance[subj] = {}
        for bi, beta in enumerate(BETAS):
            issuance[subj][str(beta)] = {m: {} for m in METHODS}
            for N in NS:
                counts = {m: 0 for m in METHODS}
                for r in range(args.reps):
                    rng = np.random.default_rng((si, bi, N, r, SALT))
                    s, raw = recs[int(rng.integers(len(recs)))]
                    st = setups[s][bi]
                    idx = rng.choice(N_PAIRS, size=N, p=st["p"])
                    T = signed_terms(raw[idx], rng)
                    cohorts = {
                        "unweighted": (T, 1.0, 1.0),
                        "weighted_known": (st["w"][idx] * T, st["wbar"], st["V"]),
                        "weighted_estimated": (st["what"][idx] * T, st["chat"], st["Vhat"]),
                    }
                    for m, (Y, c, V) in cohorts.items():
                        issued, _ = certify(Y[None, :], EPS, c, V, ALPHA)
                        counts[m] += int(issued[0])
                for m in METHODS:
                    issuance[subj][str(beta)][m][str(N)] = {
                        "rate": counts[m] / args.reps, "n_issued": counts[m],
                        "reps": args.reps}
            print(f"  {subj} beta={beta} done", flush=True)

    runtime = time.time() - t_start
    result = {
        "config": {
            "input": os.path.relpath(args.inp, EXT_DIR),
            "seeds": seeds,
            "subjects": list(SUBJECTS),
            "betas": list(BETAS),
            "Ns": list(NS),
            "methods": list(METHODS),
            "reps": args.reps,
            "eps": EPS,
            "alpha": ALPHA,
            "n_pairs": N_PAIRS,
            "split": SPLIT,
            "features": list(FEATURES),
            "classifier": {"model": "LogisticRegression", "C": 1.0, "max_iter": 1000,
                           "n_fit_per_class": N_FIT, "standardized": True},
            "clip_percentile": CLIP_Q,
            "salt": SALT,
            "runtime_seconds": round(runtime, 1),
        },
        "reference": reference,
        "issuance": issuance,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)

    # ---- compact printout ----
    print(f"\nruntime {runtime:.1f}s, output {args.out}\n")
    print("Reference (mean over seeds):")
    hdr = f"{'subject':<15}{'beta':>5}{'Delta_o':>9}{'E_P[T]':>9}{'corr':>8}{'V':>8}" \
          f"{'chi2':>8}{'wbar':>8}{'Vhat':>8}{'chat':>8}{'L1(what)':>10}"
    print(hdr)
    for subj in SUBJECTS:
        for beta in BETAS:
            R = reference[subj][str(beta)]

            def g(k):
                v = R[k]["mean"]
                return "nan" if v is None else f"{v:.4f}"
            print(f"{subj:<15}{beta:>5.0f}{g('Delta_o'):>9}{g('E_P_T'):>9}{g('corr_z_sign'):>8}"
                  f"{g('V'):>8}{g('chi2'):>8}{g('wbar'):>8}{g('Vhat'):>8}{g('chat'):>8}"
                  f"{g('L1_what'):>10}")
    print("\nIssuance rate (fraction of reps issued), columns = N:")
    print(f"{'subject':<15}{'beta':>5}{'method':<20}" + "".join(f"{N:>8}" for N in NS))
    for subj in SUBJECTS:
        for beta in BETAS:
            for m in METHODS:
                row = issuance[subj][str(beta)][m]
                print(f"{subj:<15}{beta:>5.0f}{m:<20}" +
                      "".join(f"{row[str(N)]['rate']:>8.3f}" for N in NS))


if __name__ == "__main__":
    sys.exit(main())
