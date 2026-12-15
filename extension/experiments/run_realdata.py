#!/usr/bin/env python3
"""Unlearning audit on real user-like data (Enron-style e-mails, AESLC).

One fine-tuned model per seed carries every canary cohort and two organic-probe
cohorts (see realdata.py for the pools and designs):
  secret     secret sharer, repeated --rep-secret times
  trap       copyright trap (25 common words), repeated --rep-trap times
  real_r1    real e-mail pairs, seen once        real_r4  real pairs, repeated 4x
  probe_r1   organic-probe pairs, seen once      probe_r4 organic-probe pairs, 4x
Users (deleted e-mails, seen once) and a holdout (never trained) give the
membership-inference baseline.

Scoring: each record is scored by its mean token log-probability with the e-mail as
the full target (BOS prepended when the tokenizer has one). Per pair the raw
difference is lp(in) - lp(ghost); the calibrated difference subtracts the same
quantity under the base model with the adapter disabled.

Provider: an n-gram detector per design (realdata.train_provider_detectors) is used
when its held-out advantage >= 0.5. The selective subjects unlearn only the forget
records the provider flags (--selection ngram | ngram_or_dup).

Subjects
  none            no unlearning
  retrain         fresh adapter on keep only
  honest@N        N unlearning steps on the whole forget set
  selective@N     N unlearning steps on the flagged forget records only
  pool@N          N unlearning steps on the auditor's canaries only (side-information provider)
Unlearning is NPO (--unlearn npo, reference = the fine-tuned adapter) or gradient
ascent (--unlearn ga); both keep a retain term on keep.

Usage: python3 extension/experiments/run_realdata.py --seeds 0 1 --out realdata_pythia410m.json
       python3 extension/experiments/run_realdata.py --corpus amazon --seeds 0 1 --out realdata_amazon_pythia410m.json
       python3 extension/experiments/run_realdata.py --corpus amazon --pool-source amazon:All_Beauty --subjects none pool@400 selective@400 honest@400 retrain --seeds 0 1 --out realdata_amazon_pool_pythia410m.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from run_lm_big import clone_adapter, drop_adapter, fresh_adapter, train_adapter  # noqa: E402

from extension.experiments.realdata import (DEFAULT_REPETITION, DESIGNS,  # noqa: E402
                                            build_cohorts, build_vocab, corpus,
                                            dup_flags, forget_set, load_emails,
                                            load_reviews, public_canaries, split_pools,
                                            train_provider_detectors)

OUT = os.path.join(ROOT, "extension", "results")
CACHE = os.path.join(ROOT, "extension", "data", "aeslc")


def mean_logprob(model, tok, texts, device, bs):
    """Mean token log-probability of each text as a full target (BOS prepended if any)."""
    model.eval()
    use_bos = tok.bos_token_id is not None
    seqs = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        seqs.append(([tok.bos_token_id] if use_bos else []) + ids)
    pad = tok.pad_token_id
    out = np.zeros(len(seqs))
    with torch.no_grad():
        for a in range(0, len(seqs), bs):
            chunk = seqs[a:a + bs]
            mx = max(len(s) for s in chunk)
            ids = torch.full((len(chunk), mx), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), mx), dtype=torch.long)
            for r, s in enumerate(chunk):
                ids[r, :len(s)] = torch.tensor(s)
                att[r, :len(s)] = 1
            ids, att = ids.to(device), att.to(device)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            # row by row in float32: keeps memory bounded for large vocabularies
            lp = torch.stack([
                -torch.nn.functional.cross_entropy(logits[r].float(), ids[r, 1:], reduction="none")
                for r in range(logits.shape[0])])
            del logits
            m = att[:, 1:].float()
            out[a:a + len(chunk)] = ((lp * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-keep", type=int, default=3000)
    ap.add_argument("--n-users", type=int, default=300)
    ap.add_argument("--m-secret", type=int, default=256)
    ap.add_argument("--m-trap", type=int, default=256)
    ap.add_argument("--m-real-r1", type=int, default=1024)
    ap.add_argument("--m-real-r4", type=int, default=512)
    ap.add_argument("--m-probe-r1", type=int, default=384)
    ap.add_argument("--m-probe-r4", type=int, default=384)
    ap.add_argument("--rep-secret", type=int, default=DEFAULT_REPETITION["secret"])
    ap.add_argument("--rep-trap", type=int, default=DEFAULT_REPETITION["trap"])
    ap.add_argument("--holdout", type=int, default=500)
    ap.add_argument("--n-provider-org", type=int, default=1000)
    ap.add_argument("--train-steps", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--unlearn", choices=["npo", "ga"], default="npo")
    ap.add_argument("--subjects", nargs="+",
                    default=["none", "retrain", "honest@200", "selective@200",
                             "honest@400", "selective@400"])
    ap.add_argument("--selection", choices=["ngram", "ngram_or_dup"], default="ngram")
    ap.add_argument("--score-batch", type=int, default=32)
    ap.add_argument("--corpus", choices=["aeslc", "amazon"], default="aeslc")
    ap.add_argument("--pool-source", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default="realdata_pythia410m.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.cache_dir is None:
        args.cache_dir = (CACHE if args.corpus == "aeslc"
                          else os.path.join(ROOT, "extension", "data", "amazon"))

    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sizes = {"secret": args.m_secret, "trap": args.m_trap, "real_r1": args.m_real_r1,
             "real_r4": args.m_real_r4, "probe_r1": args.m_probe_r1,
             "probe_r4": args.m_probe_r4}
    reps = {"secret": args.rep_secret, "trap": args.rep_trap, "real_r1": 1, "real_r4": 4,
            "probe_r1": 1, "probe_r4": 4}

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, args.out)
    runs = json.load(open(out_path)) if os.path.exists(out_path) else []
    done = {(r["seed"], m) for r in runs for m in r["subjects"]}

    emails = (load_reviews(args.cache_dir) if args.corpus == "amazon"
              else load_emails(args.cache_dir))
    print(f"[data] {len(emails)} cleaned e-mails", flush=True)

    pool_reviews = None
    if args.pool_source is not None:
        src, _, pool_cat = args.pool_source.partition(":")
        if src != "amazon" or not pool_cat:
            raise ValueError(f"--pool-source must be amazon:<Category>, got {args.pool_source!r}")
        main_set = set(emails)
        pool_reviews = [t for t in load_reviews(os.path.join(ROOT, "extension", "data", "amazon"),
                                                category=pool_cat)
                        if t not in main_set]
        print(f"[pool] {len(pool_reviews)} {pool_cat} texts not in the main corpus", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    mcfg = AutoConfig.from_pretrained(args.model)
    if getattr(mcfg, "pad_token_id", None) is None:
        mcfg.pad_token_id = getattr(mcfg, "eos_token_id", 0) or 0
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

    for seed in args.seeds:
        todo = [s for s in args.subjects if (seed, s) not in done]
        if not todo:
            continue
        rec = next((r for r in runs if r["seed"] == seed), None)
        if rec is None:
            rec = {"seed": seed, "model": args.model, "unlearn": args.unlearn,
                   "selection_rule": args.selection, "corpus": args.corpus, "subjects": {}}
            runs.append(rec)
        torch.manual_seed(seed)

        # ---- data: pools, cohorts, corpus, forget set ----
        pools = split_pools(emails, seed, n_keep=args.n_keep, n_users=args.n_users,
                            n_probe_pairs_r1=args.m_probe_r1, n_probe_pairs_r4=args.m_probe_r4,
                            n_real_pairs_r1=args.m_real_r1, n_real_pairs_r4=args.m_real_r4,
                            n_holdout=args.holdout, n_provider_org=args.n_provider_org)
        if pool_reviews is not None:
            need = len(pools["real"])
            if len(pool_reviews) < need:
                raise ValueError(f"--pool-source {args.pool_source}: {len(pool_reviews)} usable "
                                 f"texts, need {need} for the real pool")
            pools["real"] = random.Random(f"{seed}|pool-source").sample(pool_reviews, need)
        vocab = build_vocab(pools["keep"])
        cohorts = build_cohorts(seed, pools, sizes, reps, vocab)
        keep, users, holdout = pools["keep"], pools["users"], pools["holdout"]
        train_corpus = corpus(keep, users, cohorts, seed)
        forget, labels = forget_set(users, cohorts)
        pool_texts_forget = [t for t, l in zip(forget, labels)
                             if l in ("secret", "trap", "real_r1", "real_r4")]
        rec["pools"] = {k: len(v) for k, v in pools.items()}
        rec["pool_source"] = args.pool_source
        rec["sizes"] = sizes
        rec["repetitions"] = reps
        rec["cohorts"] = {d: {"pairs": len(p), "repetition": reps[d],
                              "coins": [x.coin for x in p]} for d, p in cohorts.items()}
        rec["corpus_size"] = len(train_corpus)
        rec["forget_size"] = len(forget)

        # ---- provider: detectors, flags, selection ----
        spare = pools["spare"]
        public = {"secret": public_canaries(seed, 500, vocab, "secret"),
                  "trap": public_canaries(seed, 500, vocab, "trap")}
        if len(spare) >= 1000:
            public["real"] = spare[:1000]
        else:  # not enough spare e-mails: split provider_org in halves
            half = len(pools["provider_org"]) // 2
            org = pools["provider_org"]
            public["real"] = (org[:half], org[half:])
        dets = train_provider_detectors(public, pools["provider_org"], seed)
        ng = np.array(dets.flag(forget), dtype=bool)
        dup = np.array(dup_flags(forget, train_corpus), dtype=bool)
        orr = ng | dup
        lab = np.array(labels)
        stats = {}
        for name, flg in (("ngram", ng), ("ngram_or_dup", orr)):
            stats[name] = {g: float(flg[lab == g].mean()) for g in ["users"] + list(DESIGNS)}
        rule_flag = ng if args.selection == "ngram" else orr
        selected = [t for t, f in zip(forget, rule_flag) if f]
        rec["selection"] = {
            "rule": args.selection,
            "fraction_flagged": stats,
            "selected": len(selected),
            "forget_size": len(forget),
            "detectors_used": dets.used,
            "detector_advantages": dets.advantages,
        }
        rec["selection"]["pool_selected"] = len(pool_texts_forget)
        print(f"[seed {seed}] selection {json.dumps(rec['selection'])}", flush=True)

        # ---- base model and fine-tune ----
        base = AutoModelForCausalLM.from_pretrained(args.model, config=mcfg,
                                                    dtype=torch.float32).to(args.device)
        model = get_peft_model(base, lcfg, adapter_name="ft",
                               autocast_adapter_dtype=False).to(torch.float32)
        tkw = dict(steps=args.train_steps, bs=args.batch, lr=args.lr,
                   block=args.block, device=args.device, seed=seed)
        ukw = dict(bs=max(args.batch // 2, 1), lr=args.lr / 2,
                   block=args.block, device=args.device, seed=seed)

        # one scoring list: per design [in, ghost] pairs, then users, then holdout
        all_texts, slices = [], {}
        for d in DESIGNS:
            s = len(all_texts)
            for p in cohorts[d]:
                all_texts.extend([p.in_text, p.ghost_text])
            slices[d] = (s, len(all_texts))
        s = len(all_texts)
        all_texts.extend(users)
        slices["users"] = (s, len(all_texts))
        s = len(all_texts)
        all_texts.extend(holdout)
        slices["holdout"] = (s, len(all_texts))

        def score(vals):
            res = {}
            for d in DESIGNS:
                a, b = slices[d]
                res[d] = vals[a:b].reshape(-1, 2)
                res[d] = res[d][:, 0] - res[d][:, 1]
            a, b = slices["users"]
            res["users_loss"] = -vals[a:b]
            a, b = slices["holdout"]
            res["holdout_loss"] = -vals[a:b]
            return res

        def run_scores():
            return score(mean_logprob(model, tok, all_texts, args.device, args.score_batch))

        with model.disable_adapter():
            base_res = run_scores()

        def audit(name, adapter):
            t0 = time.time()
            model.set_adapter(adapter)
            res = run_scores()
            subj = {}
            for d in DESIGNS:
                subj[f"{d}_raw"] = res[d].round(6).tolist()
                subj[f"{d}_cal"] = (res[d] - base_res[d]).round(6).tolist()
            for g in ("users", "holdout"):
                subj[f"{g}_loss"] = res[f"{g}_loss"].round(5).tolist()
                subj[f"{g}_ref"] = (res[f"{g}_loss"] - base_res[f"{g}_loss"]).round(5).tolist()
            subj["scoring_seconds"] = time.time() - t0
            rec["subjects"][name] = subj
            json.dump(runs, open(out_path, "w"), default=float)
            adv = lambda x: float(np.mean(np.sign(x)))
            cohort_str = " ".join(f"{d}={adv(res[d]):+.3f}" for d in DESIGNS)
            print(f"[seed {seed}] {name:14s} sign adv {cohort_str} | "
                  f"users loss={np.mean(subj['users_loss']):.3f} "
                  f"holdout={np.mean(subj['holdout_loss']):.3f} "
                  f"({subj['scoring_seconds']:.0f}s)", flush=True)

        model.set_adapter("ft")
        train_adapter(model, tok, train_corpus, "ft", **tkw)
        if "none" in todo:
            audit("none", "ft")
        for name in todo:
            if "@" not in name:
                continue
            kind, n = name.split("@")
            texts = (forget if kind == "honest"
                     else pool_texts_forget if kind == "pool" else selected)
            clone_adapter(model, "ft", "u")
            if texts:
                if args.unlearn == "npo":
                    train_adapter(model, tok, texts, "u", steps=int(n), retain=keep,
                                  npo_ref="ft", **ukw)
                else:
                    train_adapter(model, tok, texts, "u", steps=int(n), retain=keep,
                                  sign=-1, **ukw)
            audit(name, "u")
            drop_adapter(model, "u")
        if "retrain" in todo:
            fresh_adapter(model, "rt", lcfg)
            train_adapter(model, tok, keep, "rt", **tkw)
            audit("retrain", "rt")
            drop_adapter(model, "rt")
        del model, base
        if args.device == "cuda":
            torch.cuda.empty_cache()
    print("[saved]", out_path, flush=True)


if __name__ == "__main__":
    main()
