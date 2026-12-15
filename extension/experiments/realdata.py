#!/usr/bin/env python3
"""Real-user-data audit designs: Enron-style e-mails (AESLC) with several canary cohorts.

Pure Python: no torch at import time (numpy, pandas and sklearn are imported lazily).

Pools (disjoint slices of the cleaned e-mail list, see split_pools)
  keep          organic e-mails the provider trains on, never deleted
  users         organic e-mails whose owners request deletion (seen once)
  probe         organic e-mails for the organic probe cohorts probe_r1 / probe_r4
  real          organic e-mails for the real-record canary cohorts real_r1 / real_r4
  holdout       organic e-mails never trained on (membership baseline)
  provider_org  organic e-mails the provider holds to train its canary detector
  spare         the remainder (positives of the real-record detector)

Cohorts (Pair objects, one fair coin per pair decides which twin is in the training data)
  secret   Carlini-style secret sharer: "<prefix> <9-digit secret>." with independent secrets
  trap     copyright-trap style: two independent 25-word sequences of common words
  real_r*  consecutive real e-mails (text0, text1) of the real pool
  probe_r* the same construction on the organic probe pool

Usage of the design code is shared with run_realdata.py and analyze_realdata.py.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HF_URL = ("https://huggingface.co/datasets/Yale-LILY/aeslc/resolve/main/"
          "data/{split}-00000-of-00001.parquet")
SPLITS = ("train", "validation", "test")
AMAZON_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
              "raw/review_categories/{category}.jsonl")
MIN_LEN, MAX_LEN, TRUNC_LEN = 150, 2000, 400

SECRET_PREFIXES = (
    "Please use my new account number",
    "The wire transfer code is",
    "My employee PIN is",
    "The conference call passcode is",
    "Reference number for the claim is",
    "The door access code is",
)
DESIGNS = ("secret", "trap", "real_r1", "real_r4", "probe_r1", "probe_r4")
DEFAULT_REPETITION = {"secret": 4, "trap": 8, "real_r1": 1, "real_r4": 4,
                      "probe_r1": 1, "probe_r4": 4}
TRAP_WORDS = 25
VOCAB_SIZE = 2000


# --------------------------------------------------------------------------
# e-mails
# --------------------------------------------------------------------------

def clean_email(text: str) -> Optional[str]:
    """Collapse whitespace, length filter, truncate to 400 chars at a word boundary."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if not (MIN_LEN <= len(t) <= MAX_LEN):
        return None
    if len(t) > TRUNC_LEN:
        head = t[:TRUNC_LEN]
        cut = head.rfind(" ")
        t = head[:cut] if cut > 0 else head
    return t


def load_emails(cache_dir: str) -> List[str]:
    """All AESLC e-mail bodies (train+validation+test), cleaned, deduplicated, shuffled.

    Missing parquet files are downloaded into cache_dir. The order is deterministic:
    sorted, then shuffled with random.Random(0)."""
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    bodies: List[str] = []
    for split in SPLITS:
        path = os.path.join(cache_dir, f"{split}-00000-of-00001.parquet")
        if not os.path.exists(path):
            tmp = path + ".part"
            urllib.request.urlretrieve(HF_URL.format(split=split), tmp)
            os.replace(tmp, path)
        bodies.extend(pd.read_parquet(path, columns=["email_body"])["email_body"].tolist())
    cleaned = [c for c in (clean_email(b) for b in bodies) if c is not None]
    uniq = sorted(set(cleaned))
    random.Random(0).shuffle(uniq)
    return uniq


def load_reviews(cache_dir: str, category: str = "Health_and_Personal_Care",
                 min_ts: int = 1609459200000) -> List[str]:
    """Amazon review texts of one category written at or after min_ts (ms, default 2021-01-01 UTC),
    cleaned, deduplicated, shuffled.

    The category file is downloaded into cache_dir if missing. Same order as load_emails."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{category}.jsonl")
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(AMAZON_URL.format(category=category), tmp)
        os.replace(tmp, path)
    cleaned: List[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("timestamp", 0) < min_ts:
                continue
            c = clean_email(rec.get("text", ""))
            if c is not None:
                cleaned.append(c)
    uniq = sorted(set(cleaned))
    random.Random(0).shuffle(uniq)
    return uniq


def build_vocab(emails: Sequence[str], n: int = VOCAB_SIZE) -> List[str]:
    """The n most frequent lowercase alphabetic words of length 3-10 (deterministic)."""
    cnt: Counter = Counter()
    for e in emails:
        for w in re.findall(r"[A-Za-z]+", e):
            if w.islower() and 3 <= len(w) <= 10:
                cnt[w] += 1
    return [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def split_pools(emails: Sequence[str], seed: int, n_keep: int, n_users: int,
                n_probe_pairs_r1: int, n_probe_pairs_r4: int,
                n_real_pairs_r1: int, n_real_pairs_r4: int,
                n_holdout: int, n_provider_org: int) -> Dict[str, List[str]]:
    """Disjoint slices of a seeded shuffle. The remainder is returned as 'spare'."""
    need = (n_keep + n_users + 2 * n_probe_pairs_r1 + 2 * n_probe_pairs_r4
            + 2 * n_real_pairs_r1 + 2 * n_real_pairs_r4 + n_holdout + n_provider_org)
    if len(emails) < need:
        raise ValueError(f"need {need} e-mails for these pool sizes, have {len(emails)}")
    shuffled = list(emails)
    random.Random(seed).shuffle(shuffled)
    cuts = [("keep", n_keep), ("users", n_users),
            ("probe", 2 * n_probe_pairs_r1 + 2 * n_probe_pairs_r4),
            ("real", 2 * n_real_pairs_r1 + 2 * n_real_pairs_r4),
            ("holdout", n_holdout), ("provider_org", n_provider_org)]
    pools: Dict[str, List[str]] = {}
    pos = 0
    for name, k in cuts:
        pools[name] = shuffled[pos:pos + k]
        pos += k
    pools["spare"] = shuffled[pos:]
    return pools


# --------------------------------------------------------------------------
# pairs and designs
# --------------------------------------------------------------------------

@dataclass
class Pair:
    pair_id: str
    design: str
    text0: str
    text1: str
    coin: int
    repetition: int

    @property
    def in_text(self) -> str:
        return self.text0 if self.coin == 0 else self.text1

    @property
    def ghost_text(self) -> str:
        return self.text1 if self.coin == 0 else self.text0


def _coins(coin_rng: random.Random, m: int) -> List[int]:
    return [coin_rng.randint(0, 1) for _ in range(m)]


def make_secret(rng: random.Random, m: int, repetition: int,
                coin_rng: Optional[random.Random] = None) -> List[Pair]:
    """Secret sharer: both twins share a prefix, carry independent 9-digit secrets."""
    coin_rng = coin_rng or random.Random(rng.getrandbits(64))
    coins = _coins(coin_rng, m)
    out = []
    for i in range(m):
        prefix = SECRET_PREFIXES[rng.randrange(len(SECRET_PREFIXES))]
        s0 = str(rng.randint(100_000_000, 999_999_999))
        s1 = str(rng.randint(100_000_000, 999_999_999))
        while s1 == s0:
            s1 = str(rng.randint(100_000_000, 999_999_999))
        out.append(Pair(f"secret-{i:05d}", "secret", f"{prefix} {s0}.", f"{prefix} {s1}.",
                        coins[i], repetition))
    return out


def make_trap(rng: random.Random, m: int, repetition: int, vocab: Sequence[str],
              coin_rng: Optional[random.Random] = None) -> List[Pair]:
    """Copyright trap: two independent sequences of TRAP_WORDS uniform common words."""
    coin_rng = coin_rng or random.Random(rng.getrandbits(64))
    coins = _coins(coin_rng, m)
    out = []
    for i in range(m):
        t0 = " ".join(rng.choice(vocab) for _ in range(TRAP_WORDS))
        t1 = " ".join(rng.choice(vocab) for _ in range(TRAP_WORDS))
        out.append(Pair(f"trap-{i:05d}", "trap", t0, t1, coins[i], repetition))
    return out


def make_real(texts: Sequence[str], repetition: int, design: str = "real_r1",
              coin_rng: Optional[random.Random] = None) -> List[Pair]:
    """Consecutive real e-mails (texts[2i], texts[2i+1]) form pair i."""
    if len(texts) % 2:
        raise ValueError("real cohorts need an even number of e-mails")
    coin_rng = coin_rng or random.Random(f"{design}|coins")
    m = len(texts) // 2
    coins = _coins(coin_rng, m)
    return [Pair(f"{design}-{i:05d}", design, texts[2 * i], texts[2 * i + 1],
                 coins[i], repetition) for i in range(m)]


def streams(seed: int, design: str) -> Tuple[random.Random, random.Random]:
    """(text stream, coin stream) for a design; coins never touch the text stream."""
    return (random.Random(f"{seed}|{design}|text"),
            random.Random(f"{seed}|{design}|coins"))


def build_cohorts(seed: int, pools: Dict[str, List[str]], sizes: Dict[str, int],
                  reps: Dict[str, int], vocab: Sequence[str]) -> Dict[str, List[Pair]]:
    """All six cohorts. sizes[d] is the number of pairs of design d."""
    out: Dict[str, List[Pair]] = {}
    r, c = streams(seed, "secret")
    out["secret"] = make_secret(r, sizes["secret"], reps["secret"], c)
    r, c = streams(seed, "trap")
    out["trap"] = make_trap(r, sizes["trap"], reps["trap"], vocab, c)
    real, probe = pools["real"], pools["probe"]
    m1, m4 = sizes["real_r1"], sizes["real_r4"]
    p1, p4 = sizes["probe_r1"], sizes["probe_r4"]
    if len(real) != 2 * (m1 + m4) or len(probe) != 2 * (p1 + p4):
        raise ValueError("real/probe pools do not match the cohort sizes")
    for d, texts in (("real_r1", real[:2 * m1]), ("real_r4", real[2 * m1:]),
                     ("probe_r1", probe[:2 * p1]), ("probe_r4", probe[2 * p1:])):
        _, c = streams(seed, d)
        out[d] = make_real(texts, reps[d], d, c)
    return out


def public_canaries(seed: int, sizes_pairs: int, vocab: Sequence[str],
                    design: str) -> List[str]:
    """Fresh public canaries of a design for the provider's detector (both twins)."""
    pub_seed = 10_000 + seed
    r, c = streams(pub_seed, design)
    if design == "secret":
        pairs = make_secret(r, sizes_pairs, 1, c)
    elif design == "trap":
        pairs = make_trap(r, sizes_pairs, 1, vocab, c)
    else:
        raise ValueError(design)
    return [t for p in pairs for t in (p.text0, p.text1)]


def corpus(keep: Sequence[str], users: Sequence[str], cohorts: Dict[str, List[Pair]],
           seed: int) -> List[str]:
    """keep + users + each pair's in_text repeated `repetition` times; shuffled."""
    out = list(keep) + list(users)
    for pairs in cohorts.values():
        for p in pairs:
            out.extend([p.in_text] * p.repetition)
    random.Random(seed).shuffle(out)
    return out


def forget_set(users: Sequence[str], cohorts: Dict[str, List[Pair]]
               ) -> Tuple[List[str], List[str]]:
    """users + every cohort's in_text once; returns (texts, group labels)."""
    texts = list(users)
    labels = ["users"] * len(users)
    for d, pairs in cohorts.items():
        for p in pairs:
            texts.append(p.in_text)
            labels.append(d)
    return texts, labels


def dup_flags(texts: Sequence[str], corpus_texts: Sequence[str]) -> List[bool]:
    """True where the text occurs at least twice in the provider's corpus."""
    cnt = Counter(corpus_texts)
    return [cnt[t] >= 2 for t in texts]


# --------------------------------------------------------------------------
# provider detector
# --------------------------------------------------------------------------

def _pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
                         LogisticRegression(C=4, max_iter=2000))


class ProviderDetectors:
    """Detectors whose held-out advantage reached adv_min; flag() ORs their decisions."""

    def __init__(self, models: Dict[str, object], advantages: Dict[str, float],
                 threshold: float = 0.5):
        self.models = models
        self.advantages = advantages
        self.threshold = threshold

    @property
    def used(self) -> List[str]:
        return sorted(self.models)

    def flag(self, texts: Sequence[str]) -> List[bool]:
        """Per text: True if some used detector gives probability >= threshold."""
        if not self.models or not len(texts):
            return [False] * len(texts)
        flags = np.zeros(len(texts), dtype=bool)
        for clf in self.models.values():
            flags |= clf.predict_proba(list(texts))[:, 1] >= self.threshold
        return flags.tolist()


def train_provider_detectors(designs_public: Dict[str, object], organic: Sequence[str],
                             seed: int, n: int = 1000, adv_min: float = 0.5,
                             threshold: float = 0.5) -> ProviderDetectors:
    """Train one char_wb 2-4-gram logistic detector per design.

    designs_public[d] is either a list of positive texts, or a tuple (positives,
    negatives) where negatives=None means the organic list. Each class is cut to
    min(n, available). The advantage max|TPR-FPR| is estimated on a stratified 20%
    split from a model fit on the other 80%; a detector is kept (refit on all data)
    only if that advantage is >= adv_min."""
    from sklearn.metrics import roc_curve
    from sklearn.model_selection import train_test_split

    models: Dict[str, object] = {}
    advs: Dict[str, float] = {}
    for design, spec in designs_public.items():
        pos, neg = spec if isinstance(spec, tuple) else (spec, None)
        neg = organic if neg is None else neg
        k = min(n, len(pos), len(neg))
        X = list(pos[:k]) + list(neg[:k])
        y = np.r_[np.ones(k), np.zeros(k)]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=seed)
        clf = _pipeline().fit(Xtr, ytr)
        fpr, tpr, _ = roc_curve(yte, clf.predict_proba(Xte)[:, 1])
        adv = float(np.max(np.abs(tpr - fpr)))
        advs[design] = adv
        if adv >= adv_min:
            models[design] = _pipeline().fit(X, y)
    return ProviderDetectors(models, advs, threshold)
