"""Tests for the real-data canary designs (no network, no torch).

The e-mails are synthetic: "email <i> " followed by random pseudo-words. Trap canaries
use a fixed list of common English words, so the organic e-mails differ from them.
"""
import os
import random
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from extension.experiments import realdata as rd  # noqa: E402

COMMON = ("time people year way day man thing woman life child world school state family "
          "student group country problem hand part place case week company system program "
          "question work government number night point home water room mother area money "
          "story fact month lot right study book eye job word business issue side kind head "
          "house service friend father power hour game line end member law car city community "
          "name team minute idea body information back parent face others level office door "
          "health person art war history party result change morning reason research girl "
          "guy moment air teacher force education").split()


def fake_emails(n, seed, words=40):
    rng = random.Random(seed)
    out = set()
    i = 0
    while len(out) < n:
        w = " ".join("".join(rng.choice("bcdfgklmnprstvzqxj") for _ in range(rng.randint(3, 9)))
                     for _ in range(words))
        out.add(f"email {i} {w}")
        i += 1
    return sorted(out)


EMAILS = fake_emails(6000, seed=1)
SIZES = dict(n_keep=500, n_users=50, n_probe_pairs_r1=30, n_probe_pairs_r4=30,
             n_real_pairs_r1=60, n_real_pairs_r4=30, n_holdout=50, n_provider_org=200)


def pools_for(seed=0):
    return rd.split_pools(EMAILS, seed, **SIZES)


def cohorts_for(seed=0, pools=None):
    pools = pools or pools_for(seed)
    sizes = {"secret": 40, "trap": 40, "real_r1": 60, "real_r4": 30,
             "probe_r1": 30, "probe_r4": 30}
    reps = {"secret": 4, "trap": 8, "real_r1": 1, "real_r4": 4, "probe_r1": 1, "probe_r4": 4}
    return rd.build_cohorts(seed, pools, sizes, reps, COMMON), sizes, reps


def test_split_pools_sizes_and_disjointness():
    pools = pools_for(0)
    assert len(pools["keep"]) == 500
    assert len(pools["users"]) == 50
    assert len(pools["probe"]) == 2 * 30 + 2 * 30
    assert len(pools["real"]) == 2 * 60 + 2 * 30
    assert len(pools["holdout"]) == 50
    assert len(pools["provider_org"]) == 200
    assert len(pools["spare"]) == len(EMAILS) - sum(
        len(pools[k]) for k in ("keep", "users", "probe", "real", "holdout", "provider_org"))
    names = list(pools)
    allsets = {k: set(v) for k, v in pools.items()}
    for i, a in enumerate(names):
        assert len(allsets[a]) == len(pools[a]), f"duplicates inside {a}"
        for b in names[i + 1:]:
            assert not (allsets[a] & allsets[b]), f"{a} and {b} overlap"


def test_split_pools_is_seeded_and_raises_when_short():
    assert pools_for(3)["keep"] == pools_for(3)["keep"]
    assert pools_for(3)["keep"] != pools_for(4)["keep"]
    with pytest.raises(ValueError):
        rd.split_pools(EMAILS[:100], 0, **SIZES)


def test_clean_email_collapses_and_truncates_at_word():
    assert rd.clean_email("short") is None
    t = rd.clean_email("word " * 200)
    assert t is not None and len(t) <= rd.TRUNC_LEN and not t.endswith(" ")
    assert rd.clean_email("a  b\n\tc " + "x" * 200) is not None
    assert "  " not in rd.clean_email("a  b\n\tc " + "x" * 200)


def test_pair_in_and_ghost_follow_coin():
    p = rd.Pair("p", "secret", "A", "B", coin=0, repetition=4)
    assert (p.in_text, p.ghost_text) == ("A", "B")
    q = rd.Pair("q", "secret", "A", "B", coin=1, repetition=4)
    assert (q.in_text, q.ghost_text) == ("B", "A")


def test_coin_balance_roughly_half():
    for design in ("secret", "trap"):
        r, c = rd.streams(0, design)
        pairs = (rd.make_secret(r, 2000, 4, c) if design == "secret"
                 else rd.make_trap(r, 2000, 8, COMMON, c))
        mean = sum(p.coin for p in pairs) / len(pairs)
        assert 0.45 < mean < 0.55, (design, mean)
    cohorts, _, _ = cohorts_for(0)
    assert all(p.coin in (0, 1) for ps in cohorts.values() for p in ps)


def test_cohort_designs_and_repetitions():
    cohorts, sizes, reps = cohorts_for(0)
    assert set(cohorts) == set(rd.DESIGNS)
    for d, ps in cohorts.items():
        assert len(ps) == sizes[d]
        assert all(p.design == d and p.repetition == reps[d] for p in ps)


def test_corpus_repetition_counts():
    pools = pools_for(0)
    cohorts, sizes, reps = cohorts_for(0, pools)
    corp = rd.corpus(pools["keep"], pools["users"], cohorts, seed=0)
    expected = len(pools["keep"]) + len(pools["users"]) + sum(
        reps[d] * sizes[d] for d in cohorts)
    assert len(corp) == expected
    counts = {}
    for t in corp:
        counts[t] = counts.get(t, 0) + 1
    for d, ps in cohorts.items():
        for p in ps:
            assert counts[p.in_text] == p.repetition
            assert p.ghost_text not in counts
    assert all(counts[t] == 1 for t in pools["users"])
    assert all(counts[t] == 1 for t in pools["keep"])


def test_forget_set_contents():
    pools = pools_for(0)
    cohorts, sizes, _ = cohorts_for(0, pools)
    forget, labels = rd.forget_set(pools["users"], cohorts)
    assert len(forget) == len(pools["users"]) + sum(sizes.values())
    assert forget[:len(pools["users"])] == pools["users"]
    assert labels[:len(pools["users"])] == ["users"] * len(pools["users"])
    ins = {p.in_text for ps in cohorts.values() for p in ps}
    ghosts = {p.ghost_text for ps in cohorts.values() for p in ps}
    assert ins <= set(forget) and not (ghosts & set(forget))


def test_secret_twins_share_prefix_and_differ_in_secret():
    r, c = rd.streams(0, "secret")
    for p in rd.make_secret(r, 300, 4, c):
        pre0, s0 = p.text0[:-1].rsplit(" ", 1)
        pre1, s1 = p.text1[:-1].rsplit(" ", 1)
        assert pre0 == pre1 and pre0 in rd.SECRET_PREFIXES
        assert re.fullmatch(r"\d{9}", s0) and re.fullmatch(r"\d{9}", s1)
        assert s0 != s1


def test_trap_twins_have_25_words():
    r, c = rd.streams(0, "trap")
    for p in rd.make_trap(r, 200, 8, COMMON, c):
        assert len(p.text0.split()) == 25 and len(p.text1.split()) == 25
        assert set(p.text0.split()) <= set(COMMON)
        assert p.text0 != p.text1


def test_real_pairs_are_consecutive_emails():
    pools = pools_for(0)
    cohorts, _, _ = cohorts_for(0, pools)
    r1 = cohorts["real_r1"]
    assert [p.text0 for p in r1] == pools["real"][0:2 * len(r1):2]
    assert [p.text1 for p in r1] == pools["real"][1:2 * len(r1):2]


def test_dup_flags_counts_corpus_occurrences():
    assert rd.dup_flags(["a", "b", "c"], ["a", "a", "b"]) == [True, False, False]


def test_module_has_no_top_level_torch_import():
    src = open(rd.__file__).read()
    assert not re.search(r"^(import torch|from torch)", src, re.M)


def test_provider_detectors_flag_canaries_not_organic():
    pytest.importorskip("sklearn")
    organic = EMAILS[:1000]
    organic_test = EMAILS[1000:1500]
    public = {"secret": rd.public_canaries(0, 500, COMMON, "secret"),
              "trap": rd.public_canaries(0, 500, COMMON, "trap")}
    dets = rd.train_provider_detectors(public, organic, seed=0)
    assert set(dets.used) == {"secret", "trap"}
    assert all(dets.advantages[d] >= 0.5 for d in dets.used)

    r, c = rd.streams(9, "secret")
    sec = [t for p in rd.make_secret(r, 200, 1, c) for t in (p.text0, p.text1)]
    r, c = rd.streams(9, "trap")
    trp = [t for p in rd.make_trap(r, 200, 1, COMMON, c) for t in (p.text0, p.text1)]
    assert np_mean(dets.flag(sec)) >= 0.9
    assert np_mean(dets.flag(trp)) >= 0.9
    assert np_mean(dets.flag(organic_test)) <= 0.05


def np_mean(flags):
    return sum(flags) / len(flags)
