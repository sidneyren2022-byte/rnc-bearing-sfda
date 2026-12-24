"""Ten reciprocal pairs. The first group is B and the second A."""

from __future__ import annotations

from dataclasses import asdict, replace
from itertools import combinations, product

import numpy as np

from s1 import protocol as old
from s2.protocol import LR as LR
from s2.protocol import PANELS, Job
from s3 import protocol as third

VERSION = "PU15-S4-v4.0"
REPS = third.REPS
SHARED = third.METHODS
CAL = {"ns_cal": "ns", "rnc_cal": "rnc"}

AUG = {"kl_view": (0, 0), "kl_mask": (1, 0), "kl_noise": (0, 1), "kl_only": (1, 1)}
EXTRA = tuple(CAL) + tuple(AUG)[:-1]
METHODS = SHARED + EXTRA
NAMES = old.NAMES
TASKS = old.TASKS

PAIRS = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 1), (1, 3), (1, 4), (2, 4), (2, 5), (3, 5))
if {tuple(sorted(i)) for i in PAIRS} != set(combinations(range(1, 6), 2)):
    raise RuntimeError("Incomplete pair design")


def split(fold):
    if fold not in range(1, 11):
        raise ValueError("Expected pair 1 through 10")
    b, a = PAIRS[fold - 1]

    def block(i):
        return tuple(range(3 * i - 3, 3 * i))

    if fold <= 5:
        ss, aa, bb = old.split(fold)
    else:
        ss = tuple(k for i in range(1, 6) if i not in (a, b) for k in block(i))
        aa, bb = block(a), block(b)
    if sorted(ss + aa + bb) != list(range(15)) or aa != block(a) or bb != block(b):
        raise ValueError("Invalid triplet partition")
    return ss, aa, bb


def entity(fold, panel):
    if panel not in PANELS:
        raise ValueError(panel)
    return split(fold)[1 if panel == "A" else 2]


def source_data(ds, j):
    ids = split(j.fold)[0]
    return (*old._xy(ds[j.src], ids, 0, 12), *old._xy(ds[j.src], ids, 12, 14))


def target(ds, j):
    if j.pool not in PANELS or (j.src, j.tgt) not in TASKS:
        raise ValueError("Invalid pool or transfer")
    raw = ds[j.tgt][list(entity(j.fold, j.pool)), :14].reshape(42, 20, old.LENGTH)
    p = np.random.default_rng([2026, j.fold, j.seed, j.src, j.tgt]).permutation(42)
    return np.ascontiguousarray(raw[p].reshape(840, old.LENGTH)), np.repeat(
        np.arange(42, dtype=np.int64), 20
    )


def test_data(ds, j, panel):
    ids = entity(j.fold, panel)
    x, y = old._xy(ds[j.tgt], ids, 14, 20)
    keep = ds.keep[j.tgt][list(ids), 14:20].reshape(360)
    return x, y, tuple(NAMES[i] for i in ids), keep


def plan(mode):
    if mode not in ("formal", "demo", "smoke", "pilot"):
        raise ValueError(mode)
    folds = range(1, 11) if mode == "formal" else (5, 10) if mode == "pilot" else (1, 6)
    seeds = range(3) if mode == "formal" else [0]
    tasks = TASKS if mode in ("formal", "pilot") else TASKS[:1]
    base = [Job(f, s, src, tgt) for f, s, (src, tgt) in product(folds, seeds, tasks)]
    src = list(dict.fromkeys(j.parent() for j in base))
    adapt = [
        replace(j, pool=p, method=m)
        for j in base
        for p in PANELS
        for m in (METHODS if j.fold <= 5 else SHARED)
    ]
    if len({j.key for j in src + adapt}) != len(src) + len(adapt):
        raise RuntimeError("Duplicate training keys")
    return src, adapt, base + adapt


def parent(j):
    if j.method == "source":
        return None
    return replace(j, method=CAL[j.method]) if j.method in CAL else j.parent()


def reused(j, reuse):
    if reuse not in ("all", "sources", "none"):
        raise ValueError(reuse)
    return j.fold <= 5 and (
        reuse == "all"
        and j.method not in EXTRA
        or reuse == "sources"
        and j.method == "source"
    )


def origin(j, reuse):
    return third.origin(j, "all") if reused(j, reuse) else "S4"


def operation(j):
    if j.method == "source":
        return "source"
    if j.method in CAL:
        return "recalibrate"
    if j.method in AUG and j.method != "kl_only":
        return "augmentation"
    return "adapt_or_adabn"


def row(j, reuse):
    k = parent(j)
    oldref = third.row(j, "all")["old_key"] if reused(j, reuse) else ""
    if reused(j, reuse) and not oldref:
        oldref = j.key
    mask, noise = AUG.get(j.method, ("", ""))
    return dict(
        key=j.key,
        **asdict(j),
        lr=j.lr,
        origin=origin(j, reuse),
        old_key=oldref,
        parent_key=k.key if k else "",
        cohort="original" if j.fold <= 5 else "new",
        operation=operation(j),
        pool_group=f"G{entity(j.fold, j.pool)[0] // 3 + 1}"
        if j.pool in PANELS
        else "-",
        factorial_mask=mask,
        factorial_noise=noise,
        replicate=j.method[-1] if j.method in REPS else "",
    )


def split_table(mode):
    for f in sorted({j.fold for j in plan(mode)[0]}):
        for panel, ids in zip(("-", *PANELS), split(f)):
            for k in ids:
                yield dict(
                    fold=f,
                    panel=panel,
                    bearing=NAMES[k],
                    group=f"G{k // 3 + 1}",
                    label=k % 3,
                    health=old.CLASSES[k % 3],
                    source_train="01-12" if panel == "-" else "",
                    source_val="13-14" if panel == "-" else "",
                    pool_A={"-": "source", "A": "seen", "B": "unseen"}[panel],
                    pool_B={"-": "source", "A": "unseen", "B": "seen"}[panel],
                    adapt_only_if_seen="01-14" if panel != "-" else "",
                    test_records="15-20" if panel != "-" else "",
                )


def sample_jobs(mode):

    a = plan(mode)[1]
    return [next(j for j in a if j.method == "kl_only" and j.pool == p) for p in PANELS]
