"""Five additional cells per pool for pairs 6 to 10."""

from dataclasses import replace
from functools import lru_cache
from itertools import product

from s4 import protocol as Q

VERSION = "PU15-S5-v5.0"
TOL = 1e-6
COUNTS = {
    # new states, old states read, S4 panel count, S5 valid, S4 valid, #S4 states
    "formal": (600, 405, 6720, 430800, 2412480, 3330),
    "demo": (10, 7, 112, 7200, 40320, 56),
}


@lru_cache(None)
def conditions(mode):
    if mode not in COUNTS:
        raise ValueError(mode)
    f, s, t = (
        (range(6, 11), range(3), Q.TASKS)
        if mode == "formal"
        else ([6], [0], Q.TASKS[:1])
    )
    return tuple(
        Q.Job(k, seed, src, tgt, "kl_only", pool)
        for k, seed, (src, tgt), pool in product(f, s, t, Q.PANELS)
    )


@lru_cache(None)
def jobs(mode):
    tasks = tuple(
        replace(j, method=m)
        for methods in (Q.EXTRA[:2], Q.EXTRA[2:])
        for j in conditions(mode)
        for m in methods
    )
    if len(tasks) != COUNTS[mode][0] or len({j.key for j in tasks}) != len(tasks):
        raise RuntimeError("Unexpected extension count or duplicate key")
    return tasks


@lru_cache(None)
def references(mode):
    sources = tuple(dict.fromkeys(j.parent() for j in conditions(mode)))
    refs = sources + tuple(
        replace(j, method=m) for j in conditions(mode) for m in ("ns", "rnc", "kl_only")
    )
    if len(refs) != COUNTS[mode][1] or len({j.key for j in refs}) != len(refs):
        raise RuntimeError("Invalid parent state list")
    return refs


def row(j):
    return dict(
        Q.row(j, "all"),
        origin="S5",
        source_key=j.parent().key,
        joint_control=replace(j, method="kl_only").key,
        strong_BN_write="n/a" if j.method in Q.CAL else 0,
    )


def samples(mode):
    return conditions(mode)[:2]


def preflight_keys(mode):
    return [
        (j.key, test)
        for j in samples(mode)
        for test in ("replay_11", "ns_cal_vs_adabn", "rnc_cal_vs_11_cal")
    ]
