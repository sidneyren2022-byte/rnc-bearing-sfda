"""Normalization and recording-block controls."""

from dataclasses import asdict

from s2.protocol import LR as LR
from s2.protocol import (
    PANELS,
    Job,
)
from s2.protocol import plan as old_plan
from s2.protocol import split_table as split_table
from s2.protocol import target as target

VERSION = "PU15-S3-v3.0"
OLD = ("aad", "adabn", "ns", "rnc")
REPS = tuple(f"rand{i}" for i in range(1, 6))
NEW = ("bn_only", "kl_only", *REPS)
METHODS = OLD + NEW

CELLS = {"ns": (0, 0), "bn_only": (0, 1), "kl_only": (1, 0), "rnc": (1, 1)}


def plan(mode):
    ss, _, ev = old_plan(mode)
    base = [j for j in ev if j.src != j.tgt and j.method == "source"]

    active = {j.parent().key for j in base}
    ss = [j for j in ss if j.key in active]
    aa = [
        Job(j.fold, j.seed, j.src, j.tgt, method, p)
        for j in base
        for p in PANELS
        for method in METHODS
    ]
    return ss, aa, base + aa


def reused(j, reuse):
    return (reuse in ("all", "sources") and j.method == "source") or (
        reuse == "all" and j.method in OLD
    )


def origin(j, reuse):
    if not reused(j, reuse):
        return "S3"
    return "S1" if j.s1_key("all") is not None else "S2"


def row(j, reuse):
    kl, bn = CELLS.get(j.method, ("", ""))
    src = origin(j, reuse)
    return dict(
        key=j.key,
        **asdict(j),
        lr=j.lr,
        origin=src,
        old_key=(j.s1_key("all") if src == "S1" else j.key if src == "S2" else ""),
        kl=kl,
        strong_bn_write=bn,
        replicate=j.method[-1] if j.method in REPS else "",
    )


def sample_jobs(mode):

    aa = plan(mode)[1]
    return [
        next(j for j in aa if j.pool == pool and j.method == "ns") for pool in PANELS
    ]
