"""Reciprocal pools and same-condition controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from s1 import protocol as p

VERSION = "PU15-S2-v2.0"
METHODS = ("aad", "nf", "rnc", "ns", "shuffled", "frozen", "adabn")
PANELS = ("A", "B")
LR = "1e-4"


@dataclass(frozen=True)
class Job:
    fold: int
    seed: int
    src: int
    tgt: int = -1
    method: str = "source"
    pool: str = "-"

    @property
    def lr(self):
        return "0" if self.method in ("source", "adabn") else LR

    def parent(self):
        return Job(self.fold, self.seed, self.src)

    @property
    def key(self):
        base = f"f{self.fold}_s{self.seed}_P{self.src}"
        if self.method == "source":
            return base
        return base + f"_P{self.tgt}_{self.pool}_{self.method}"

    def s1_key(self, reuse):
        if reuse == "none":
            return None
        if self.method == "source":
            return self.key
        if reuse == "all" and self.pool == "A" and self.method in p.METHODS:
            return p.Job(self.fold, self.seed, self.src, self.tgt, self.method, LR).key
        return None

    def row(self, reuse):
        old = self.s1_key(reuse)
        return dict(
            key=self.key,
            **asdict(self),
            lr=self.lr,
            s1_key=old or "",
            origin="S1" if old else "S2",
        )

    def meta(self, panel):
        if panel not in PANELS or self.tgt < 0:
            raise ValueError("Invalid panel or target")
        if self.method == "source":
            role = "same" if self.src == self.tgt else "base"
        else:
            role = "seen" if self.pool == panel else "unseen"
        return dict(
            fold=self.fold,
            seed=self.seed,
            src=f"P{self.src}",
            tgt=f"P{self.tgt}",
            panel=panel,
            method=self.method,
            lr=self.lr,
            pool=self.pool,
            role=role,
        )


def plan(mode):
    if mode not in ("formal", "smoke", "demo", "pilot"):
        raise ValueError(mode)
    folds = range(1, 6) if mode == "formal" else ([5] if mode == "pilot" else [1])
    seeds = range(3) if mode == "formal" else [0]
    tasks = p.TASKS if mode in ("formal", "pilot") else p.TASKS[:1]
    conditions = sorted({i for pair in tasks for i in pair})
    sources = [Job(f, s, d) for f, s, d in product(folds, seeds, conditions)]
    same = [Job(j.fold, j.seed, j.src, j.src) for j in sources]
    base = [Job(f, s, a, b) for f, s, (a, b) in product(folds, seeds, tasks)]
    adapt = [
        Job(f, s, a, b, m, t)
        for f, s, (a, b), t, m in product(folds, seeds, tasks, PANELS, METHODS)
    ]
    return sources, adapt, same + base + adapt


def target(domains, j):

    if j.pool not in PANELS or j.src == j.tgt or j.tgt < 0:
        raise ValueError("Invalid adaptation pool or transfer")
    ids = p.split(j.fold)[1 if j.pool == "A" else 2]
    x = domains[j.tgt][list(ids), :14].reshape(42, 20, p.LENGTH)
    order = np.random.default_rng([2026, j.fold, j.seed, j.src, j.tgt]).permutation(42)
    return np.ascontiguousarray(x[order].reshape(840, p.LENGTH)), np.repeat(
        np.arange(42, dtype=np.int64), 20
    )


def split_table(mode):
    used = {j.fold for j in plan(mode)[0]}
    for row in p.splits_table():
        if row["fold"] not in used:
            continue
        panel = {"source": "-", "adapt_A": "A", "holdout_B": "B"}[row["role"]]
        yield dict(
            fold=row["fold"],
            panel=panel,
            bearing=row["bearing"],
            group=row["group"],
            label=row["label"],
            health=row["health"],
            source_train=row["train_records"],
            source_val=row["val_records"],
            pool_A={"-": "source", "A": "seen", "B": "unseen"}[panel],
            pool_B={"-": "source", "A": "unseen", "B": "seen"}[panel],
            adapt_only_if_seen="01-14" if panel != "-" else "",
            test_records=row["test_records"],
        )
