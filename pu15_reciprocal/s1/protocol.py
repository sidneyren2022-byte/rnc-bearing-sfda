"""Initial five cyclic bearing pairs and development runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .data import CLASSES, GROUPS

TASKS = ((0, 1), (1, 0), (0, 2), (2, 0))
LRS = ("1e-4", "5e-4")
METHODS = ("aad", "nf", "rnc")
NAMES = tuple(b for g in GROUPS for b in g)
LENGTH = 2048
PROTOCOL = "PU15-S1-v1.1"
assert len(NAMES) == len(set(NAMES)) == 15 and len(CLASSES) == 3


def split(fold: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:

    if not 1 <= fold <= 5:
        raise ValueError("Expected pair 1 through 5")

    def rows(i):
        return tuple(range(3 * (i % 5), 3 * (i % 5) + 3))

    held, adapt = rows(fold - 1), rows(fold)
    source = sum((rows(fold + j) for j in (1, 2, 3)), ())
    if sorted(source + adapt + held) != list(range(15)):
        raise RuntimeError("Invalid triplet partition")
    return source, adapt, held


def splits_table():
    for f in range(1, 6):
        for role, ids in zip(("source", "adapt_A", "holdout_B"), split(f)):
            for b in ids:
                yield dict(
                    fold=f,
                    role=role,
                    bearing=NAMES[b],
                    group=f"G{b // 3 + 1}",
                    label=b % 3,
                    health=CLASSES[b % 3],
                    train_records="01-12" if role == "source" else "",
                    val_records="13-14" if role == "source" else "",
                    adapt_records="01-14" if role == "adapt_A" else "",
                    test_records="15-20" if role != "source" else "",
                )


@dataclass(frozen=True)
class Job:
    fold: int
    seed: int
    src: int
    tgt: int = -1
    method: str = "source"
    lr: str = "0"

    def source(self):
        return Job(self.fold, self.seed, self.src)

    @property
    def key(self):
        name = f"f{self.fold}_s{self.seed}_P{self.src}"
        if self.tgt >= 0:
            name += f"_P{self.tgt}_{self.method}_{self.lr}"
        return name

    def row(self):
        return dict(key=self.key, **asdict(self))

    def meta(self, panel):
        return dict(
            fold=self.fold,
            seed=self.seed,
            src=f"P{self.src}",
            tgt=f"P{self.tgt}",
            panel=panel,
            method=self.method,
            lr=self.lr,
        )


def plan(mode):

    if mode not in ("formal", "smoke", "synthetic"):
        raise ValueError(mode)
    full = mode == "formal"
    test_pairs = [
        Job(f, s, a, b)
        for f, s, (a, b) in product(
            range(1, 6) if full else [1],
            range(3) if full else [0],
            TASKS if full else TASKS[:1],
        )
    ]
    sources = list(dict.fromkeys(q.source() for q in test_pairs))
    adapts = [
        Job(q.fold, q.seed, q.src, q.tgt, m, lr)
        for q in test_pairs
        for lr in LRS
        for m in METHODS
    ]
    return sources, adapts, test_pairs + adapts


def _xy(arr, ids, start, stop):
    x = arr[list(ids), start:stop].reshape(-1, LENGTH)
    y = np.repeat(np.asarray(ids, dtype=np.int64) % 3, (stop - start) * 20)
    return np.ascontiguousarray(x), y


def source_data(domains, job):
    ids = split(job.fold)[0]
    a = domains[job.src]
    return (*_xy(a, ids, 0, 12), *_xy(a, ids, 12, 14))


def target_data(domains, job):

    ids = split(job.fold)[1]

    x = domains[job.tgt][list(ids), :14].reshape(42, 20, LENGTH)
    shuffle = np.random.default_rng([2026, job.fold, job.seed, job.src, job.tgt])
    x = x[shuffle.permutation(42)].reshape(840, LENGTH)
    return np.ascontiguousarray(x), np.repeat(np.arange(42, dtype=np.int64), 20)


def test_data(domains, job, panel):
    if panel not in ("A", "B"):
        raise ValueError(panel)
    ids = split(job.fold)[1 if panel == "A" else 2]
    x, y = _xy(domains[job.tgt], ids, 14, 20)
    return x, y, tuple(NAMES[i] for i in ids)
