"""Optional cold reruns of the four development schedules."""

import json
from importlib import import_module
from itertools import groupby

import torch

from reproduce import fit, outcomes, write
from s1 import model
from s4 import protocol as q


def replay(args, ds, out):
    n = args.stage
    p = import_module(f"s{n}.protocol")
    engine = import_module(f"s{n}.model")
    demo = args.action == "smoke"
    dev = args.device
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.weights or args.predictions:
        raise ValueError("Optional checkpoint and prediction exports require stage 5")
    ss, aa, ev = p.plan(("synthetic" if n == 1 else "demo") if demo else "formal")

    def key(j):
        return j.fold, j.seed, j.src

    jobs = sorted(
        [j for j in ev if j.fold in args.pairs and j.seed in args.seeds], key=key
    )
    if not jobs:
        raise ValueError("Empty schedule")
    scores = []
    votes = []
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                stage=n,
                synthetic=demo,
                device=dev,
                torch=str(torch.__version__),
                audit=ds.audit,
            ),
            indent=2,
        )
    )
    for k, events in groupby(jobs, key):
        first = next(j for j in ss if key(j) == k)
        source, _ = model.train_source(
            *q.source_data(ds, first),
            seed=first.seed,
            device=dev,
            epochs=1 if demo else 50,
        )
        parents = {}
        for j in events:
            job = (
                q.Job(*k, j.tgt, j.method, "-" if j.method == "source" else "A")
                if n == 1
                else j
            )
            if j.method == "source":
                state = source
            elif n <= 2:
                x, ids = p.target_data(ds, j) if n == 1 else p.target(ds, j)
                state, _ = engine.adapt(
                    source,
                    x,
                    ids,
                    method=j.method,
                    seed=j.seed,
                    epochs=1 if demo else 30,
                    lr=float(j.lr),
                    device=dev,
                )
            else:
                parent = (
                    parents[j.tgt, j.pool, q.CAL[j.method]]
                    if j.method in q.CAL
                    else source
                )
                state, _ = fit(parent, ds, j, dev, 1 if demo else 30)
                if j.method in q.CAL.values():
                    parents[j.tgt, j.pool, j.method] = state
            for panel in q.PANELS:
                r, b = outcomes(ds, job, panel, state, dev)
                for row in [r, *b]:
                    row.update(method=j.method, lr=j.lr)
                scores.append(r)
                votes.extend(b)
        print("S", n, k, len(scores), "panels")
    if len(scores) != len(jobs) * 2:
        raise ValueError("Incomplete schedule")
    write(out / "development_panels.csv", scores)
    write(out / "development_votes.csv", votes)
