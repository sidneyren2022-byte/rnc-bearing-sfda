"""Entry point for archived verification and independent PU15 experiments."""

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "ESM_2"
NAMES = dict(
    adabn="AdaBN",
    aad="AaD",
    ns="N+S",
    bn_only="BN_only",
    kl_view="A00",
    kl_mask="A10",
    kl_noise="A01",
    kl_only="A11",
    rnc="RNC",
    ns_cal="N+S_cal",
    rnc_cal="RNC_cal",
    **{f"rand{i}": f"Random_{i}" for i in range(1, 6)},
)


def inputs(args):
    from s1 import audit, data

    ds = audit.Domains()
    demo = args.action == "smoke"
    folder = None
    mode = "synthetic"
    if not demo:
        mode, folder = data.resolve_data(args.data, args.mode)
    for i in data.REQUIRED:
        ds[i] = data.load_domain(folder, mode, i, defer_unique=True)
    hashes = {f"P{i}": audit._sha(x) for i, x in ds.items()}
    raw = (
        folder if mode == "raw" else (folder.parent / "raw" / "PU" if folder else None)
    )
    ds.audit, ds.keep = audit.scan(ds, hashes, raw_root=raw)
    if ds.audit["status"] != "pass":
        raise ValueError(ds.audit["errors"])
    if not demo and (hashes != audit.REFERENCE or ds.audit["n_primary_test"] != 5380):
        raise ValueError(
            f"Expected the three reference PU15 domains. Observed {hashes}"
        )
    print(mode, hashes, "retained distinct test windows", ds.audit["n_primary_test"])
    return ds


def plan():
    from s1 import protocol as p1
    from s2 import protocol as p2
    from s3 import protocol as p3
    from s4 import protocol as q
    from s5 import protocol as p5

    for p in [p1, p2, p3, q]:
        ss, aa, ev = p.plan("formal")
        print(
            p.PROTOCOL if p is p1 else p.VERSION,
            "source",
            len(ss),
            "target",
            len(aa),
            "panels",
            len(ev) * 2,
        )
    base = ss + aa
    extra = p5.jobs("formal")
    jobs = base + list(extra)
    assert len({j.key for j in jobs}) == len(jobs) == 3930
    assert len(extra) == 600 and len(p5.references("formal")) == 405
    assert set(q.METHODS) == set(NAMES)
    with (ARCHIVE / "01_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            fold = int(r["pair"])
            ids, a, b = q.split(fold)
            assert [r["group_1"], r["group_2"]] == [group(b), group(a)]
            assert r["source_groups"].split() == [
                group(ids[k:]) for k in range(0, 9, 3)
            ]
    with (ARCHIVE / "03_configurations.csv").open() as f:
        assert {r["method"] for r in csv.DictReader(f)} == set(NAMES.values()) | {
            "Source"
        }
    print(
        "S5 adds",
        len(extra),
        "states, including",
        sum(j.method in q.CAL for j in extra),
        "recalibrations. Final design: 3930 states, 7920 panels.",
    )


def group(ids):
    return f"G{ids[0] // 3 + 1}"


def newdir(args):
    dest = args.out.expanduser().resolve()
    roots = [ROOT]
    if args.data:
        roots.append(args.data.expanduser().resolve())
    if any(dest == r or r in dest.parents for r in roots):
        raise ValueError(
            "Use a fresh output directory outside the code and input trees."
        )
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def fit(state, ds, j, device, epochs):
    from s2 import model as second
    from s3 import model as third
    from s4 import model
    from s4 import protocol as q

    x, ids = q.target(ds, j)
    kw = dict(epochs=epochs, lr=float(q.LR), device=device)
    if j.method in q.CAL:
        return model.recalibrate(state, x, device=device)
    if j.method in ("aad", "adabn", "ns"):
        return second.adapt(state, x, ids, method=j.method, seed=j.seed, **kw)
    if j.method in q.EXTRA:
        return model.adapt(state, x, ids, job=j, **kw)
    if j.method not in q.SHARED:
        raise ValueError(j)
    internal = replace(j, method="full") if j.method == "rnc" else j
    return third.adapt(state, x, ids, job=internal, **kw)


def outcomes(ds, j, panel, state, device, probs=None):
    import numpy as np

    from s1 import metrics, model
    from s4 import protocol as q

    x, y, names, keep = q.test_data(ds, j, panel)
    p = model.predict(state, x, device=device)
    meta = dict(
        pair=j.fold,
        source=f"P{j.src}",
        target=f"P{j.tgt}",
        seed=j.seed,
        test_group=group(q.entity(j.fold, panel)),
        adapt_group="none" if j.method == "source" else group(q.entity(j.fold, j.pool)),
        role=j.meta(panel)["role"],
        method=NAMES.get(j.method, j.method.title()),
    )
    if probs is not None:
        tag = j.key + f"_to{j.tgt}_{panel}.npz"
        np.savez_compressed(
            probs / tag, probabilities=p, truth=y, keep=keep, bearings=names
        )
    result, groups = metrics.measure(meta, p, y, names, keep)
    v = p[keep].astype("float64")
    t = y[keep]

    def auc(score, i, k):
        pos = score[t == i]
        neg = np.sort(score[t == k])
        return float(
            50
            * (
                np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
            ).mean()
            / len(neg)
        )

    def binary(score):
        return (auc(score, 1, 0) + auc(score, 2, 0)) / 2

    fa = 100 - groups[0]["acc"]
    det = 100 - 50 * sum(r["votes_healthy"] / r["n"] for r in groups[1:])
    ring = (groups[1]["acc"] + groups[2]["acc"]) / 2
    den = v[:, 1] + v[:, 2]
    share = np.divide(v[:, 1], den, out=np.full(len(v), 0.5), where=den > 0)
    score = dict(
        meta,
        n_windows=result["n"],
        macro_f1=result["macro_f1"],
        false_alarm=fa,
        detection=det,
        binary_ba=(100 - fa + det) / 2,
        correct_ring=ring,
        wrong_ring=det - ring,
        detection_auc=binary(-v[:, 0]),
        margin_auc=binary(v[:, 1:].max(1) - v[:, 0]),
        ring_auc=auc(share, 1, 2),
        healthy_vote=groups[0]["vote"],
        outer_vote=groups[1]["vote"],
        inner_vote=groups[2]["vote"],
    )
    votes = [
        dict(
            meta,
            bearing=r["bearing"],
            truth=r["truth"],
            n_windows=r["n"],
            votes_healthy=r["votes_healthy"],
            votes_outer=r["votes_or"],
            votes_inner=r["votes_ir"],
            vote=r["vote"],
            vote_tie=r["vote_tie"],
        )
        for r in groups
    ]
    return score, votes


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def experiment(args, ds, out):
    import numpy as np
    import torch

    from s1 import model
    from s4 import protocol as q
    from s5 import protocol as final

    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu for CPU execution.")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    demo = args.action == "smoke"
    pairs = [1, 6] if demo else args.pairs
    seeds = [0] if demo else args.seeds
    tasks = q.TASKS[:1] if demo else q.TASKS
    se, ae = (1, 1) if demo else (50, 30)
    scores = []
    votes = []
    checks = []
    history = {}
    extension = {j.key for j in final.jobs("formal")}
    cfg = dict(
        synthetic=demo,
        pairs=pairs,
        seeds=seeds,
        transfers=tasks,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=dev,
        source_epochs=se,
        target_epochs=ae,
        audit=ds.audit,
    )
    (out / "settings.json").write_text(json.dumps(cfg, indent=2))
    weights = out / "weights" if args.weights else None
    probs = out / "predictions" if args.predictions else None
    for folder in [weights, probs]:
        if folder:
            folder.mkdir()

    def record(j, state, curve):
        if j.key in history:
            raise ValueError(j.key)
        history[j.key] = curve
        if weights:
            torch.save(state, weights / (j.key + ".pt"))

    def score(j, state):
        for panel in q.PANELS:
            row, by = outcomes(ds, j, panel, state, dev, probs)
            scores.append(row)
            votes.extend(by)

    for fold in pairs:
        for seed in seeds:
            sources = {}
            for a, t in tasks:
                j = q.Job(fold, seed, a, t)
                if a not in sources:
                    st, h = model.train_source(
                        *q.source_data(ds, j), seed=seed, device=dev, epochs=se
                    )
                    sources[a] = st
                    record(j.parent(), st, h)
                src = sources[a]
                score(j, src)
                for pool in q.PANELS:
                    cells = {}
                    for m in q.METHODS:
                        job = replace(j, pool=pool, method=m)
                        if (job.key in extension) != (fold > 5 and m in q.EXTRA):
                            raise ValueError("Stage allocation mismatch")
                        parent = cells[q.CAL[m]] if m in q.CAL else src
                        st, h = fit(parent, ds, job, dev, ae)
                        record(job, st, h)
                        cells[m] = st
                        score(job, st)
                    for u, v in [("bn_only", "ns"), ("rnc", "kl_only")]:
                        gap = max(
                            (x - cells[v][k]).abs().max().item()
                            for k, x in cells[u].items()
                            if not k.endswith(
                                ("running_mean", "running_var", "num_batches_tracked")
                            )
                        )
                        checks.append(
                            dict(
                                pair=fold,
                                seed=seed,
                                source=f"P{a}",
                                target=f"P{t}",
                                adapt_group=group(q.entity(fold, pool)),
                                retained=NAMES[u],
                                discarded_or_absent=NAMES[v],
                                max_nonbuffer_gap=gap,
                            )
                        )
                        if gap != 0:
                            raise RuntimeError(f"Non-buffer mismatch {checks[-1]}")
                print(f"pair {fold}, seed {seed}, P{a} to P{t}: {len(scores)} panels")
    if len(scores) != len(pairs) * len(seeds) * len(tasks) * 66:
        raise ValueError("Incomplete schedule")
    for num, rows in [("04", scores), ("05", votes), ("15", checks)]:
        write(out / next(ARCHIVE.glob(num + "_*.csv")).name, rows)
    (out / "curves.json").write_text(json.dumps(history, allow_nan=False))
    summarize(scores, out)
    print(
        "SYNTHETIC ONLY" if demo else "Independent fit",
        len(history),
        "states",
        len(scores),
        "panels",
        len(votes),
        "votes",
    )


def summarize(scores, out):
    from statistics import fmean

    rows = []
    for role in ["seen", "unseen"]:
        cells = {
            m: [r for r in scores if r["role"] == role and r["method"] == m]
            for m in ["A00", "A10", "A01", "A11"]
        }
        for metric in [
            "false_alarm",
            "detection",
            "binary_ba",
            "macro_f1",
            "detection_auc",
            "margin_auc",
            "healthy_vote",
            "fault_vote",
            "ring_vote",
        ]:

            def val(r):
                if metric == "healthy_vote":
                    return 100 * (r["healthy_vote"] != 0)
                if metric == "fault_vote":
                    return 50 * ((r["outer_vote"] != 0) + (r["inner_vote"] != 0))
                if metric == "ring_vote":
                    return 50 * ((r["outer_vote"] == 1) + (r["inner_vote"] == 2))
                return float(r[metric])

            a, b, c, d = [fmean(val(r) for r in v) for v in cells.values()]
            rows.append(
                dict(
                    role=role,
                    metric=metric,
                    mask_pp=(b - a + d - c) / 2,
                    joint_pp=d - a,
                )
            )
    write(out / "effects.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["verify", "plan", "check", "smoke", "run", "fig3", "plots"]
    )
    parser.add_argument("--stage", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=["auto", "raw", "processed"], default="auto")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--pairs", type=int, nargs="+", choices=range(1, 11), default=list(range(1, 11))
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=[0, 1, 2], default=[0, 1, 2]
    )
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--predictions", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        cmd = [sys.executable, "-B", str(ARCHIVE / "check_summaries.py")]
        if args.out:
            if args.out.resolve().is_relative_to(ROOT):
                parser.error("Use an external directory")
            cmd += ["--export", str(args.out.resolve())]
        subprocess.run(cmd, check=True)
        return
    if args.action == "plan":
        return plan()
    if args.action in ("check", "run", "fig3") and not args.data:
        parser.error("Missing --data")
    if args.action == "check":
        inputs(args)
        return
    if not args.out:
        parser.error("Specify a new --out directory")
    for v in (args.pairs, args.seeds):
        if len(set(v)) != len(v):
            parser.error("Duplicate labels")
    if args.action == "plots":
        from plots import render

        render(ARCHIVE, newdir(args))
        return
    ds = inputs(args)
    out = newdir(args)
    if args.action == "fig3":
        from fig3 import artwork, signals

        artwork.render(signals.prepare(ds[0][:, :14], None), out)
    elif args.stage < 5:
        from development import replay

        replay(args, ds, out)
    else:
        experiment(args, ds, out)


if __name__ == "__main__":
    main()
