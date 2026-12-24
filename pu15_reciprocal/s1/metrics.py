"""Equal bearing weights after applying the window mask."""

import numpy as np


def _keep_mask(keep):
    if keep is None:
        return np.ones(360, dtype=bool)
    mask = np.asarray(keep)
    if mask.shape != (360,) or mask.dtype.kind != "b":
        raise ValueError("Expected Boolean mask of length 360")
    if not mask.reshape(3, 120).any(axis=1).all():
        raise ValueError("Empty bearing after filtering")
    return mask


def measure(meta, prob, y, names, keep=None):

    prob = np.asarray(prob)
    y = np.asarray(y)
    keep = _keep_mask(keep)
    if (
        prob.shape != (360, 3)
        or y.shape != (360,)
        or not np.array_equal(y, np.repeat(np.arange(3), 120))
        or len(names) != 3
        or not np.isfinite(prob).all()
        or not np.allclose(prob.sum(1), 1, atol=1e-5)
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError("Invalid probability or label array")
    pred = prob[keep].argmax(1)
    cm = np.bincount(3 * y[keep].astype(np.int64) + pred, minlength=9).reshape(3, 3)
    sizes = cm.sum(1)

    equal = (cm * 120.0) / sizes[:, None]
    f1 = 2 * equal.diagonal() / (equal.sum(0) + equal.sum(1))
    groups = []
    for k, b in enumerate(names):
        sl = slice(120 * k, 120 * (k + 1))
        n = int(sizes[k])
        counts = cm[k]
        tied = np.flatnonzero(counts == counts.max())

        means = prob[sl][keep[sl]].astype("float64").mean(0)
        vote = int(tied[means[tied].argmax()])
        acc = 100.0 * counts[k] / n
        groups.append(
            dict(
                meta,
                bearing=b,
                truth=k,
                vote=vote,
                acc=acc,
                max_wrong_pct=100.0 * np.delete(counts, k).max() / n,
                n=n,
                n_original=120,
                low_acc=int(acc < 50),
                vote_error=int(vote != k),
                vote_tie=int(len(tied) > 1),
                votes_healthy=int(counts[0]),
                votes_or=int(counts[1]),
                votes_ir=int(counts[2]),
            )
        )
    result = dict(
        meta,
        acc=100.0 * equal.trace() / 360,
        macro_f1=100.0 * f1.mean(),
        vote_acc=100.0 * sum(g["vote"] == g["truth"] for g in groups) / 3,
        f1_healthy=100 * f1[0],
        f1_or=100 * f1[1],
        f1_ir=100 * f1[2],
        n=int(sizes.sum()),
        n_original=360,
    )
    return result, groups


PRED_COLS = [
    "fold",
    "seed",
    "src",
    "tgt",
    "panel",
    "method",
    "lr",
    "bearing",
    "recording",
    "window",
    "truth",
    "prediction",
    "p_healthy",
    "p_or",
    "p_ir",
    "is_unique",
]


def write_predictions(writer, meta, names, y, prob, keep=None):

    keep = _keep_mask(keep)
    prob = np.asarray(prob)
    if prob.shape != (360, 3) or np.shape(y) != (360,) or len(names) != 3:
        raise ValueError("Expected three test bearings")
    prefix = [meta[k] for k in PRED_COLS[:7]]
    for i, (p, truth, vote) in enumerate(zip(prob, y, prob.argmax(1))):
        writer.writerow(
            prefix
            + [
                names[i // 120],
                15 + (i % 120) // 20,
                1 + (i % 20),
                int(truth),
                int(vote),
                *(format(float(q), ".9g") for q in p),
                int(keep[i]),
            ]
        )
