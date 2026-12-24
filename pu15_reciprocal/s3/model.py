"""Separate consistency gradients from stored BN moments. Independent PCG64 block controls."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from s1 import model as base

FACTORIAL = {
    "sham": (False, False),
    "bn_only": (False, True),
    "kl_only": (True, False),
    "full": (True, True),
}
RANDOM_METHODS = tuple(f"rand{i}" for i in range(1, 6))


def shuffle_entropy(job):

    if job.method not in RANDOM_METHODS or job.pool not in ("A", "B"):
        raise ValueError("Invalid randomized control")
    return (
        0x53335055,
        int(job.fold),
        int(job.src),
        int(job.tgt),
        0 if job.pool == "A" else 1,
        int(job.seed),
        int(job.method[-1]),
    )


def shuffled_peers(n, job):

    size = base.SESSION_SIZE
    if n <= 0 or n % size:
        raise ValueError(f" Invalid s3 model input {size}   ")
    rng = np.random.Generator(np.random.PCG64(shuffle_entropy(job)))
    ids = np.arange(n, dtype=np.int64) // size
    rng.shuffle(ids)
    return base.session_peers(ids, size=size)


def _strong_forward(model, batch, bn_layers, write):

    if write:
        return model(batch)
    originals = []
    try:
        for bn in bn_layers:
            if not bn.training or not bn.track_running_stats:
                raise RuntimeError("Expected training-mode BN")
            originals.append(
                (bn, bn.running_mean, bn.running_var, bn.num_batches_tracked)
            )
            bn.running_mean = bn.running_mean.clone()
            bn.running_var = bn.running_var.clone()
            bn.num_batches_tracked = bn.num_batches_tracked.clone()
        return model(batch)
    finally:
        for bn, mean, var, count in originals:
            bn.running_mean = mean
            bn.running_var = var
            bn.num_batches_tracked = count


def adapt(state, x, record_ids, *, job, epochs=30, lr=1e-4, device="cpu"):

    method = job.method
    if method not in FACTORIAL and method not in RANDOM_METHODS:
        raise ValueError(f" Invalid s3 model input {method!r}")
    if epochs < 1 or not math.isfinite(lr) or lr <= 0 or len(x) <= base.K_NEIGHBORS:
        raise ValueError("Invalid adaptation settings")
    if len(record_ids) != len(x):
        raise ValueError("Recording count mismatch")

    seed = int(job.seed)
    base._seed(seed)
    order = torch.Generator().manual_seed(seed)
    weak = base._Views(seed + 1000, device)
    strong = base._Views(seed + 2000, device)
    signals = base._windows(x, device)
    model = base._load(state, device)
    model.C.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    use_strong = method in FACTORIAL
    use_kl, write = FACTORIAL.get(method, (False, False))
    groups = (
        base.session_peers(record_ids) if use_strong else shuffled_peers(len(x), job)
    )
    peers = torch.from_numpy(groups).to(device)
    bank, scores = base._memory_bank(model, signals)
    steps = epochs * max(1, len(signals) // base.BATCH_SIZE)
    step = 0
    history = []
    model.train()
    bn_layers = tuple(
        layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)
    )

    for epoch in range(1, epochs + 1):
        losses = []
        for idx in base._batches(len(signals), order, device):
            batch = signals[idx]
            logits, features = model(weak.weak(batch), return_feat=True)
            probabilities = logits.softmax(1)
            with torch.no_grad():
                unit = F.normalize(features, dim=1)
                bank[idx] = unit
                scores[idx] = probabilities.detach()
                sim = unit @ bank.T
                sim.scatter_(1, idx[:, None], -float("inf"))
                near = sim.topk(base.K_NEIGHBORS, dim=1).indices

            attraction = -(probabilities[:, None] * scores[near]).sum(2).sum(1).mean()
            pairwise = probabilities @ probabilities.T
            dispersion = (pairwise.sum(1) - pairwise.diag()).mean()
            loss = attraction + (1 + 10 * step / steps) ** (-1.0) * dispersion
            same_session = scores[peers[idx]]
            loss = loss - (probabilities[:, None] * same_session).sum(2).mean(1).mean()

            if use_strong:
                strong_logits = _strong_forward(
                    model, strong.strong(batch), bn_layers, write
                )
                if use_kl:
                    loss = loss + base.SPECTRAL_WEIGHT * F.kl_div(
                        strong_logits.log_softmax(1),
                        probabilities.detach(),
                        reduction="batchmean",
                    )
                del strong_logits
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            step += 1
        history.append(dict(epoch=epoch, train_loss=base._mean_loss(losses)))
    return base._snapshot(model), history
