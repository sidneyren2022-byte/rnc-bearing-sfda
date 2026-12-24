"""Recording controls, frozen normalization and clean layerwise calibration."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from s1 import model as base


def shuffled_peers(n, seed):

    size = base.SESSION_SIZE
    if n <= 0 or n % size:
        raise ValueError(f" Invalid s2 model input {size}   ")
    rng = np.random.Generator(np.random.PCG64([int(seed), 0x524E43]))
    group_ids = np.arange(n, dtype=np.int64) // size
    rng.shuffle(group_ids)
    return base.session_peers(group_ids, size=size)


@torch.no_grad()
def _adabn(state, x, device):

    model = base._load(state, device).eval().requires_grad_(False)
    signals = base._windows(x, device)

    def calibrate(bn, args):
        z = args[0]

        dims = (0,) + tuple(range(2, z.ndim))
        var, mean = torch.var_mean(z, dim=dims, unbiased=False)
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
        bn.num_batches_tracked.fill_(1)

    hooks = [
        layer.register_forward_pre_hook(calibrate)
        for layer in model.modules()
        if isinstance(layer, nn.BatchNorm1d)
    ]
    try:
        output = model(signals)
        if not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite output")
    finally:
        for hook in hooks:
            hook.remove()
    return base._snapshot(model), [dict(epoch=1, train_loss=None)]


def adapt(state, x, record_ids, *, method, seed, epochs, lr, device):

    if method in ("aad", "nf", "rnc"):
        return base.adapt(
            state,
            x,
            record_ids,
            method=method,
            seed=seed,
            epochs=epochs,
            lr=lr,
            device=device,
        )
    if method not in ("ns", "shuffled", "frozen", "adabn"):
        raise ValueError(f" Invalid s2 model input {method!r}")
    if len(record_ids) != len(x):
        raise ValueError("Recording count mismatch")
    base._seed(seed)
    if method == "adabn":
        return _adabn(state, x, device)
    if epochs < 1 or lr <= 0 or len(x) <= base.K_NEIGHBORS:
        raise ValueError("Invalid adaptation settings")

    order = torch.Generator().manual_seed(seed)
    weak = base._Views(seed + 1000, device)
    strong = base._Views(seed + 2000, device)
    signals = base._windows(x, device)
    model = base._load(state, device)
    model.C.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    groups = (
        shuffled_peers(len(x), seed)
        if method == "shuffled"
        else base.session_peers(record_ids)
    )
    peers = torch.from_numpy(groups).to(device)
    bank, scores = base._memory_bank(model, signals)
    steps = epochs * max(1, len(signals) // base.BATCH_SIZE)
    step = 0
    history = []
    model.train()
    if method == "frozen":
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.eval()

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
            if method != "ns":
                strong_logits = model(strong.strong(batch))
                loss = loss + base.SPECTRAL_WEIGHT * F.kl_div(
                    strong_logits.log_softmax(1),
                    probabilities.detach(),
                    reduction="batchmean",
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            step += 1
        history.append(dict(epoch=epoch, train_loss=base._mean_loss(losses)))
    return base._snapshot(model), history
