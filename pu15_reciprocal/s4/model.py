"""Matched draws for masking and noise. Use the remaining signal power to scale noise."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from s1 import model as base
from s2.model import _adabn
from s3.model import _strong_forward

AUGMENTATIONS = {
    "kl_view": (False, False),
    "kl_mask": (True, False),
    "kl_noise": (False, True),
    "kl_only": (True, True),
}
BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


class _FactorViews(base._Views):
    def view(self, x, *, mask, noise):
        x = self.weak(x)
        nf = x.shape[-1] // 2 + 1
        if mask:
            spec = torch.fft.rfft(x, dim=-1)
            bins = torch.arange(nf, device=x.device)[None, :]
            keep = torch.ones((len(x), nf), dtype=torch.bool, device=x.device)
        for _ in range(2):
            frac = x.new_empty((len(x), 1)).uniform_(0.02, 0.15, generator=self.aug_rng)
            width = (nf * frac).long()
            r = torch.rand((len(x), 1), generator=self.aug_rng, device=x.device)
            start = (r * (nf - width - 1)).long() + 1
            if mask:
                keep &= ~((bins >= start) & (bins < start + width))
        if mask:
            x = torch.fft.irfft(spec * keep[:, None, :], n=x.shape[-1], dim=-1)
        snr = x.new_empty((len(x), 1, 1)).uniform_(4, 20, generator=self.aug_rng)
        power = x.square().mean(-1, keepdim=True)
        draw = torch.randn(x.shape, generator=self.aug_rng, device=x.device)
        if noise:
            return x + draw * torch.sqrt(power / (10 ** (snr / 10)))
        return x


def adapt(state, x, record_ids, *, job, epochs=30, lr=1e-4, device="cpu"):

    if job.method not in AUGMENTATIONS:
        raise ValueError(f" Invalid s4 model input {job.method!r}")
    if epochs < 1 or not math.isfinite(lr) or lr <= 0 or len(x) <= base.K_NEIGHBORS:
        raise ValueError("Invalid adaptation settings")
    if len(x) != len(record_ids):
        raise ValueError("Recording count mismatch")
    mask, noise = AUGMENTATIONS[job.method]
    seed = int(job.seed)
    base._seed(seed)
    order = torch.Generator().manual_seed(seed)
    weak = base._Views(seed + 1000, device)
    strong = _FactorViews(seed + 2000, device)
    signals = base._windows(x, device)
    model = base._load(state, device)
    model.C.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    peers = torch.from_numpy(base.session_peers(record_ids)).to(device)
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

            view = strong.view(batch, mask=mask, noise=noise)
            strong_logits = _strong_forward(model, view, bn_layers, write=False)
            loss = loss + base.SPECTRAL_WEIGHT * F.kl_div(
                strong_logits.log_softmax(1),
                probabilities.detach(),
                reduction="batchmean",
            )
            del view, strong_logits
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            step += 1
        history.append(dict(epoch=epoch, train_loss=base._mean_loss(losses)))
    return base._snapshot(model), history


@torch.no_grad()
def recalibrate(state, x, *, device="cpu"):

    if np.shape(x) != (840, 2048):
        raise ValueError("Recalibration requires 840 windows")

    base._seed(0)
    out, history = _adabn(state, x, device)
    if set(out) != set(state):
        raise RuntimeError("Recalibration changed state keys")
    counts = [v for k, v in out.items() if k.endswith("num_batches_tracked")]
    if len(counts) != 6 or any(int(v) != 1 for v in counts):
        raise RuntimeError("Expected six single-update BN layers")
    for k, v in out.items():
        if not torch.isfinite(v).all() or (k.endswith("running_var") and (v < 0).any()):
            raise FloatingPointError("Nonfinite recalibrated tensor " + k)
        if not k.endswith(BUFFERS):
            if v.dtype != state[k].dtype or not torch.equal(v, state[k].detach().cpu()):
                raise RuntimeError("Non-buffer tensor changed during calibration" + k)
    return out, history
