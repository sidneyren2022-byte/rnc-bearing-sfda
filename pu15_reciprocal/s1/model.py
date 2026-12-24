"""Source training, frozen-classifier adaptation and batched inference."""

import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
N_CLASSES = 3
BOTTLENECK = 256
K_NEIGHBORS = 5
SESSION_SIZE = 10
SPECTRAL_WEIGHT = 0.5


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x.mean(-1)).unsqueeze(-1)


class LiteWDCNN(nn.Module):
    def __init__(self, width=16, se=True):
        super().__init__()
        channels = [width, 2 * width, 4 * width, 4 * width, 8 * width]
        blocks = [
            nn.Conv1d(1, width, 64, stride=8, padding=28),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.MaxPool1d(2),
        ]
        for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
            blocks.extend(
                [nn.Conv1d(cin, cout, 3, padding=1), nn.BatchNorm1d(cout), nn.ReLU()]
            )
            if se:
                blocks.append(SE(cout))
            if i < 3:
                blocks.append(nn.MaxPool1d(2))
        self.net = nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out_dim = channels[-1]

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    def __init__(self, n_cls=N_CLASSES, width=16, bottleneck=BOTTLENECK, se=True):
        super().__init__()
        self.F = LiteWDCNN(width, se)
        self.B = nn.Sequential(
            nn.Linear(self.F.out_dim, bottleneck), nn.BatchNorm1d(bottleneck)
        )
        self.C = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck, n_cls), dim=0
        )

    def feat(self, x):
        return self.B(self.F(x))

    def forward(self, x, return_feat=False):
        features = self.feat(x)
        logits = self.C(features)
        return (logits, features) if return_feat else logits


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _snapshot(model):

    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _load(state, device):
    model = Net()
    model.load_state_dict(state, strict=True)
    return model.to(device)


def _windows(x, device):

    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2048 or not len(a):
        raise ValueError(f" Expected N by 2048 {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite sample")
    z = (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-8)
    return torch.from_numpy(np.ascontiguousarray(z)).unsqueeze(1).to(device)


def _labels(y, n, device):
    a = np.asarray(y)
    if (
        a.shape != (n,)
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or a.max() >= N_CLASSES
    ):
        raise ValueError("Invalid source labels")
    return torch.tensor(a, device=device, dtype=torch.long)


def _batches(n, order_rng, device):

    indices = torch.randperm(n, generator=order_rng).to(device)
    for idx in indices.split(BATCH_SIZE):
        if len(idx) == BATCH_SIZE or n <= BATCH_SIZE:
            yield idx


class _Views:
    def __init__(self, seed, device):
        self.shift_rng = torch.Generator().manual_seed(seed)
        self.aug_rng = torch.Generator(device=device).manual_seed(seed + 1)

    def weak(self, x):
        limit = x.shape[-1] // 4
        shift = torch.randint(-limit, limit + 1, (1,), generator=self.shift_rng).item()
        scale = x.new_empty((len(x), 1, 1)).uniform_(0.8, 1.2, generator=self.aug_rng)
        return torch.roll(x, shift, dims=-1) * scale

    def strong(self, x):

        x = self.weak(x)
        spec = torch.fft.rfft(x, dim=-1)
        nf = spec.shape[-1]
        bins = torch.arange(nf, device=x.device)[None, :]
        keep = torch.ones((len(x), nf), dtype=torch.bool, device=x.device)
        for _ in range(2):
            frac = x.new_empty((len(x), 1)).uniform_(0.02, 0.15, generator=self.aug_rng)
            width = (nf * frac).long()
            r = torch.rand((len(x), 1), generator=self.aug_rng, device=x.device)
            start = (r * (nf - width - 1)).long() + 1
            keep &= ~((bins >= start) & (bins < start + width))
        masked = torch.fft.irfft(spec * keep[:, None, :], n=x.shape[-1], dim=-1)
        snr = x.new_empty((len(x), 1, 1)).uniform_(4, 20, generator=self.aug_rng)
        power = masked.square().mean(-1, keepdim=True)
        noise = torch.randn(x.shape, generator=self.aug_rng, device=x.device)
        return masked + noise * torch.sqrt(power / (10 ** (snr / 10)))


def session_peers(record_ids, size=SESSION_SIZE):

    ids = np.asarray(record_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or size < 2:
        raise ValueError("Invalid recording IDs")
    by_record = {}
    for i, rec in enumerate(ids.tolist()):
        by_record.setdefault(rec, []).append(i)
    peers = np.empty((len(ids), size - 1), dtype=np.int64)
    for indices in by_record.values():
        if len(indices) % size:
            raise ValueError("Incomplete session")
        for start in range(0, len(indices), size):
            block = indices[start : start + size]
            for j, i in enumerate(block):
                peers[i] = block[:j] + block[j + 1 :]
    return peers


def _mean_loss(values):
    loss = torch.stack(values).mean().item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    return loss


def train_source(x, y, xv, yv, *, seed, epochs, device):

    if epochs < 1 or len(x) < 2:
        raise ValueError("Insufficient source data or epochs")
    _seed(seed)
    order = torch.Generator().manual_seed(seed)
    weak = _Views(seed + 1000, device)
    signals, labels = _windows(x, device), _labels(y, len(x), device)
    valid, truth = _windows(xv, device), _labels(yv, len(xv), device)
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    best_score, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in _batches(len(signals), order, device):
            logits = model(weak.weak(signals[idx]))

            target = torch.full_like(logits, 0.1 / N_CLASSES)
            target.scatter_(1, labels[idx, None], 0.9 + 0.1 / N_CLASSES)
            loss = -(target * logits.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(v).argmax(1) for v in valid.split(EVAL_BATCH_SIZE)])
            val_acc = 100.0 * int((pred == truth).sum().item()) / len(truth)
        history.append(
            dict(epoch=epoch, train_loss=_mean_loss(losses), val_acc=val_acc)
        )
        if val_acc >= best_score:
            best_score = val_acc
            best_state = _snapshot(model)
    return best_state, history


@torch.no_grad()
def _memory_bank(model, signals):
    model.eval()
    feats, preds = [], []
    for batch in signals.split(EVAL_BATCH_SIZE):
        logits, features = model(batch, return_feat=True)
        feats.append(F.normalize(features, dim=1))
        preds.append(logits.softmax(1))
    return torch.cat(feats), torch.cat(preds)


def adapt(state, x, record_ids, *, method, seed, epochs, lr, device):

    if method not in ("aad", "nf", "rnc"):
        raise ValueError(f" Invalid s1 model input {method!r}")
    if epochs < 1 or lr <= 0 or len(x) <= K_NEIGHBORS or len(record_ids) != len(x):
        raise ValueError(
            "Invalid epochs, learning rate, sample size or recording count"
        )
    _seed(seed)
    order = torch.Generator().manual_seed(seed)
    weak = _Views(seed + 1000, device)
    strong = _Views(seed + 2000, device)
    signals = _windows(x, device)
    model = _load(state, device)
    model.C.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    peers = None
    if method == "rnc":
        peers = torch.from_numpy(session_peers(record_ids)).to(device)
    bank, scores = _memory_bank(model, signals)
    steps = epochs * max(1, len(signals) // BATCH_SIZE)
    step = 0
    history = []
    model.train()
    for epoch in range(1, epochs + 1):
        losses = []
        for idx in _batches(len(signals), order, device):
            batch = signals[idx]
            logits, features = model(weak.weak(batch), return_feat=True)
            probabilities = logits.softmax(1)
            with torch.no_grad():
                unit = F.normalize(features, dim=1)
                bank[idx] = unit
                scores[idx] = probabilities.detach()
                sim = unit @ bank.T
                sim.scatter_(1, idx[:, None], -float("inf"))
                near = sim.topk(K_NEIGHBORS, dim=1).indices

            attraction = -(probabilities[:, None] * scores[near]).sum(2).sum(1).mean()
            pairwise = probabilities @ probabilities.T
            dispersion = (pairwise.sum(1) - pairwise.diag()).mean()
            loss = attraction + (1 + 10 * step / steps) ** (-1.0) * dispersion

            if peers is not None:
                same_session = scores[peers[idx]]
                loss = (
                    loss - (probabilities[:, None] * same_session).sum(2).mean(1).mean()
                )
            if method in ("nf", "rnc"):
                strong_logits = model(strong.strong(batch))
                loss = loss + SPECTRAL_WEIGHT * F.kl_div(
                    strong_logits.log_softmax(1),
                    probabilities.detach(),
                    reduction="batchmean",
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            step += 1
        history.append(dict(epoch=epoch, train_loss=_mean_loss(losses)))
    return _snapshot(model), history


@torch.no_grad()
def predict(state, x, *, device):

    model = _load(state, device).eval()
    signals = _windows(x, device)
    probs = torch.cat([model(b).softmax(1) for b in signals.split(EVAL_BATCH_SIZE)])
    if not torch.isfinite(probs).all():
        raise FloatingPointError("Invalid output probabilities")
    return probs.cpu().numpy()
