"""Reconstruct the first target batch and audit an independently instrumented CPU realization."""

import numpy as np
import torch

from s1.model import _batches, _Views, _windows
from s4.model import _FactorViews

from .pu import ANCHOR, BATCH, BEARINGS, FS, N, require, sha

FREQ = np.fft.rfftfreq(N, 1 / FS)
SPACING = FS / N
CONFIG = {
    "A00": (False, False),
    "A10": (True, False),
    "A01": (False, True),
    "A11": (True, True),
}


def spectrum(x):
    """One-sided peak amplitude, no taper or padding. Keep DC and Nyquist single."""
    a = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64), axis=-1)) / N
    a[..., 1:-1] *= 2
    return a


def features(x):
    # All 15 bearings at P0, records 1–14 only. No labels enter the adaptation function.
    each = []
    for row in x:
        z = _windows(row.reshape(-1, N), "cpu").numpy()[:, 0]
        each.append(spectrum(z).mean(axis=0))
    each = np.stack(each)
    return each, each.reshape(5, 3, -1).mean(0)


def band_info(lo, hi):
    return {
        "first_bin": lo,
        "last_bin_inclusive": hi - 1,
        "count": hi - lo,
        "first_center_hz": lo * SPACING,
        "last_center_hz": (hi - 1) * SPACING,
        "left_edge_hz": (lo - 0.5) * SPACING,
        "right_edge_hz": (hi - 0.5) * SPACING,
    }


def draw(batch):
    """Replay the per-batch and per-row RNG draws, exposing the hidden mask boundaries."""
    g0 = torch.Generator().manual_seed(2000)
    g = torch.Generator(device="cpu").manual_seed(2001)
    n = len(batch)
    shift = int(torch.randint(-N // 4, N // 4 + 1, (1,), generator=g0).item())
    scale = torch.empty(n, 1, 1).uniform_(0.8, 1.2, generator=g)
    plain = torch.roll(batch, shift, dims=-1) * scale
    nf = N // 2 + 1
    k = torch.arange(nf)[None, :]
    bands = []
    keep = torch.ones(n, nf, dtype=torch.bool)
    for _ in range(2):
        w = (nf * torch.empty(n, 1).uniform_(0.02, 0.15, generator=g)).long()
        start = (torch.rand(n, 1, generator=g) * (nf - w - 1)).long() + 1
        bands.append((start, start + w))
        keep &= ~((k >= start) & (k < start + w))
    masked = torch.fft.irfft(
        torch.fft.rfft(plain, dim=-1) * keep[:, None, :], n=N, dim=-1
    )
    snr = torch.empty(n, 1, 1).uniform_(4, 20, generator=g)
    eps = torch.randn(plain.shape, generator=g)

    def noisy(x):
        return x + eps * torch.sqrt(
            x.square().mean(-1, keepdim=True) / (10 ** (snr / 10))
        )

    v = dict(A00=plain, A10=masked, A01=noisy(plain), A11=noisy(masked))
    return v, keep, shift, scale, snr, bands, eps


def power(y):
    return np.square(np.asarray(y, dtype="float64")).mean(axis=-1)


def realized(a, b):
    return float(10 * np.log10(power(a) / power(np.asarray(b, dtype="float64") - a)))


@torch.no_grad()
def prepare(x, source_rows):
    # s4.protocol.target, pair 1, seed 0, source P1, target P0, adaptation pool B (G1).
    perm = np.random.default_rng([2026, 1, 0, 1, 0]).permutation(42)
    pool = np.ascontiguousarray(x[:3].reshape(42, 20, N)[perm].reshape(840, N))
    idx = next(_batches(840, torch.Generator().manual_seed(0), "cpu"))
    ix = idx.numpy()
    require(sha(pool[ix]) == BATCH, "Reference batch mismatch")
    rid = perm[ix // 20]
    bi, rec = np.divmod(rid, 14)
    win = ix % 20
    first = [int(np.flatnonzero(bi == k)[0]) for k in range(3)]
    row = first[0]
    require(
        (row, int(ix[row]), int(rec[row]), int(win[row])) == (4, 243, 2, 3),
        "Incorrect anchor index",
    )
    require(sha(pool[ix[row]]) == ANCHOR, "Anchor waveform mismatch")
    require(np.array_equal(pool[ix], x[bi, rec, win]), "Batch provenance mismatch")
    batch = _windows(pool, "cpu")[idx]
    weak = _Views(1000, "cpu").weak(batch)
    views, keep, shift, scale, snr, bands, eps = draw(batch)
    errors = {}
    # Check all rows against the original uninstrumented implementation. Always use fresh RNG streams.
    for key, (m, n) in CONFIG.items():
        ref = _FactorViews(2000, "cpu").view(batch, mask=m, noise=n)
        errors[key] = float((views[key] - ref).abs().max())
    errors["S1_strong_vs_A11"] = float(
        (_Views(2000, "cpu").strong(batch) - views["A11"]).abs().max()
    )
    require(max(errors.values()) <= 1e-6, "View implementation mismatch")
    require(bool(keep[:, [0, -1]].all()), "Unexpected endpoint mask")
    masks = ~keep.numpy()
    full = {k: y[:, 0].numpy() for k, y in views.items()}
    h = {k: z[row].copy() for k, z in full.items()}
    raw = pool[ix[row]].copy()
    z = batch[row, 0].numpy()
    parts = [band_info(int(a[row, 0]), int(b[row, 0])) for a, b in bands]
    require(
        [(b["first_bin"], b["last_bin_inclusive"]) for b in parts]
        == [(309, 450), (672, 789)]
        and shift == -134
        and abs(float(snr[row, 0, 0]) - 5.752010) < 0.0001,
        "Unexpected mask or noise setting",
    )
    transform = np.fft.rfft(full["A00"].astype("float64"))
    after = np.fft.rfft(full["A10"].astype("float64"))
    fft_err = float(np.max(abs(after - transform * (~masks))) / np.max(abs(transform)))
    removed = 100 * (1 - power(full["A10"]) / power(full["A00"]))
    # Parseval with correct endpoint weights. Count overlapping mask bins once.
    spec_energy = np.abs(transform) ** 2
    spec_energy[:, 1:-1] *= 2
    parseval = np.max(
        np.abs(removed - 100 * (spec_energy * masks).sum(1) / spec_energy.sum(1))
    )
    require(fft_err < 1e-5 and parseval < 0.001, "Energy check failed")
    require(23.58 < removed[row] < 23.61, "Unexpected removed energy")
    masks_nr = masks[row]
    meta = dict(
        fold=1,
        source="P1",
        target="P0",
        pool="B",
        group="G1",
        seed=0,
        epoch=1,
        batch_number=1,
        batch_size=64,
        ordered_pool_sha256=sha(pool),
        first_batch_sha256=BATCH,
        anchor_sha256=ANCHOR,
        rule="First healthy window in the first shuffled adaptation minibatch, fixed after the study. No prediction used.",
        bearing=BEARINGS[bi[row]],
        recording=int(rec[row] + 1),
        retained_window=int(win[row] + 1),
        batch_index_zero_based=row,
        adaptation_index_zero_based=int(ix[row]),
        npz_row_zero_based=None
        if source_rows is None
        else int(source_rows[bi[row], rec[row]] + win[row]),
        duration_ms=1000 * N / FS,
        bin_spacing_hz=SPACING,
        shift_samples=shift,
        gain=float(scale[row, 0, 0]),
        shift_seed=2000,
        scale_mask_noise_seed=2001,
        permutation_seed=[2026, 1, 0, 1, 0],
        bands=parts,
        unique_mask_bins=int(masks_nr.sum()),
        removed_energy_percent=float(removed[row]),
        snr_target_db=float(snr[row, 0, 0]),
        snr_measured_A01_vs_A00_db=realized(h["A00"], h["A01"]),
        snr_measured_A11_vs_A10_db=realized(h["A10"], h["A11"]),
        max_errors_vs_frozen=errors,
        max_fft_error_relative=fft_err,
        max_parseval_discrepancy_percentage_points=float(parseval),
        label_use="Post hoc identification and grouping only. No model is fitted or scored.",
        backend="CPU illustration, not a stored GPU draw",
        class_context="P0 only, all 15 bearings, records 01-14, 280 standardized windows per bearing, mean within bearing then within class",
    )
    details = []
    for i in range(64):
        details.append(
            dict(
                batch_row0=i,
                target_row0=int(ix[i]),
                bearing=BEARINGS[bi[i]],
                recording=int(rec[i] + 1),
                retained_window=int(win[i] + 1),
                figure=int(i == row),
                gain=float(scale[i, 0, 0]),
                band1_start=int(bands[0][0][i, 0]),
                band1_stop_exclusive=int(bands[0][1][i, 0]),
                band2_start=int(bands[1][0][i, 0]),
                band2_stop_exclusive=int(bands[1][1][i, 0]),
                masked_bins=int(masks[i].sum()),
                target_snr_db=float(snr[i, 0, 0]),
                removed_energy_pct=float(removed[i]),
            )
        )
    waves = dict(raw=raw, z=z, weak=weak[row, 0].numpy(), **h)
    a = {k: spectrum(y) for k, y in waves.items()}
    bearings, means = features(x)
    return dict(
        meta=meta,
        details=details,
        waves=waves,
        spectra=a,
        masked=masks_nr,
        epsilon=eps[row, 0].numpy(),
        by_bearing=bearings,
        by_class=means,
    )
