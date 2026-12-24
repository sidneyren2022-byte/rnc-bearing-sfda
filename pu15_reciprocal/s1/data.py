"""Read-only PU15 input adapters for the first bearing-disjoint experiment.

The original data/prepare.py saves each recording as a contiguous block of
20 windows. A PU15 tag identifies the recording, but not a window's position
inside it. Keep the original within-block order and reject fragmented blocks.
No paths under the input tree are ever created, modified or removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np

CONDITIONS = ("N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04")
CLASSES = ("Healthy", "OR", "IR")
GROUPS = (
    ("K001", "KA04", "KI04"),
    ("K002", "KA15", "KI14"),
    ("K003", "KA16", "KI16"),
    ("K004", "KA22", "KI18"),
    ("K005", "KA30", "KI21"),
)
BEARINGS = tuple(b for group in GROUPS for b in group)
DOMAIN_SHAPE = (len(BEARINGS), 20, 20, 2048)
REQUIRED = (0, 1, 2)
_WINDOW = DOMAIN_SHAPE[-1]


def _raw_names(index: int) -> dict[str, tuple[int, int]]:
    return {
        f"{CONDITIONS[index]}_{b}_{rec}.mat": (bi, rec - 1)
        for bi, b in enumerate(BEARINGS)
        for rec in range(1, 21)
    }


def _find_records(root: Path, indices) -> dict[str, Path]:
    """Match files by full basename. A duplicate usually means two raw copies."""
    wanted = {n for i in indices for n in _raw_names(i)}
    # Fast path for the standard PU/<bearing>/ hierarchy, including symlinks.
    direct = {n: root / n.split("_")[-2] / n for n in wanted}
    if all(p.is_file() for p in direct.values()):
        return direct
    found: dict[str, Path] = {}
    for path, dirs, files in os.walk(root, followlinks=False):
        directory = Path(path)
        # Handle one or more archive wrapper folders without following cycles.
        if len(directory.relative_to(root).parts) >= 5:
            dirs.clear()
        for fname in files:
            if not fname.lower().endswith(".mat"):
                continue
            key = fname[:-4] + ".mat"
            if key not in wanted:
                continue
            p = directory / fname
            if key in found:
                raise ValueError(f"Duplicate recordings {found[key]} and {p}")
            found[key] = p
    return found


def resolve_data(base, mode: str = "auto") -> tuple[str, Path]:
    """Use the three original NPZ files as a set, or the three raw domains.

    Auto falls back only when a required file is absent. It never swallows
    validation errors in a complete set, and never mixes processed/raw domains.
    """
    if mode not in ("auto", "processed", "raw"):
        raise ValueError(f"Unknown mode {mode!r}")
    base = Path(base).expanduser().resolve()
    if not base.is_dir() or base == base.parent:
        raise FileNotFoundError(f" Invalid data directory {base}")
    candidates = [base / "data" / "processed", base / "processed", base]
    files = [f"pu15_{i}.npz" for i in REQUIRED]
    best = max(candidates, key=lambda d: sum((d / n).is_file() for n in files))
    missing = [n for n in files if not (best / n).is_file()]
    if mode in ("auto", "processed") and not missing:
        return "processed", best.resolve()

    problem = f"{best} Missing processed files {', '.join(missing)}"
    if mode == "processed":
        raise FileNotFoundError(f"{problem} Need three complete PU15 archives ")

    options = [base / "data" / "raw" / "PU", base / "raw" / "PU", base / "PU"]
    if base.name == "processed":
        options.append(base.parent / "raw" / "PU")
    root = next((p for p in options if p.is_dir()), base).resolve()
    found = _find_records(root, REQUIRED)
    if len(found) == len(REQUIRED) * 300:
        if mode == "auto" and len(missing) < len(files):
            warnings.warn(
                f"{problem} Falling back to raw MAT input {root}", stacklevel=2
            )
        return "raw", root
    absent = [name for i in REQUIRED for name in _raw_names(i) if name not in found]
    prefix = f"{problem}. " if mode == "auto" else ""
    raise FileNotFoundError(
        f"{prefix}Found {len(found)} of 900 files in {root}. Missing examples "
        f"{', '.join(absent[:3])}"
    )


def _metadata(root: Path, index: int) -> None:
    path = root / f"pu15_{index}.json"
    if not path.exists():
        warnings.warn(
            f"Metadata absent at {path}. Checking recording tags.", stacklevel=3
        )
        return
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(meta, dict):
        raise ValueError(f"{path} Expected JSON object ")
    expected = dict(
        dataset="PU",
        condition=CONDITIONS[index],
        fs=64000,
        L=_WINDOW,
        classes=list(CLASSES),
        split="by_recording",
        train_recordings=list(range(1, 15)),
        test_recordings=list(range(15, 21)),
    )
    for key, value in expected.items():
        if key in meta and meta[key] != value:
            raise ValueError(f"{path} {key} was {meta[key]!r}, expected {value!r}")
    if "fs" not in meta:
        warnings.warn(f"{path} Verify sampling rate of 64 kHz ", stacklevel=3)
    if "bearings" in meta:
        expected_groups = {
            c: sorted(group[k] for group in GROUPS) for k, c in enumerate(CLASSES)
        }
        parsed = {c: sorted(bs) for c, bs in meta["bearings"].items()}
        if parsed != expected_groups:
            raise ValueError(f"{path} Incorrect bearing map ")


def _load_npz(root: Path, index: int) -> np.ndarray:
    _metadata(root, index)
    path = root / f"pu15_{index}.npz"
    out = np.empty(DOMAIN_SHAPE, dtype=np.float32)
    with np.load(path, allow_pickle=False) as z:
        for split, recs in (("train", range(1, 15)), ("test", range(15, 21))):
            keys = [f"{field}_{split}" for field in ("X", "y", "src")]
            missing = sorted(set(keys) - set(z.files))
            if missing:
                raise ValueError(f"{path} missing arrays {missing}")
            x, y, tags = (z[k] for k in keys)
            n = len(BEARINGS) * len(recs) * 20
            if x.shape != (n, _WINDOW) or y.shape != (n,) or tags.shape != (n,):
                raise ValueError(
                    f"{path} {split} expected {n} entries. Shapes "
                    f"x={x.shape}, y={y.shape}, src={tags.shape}"
                )
            if (
                x.dtype.kind not in "fiu"
                or y.dtype.kind not in "iu"
                or tags.dtype.kind not in "SU"
            ):
                raise ValueError(
                    f"{path} {split} Expected numeric samples, integer labels and string tags "
                )
            tags = tags.astype("U")
            remaining = {
                f"{b}_{CONDITIONS[index]}_{rec}": (bi, rec - 1)
                for bi, b in enumerate(BEARINGS)
                for rec in recs
            }
            for start in range(0, n, 20):
                block = slice(start, start + 20)
                tag = str(tags[start])
                if not np.all(tags[block] == tag):
                    raise ValueError(
                        f"{path} {split} fragmented recording at {start + 1}"
                    )
                if tag not in remaining:
                    raise ValueError(
                        f"{path} {split} repeated or misplaced recording {tag!r}"
                    )
                bi, ri = remaining.pop(tag)
                label = bi % len(CLASSES)
                if not np.all(y[block] == label):
                    raise ValueError(
                        f"{path} {tag} Label mismatch {label} ({CLASSES[label]})."
                    )
                out[bi, ri] = x[block]
            if remaining:
                raise ValueError(f"{path} Missing recording {next(iter(remaining))}.")
    return out


def _read_mat_signal(path: Path) -> np.ndarray:
    """Select vibration_1 by name, then match original prepare.py's linspace."""
    from scipy.io import loadmat

    values = loadmat(str(path), struct_as_record=False, squeeze_me=True)
    signals = []
    for key, item in values.items():
        if key.startswith("__") or not hasattr(item, "Y"):
            continue
        for channel in np.atleast_1d(item.Y).ravel():
            name = str(getattr(channel, "Name", "")).strip()
            if name == "vibration_1":
                signals.append(np.asarray(channel.Data).squeeze())
    if len(signals) != 1:
        raise ValueError(
            f"{path} expected one vibration_1 channel, found {len(signals)}"
        )
    sig = signals[0]
    if sig.ndim != 1 or sig.dtype.kind not in "fiu" or len(sig) < 20 * _WINDOW:
        raise ValueError(
            f"{path} expected at least {20 * _WINDOW} points, found {sig.shape}"
        )
    if not np.isfinite(sig).all():
        raise ValueError(f"{path} Nonfinite vibration ")
    return sig


def _read_mat_windows(path: Path) -> np.ndarray:
    return _mat_windows(_read_mat_signal(path))


def _mat_windows(sig: np.ndarray) -> np.ndarray:
    count = len(sig) // _WINDOW
    idx = np.linspace(0, count - 1, 20).astype(int)
    return sig[: count * _WINDOW].reshape(count, _WINDOW)[idx].astype(np.float32)


def _load_raw(root: Path, index: int) -> np.ndarray:
    paths = _find_records(root, [index])
    out = np.empty(DOMAIN_SHAPE, dtype=np.float32)
    for name, (bi, ri) in _raw_names(index).items():
        if name not in paths:
            raise FileNotFoundError(f"{root} Missing raw file {name}.")
        try:
            out[bi, ri] = _read_mat_windows(paths[name])
        except Exception as exc:
            raise ValueError(f"Cannot read {paths[name]} ({exc})") from exc
    return out


def _synthetic(index: int) -> np.ndarray:
    """Deterministic smoke-test data, never a scientific benchmark."""
    rng = np.random.default_rng(24000 + index)
    x = rng.standard_normal(DOMAIN_SHAPE, dtype=np.float32)
    x *= 0.3
    time = np.arange(_WINDOW, dtype=np.float32) * (2 * np.pi / _WINDOW)
    for bi in range(len(BEARINGS)):
        phase = rng.uniform(0, 2 * np.pi, size=(20, 20, 1)).astype(np.float32)
        freq = (14 + 31 * (bi % 3) + bi * 0.13) * (1 + 0.035 * index)
        x[bi] += np.sin(freq * time + phase)
    return x


def _window_name(domain: int, i: int) -> str:
    bi, wi = divmod(i, 400)
    ri, j = divmod(wi, 20)
    return f"P{domain}/{BEARINGS[bi]}/{ri + 1}/{j + 1}"


def _check_unique(domains: Mapping[int, np.ndarray]) -> None:
    """Fingerprint complete float32 windows. Does not rule out partial overlaps."""
    seen: dict[bytes, tuple[int, int]] = {}
    for domain, x in domains.items():
        for i, row in enumerate(x.reshape(-1, _WINDOW)):
            key = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
            if key in seen:
                raise ValueError(
                    f"Duplicate windows {_window_name(*seen[key])} and {_window_name(domain, i)}"
                )
            seen[key] = (domain, i)


def check_disjoint_domains(domains: Mapping[int, np.ndarray]) -> None:
    """Check all selected operating conditions together for duplicate waveforms."""
    _check_unique(domains)


def load_domain(root, kind: str, index: int, *, defer_unique=False) -> np.ndarray:
    """Return [bearing, recording, retained window, sample] as float32, read-only."""
    if index not in range(len(CONDITIONS)):
        raise ValueError(f" Unknown condition {index!r}.")
    try:
        if kind == "synthetic":
            out = _synthetic(index)
        elif kind == "processed":
            out = _load_npz(Path(root), index)
        elif kind == "raw":
            out = _load_raw(Path(root), index)
        else:
            raise ValueError(f" Unknown input kind {kind!r}.")
    except Exception as exc:
        raise ValueError(f"P{index} cannot load {kind} in {root} ({exc})") from exc
    for bi, rows in enumerate(out):
        if not np.isfinite(rows).all():
            raise ValueError(f"P{index}/{BEARINGS[bi]} Nonfinite samples ")
        std = rows.std(axis=-1)
        if not np.isfinite(std).all() or np.any(std <= 1e-8):
            raise ValueError(f"P{index}/{BEARINGS[bi]} Invalid signal variance ")
    if not defer_unique:  # engine defers this check to a single, mandatory joint scan.
        _check_unique({index: out})
    out.setflags(write=False)
    return out
