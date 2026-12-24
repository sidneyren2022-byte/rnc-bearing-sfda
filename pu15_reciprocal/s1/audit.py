"""Joint audit before model construction. Only one confirmed test copy is eligible.

The reference values below were computed from the official PU archives. They
describe waveform content, not MAT/NPZ containers. See README.md.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import data
from . import protocol as P

REFERENCE = {
    "P0": "2fd106cac5a1c8626c8ddfa3e7a2801d11d090add8a114543428aa0acd5b9525",
    "P1": "3ed16ec362b3e4e4d88bf148de373d6742bc64c7313f1f9b6d237de258f1bb9a",
    "P2": "65212a9494607c0ceba42db04a0a92463bdad2e931441d1a92dc35f211f5bae4",
}
BLOCK_SHA = "95d2e55b7f2b9180194e1645f15f08909d048f593dd87b08736878cfb638e766"
SIGNAL_SHA = "ad606065cb94d00b8dcb0433a498a031542848b9119c29b66f1954baaa290d86"
KA04 = data.BEARINGS.index("KA04")
RULE = "P1-KA04-17-18-exact-reference-v1"


class Domains(dict):
    """A checked set has a read-only scoring mask and a JSON-friendly audit trail."""

    def score_mask(self, job, panel):
        if panel not in ("A", "B"):
            raise ValueError(panel)
        ids = P.split(job.fold)[1 if panel == "A" else 2]
        return self.keep[job.tgt][list(ids), 14:20].reshape(360)


def _sha(a, dtype="<f4"):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def _position(loc):
    d, b, rec, w = loc
    return f"P{d}/{data.BEARINGS[b]}/{rec + 1}/{w + 1}"


def _reason(first, other, reference):
    d, b, r, w = first
    dd, bb, rr, ww = other
    if d != dd:
        return "cross_condition"
    if b != bb:
        return "cross_bearing"
    if r < 14 or rr < 14:
        if max(r, rr) >= 14:
            return "development_test_overlap"
        if min(r, rr) < 12 <= max(r, rr):
            return "source_train_validation_overlap"
        return "development_repeat"
    if (d, b, r, rr) == (1, KA04, 16, 17) and w == ww and reference:
        return "verified_test_copy"
    return "unrecognized_test_repeat"


def _cross_check(domains, records, root):
    """Check only implicated recordings. Never write to the data path."""
    findings, errors = [], []
    if not records:
        return findings, errors
    try:
        paths = (
            data._find_records(root, sorted({d for d, b, r in records}))
            if root and root.is_dir()
            else {}
        )
    except (OSError, ValueError) as exc:
        return findings, [f" Raw lookup failed {exc}"]
    for d, b, r in sorted(records):
        name = f"{data.CONDITIONS[d]}_{data.BEARINGS[b]}_{r + 1}.mat"
        row = dict(
            file=name, window_sha256=_sha(domains[d][b, r]), mat_found=name in paths
        )
        findings.append(row)
        if name not in paths:
            continue
        try:
            sig = data._read_mat_signal(paths[name])
            match = bool(np.array_equal(data._mat_windows(sig), domains[d][b, r]))
            row.update(
                n_samples=len(sig),
                vibration_sha256=_sha(sig, "<f8"),
                matches_all_20_windows=match,
            )
            if not match:
                errors.append(f"{name} Extracted windows disagree ")
            if (
                d == 1
                and b == KA04
                and r in (16, 17)
                and row["vibration_sha256"] != SIGNAL_SHA
            ):
                errors.append(f"{name} Channel mismatch ")
        except Exception as exc:
            errors.append(f" Could not check recording {name}, {exc}")
    return findings, errors


def scan(domains, checks, *, raw_root=None):
    """Audit all 18,000 windows and retain all conflicts for diagnostics.

    At most one known block may be excluded, and only after both the records'
    contents and the twenty individual ordered correspondences are verified.
    The caller must fail closed if the status is 'blocked'.
    """
    if set(domains) != set(data.REQUIRED) or any(
        a.shape != data.DOMAIN_SHAPE for a in domains.values()
    ):
        raise ValueError("Expected all three domains")
    block = domains[1][KA04, 16:18]
    reference = np.array_equal(block[0], block[1]) and _sha(block[0]) == BLOCK_SHA
    repeats, seen, records = [], {}, set()
    keep = {i: np.ones(a.shape[:-1], dtype=bool) for i, a in domains.items()}
    for d in data.REQUIRED:
        for b, r, w in np.ndindex(domains[d].shape[:-1]):
            row = domains[d][b, r, w]
            # Equal numeric zeros must compare equal even for different sign bits.
            buf = row.copy()
            buf[buf == 0] = 0
            key = hashlib.sha256(buf.tobytes()).digest()
            curr = (d, b, r, w)
            first = seen.setdefault(key, curr)
            if first == curr:
                continue
            if not np.array_equal(row, domains[first[0]][first[1:]]):
                raise RuntimeError("Sample comparison failed")
            reason = _reason(first, curr, reference)
            ok = reason == "verified_test_copy"
            repeats.append(
                dict(
                    first=_position(first),
                    repeat=_position(curr),
                    reason=reason,
                    action="omit_from_primary" if ok else "block",
                )
            )
            records.update((first[:3], curr[:3]))
            if ok:
                keep[d][b, r, w] = False
    raw, errors = _cross_check(domains, records, Path(raw_root) if raw_root else None)
    unexpected = [z for z in repeats if z["action"] == "block"]
    if unexpected:
        e = unexpected[0]
        errors.append(
            f" Unexpected duplicated windows {len(unexpected)} {e['first']} {e['repeat']} ({e['reason']})."
        )
    omitted = sum(int((~x).sum()) for x in keep.values())
    if omitted != (20 if reference else 0):
        errors.append("Incomplete duplicate set")
    total = sum(x.size for x in keep.values())
    test = sum(x[:, 14:].size for x in keep.values())
    for mask in keep.values():
        mask.setflags(write=False)
    report = dict(
        protocol=P.PROTOCOL,
        rule=RULE,
        status="blocked" if errors else "pass",
        source_url="https://groups.uni-paderborn.de/kat/BearingDataCenter/",
        window_sha256=checks,
        matches_public_windows={k: v == checks.get(k) for k, v in REFERENCE.items()},
        n_recordings=total // 20,
        n_windows=total,
        n_distinct_windows=len(seen),
        n_repeated_windows=len(repeats),
        n_unexpected=len(unexpected),
        n_excluded_primary=None if errors else omitted,
        n_nominal_test=test,
        n_primary_test=None if errors else test - omitted,
        positions="condition/bearing/recording/window, recording and window are 1-based",
        known_pair_windows_match=bool(reference),
        recording_checks=raw,
        duplicates=repeats,
        errors=errors,
        primary_rule="remove only the verified P1 KA04 18 copy, equal bearing weights",
        sensitivity_rule="all nominal windows, no refitting",
        scope="exact whole float32 windows only, no inference about shifted or partial overlaps",
    )
    return report, keep
