"""Canonical sequence model shared by all formats.

A sequence is a dict with sequence_id, fps, frame_id[N], timestamp_ms[N], detected[N]
and values float32[N, 33, 4] (x, y, z, visibility; zeros where nothing was detected).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config


def make_canonical(sequence_id, fps, frame_id, timestamp_ms, detected, values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (config.LANDMARK_COUNT, config.ATTRIBUTE_COUNT):
        raise ValueError(f"values shape must be (N,33,4), got {values.shape}")
    values = np.round(values, config.CANONICAL_DECIMALS).astype(np.float32)
    seq = {
        "sequence_id": str(sequence_id),
        "fps": float(np.float32(fps)),
        "frame_id": np.asarray(frame_id, dtype=np.uint32),
        "timestamp_ms": np.asarray(timestamp_ms, dtype=np.uint32),
        "detected": np.asarray(detected, dtype=bool),
        "values": values,
    }
    validate(seq)
    return seq


def validate(seq):
    n = len(seq["frame_id"])
    assert seq["values"].shape == (n, config.LANDMARK_COUNT, config.ATTRIBUTE_COUNT)
    assert len(seq["timestamp_ms"]) == n and len(seq["detected"]) == n
    assert np.all(np.diff(seq["timestamp_ms"].astype(np.int64)) > 0), "timestamps must increase"
    assert np.all(np.isfinite(seq["values"])), "NaN/Inf values are not allowed"
    assert not np.any(seq["values"][~seq["detected"]]), "undetected frames must be zero"
    # below |8| the float32 spacing is < 1e-6, so 6-decimal JSON text round-trips to the same float32
    assert seq["values"].size == 0 or np.abs(seq["values"]).max() < 8.0, \
        "value |x|>=8 is outside the precision design (check coordinate units)"


def save(seq, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sequence_id=np.array(seq["sequence_id"]),
        fps=np.array(seq["fps"], dtype=np.float32),
        frame_id=seq["frame_id"],
        timestamp_ms=seq["timestamp_ms"],
        detected=seq["detected"],
        values=seq["values"],
    )


def load(path: Path):
    z = np.load(path, allow_pickle=False)
    seq = {
        "sequence_id": str(z["sequence_id"]),
        "fps": float(z["fps"]),
        "frame_id": z["frame_id"].astype(np.uint32),
        "timestamp_ms": z["timestamp_ms"].astype(np.uint32),
        "detected": z["detected"].astype(bool),
        "values": z["values"].astype(np.float32),
    }
    validate(seq)
    return seq


def compare(ref, got, tol: float = 0.0):
    """Return (ok, max_abs_error); tol=0 requires bit-identical float32."""
    if ref["sequence_id"] != got["sequence_id"]:
        return False, float("nan")
    if np.float32(ref["fps"]) != np.float32(got["fps"]):
        return False, float("nan")
    for k in ("frame_id", "timestamp_ms", "detected"):
        if not np.array_equal(ref[k], got[k]):
            return False, float("nan")
    a = ref["values"].astype(np.float64)
    b = np.asarray(got["values"], dtype=np.float32).astype(np.float64)
    if a.shape != b.shape:
        return False, float("nan")
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    return err <= tol, err
