"""Synthetic sequences for smoke tests only (not research data).

    python src/make_synthetic.py --out data/skeleton_synthetic --durations 10 30 60
"""
import argparse
from pathlib import Path

import numpy as np

import canonical
import config


def synth(seq_id, seconds, fps=30.0, seed=0, missing_rate=0.02):
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fps))
    t = np.arange(n) / fps
    base = rng.normal(0, 0.3, (config.LANDMARK_COUNT, 3))
    freq = rng.uniform(0.2, 1.5, (config.LANDMARK_COUNT, 3))
    amp = rng.uniform(0.02, 0.25, (config.LANDMARK_COUNT, 3))
    phase = rng.uniform(0, 2 * np.pi, (config.LANDMARK_COUNT, 3))
    xyz = base + amp * np.sin(2 * np.pi * freq * t[:, None, None] + phase)
    xyz += rng.normal(0, 0.003, xyz.shape)
    vis = np.clip(rng.normal(0.93, 0.06, (n, config.LANDMARK_COUNT, 1)), 0, 1)
    values = np.concatenate([xyz, vis], axis=2)
    detected = rng.random(n) > missing_rate
    values[~detected] = 0.0
    ts = np.round(np.arange(n) * 1000.0 / fps).astype(np.int64)
    return canonical.make_canonical(seq_id, fps, np.arange(n), ts, detected, values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=config.DATA / "skeleton_synthetic")
    ap.add_argument("--durations", type=float, nargs="+", default=[10, 30, 60])
    args = ap.parse_args()
    for i, d in enumerate(args.durations):
        sid = f"SYN{i + 1:02d}_{int(d)}s"
        canonical.save(synth(sid, d, seed=i), args.out / f"{sid}.npz")
        print("dibuat", args.out / f"{sid}.npz")


if __name__ == "__main__":
    main()
