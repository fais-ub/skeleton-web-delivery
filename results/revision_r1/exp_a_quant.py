"""Exp A (revision R1): quantization step sweep and Q/D ablation, payload and fidelity only.

Uses the encoders in src/ as they are. d_only = qd_encode with steps of 1e-6 (lossless on the
6-decimal canonical grid); q_only = the QD message with deltas holding Q itself.

    python results/revision_r1/exp_a_quant.py --input data/skeleton_main --out results/revision_r1
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import canonical  # noqa: E402
import codecs_sk as C  # noqa: E402
import config  # noqa: E402
from pb_schema import QuantizedSequence  # noqa: E402

PAPER_VIS_STEP = config.VISIBILITY_STEP
COORD_STEPS_MM = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]


@contextlib.contextmanager
def steps(coord, vis):
    old = (config.COORD_STEP, config.VISIBILITY_STEP)
    config.COORD_STEP, config.VISIBILITY_STEP = coord, vis
    try:
        yield
    finally:
        config.COORD_STEP, config.VISIBILITY_STEP = old


def qonly_encode(seq) -> bytes:
    """Fixed-point Q = rint(v/step) without temporal delta, in the QD message."""
    n = len(seq["frame_id"])
    q = np.rint(seq["values"].astype(np.float64) / C._steps()).astype(np.int64).reshape(n, -1)
    if q.size and (q.min() < -(2**31) or q.max() >= 2**31):
        raise OverflowError("Q out of sint32 range")
    msg = QuantizedSequence(
        sequence_id=seq["sequence_id"], fps=seq["fps"],
        landmark_count=config.LANDMARK_COUNT, attribute_count=config.ATTRIBUTE_COUNT,
        coord_step=config.COORD_STEP, visibility_step=config.VISIBILITY_STEP,
    )
    msg.frame_id.extend(seq["frame_id"].tolist())
    msg.timestamp_ms.extend(seq["timestamp_ms"].tolist())
    msg.detected.extend(seq["detected"].tolist())
    msg.deltas.extend(q.ravel().tolist())
    return msg.SerializeToString()


def qonly_decode(data: bytes):
    msg = QuantizedSequence.FromString(data)
    n, lc, ac = len(msg.frame_id), msg.landmark_count, msg.attribute_count
    q = np.array(msg.deltas, dtype=np.int64).reshape(n, lc, ac)
    st = np.full(ac, msg.coord_step)
    st[config.ATTRIBUTES.index("visibility")] = msg.visibility_step
    return {"sequence_id": msg.sequence_id, "fps": msg.fps,
            "frame_id": np.array(msg.frame_id, dtype=np.uint32),
            "timestamp_ms": np.array(msg.timestamp_ms, dtype=np.uint32),
            "detected": np.array(msg.detected, dtype=bool),
            "values": (q * st).astype(np.float32)}


def int_stream(data: bytes) -> np.ndarray:
    return np.array(QuantizedSequence.FromString(data).deltas, dtype=np.int64)


def varint_bytes(v: np.ndarray) -> int:
    zz = ((v << 1) ^ (v >> 63)).astype(np.uint64)
    nb = np.ones(zz.shape, dtype=np.int64)
    for k in range(1, 10):
        nb += zz >= np.uint64(1 << (7 * k))
    return int(nb.sum())


def fidelity(ref, got):
    """Coordinate error in mm over detected frames; velocity error over consecutive detected pairs."""
    det = ref["detected"]
    a = ref["values"][:, :, :3].astype(np.float64)
    b = np.asarray(got["values"], dtype=np.float32)[:, :, :3].astype(np.float64)
    e = (b - a)[det] * 1000.0
    vis_err = float(np.max(np.abs(np.asarray(got["values"], np.float32)[:, :, 3].astype(np.float64)
                                  - ref["values"][:, :, 3].astype(np.float64))))
    pair = det[1:] & det[:-1]
    fps = float(ref["fps"])
    va = np.diff(a, axis=0)[pair] * fps
    vb = np.diff(b, axis=0)[pair] * fps
    ev = (vb - va) * 1000.0
    return {
        "max_abs_err_mm": float(np.max(np.abs(e))) if e.size else 0.0,
        "rmse_mm": float(np.sqrt(np.mean(e ** 2))) if e.size else 0.0,
        "vel_rmse_mm_s": float(np.sqrt(np.mean(ev ** 2))) if ev.size else 0.0,
        "vis_max_abs_err": vis_err,
    }


def build_rows():
    rows = [("json", None, None, "json"), ("protobuf", None, None, "protobuf_f32"),
            ("d_only", 1e-6, 1e-6, "d_only_lossless_1e-6")]
    for s in COORD_STEPS_MM:
        rows.append(("q_only", s * 1e-3, PAPER_VIS_STEP, f"q_only_{s}mm"))
    for s in COORD_STEPS_MM:
        rows.append(("qd", s * 1e-3, PAPER_VIS_STEP, f"qd_{s}mm"))
    rows.append(("qd", 1e-3, 1e-2, "qd_1.0mm_vis0.01"))
    return rows


def encode(kind, cs, vs, seq):
    if kind == "json":
        return C.json_encode(seq), C.json_decode, 0.0
    if kind == "protobuf":
        return C.pb_encode(seq), C.pb_decode, 0.0
    with steps(cs, vs):
        if kind == "q_only":
            return qonly_encode(seq), qonly_decode, max(cs, vs) / 2 + 1e-6
        return C.qd_encode(seq), C.qd_decode, (0.0 if kind == "d_only" else max(cs, vs) / 2 + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "skeleton_main")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    files = sorted(args.input.glob("*.npz"))
    reps = build_rows()
    out_rows = []
    for ci, path in enumerate(files, 1):
        seq = canonical.load(path)
        n = len(seq["frame_id"])
        nvals = n * config.LANDMARK_COUNT * config.ATTRIBUTE_COUNT
        json_sizes = {}
        for ri, (kind, cs, vs, label) in enumerate(reps, 1):
            raw, dec, tol = encode(kind, cs, vs, seq)
            got = dec(raw)
            ok, err = canonical.compare(seq, got, tol)
            if not ok:
                raise AssertionError(f"verification failed {seq['sequence_id']} {label} err={err} tol={tol}")
            fid = fidelity(seq, got)
            bpv = (varint_bytes(int_stream(raw)) / nvals) if kind in ("q_only", "qd", "d_only") else None
            for comp in config.COMPRESSIONS:
                data = C.compress(raw, comp)
                assert C.decompress(data, comp) == raw
                if kind == "json":
                    json_sizes[comp] = len(data)
                out_rows.append({
                    "sequence_id": seq["sequence_id"], "frames": n, "row": label,
                    "representation": kind,
                    "coord_step_mm": None if cs is None else round(cs * 1e3, 6),
                    "vis_step": vs, "compression": comp,
                    "serialized_bytes": len(raw), "payload_bytes": len(data),
                    "bytes_per_frame": len(data) / n,
                    "reduction_vs_json_raw_pct": 100 * (1 - len(data) / json_sizes["none"]),
                    "reduction_vs_json_same_comp_pct": 100 * (1 - len(data) / json_sizes[comp]),
                    "compression_ratio": len(raw) / len(data),
                    "varint_bytes_per_value": bpv,
                    "verified_max_abs_err_m": err, **fid,
                })
                print(f"clip {ci}/{len(files)}, config {(ri - 1) * 3 + config.COMPRESSIONS.index(comp) + 1}"
                      f"/{len(reps) * 3}  {label} {comp} {len(data)} B", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    per = args.out / "expA_per_clip.csv"
    with per.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    import pandas as pd
    d = pd.read_csv(per)
    metrics = ["payload_bytes", "bytes_per_frame", "reduction_vs_json_raw_pct",
               "reduction_vs_json_same_comp_pct", "compression_ratio", "varint_bytes_per_value",
               "max_abs_err_mm", "rmse_mm", "vel_rmse_mm_s", "vis_max_abs_err"]
    order = {lab: i for i, (_, _, _, lab) in enumerate(reps)}
    g = d.groupby(["row", "compression"], sort=False)
    summ = []
    for (row, comp), x in g:
        r = {"row": row, "compression": comp}
        for m in metrics:
            if x[m].isna().all():
                r[f"{m}_median"] = r[f"{m}_min"] = r[f"{m}_max"] = None
            else:
                r[f"{m}_median"], r[f"{m}_min"], r[f"{m}_max"] = x[m].median(), x[m].min(), x[m].max()
        summ.append(r)
    s = pd.DataFrame(summ)
    s["_o"] = s["row"].map(order) * 3 + s["compression"].map({"none": 0, "gzip": 1, "brotli": 2})
    s.sort_values("_o").drop(columns="_o").to_csv(args.out / "expA_summary.csv", index=False, float_format="%.6g")
    print("done ->", per, args.out / "expA_summary.csv")


if __name__ == "__main__":
    main()
