"""Exp B (revision R1): masked-face landmarks (0-10) vs body (11-32).

(a) jitter: |second difference| of 3D position in mm, median per landmark per clip
(b) rigidity: coefficient of variation of inter-landmark distances (face pairs vs body segments)
(c) payload of the 9 configurations with body landmarks only (LANDMARK_COUNT = 22)

    python results/revision_r1/exp_b_face.py --input data/skeleton_main --out results/revision_r1
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import canonical  # noqa: E402
import codecs_sk as C  # noqa: E402
import config  # noqa: E402

FACE = list(range(0, 11))
BODY = list(range(11, 33))
FACE_PAIRS = [(2, 5), (1, 4), (3, 6), (7, 8), (0, 9), (0, 10), (9, 10), (7, 0), (8, 0)]
BODY_PAIRS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28),
              (11, 12), (23, 24)]


@contextlib.contextmanager
def landmark_count(k):
    old = config.LANDMARK_COUNT
    config.LANDMARK_COUNT = k
    try:
        yield
    finally:
        config.LANDMARK_COUNT = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "skeleton_main")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    files = sorted(args.input.glob("*.npz"))
    jit_rows, rig_rows, pay_rows = [], [], []
    for ci, path in enumerate(files, 1):
        seq = canonical.load(path)
        sid, n = seq["sequence_id"], len(seq["frame_id"])
        det = seq["detected"]
        xyz = seq["values"][:, :, :3].astype(np.float64)
        tri = det[2:] & det[1:-1] & det[:-2]
        d2 = (xyz[2:] - 2 * xyz[1:-1] + xyz[:-2])[tri] * 1000.0
        mag = np.linalg.norm(d2, axis=2)
        for lm in range(33):
            jit_rows.append({"sequence_id": sid, "landmark": lm, "group": "face" if lm in FACE else "body",
                             "median_abs_d2_mm": float(np.median(mag[:, lm])),
                             "mean_abs_d2_mm": float(np.mean(mag[:, lm])), "triples": int(tri.sum())})
        print(f"clip {ci}/{len(files)}, step 1/3 jitter ({int(tri.sum())} triples)", flush=True)
        P = xyz[det]
        for grp, pairs in (("face", FACE_PAIRS), ("body", BODY_PAIRS)):
            for a, b in pairs:
                dist = np.linalg.norm(P[:, a] - P[:, b], axis=1) * 1000.0
                rig_rows.append({"sequence_id": sid, "group": grp, "pair": f"{a}-{b}",
                                 "mean_mm": float(dist.mean()), "std_mm": float(dist.std(ddof=1)),
                                 "cv_pct": float(100 * dist.std(ddof=1) / dist.mean())})
        print(f"clip {ci}/{len(files)}, step 2/3 rigidity", flush=True)
        body = dict(seq)
        body["values"] = np.ascontiguousarray(seq["values"][:, 11:, :])
        sizes_full, sizes_body = {}, {}
        k = 0
        for rep in config.REPRESENTATIONS:
            enc, dec = C.SERIALIZERS[rep]
            raw_full = enc(seq)
            with landmark_count(22):
                raw_body = enc(body)
            ok, err = canonical.compare(body, dec(raw_body), C.tolerance(rep))
            if not ok:
                raise AssertionError(f"body-only verification failed {sid} {rep} err={err}")
            for comp in config.COMPRESSIONS:
                k += 1
                bf, bb = len(C.compress(raw_full, comp)), len(C.compress(raw_body, comp))
                sizes_full[(rep, comp)], sizes_body[(rep, comp)] = bf, bb
                print(f"clip {ci}/{len(files)}, step 3/3 payload config {k}/9 {rep} {comp}", flush=True)
        jraw = sizes_full[("json", "none")]
        for (rep, comp), bb in sizes_body.items():
            bf = sizes_full[(rep, comp)]
            pay_rows.append({"sequence_id": sid, "frames": n, "representation": rep, "compression": comp,
                             "bytes_33": bf, "bytes_22_body": bb, "bytes_per_frame_22": bb / n,
                             "reduction_vs_json33_raw_pct": 100 * (1 - bb / jraw),
                             "reduction_vs_same_config_33_pct": 100 * (1 - bb / bf),
                             "reduction_33_vs_json33_raw_pct": 100 * (1 - bf / jraw)})
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    J, Rg, Py = pd.DataFrame(jit_rows), pd.DataFrame(rig_rows), pd.DataFrame(pay_rows)
    J.to_csv(out / "expB_jitter_per_clip_landmark.csv", index=False)
    Rg.to_csv(out / "expB_rigidity_per_clip_pair.csv", index=False)
    Py.to_csv(out / "expB_bodyonly_payload_per_clip.csv", index=False)

    def mmm(x):
        return pd.Series({"median": x.median(), "min": x.min(), "max": x.max()})

    summ = []
    # per clip: median over landmarks; then median/range across clips
    jc = J.groupby(["sequence_id", "group"]).median_abs_d2_mm.median().reset_index()
    for g, x in jc.groupby("group"):
        s = mmm(x.median_abs_d2_mm)
        summ.append({"section": "a_jitter_group", "item": g, "metric": "median|d2| mm (clip median of landmark medians)",
                     **s.to_dict()})
    ratio = jc.pivot(index="sequence_id", columns="group", values="median_abs_d2_mm")
    s = mmm(ratio["face"] / ratio["body"])
    summ.append({"section": "a_jitter_group", "item": "face/body ratio", "metric": "ratio per clip", **s.to_dict()})
    for lm, x in J.groupby("landmark"):
        s = mmm(x.median_abs_d2_mm)
        summ.append({"section": "a_jitter_landmark", "item": f"lm{lm}", "metric": "median|d2| mm", **s.to_dict()})
    rc = Rg.groupby(["sequence_id", "group"]).cv_pct.median().reset_index()
    for g, x in rc.groupby("group"):
        s = mmm(x.cv_pct)
        summ.append({"section": "b_rigidity_group", "item": g, "metric": "CV % (clip median over pairs)", **s.to_dict()})
    for (g, p), x in Rg.groupby(["group", "pair"], sort=False):
        s = mmm(x.cv_pct)
        summ.append({"section": "b_rigidity_pair", "item": f"{g} {p} (mean len {x.mean_mm.median():.1f} mm)",
                     "metric": "CV %", **s.to_dict()})
    for (rep, comp), x in Py.groupby(["representation", "compression"], sort=False):
        for m in ("bytes_22_body", "reduction_vs_json33_raw_pct", "reduction_vs_same_config_33_pct",
                  "reduction_33_vs_json33_raw_pct"):
            s = mmm(x[m])
            summ.append({"section": "c_bodyonly_payload", "item": f"{rep}+{comp}", "metric": m, **s.to_dict()})
    pd.DataFrame(summ).to_csv(out / "expB_summary.csv", index=False, float_format="%.5g")
    print("done ->", out / "expB_summary.csv")


if __name__ == "__main__":
    main()
