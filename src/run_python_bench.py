"""Server-side benchmark: payload sizes and encode/compress/decompress/decode times.

    python src/run_python_bench.py --input data/skeleton_main --tag main

Every configuration is verified first (byte-identical decompression; decoded values equal to the
canonical data, within step/2 for qd_protobuf) and the run stops on any mismatch. Task order is
shuffled per run and the garbage collector is disabled while timing.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

import canonical
import codecs_sk as C
import config


def environment_info():
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": None,
        "packages": {},
    }
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    for p in ("numpy", "protobuf", "brotli", "scipy", "pandas", "mediapipe", "opencv-python"):
        try:
            info["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            info["packages"][p] = None
    try:
        from google.protobuf.internal import api_implementation
        info["protobuf_backend"] = api_implementation.Type()
    except Exception:  # pragma: no cover
        info["protobuf_backend"] = None
    try:
        info["mem_total"] = next(l for l in Path("/proc/meminfo").read_text().splitlines()
                                 if l.startswith("MemTotal")).split(":")[1].strip()
    except Exception:
        info["mem_total"] = None
    info["config"] = {k: getattr(config, k) for k in (
        "CANONICAL_DECIMALS", "COORD_STEP", "VISIBILITY_STEP", "GZIP_LEVEL", "BROTLI_QUALITY",
        "WARMUP_RUNS", "MEASURED_RUNS")}
    return info


def timed(fn, *args):
    gc_was = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter_ns()
        out = fn(*args)
        t1 = time.perf_counter_ns()
    finally:
        if gc_was:
            gc.enable()
    return out, t1 - t0


def prepare(seq, payload_root: Path):
    """Encode, verify and save every configuration once."""
    sid = seq["sequence_id"]
    n = len(seq["frame_id"])
    serialized, compressed, sizes, verif = {}, {}, [], []
    json_raw = None
    for rep in config.REPRESENTATIONS:
        enc, dec = C.SERIALIZERS[rep]
        raw = enc(seq)
        serialized[rep] = raw
        if rep == "json":
            json_raw = len(raw)
        ok, err = canonical.compare(seq, dec(raw), C.tolerance(rep))
        verif.append({"sequence_id": sid, "representation": rep, "compression": "none",
                      "decode_ok": ok, "max_abs_error": err, "tolerance": C.tolerance(rep)})
        if not ok:
            raise AssertionError(f"Verification failed: {sid} {rep} (err={err})")
        for comp in config.COMPRESSIONS:
            data = C.compress(raw, comp)
            compressed[(rep, comp)] = data
            if C.decompress(data, comp) != raw:
                raise AssertionError(f"Decompression not identical: {sid} {rep} {comp}")
            if comp != "none":
                ok2, err2 = canonical.compare(seq, dec(C.decompress(data, comp)), C.tolerance(rep))
                verif.append({"sequence_id": sid, "representation": rep, "compression": comp,
                              "decode_ok": ok2, "max_abs_error": err2, "tolerance": C.tolerance(rep)})
                if not ok2:
                    raise AssertionError(f"Verification failed: {sid} {rep} {comp}")
            fname = f"{sid}{C.FILE_EXT[rep]}{C.COMP_EXT[comp]}"
            (payload_root / sid).mkdir(parents=True, exist_ok=True)
            (payload_root / sid / fname).write_bytes(data)
            sizes.append({
                "sequence_id": sid, "frames": n, "representation": rep, "compression": comp,
                "serialized_bytes": len(raw), "payload_bytes": len(data),
                "bytes_per_frame": round(len(data) / n, 3),
                "compression_ratio": round(len(raw) / len(data), 4),
                "reduction_vs_json_pct": None,
                "file": f"{sid}/{fname}",
            })
    for r in sizes:
        r["reduction_vs_json_pct"] = round(100 * (1 - r["payload_bytes"] / json_raw), 3)
    return serialized, compressed, sizes, verif


def bench_sequence(seq, serialized, compressed, warmup, runs, rng, label=""):
    sid = seq["sequence_id"]
    tasks = []
    for rep in config.REPRESENTATIONS:
        enc, dec = C.SERIALIZERS[rep]
        tasks.append((rep, "none", "serialize", enc, (seq,)))
        tasks.append((rep, "none", "deserialize", dec, (serialized[rep],)))
        for comp in config.COMPRESSIONS:
            if comp == "none":
                continue
            raw = serialized[rep]
            tasks.append((rep, comp, "compress", C.compress, (raw, comp)))
            tasks.append((rep, comp, "decompress", C.decompress, (compressed[(rep, comp)], comp)))
    rows = []
    for rnd in range(warmup + runs):
        order = list(range(len(tasks)))
        rng.shuffle(order)
        for i in order:
            rep, comp, op, fn, args = tasks[i]
            _, ns = timed(fn, *args)
            if rnd >= warmup:
                rows.append({"sequence_id": sid, "representation": rep, "compression": comp,
                             "operation": op, "run": rnd - warmup, "ns": ns})
        # progress output, outside the timed window
        print(f"  round {rnd + 1}/{warmup + runs} (incl. {warmup} warm-up), {label}, 9 configs done",
              flush=True)
    return rows


def write_csv(path: Path, rows, mode="w"):
    if not rows:
        return
    exists = path.exists() and mode == "a"
    with path.open(mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=config.SKELETON_DIR)
    ap.add_argument("--tag", default="main", help="results subfolder, e.g. main or smoke")
    ap.add_argument("--runs", type=int, default=config.MEASURED_RUNS)
    ap.add_argument("--warmup", type=int, default=config.WARMUP_RUNS)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    files = sorted(args.input.glob("*.npz"))
    if not files:
        sys.exit(f"No .npz files in {args.input}. Run extract_pose.py first.")
    out = config.RESULTS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    payload_root = config.PAYLOAD_DIR / args.tag
    for f in ("sizes.csv", "python_timings_raw.csv", "verification.csv"):
        (out / f).unlink(missing_ok=True)
    (out / "environment.json").write_text(json.dumps(environment_info(), indent=2))

    rng = random.Random(args.seed)
    manifest = []
    for si, path in enumerate(files, 1):
        seq = canonical.load(path)
        print(f"[bench] sequence {si}/{len(files)} {seq['sequence_id']}  frames={len(seq['frame_id'])}", flush=True)
        serialized, compressed, sizes, verif = prepare(seq, payload_root)
        write_csv(out / "sizes.csv", sizes, "a")
        write_csv(out / "verification.csv", verif, "a")
        manifest.append({"sequence_id": seq["sequence_id"], "frames": len(seq["frame_id"]),
                         "files": [{k: r[k] for k in ("representation", "compression", "file",
                                                      "payload_bytes", "serialized_bytes")} for r in sizes]})
        t0 = time.perf_counter()
        rows = bench_sequence(seq, serialized, compressed, args.warmup, args.runs, rng,
                              label=f"sequence {si}/{len(files)}")
        write_csv(out / "python_timings_raw.csv", rows, "a")
        print(f"  verification OK, {len(rows)} pengukuran, {time.perf_counter() - t0:.1f}s", flush=True)
    (payload_root / "manifest.json").write_text(json.dumps(
        {"tag": args.tag, "landmark_count": config.LANDMARK_COUNT,
         "attribute_count": config.ATTRIBUTE_COUNT,
         "qd_tolerance": C.qd_tolerance(), "sequences": manifest}, indent=2))
    print(f"Done. Results in {out}  | payloads in {payload_root}")


if __name__ == "__main__":
    main()
