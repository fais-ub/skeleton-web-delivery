"""Encoders and decoders for 3 representations x 3 compression modes.

json and protobuf (packed float32) are lossless; qd_protobuf stores fixed-point values as
inter-frame deltas in zigzag sint32 varints (error <= step/2). Every decoder returns the
canonical float32[N, 33, 4] array, so all configurations are timed to the same point.
"""
from __future__ import annotations

import gzip
import json

import numpy as np

import config
from pb_schema import QuantizedSequence, Sequence

try:
    import brotli
except ImportError as e:  # pragma: no cover
    raise ImportError("Package 'brotli' is not installed: pip install brotli") from e


def json_encode(seq) -> bytes:
    n = len(seq["frame_id"])
    flat = np.round(seq["values"].reshape(n, -1).astype(np.float64), config.CANONICAL_DECIMALS).tolist()
    fid = seq["frame_id"].tolist()
    ts = seq["timestamp_ms"].tolist()
    det = seq["detected"].tolist()
    obj = {
        "sequence_id": seq["sequence_id"],
        "fps": seq["fps"],
        "landmark_count": config.LANDMARK_COUNT,
        "attribute_count": config.ATTRIBUTE_COUNT,
        "frames": [
            {"frame_id": fid[i], "timestamp_ms": ts[i], "detected": det[i], "landmarks": flat[i]}
            for i in range(n)
        ],
    }
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def json_decode(data: bytes):
    obj = json.loads(data)
    frames = obj["frames"]
    lc, ac = obj["landmark_count"], obj["attribute_count"]
    return {
        "sequence_id": obj["sequence_id"],
        "fps": obj["fps"],
        "frame_id": np.fromiter((f["frame_id"] for f in frames), np.uint32, len(frames)),
        "timestamp_ms": np.fromiter((f["timestamp_ms"] for f in frames), np.uint32, len(frames)),
        "detected": np.fromiter((f["detected"] for f in frames), bool, len(frames)),
        "values": np.array([f["landmarks"] for f in frames], dtype=np.float32).reshape(len(frames), lc, ac),
    }


def pb_encode(seq) -> bytes:
    n = len(seq["frame_id"])
    msg = Sequence(
        sequence_id=seq["sequence_id"], fps=seq["fps"],
        landmark_count=config.LANDMARK_COUNT, attribute_count=config.ATTRIBUTE_COUNT,
    )
    flat = seq["values"].reshape(n, -1).tolist()  # float32 -> Python float is exact
    fid, ts, det = seq["frame_id"].tolist(), seq["timestamp_ms"].tolist(), seq["detected"].tolist()
    for i in range(n):
        f = msg.frames.add()
        f.frame_id = fid[i]
        f.timestamp_ms = ts[i]
        f.detected = det[i]
        f.landmarks.extend(flat[i])
    return msg.SerializeToString()


def pb_decode(data: bytes):
    msg = Sequence.FromString(data)
    n, lc, ac = len(msg.frames), msg.landmark_count, msg.attribute_count
    return {
        "sequence_id": msg.sequence_id,
        "fps": msg.fps,
        "frame_id": np.fromiter((f.frame_id for f in msg.frames), np.uint32, n),
        "timestamp_ms": np.fromiter((f.timestamp_ms for f in msg.frames), np.uint32, n),
        "detected": np.fromiter((f.detected for f in msg.frames), bool, n),
        "values": np.array([f.landmarks for f in msg.frames], dtype=np.float32).reshape(n, lc, ac),
    }


def _steps():
    s = np.full(config.ATTRIBUTE_COUNT, config.COORD_STEP, dtype=np.float64)
    s[config.ATTRIBUTES.index("visibility")] = config.VISIBILITY_STEP
    return s


def qd_tolerance() -> float:
    """step/2 plus a float32 rounding margin."""
    return float(_steps().max()) / 2 + 1e-6


def qd_encode(seq) -> bytes:
    n = len(seq["frame_id"])
    q = np.rint(seq["values"].astype(np.float64) / _steps()).astype(np.int64).reshape(n, -1)
    d = q.copy()
    d[1:] -= q[:-1]
    if d.size and (d.min() < -(2**31) or d.max() >= 2**31):
        raise OverflowError("delta exceeds sint32 range; increase step")
    msg = QuantizedSequence(
        sequence_id=seq["sequence_id"], fps=seq["fps"],
        landmark_count=config.LANDMARK_COUNT, attribute_count=config.ATTRIBUTE_COUNT,
        coord_step=config.COORD_STEP, visibility_step=config.VISIBILITY_STEP,
    )
    msg.frame_id.extend(seq["frame_id"].tolist())
    msg.timestamp_ms.extend(seq["timestamp_ms"].tolist())
    msg.detected.extend(seq["detected"].tolist())
    msg.deltas.extend(d.ravel().tolist())
    return msg.SerializeToString()


def qd_decode(data: bytes):
    msg = QuantizedSequence.FromString(data)
    n, lc, ac = len(msg.frame_id), msg.landmark_count, msg.attribute_count
    d = np.array(msg.deltas, dtype=np.int64).reshape(n, lc * ac)
    q = np.cumsum(d, axis=0).reshape(n, lc, ac)
    steps = np.full(ac, msg.coord_step)
    steps[config.ATTRIBUTES.index("visibility")] = msg.visibility_step
    return {
        "sequence_id": msg.sequence_id,
        "fps": msg.fps,
        "frame_id": np.array(msg.frame_id, dtype=np.uint32),
        "timestamp_ms": np.array(msg.timestamp_ms, dtype=np.uint32),
        "detected": np.array(msg.detected, dtype=bool),
        "values": (q * steps).astype(np.float32),
    }


def compress(data: bytes, method: str) -> bytes:
    if method == "none":
        return data
    if method == "gzip":
        return gzip.compress(data, compresslevel=config.GZIP_LEVEL, mtime=config.GZIP_MTIME)
    if method == "brotli":
        return brotli.compress(data, quality=config.BROTLI_QUALITY)
    raise ValueError(method)


def decompress(data: bytes, method: str) -> bytes:
    if method == "none":
        return data
    if method == "gzip":
        return gzip.decompress(data)
    if method == "brotli":
        return brotli.decompress(data)
    raise ValueError(method)


SERIALIZERS = {
    "json": (json_encode, json_decode),
    "protobuf": (pb_encode, pb_decode),
    "qd_protobuf": (qd_encode, qd_decode),
}

FILE_EXT = {"json": ".json", "protobuf": ".pb", "qd_protobuf": ".qd.pb"}
COMP_EXT = {"none": "", "gzip": ".gz", "brotli": ".br"}


def tolerance(representation: str) -> float:
    return qd_tolerance() if representation == "qd_protobuf" else 0.0
