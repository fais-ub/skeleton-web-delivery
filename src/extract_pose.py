"""3D pose extraction from dance videos (MediaPipe Pose Landmarker, VIDEO mode).

    python src/extract_pose.py data/videos/*.mp4 [--rotate 90] [--overlay]

Timestamps are round(frame_index * 1000 / fps). Frames without a detection are kept with
detected=False and zeros (no interpolation). World landmarks are monocular estimates.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import canonical
import config


def ensure_model(variant: str) -> Path:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODEL_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        url = config.POSE_MODEL_URL.format(v=variant)
        print(f"Downloading model {url}")
        urllib.request.urlretrieve(url, path)
    return path


def make_landmarker(model_path: Path):
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=config.MIN_POSE_DETECTION_CONFIDENCE,
        min_pose_presence_confidence=config.MIN_POSE_PRESENCE_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(opts)


CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def draw_overlay(frame_bgr, norm_landmarks):
    h, w = frame_bgr.shape[:2]
    pts = [(int(l.x * w), int(l.y * h)) for l in norm_landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame_bgr, p, 3, (0, 0, 255), -1)
    return frame_bgr


def longest_gap(detected: np.ndarray) -> int:
    best = cur = 0
    for d in detected:
        cur = 0 if d else cur + 1
        best = max(best, cur)
    return best


ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def extract(video_path: Path, model_path: Path, overlay: bool, rotate: int = 0):
    seq_id = video_path.stem
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError(f"Cannot read FPS for {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # some clips were recorded rotated without rotation metadata
    if rotate in (90, 270):
        width, height = height, width

    writer = None
    if overlay:
        qc_dir = config.RESULTS_DIR / "qc"
        qc_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(qc_dir / f"{seq_id}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    frame_ids, stamps, detected, values = [], [], [], []
    t0 = time.perf_counter()
    with make_landmarker(model_path) as lm:
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if ROTATIONS[rotate] is not None:
                bgr = cv2.rotate(bgr, ROTATIONS[rotate])
            ts = int(round(idx * 1000.0 / fps))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            row = np.zeros((config.LANDMARK_COUNT, config.ATTRIBUTE_COUNT), dtype=np.float64)
            found = bool(res.pose_world_landmarks)
            if found:
                for j, l in enumerate(res.pose_world_landmarks[0]):
                    row[j] = (l.x, l.y, l.z, l.visibility if l.visibility is not None else 0.0)
            if writer is not None:
                if res.pose_landmarks:
                    draw_overlay(bgr, res.pose_landmarks[0])
                writer.write(bgr)
            frame_ids.append(idx)
            stamps.append(ts)
            detected.append(found)
            values.append(row)
            idx += 1
            if total_frames and idx % 500 == 0:
                print(f"  frame {idx}/{total_frames}", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t0
    if not frame_ids:
        raise RuntimeError(f"No frames read from {video_path}")

    seq = canonical.make_canonical(seq_id, fps, frame_ids, stamps, detected, np.stack(values))
    canonical.save(seq, config.SKELETON_DIR / f"{seq_id}.npz")

    det = seq["detected"]
    vis = seq["values"][det][:, :, 3] if det.any() else np.zeros((0, 33))
    qc = {
        "sequence_id": seq_id,
        "frames": int(len(det)),
        "fps": round(float(fps), 3),
        "duration_s": round(len(det) / fps, 3),
        "resolution": f"{width}x{height}",
        "rotation_deg": rotate,
        "detection_rate": round(float(det.mean()), 4),
        "longest_missing_run_frames": longest_gap(det),
        "mean_visibility": round(float(vis.mean()), 4) if vis.size else None,
        # on masked dancers landmarks 0-10 are estimated from the mask
        "mean_visibility_face": round(float(vis[:, config.FACE_LANDMARKS].mean()), 4) if vis.size else None,
        "mean_visibility_body": round(float(vis[:, config.BODY_LANDMARKS].mean()), 4) if vis.size else None,
        "share_landmarks_visibility_lt_0.5": round(float((vis < 0.5).mean()), 4) if vis.size else None,
        "extraction_seconds": round(elapsed, 1),
        "pose_model": model_path.stem,
        "mediapipe_version": mp.__version__,
    }
    qc_dir = config.RESULTS_DIR / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    (qc_dir / f"{seq_id}_qc.json").write_text(json.dumps(qc, indent=2))
    return qc


def append_dataset_row(qc: dict):
    path = config.RESULTS_DIR / "dataset_characteristics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r["sequence_id"] != qc["sequence_id"]]
    rows.append({k: qc[k] for k in ("sequence_id", "duration_s", "resolution", "fps", "frames",
                                      "detection_rate", "longest_missing_run_frames", "mean_visibility",
                                      "mean_visibility_body", "mean_visibility_face")})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["sequence_id"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--overlay", action="store_true", help="save an overlay video for visual QC")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate frames clockwise before extraction")
    ap.add_argument("--model", default=config.POSE_MODEL, choices=["lite", "full", "heavy"])
    args = ap.parse_args()
    model = ensure_model(args.model)
    for i, v in enumerate(args.videos, 1):
        print(f"[extract {i}/{len(args.videos)}] {v.name} ...", flush=True)
        qc = extract(v, model, args.overlay, args.rotate)
        append_dataset_row(qc)
        print(f"  frames={qc['frames']} deteksi={qc['detection_rate']:.1%} "
              f"celah_terpanjang={qc['longest_missing_run_frames']} waktu={qc['extraction_seconds']}s")


if __name__ == "__main__":
    main()
