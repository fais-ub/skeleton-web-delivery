"""Experiment parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VIDEO_DIR = DATA / "videos"
SKELETON_DIR = DATA / "skeleton"
PAYLOAD_DIR = DATA / "payloads"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

POSE_MODEL = "heavy"  # extraction time is not benchmarked
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)
MIN_POSE_DETECTION_CONFIDENCE = 0.5
MIN_POSE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

LANDMARK_COUNT = 33
ATTRIBUTES = ("x", "y", "z", "visibility")
ATTRIBUTE_COUNT = len(ATTRIBUTES)
# BlazePose topology: 0-10 face, 11-32 body
FACE_LANDMARKS = list(range(0, 11))
BODY_LANDMARKS = list(range(11, 33))

# Values are rounded to 6 decimals and stored as float32, so JSON text and
# Protobuf float32 carry identical information.
CANONICAL_DECIMALS = 6

COORD_STEP = 1e-4  # metres (0.1 mm); max error 0.05 mm
VISIBILITY_STEP = 1e-4

# static assets compressed once on the server, so maximum levels
GZIP_LEVEL = 9
BROTLI_QUALITY = 11
GZIP_MTIME = 0  # deterministic gzip header

WARMUP_RUNS = 3
MEASURED_RUNS = 30

# Analytic transfer-time estimate (not measured): RTT + bytes * 8 / bandwidth
NETWORK_PROFILES = {
    "constrained_1Mbps": {"mbps": 1.0, "rtt_ms": 300},
    "mobile_5Mbps": {"mbps": 5.0, "rtt_ms": 100},
    "broadband_20Mbps": {"mbps": 20.0, "rtt_ms": 40},
    "fast_100Mbps": {"mbps": 100.0, "rtt_ms": 20},
}

REPRESENTATIONS = ("json", "protobuf", "qd_protobuf")
COMPRESSIONS = ("none", "gzip", "brotli")
