"""Centralised pipeline configuration."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ── Input ──────────────────────────────────────────────
SOURCE = 0                         # Local Webcam (Device Index 0) or video path / stream URL
HEAD_MODEL = str(ROOT_DIR / "models" / "head_yolov8_openvino_model")

# ── Detection Sensitivity ──────────────────────────────
# Universal baseline confidence floor. Scale-Adaptive Confidence Gating in
# src/features.py dynamically raises this for close-up webcam heads (up to 0.50)
# while maintaining high recall (0.02) for distant crowd heads.
CONF = 0.02

IOU = 0.60                         # Prevents aggressive NMS suppression
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


IMGSZ = _env_int("CROWDSHIELD_IMGSZ", 1280)  # default 1280; env override for small hosts (e.g. 640)
MAX_DET = 1500

# ── Timing & Logging ───────────────────────────────────
LOG_INTERVAL = 0.25                # 4 Hz sampling


LOG_CSV = str(ROOT_DIR / "data" / "outputs" / "log.csv")
CSV_FLUSH_SEC = 2.0
def _env_pos_float(name: str):
    try:
        v = float(os.environ.get(name, ""))
    except ValueError:
        return None
    return v if v > 0 else None


# CROWDSHIELD_MAX_RUNTIME_SEC clamps both the default and (in config_schema) the allowed maximum.
MAX_RUNTIME_CAP = _env_pos_float("CROWDSHIELD_MAX_RUNTIME_SEC")
MAX_RUNTIME_SEC = min(86400.0, MAX_RUNTIME_CAP or 86400.0)          # Session auto-stop in seconds; matches the web schema default (24 h)

# ── Audit Video ────────────────────────────────────────
OUTPUT_VIDEO = str(ROOT_DIR / "data" / "outputs" / "output_dynamics.mp4")
VIDEO_CODEC_PREFERRED = "mp4v"     # Native, universal OpenCV mp4 codec
VIDEO_CODEC_FALLBACK = "mp4v"

# ── Live Stream Output Behaviour ───────────────────────
SAVE_LIVE_VIDEO = True
LIVE_VIDEO_FALLBACK_FPS = 25.0

# ── Perspective & Scales ───────────────────────────────
GRID_ROWS = 4
MIN_HEAD_HEIGHT = 2.0              # Lower floor for tiny/distant heads
ENABLE_ADAPTIVE_CONF = True        # scale-adaptive confidence floor (src/features.py)
ROLLING_WINDOW = 20

ROLLING_KEYS = [
    "count", "density_score", "peak_density", "danger_area_pct",
    "crowd_entropy", "max_pressure", "mean_momentum",
    "turbulence_index", "flow_coherence",
]

# ── Fast Kinematic Centroid Tracking ───────────────────
TRACK_MAX_DISPLACEMENT_SCALE = 4.0 # Generous search radius for running/fast crowd movement


# ── KDE / Dynamics ─────────────────────────────────────
KDE_SCALE_DOWN = 4
KDE_GAMMA = 0.8                    # Slightly broader Gaussian splat for tiny head signatures
DANGER_THRESH = 3.0
PRESSURE_NORM = 15.0

# ── Risk Classifier Thresholds ─────────────────────────
# Calibrated for high-completeness detection (~100-180 heads in dense view):
#   max_pressure p50 ~250k, p90 ~390k  -> P_CRIT = 450000 (saturates only during true violent surges)
#   peak_density p50 ~10,   p90 ~13    -> DENS_CRIT = 18.0 (crush threshold)
#   turbulence   p50 ~7k,   p90 ~23k   -> TURB_CRIT = 25000.0
#   sigmoid_k = 6.0 (smooth, non-saturating logistic gradient)
RISK_WINDOW_SEC  = 5.0
RISK_COUNT_FLOOR = 35
RISK_P_CRIT      = 450000.0
RISK_DENS_CRIT   = 18.0
RISK_TURB_CRIT   = 25000.0
RISK_SIGMOID_K   = 6.0
RISK_SIGMOID_MID = 0.45
RISK_WEIGHT_DENSITY = 0.35         # weight of the density term; pressure term gets 1 - this

# ── Alert stages (cut-offs on the 0..1 risk score; must satisfy WATCH < WARNING < CRITICAL) ──
ALERT_WATCH      = 0.30
ALERT_WARNING    = 0.55
ALERT_CRITICAL   = 0.80
ALERT_MIN_DWELL_SEC = 0.0          # 0 = off; an escalation is reported only after it has held this long
ALERT_COOLDOWN_SEC  = 0.0          # 0 = off; a de-escalation is reported only after it has held this long

# ── Runtime ────────────────────────────────────────────
HEADLESS = False
WEB_PORT = 8000
DISPLAY_SCALE = 100                # VIEW% trackbar (100 = native resolution)
