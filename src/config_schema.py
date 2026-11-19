"""CrowdShield Parameter Schema, Dynamic Validation, and Presets."""
import math
from typing import Any, Dict, Optional, Tuple

try:
    import src.config as C
except ImportError:
    import config as C

# Inference size default honours CROWDSHIELD_IMGSZ (see src/config.py) when it is an allowed value.
_IMGSZ_ALLOWED = [640, 768, 960, 1280, 1536, 1920]
_IMGSZ_DEFAULT = C.IMGSZ if C.IMGSZ in _IMGSZ_ALLOWED else 1280

# Hosted deployments cap session length with CROWDSHIELD_MAX_RUNTIME_SEC (default and maximum).
_RT_CAP = getattr(C, "MAX_RUNTIME_CAP", None)
_RT_MAX = min(864000.0, _RT_CAP) if _RT_CAP else 864000.0
_RT_MIN = min(30.0, _RT_MAX)

# Stage cut-offs must satisfy ALERT_WATCH < ALERT_WARNING < ALERT_CRITICAL.
ALERT_KEYS = ("ALERT_WATCH", "ALERT_WARNING", "ALERT_CRITICAL")

PARAM_SCHEMA = {
    # ── Detection ──
    "CONF": {
        "type": "float",
        "min": 0.001,
        "max": 1.0,
        "default": 0.02,
        "group": "Detection",
        "desc": "Baseline detection confidence floor (0.001 - 1.000)",
    },
    "IOU": {
        "type": "float",
        "min": 0.01,
        "max": 1.0,
        "default": 0.60,
        "group": "Detection",
        "desc": "NMS Intersection-over-Union threshold",
    },
    "IMGSZ": {
        "type": "int",
        "allowed": _IMGSZ_ALLOWED,
        "default": _IMGSZ_DEFAULT,
        "group": "Detection",
        "desc": "YOLO inference resolution",
    },
    "MAX_DET": {
        "type": "int",
        "min": 10,
        "max": 3000,
        "default": 1500,
        "group": "Detection",
        "desc": "Maximum allowed head detections per frame",
    },
    "MIN_HEAD_HEIGHT": {
        "type": "float",
        "min": 1.0,
        "max": 50.0,
        "default": 2.0,
        "group": "Detection",
        "desc": "Minimum head box pixel height",
    },
    "ENABLE_ADAPTIVE_CONF": {
        "type": "bool",
        "default": True,
        "group": "Detection",
        "desc": "Scale-adaptive confidence floor for close-up vs distant heads",
    },
    # ── Tracking ──
    "TRACK_MAX_DISPLACEMENT_SCALE": {
        "type": "float",
        "min": 0.5,
        "max": 10.0,
        "default": 4.0,
        "group": "Tracking",
        "desc": "Centroid search radius multiplier relative to head scale (applies live)",
    },
    # ── Density & Physics ──
    "KDE_GAMMA": {
        "type": "float",
        "min": 0.1,
        "max": 3.0,
        "default": 0.8,
        "group": "Density & Physics",
        "desc": "Gaussian kernel standard deviation factor",
    },
    "KDE_SCALE_DOWN": {
        "type": "int",
        "allowed": [1, 2, 4, 8],
        "default": 4,
        "group": "Density & Physics",
        "desc": "Downscaling factor for continuous grid splatting (applies on next session)",
    },
    "DANGER_THRESH": {
        "type": "float",
        "min": 0.5,
        "max": 10.0,
        "default": 3.0,
        "group": "Density & Physics",
        "desc": "Density threshold considered hazardous",
    },
    # ── Stampede Risk Classifier ──
    "RISK_COUNT_FLOOR": {
        "type": "int",
        "min": 0,
        "max": 500,
        "default": 35,
        "group": "Risk Model",
        "desc": "Minimum heads required to trigger Watch/Warning gates",
    },
    "RISK_P_CRIT": {
        "type": "float",
        "min": 10000.0,
        "max": 2000000.0,
        "default": 450000.0,
        "group": "Risk Model",
        "desc": "Helbing pressure saturation ceiling",
    },
    "RISK_DENS_CRIT": {
        "type": "float",
        "min": 1.0,
        "max": 50.0,
        "default": 18.0,
        "group": "Risk Model",
        "desc": "Continuous density crush limit",
    },
    "RISK_TURB_CRIT": {
        "type": "float",
        "min": 1000.0,
        "max": 100000.0,
        "default": 25000.0,
        "group": "Risk Model",
        "desc": "Momentum turbulence saturation factor",
    },
    "RISK_SIGMOID_K": {
        "type": "float",
        "min": 1.0,
        "max": 20.0,
        "default": 6.0,
        "group": "Risk Model",
        "desc": "Logistic curve transition steepness",
    },
    "RISK_SIGMOID_MID": {
        "type": "float",
        "min": 0.1,
        "max": 0.9,
        "default": 0.45,
        "group": "Risk Model",
        "desc": "Logistic curve midpoint",
    },
    "RISK_WEIGHT_DENSITY": {
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "default": 0.35,
        "group": "Risk Model",
        "desc": "Weight of the density term in the raw risk (pressure term gets 1 - this)",
    },
    # ── Alert Stages ──
    "ALERT_WATCH": {
        "type": "float",
        "min": 0.01,
        "max": 0.99,
        "default": 0.30,
        "group": "Alerts",
        "desc": "Risk score at which the WATCH stage starts (must be below WARNING)",
    },
    "ALERT_WARNING": {
        "type": "float",
        "min": 0.01,
        "max": 0.99,
        "default": 0.55,
        "group": "Alerts",
        "desc": "Risk score at which the WARNING stage starts (between WATCH and CRITICAL)",
    },
    "ALERT_CRITICAL": {
        "type": "float",
        "min": 0.01,
        "max": 0.99,
        "default": 0.80,
        "group": "Alerts",
        "desc": "Risk score at which the CRITICAL stage starts (must be above WARNING)",
    },
    "ALERT_MIN_DWELL_SEC": {
        "type": "float",
        "min": 0.0,
        "max": 60.0,
        "default": 0.0,
        "group": "Alerts",
        "desc": "Seconds a higher stage must hold before it is reported (0 = off)",
    },
    "ALERT_COOLDOWN_SEC": {
        "type": "float",
        "min": 0.0,
        "max": 300.0,
        "default": 0.0,
        "group": "Alerts",
        "desc": "Seconds a lower stage must hold before de-escalation is reported (0 = off)",
    },
    # ── Runtime & Recording ──
    "MAX_RUNTIME_SEC": {
        "type": "float",
        "min": _RT_MIN,
        "max": _RT_MAX,
        "default": C.MAX_RUNTIME_SEC,
        "group": "Runtime",
        "desc": "Session auto-termination timeout in seconds",
    },
    "SAVE_LIVE_VIDEO": {
        "type": "bool",
        "default": True,
        "group": "Runtime",
        "desc": "Record annotated video artifact",
    },
}

PRESETS = {
    "High-Recall CCTV": {
        "CONF": 0.02,
        "IOU": 0.60,
        "IMGSZ": 1280,
        "MIN_HEAD_HEIGHT": 2.0,
        "TRACK_MAX_DISPLACEMENT_SCALE": 4.0,
        "KDE_GAMMA": 0.8,
        "RISK_COUNT_FLOOR": 35,
    },
    "Dense Crowd / Chokepoint": {
        "CONF": 0.05,
        "IOU": 0.50,
        "IMGSZ": 1280,
        "MIN_HEAD_HEIGHT": 2.0,
        "TRACK_MAX_DISPLACEMENT_SCALE": 5.5,
        "KDE_GAMMA": 1.0,
        "RISK_COUNT_FLOOR": 50,
        "RISK_P_CRIT": 400000.0,
    },
    "Webcam / Close-Range": {
        "CONF": 0.35,
        "IOU": 0.65,
        "IMGSZ": 640,
        "MIN_HEAD_HEIGHT": 15.0,
        "TRACK_MAX_DISPLACEMENT_SCALE": 3.0,
        "KDE_GAMMA": 0.6,
        "RISK_COUNT_FLOOR": 1,
    },
    "High-Precision (Strict)": {
        "CONF": 0.50,
        "IOU": 0.70,
        "IMGSZ": 1280,
        "MIN_HEAD_HEIGHT": 5.0,
        "TRACK_MAX_DISPLACEMENT_SCALE": 3.5,
        "KDE_GAMMA": 0.8,
    },
    # Alert-stage profiles: only the alert keys, so they can be applied on top of any detection preset.
    "Alerts: Sensitive": {
        "ALERT_WATCH": 0.20,
        "ALERT_WARNING": 0.40,
        "ALERT_CRITICAL": 0.65,
        "ALERT_MIN_DWELL_SEC": 0.0,
        "ALERT_COOLDOWN_SEC": 0.0,
    },
    "Alerts: Conservative": {
        "ALERT_WATCH": 0.40,
        "ALERT_WARNING": 0.65,
        "ALERT_CRITICAL": 0.90,
        "ALERT_MIN_DWELL_SEC": 2.0,
        "ALERT_COOLDOWN_SEC": 5.0,
    },
}


def _coerce(spec: Dict[str, Any], val: Any) -> Any:
    """Return the validated value or raise ValueError with a short reason."""
    t = spec["type"]
    if t == "bool":
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and val in (0, 1):
            return bool(val)
        if isinstance(val, str) and val.strip().lower() in ("true", "false", "1", "0"):
            return val.strip().lower() in ("true", "1")
        raise ValueError("expected a boolean")
    if isinstance(val, bool):
        raise ValueError(f"expected a {t}, got a boolean")
    if t == "float":
        try:
            v = float(val)
        except (TypeError, ValueError):
            raise ValueError("expected a number")
        if not math.isfinite(v):
            raise ValueError("must be finite")
    elif t == "int":
        try:
            f = float(val)
        except (TypeError, ValueError):
            raise ValueError("expected an integer")
        if not math.isfinite(f) or f != int(f):
            raise ValueError("expected an integer")
        v = int(f)
        if "allowed" in spec and v not in spec["allowed"]:
            raise ValueError(f"must be one of {spec['allowed']}")
    else:
        raise ValueError("unsupported type")
    if "min" in spec and v < spec["min"]:
        raise ValueError(f"must be >= {spec['min']}")
    if "max" in spec and v > spec["max"]:
        raise ValueError(f"must be <= {spec['max']}")
    return v


def validate_with_report(
    updates: Dict[str, Any], current: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Validate parameter updates. Returns (accepted, rejected) where rejected maps key -> reason.

    `current` supplies the effective values used for the cross-parameter rule
    ALERT_WATCH < ALERT_WARNING < ALERT_CRITICAL; it defaults to the live src.config values.
    If the merged alert thresholds are not strictly increasing, every ALERT_WATCH/WARNING/CRITICAL
    key in this batch is rejected (all-or-nothing) and the current thresholds stay in force.
    """
    cleaned: Dict[str, Any] = {}
    rejected: Dict[str, str] = {}
    for k, val in updates.items():
        if k not in PARAM_SCHEMA:
            rejected[k] = "unknown parameter"
            continue
        try:
            cleaned[k] = _coerce(PARAM_SCHEMA[k], val)
        except ValueError as e:
            rejected[k] = str(e)

    batch_alert = [k for k in ALERT_KEYS if k in cleaned]
    if batch_alert:
        merged = {}
        for k in ALERT_KEYS:
            if k in cleaned:
                merged[k] = cleaned[k]
            elif current is not None and k in current:
                merged[k] = current[k]
            else:
                merged[k] = getattr(C, k, PARAM_SCHEMA[k]["default"])
        w, wn, c = (merged[k] for k in ALERT_KEYS)
        if not (w < wn < c):
            reason = (
                f"thresholds must satisfy ALERT_WATCH < ALERT_WARNING < ALERT_CRITICAL "
                f"(got {w}, {wn}, {c})"
            )
            for k in batch_alert:
                rejected[k] = reason
                del cleaned[k]
    return cleaned, rejected


def validate_and_sanitize(updates: Dict[str, Any], current: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate incoming parameter updates against the schema; returns only the accepted ones."""
    return validate_with_report(updates, current)[0]
