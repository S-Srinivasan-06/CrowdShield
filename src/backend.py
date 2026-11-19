"""Inference backends for the head detector: OpenVINO (default) and ONNX Runtime.

Both run through ``ultralytics.YOLO``, which dispatches on the model path (IR directory vs
``.onnx`` file). Detectors satisfy ``contracts.Detector``.
"""
from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path

import numpy as np

try:
    from src.contracts import (
        BACKEND_ONNXRUNTIME,
        BACKEND_OPENVINO,
        BACKENDS,
        DEFAULT_BACKEND,
        Detections,
        DetectorInfo,
    )
except ImportError:  # pragma: no cover - script-style execution from src/
    from contracts import (
        BACKEND_ONNXRUNTIME,
        BACKEND_OPENVINO,
        BACKENDS,
        DEFAULT_BACKEND,
        Detections,
        DetectorInfo,
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_BACKEND = "CROWDSHIELD_BACKEND"

_MODEL_RELPATH = {
    BACKEND_OPENVINO: "head_yolov8_openvino_model",
    BACKEND_ONNXRUNTIME: "head_yolov8.onnx",
}
_RUNTIME_MODULE = {BACKEND_OPENVINO: "openvino", BACKEND_ONNXRUNTIME: "onnxruntime"}


def _models_root(models_dir) -> Path:
    p = Path(models_dir)
    if p.is_absolute() or p.exists():
        return p
    return ROOT_DIR / p


def resolve_model_path(backend: str, models_dir="models") -> str:
    if backend not in _MODEL_RELPATH:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKENDS}")
    return str(_models_root(models_dir) / _MODEL_RELPATH[backend])


def _runtime_importable(backend: str) -> bool:
    try:
        return importlib.util.find_spec(_RUNTIME_MODULE[backend]) is not None
    except (ImportError, ValueError):
        return False


def available_backends(models_dir="models") -> list:
    """Backends whose runtime is installed and whose model file exists."""
    return [
        b
        for b in BACKENDS
        if _runtime_importable(b) and os.path.exists(resolve_model_path(b, models_dir))
    ]


def default_backend(models_dir="models") -> str:
    """Startup default: env CROWDSHIELD_BACKEND if valid and available, else OpenVINO."""
    requested = os.environ.get(ENV_BACKEND, "").strip().lower()
    if not requested:
        return DEFAULT_BACKEND
    if requested not in BACKENDS:
        print(f"[Backend] {ENV_BACKEND}={requested!r} is not one of {BACKENDS}; using {DEFAULT_BACKEND}")
        return DEFAULT_BACKEND
    if requested not in available_backends(models_dir):
        print(f"[Backend] {requested!r} is not available here; using {DEFAULT_BACKEND}")
        return DEFAULT_BACKEND
    return requested


class UltralyticsDetector:
    """Detector backed by ultralytics.YOLO on an OpenVINO IR directory or an ONNX file."""

    def __init__(self, backend: str, model_path: str):
        from ultralytics import YOLO

        providers: tuple = ()
        if backend == BACKEND_ONNXRUNTIME:
            import onnxruntime as ort

            print(
                f"[Model] Loading {model_path} for ONNX Runtime inference "
                f"(available providers: {ort.get_available_providers()}; using CPUExecutionProvider)"
            )
            providers = ("CPUExecutionProvider",)
        else:
            print(f"[Model] Loading {model_path} for OpenVINO inference")
        self._model = YOLO(model_path, task="detect")
        self._lock = threading.Lock()
        self.info = DetectorInfo(backend=backend, model_path=model_path, device="CPU", providers=providers)

    def predict(self, frame_bgr, *, conf: float, iou: float, imgsz: int, max_det: int) -> Detections:
        with self._lock:
            res = self._model(
                frame_bgr, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                device="cpu", verbose=False,
            )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return Detections.empty()
        return Detections(
            boxes=res.boxes.xyxy.cpu().numpy().astype(np.float32),
            confs=res.boxes.conf.cpu().numpy().astype(np.float32),
        )


def create_detector(backend: str = DEFAULT_BACKEND, models_dir="models") -> UltralyticsDetector:
    """Load a detector. Raises ValueError for an unknown backend, FileNotFoundError if the
    model file is missing."""
    path = resolve_model_path(backend, models_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model for backend {backend!r} not found: {path}")
    return UltralyticsDetector(backend, path)
