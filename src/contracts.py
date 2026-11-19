"""Shared interfaces between the inference backends, the session manager and the web API.

Owned by the main session. Coders treat this module as read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

# --- Inference backends --------------------------------------------------------------

BACKEND_OPENVINO = "openvino"
BACKEND_ONNXRUNTIME = "onnxruntime"
BACKENDS = (BACKEND_OPENVINO, BACKEND_ONNXRUNTIME)
DEFAULT_BACKEND = BACKEND_OPENVINO


@dataclass(frozen=True)
class Detections:
    """Head detections for one frame, in original-frame pixel coordinates."""

    boxes: np.ndarray  # float32, shape (N, 4), xyxy
    confs: np.ndarray  # float32, shape (N,)

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.empty((0, 4), np.float32), np.empty(0, np.float32))

    def __len__(self) -> int:
        return int(self.boxes.shape[0])


@dataclass(frozen=True)
class DetectorInfo:
    backend: str  # one of BACKENDS
    model_path: str  # file or directory actually loaded
    device: str  # e.g. "CPU"
    providers: tuple[str, ...] = field(default_factory=tuple)  # ORT providers, empty for OpenVINO


class Detector(Protocol):
    """Implemented by src/backend.py (coder-a). Test stubs implement the same shape."""

    info: DetectorInfo

    def predict(
        self, frame_bgr: np.ndarray, *, conf: float, iou: float, imgsz: int, max_det: int
    ) -> Detections: ...


# factory signature (src/backend.py):
#   def create_detector(backend: str = DEFAULT_BACKEND, models_dir: str = "models") -> Detector
#   raises ValueError for an unknown backend, FileNotFoundError if the model file is missing.

# --- Session status ------------------------------------------------------------------

STATUS_IDLE = "IDLE"
STATUS_CONNECTING = "CONNECTING"  # opening a live source (RTSP/HTTP/YouTube/webcam)
STATUS_RUNNING = "RUNNING"
STATUS_PAUSED = "PAUSED"
STATUS_RECONNECTING = "RECONNECTING"  # live source dropped; retrying with backoff
STATUS_COMPLETED = "COMPLETED"
STATUS_ERROR = "ERROR"  # `/api/state` also returns `error`: str with the reason

ACTIVE_STATUSES = (STATUS_CONNECTING, STATUS_RUNNING, STATUS_PAUSED, STATUS_RECONNECTING)
ALL_STATUSES = (STATUS_IDLE, *ACTIVE_STATUSES, STATUS_COMPLETED, STATUS_ERROR)
