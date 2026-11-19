"""CrowdShield Unified Session & Run Lifecycle Manager."""
import csv
import json
import os
import math
import queue
import re
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

try:
    import src.config as C
    from src import backend as backend_mod
    from src.alerts import AlertDispatcher
    from src.contracts import (
        ACTIVE_STATUSES,
        BACKENDS,
        STATUS_COMPLETED,
        STATUS_CONNECTING,
        STATUS_ERROR,
        STATUS_IDLE,
        STATUS_PAUSED,
        STATUS_RECONNECTING,
        STATUS_RUNNING,
    )
    import src.config_schema as schema
    from src.features import (
        CrowdDynamicsEngine,
        FastCentroidTracker,
        PerspectiveGridEstimator,
        RollingMetrics,
        StampedeRiskClassifier,
        extract_features,
    )
    from src.plot_results import generate_plot
except ImportError:
    import backend as backend_mod
    import config as C
    from alerts import AlertDispatcher
    from contracts import (
        ACTIVE_STATUSES,
        BACKENDS,
        STATUS_COMPLETED,
        STATUS_CONNECTING,
        STATUS_ERROR,
        STATUS_IDLE,
        STATUS_PAUSED,
        STATUS_RECONNECTING,
        STATUS_RUNNING,
    )
    import config_schema as schema
    from features import (
        CrowdDynamicsEngine,
        FastCentroidTracker,
        PerspectiveGridEstimator,
        RollingMetrics,
        StampedeRiskClassifier,
        extract_features,
    )
    from plot_results import generate_plot

ROOT_DIR = Path(__file__).resolve().parent.parent

LIVE_SOURCE_TYPES = ("rtsp", "youtube", "yt", "webcam")
OPEN_TIMEOUT_MS = 5000          # RTSP/HTTP connect timeout
READ_TIMEOUT_MS = 5000          # RTSP/HTTP read timeout
READ_FAIL_LIMIT = 25            # consecutive failed reads before a live source is reopened
RECONNECT_BACKOFF_BASE = 1.0    # seconds: 1, 2, 4, 8 ... capped below
RECONNECT_BACKOFF_CAP = 15.0
MAX_RECONNECTS = 5              # consecutive failed recovery attempts before ERROR


def redact_source(source_type: str, source) -> str:
    """Source text safe to store/show: no URL credentials, file sources as basename only."""
    text = str(source)
    if source_type == "file":
        return os.path.basename(text.replace("\\", "/"))
    return re.sub(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s]*@", r"\1***@", text)


def validate_roi(polygon_norm) -> Optional[np.ndarray]:
    """Return a float32 (N, 2) array in [0, 1], or None to clear. Raises ValueError."""
    if polygon_norm is None:
        return None
    try:
        pts = list(polygon_norm)
    except TypeError:
        raise ValueError("ROI must be a list of [x, y] points")
    if len(pts) == 0:
        return None
    if len(pts) < 3:
        raise ValueError("ROI needs at least 3 points")
    out = []
    for i, pt in enumerate(pts):
        try:
            pair = list(pt)
        except TypeError:
            raise ValueError(f"ROI point {i} must be a [x, y] pair")
        if len(pair) != 2:
            raise ValueError(f"ROI point {i} must have exactly 2 numbers, got {len(pair)}")
        for v in pair:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(f"ROI point {i} has a non-numeric value: {v!r}")
            if not math.isfinite(float(v)) or not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"ROI point {i} must be within [0, 1], got {v!r}")
        out.append([float(pair[0]), float(pair[1])])
    return np.array(out, dtype=np.float32)


class SessionManager:
    """Manages full lifecycle of an active analysis run without OpenCV UI dependencies."""

    def __init__(
        self,
        backend: Optional[str] = None,
        models_dir: Optional[str] = None,
        detector=None,
        alert_dispatcher: Optional[AlertDispatcher] = None,
    ):
        self.models_dir = models_dir or str(ROOT_DIR / "models")
        self.backend: str = backend or backend_mod.default_backend(self.models_dir)
        self.detector = detector  # contracts.Detector, loaded lazily by load_model()
        self._detector_injected = detector is not None
        if detector is not None:
            self.backend = detector.info.backend
        self.lock = threading.RLock()
        self.alerts = alert_dispatcher or AlertDispatcher()

        # Session State
        self.status = STATUS_IDLE
        self.last_error: str = ""
        self.reconnects: int = 0
        self._reconnect_attempts: int = 0
        self.run_id: Optional[str] = None
        self.run_dir: Optional[Path] = None
        self.source_desc: str = ""
        self.start_time: float = 0.0
        self.elapsed_time: float = 0.0
        self.frames_processed: int = 0
        self.inferences_count: int = 0
        self.last_active_time: float = time.time()

        # Dynamic Configurations & Overlays
        self.config = {k: v["default"] for k, v in schema.PARAM_SCHEMA.items()}
        self.roi_polygon: Optional[np.ndarray] = None  # Normalized [[x, y], ...]
        self.overlay_flags = {
            "boxes": True,
            "track_ids": True,
            "velocity": True,
            "hud": True,
            "density_map": False,
        }

        # Buffers & Streams
        self.latest_jpeg: Optional[bytes] = None
        self.latest_metrics: Dict = {
            "count": 0,
            "alert_name": "NORMAL",
            "risk_score_sma": 0.0,
        }
        self.event_log: List[Dict] = []
        self._prev_stage = "NORMAL"

        # Worker threads & queues
        self.active_source_type: str = "file"
        self.client_frame_queue: queue.Queue = queue.Queue(maxsize=10)
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._gen = 0  # generation id of the current run; stale workers must not write state

    def push_client_frame(self, frame_bytes: bytes) -> bool:
        """Enqueue an incoming video frame (JPEG bytes) from a client browser/phone."""
        if self.status != STATUS_RUNNING or self.active_source_type != "client_stream":
            return False
        try:
            if self.client_frame_queue.full():
                try:
                    self.client_frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.client_frame_queue.put_nowait(frame_bytes)
            self.last_active_time = time.time()
            return True
        except Exception:
            return False

    @property
    def model(self):
        """Backwards-compatible alias for the loaded detector."""
        return self.detector

    @model.setter
    def model(self, value):
        self.detector = value
        self._detector_injected = value is not None

    @property
    def error(self) -> str:
        return self.last_error

    def load_model(self):
        if self.detector is None:
            self.detector = backend_mod.create_detector(self.backend, self.models_dir)

    def set_backend(self, name: str) -> Dict:
        """Select the inference backend. Rejected while a session is active; otherwise the model
        is dropped and reloaded lazily on the next start_session."""
        with self.lock:
            if name not in BACKENDS:
                return {"error": f"Unknown backend {name!r}; expected one of {list(BACKENDS)}"}
            if name not in backend_mod.available_backends(self.models_dir):
                return {"error": f"Backend {name!r} is not available on this machine"}
            if self.status in ACTIVE_STATUSES:
                return {"error": "Cannot change backend while a session is active. Stop it first."}
            if name != self.backend or self._detector_injected:
                self.backend = name
                self.detector = None
                self._detector_injected = False
            return {"backend": self.backend}

    def get_status_extra(self) -> Dict:
        return {
            "last_error": self.last_error,
            "error": self.last_error,
            "reconnects": self.reconnects,
            "backend": self.backend,
        }

    def update_config(self, params: Dict) -> Dict:
        with self.lock:
            sanitized = schema.validate_and_sanitize(params)
            self.config.update(sanitized)
            # Sync back to global config namespace
            for k, v in sanitized.items():
                setattr(C, k, v)
            return self.config.copy()

    def set_roi(self, polygon_norm: Optional[List[List[float]]]):
        """Set (or clear with None / []) the normalised ROI polygon. Thread-safe and valid at any
        time, including during a session: the worker reads it once per frame. Raises ValueError
        for fewer than 3 points or any point that is not a finite [x, y] pair within [0, 1]."""
        poly = validate_roi(polygon_norm)
        with self.lock:
            self.roi_polygon = poly

    def start_session(
        self, source: str, source_type: str = "file", custom_params: Optional[Dict] = None
    ) -> Dict:
        with self.lock:
            if self.status in ACTIVE_STATUSES:
                return {"error": "busy", "detail": "A session is already active. Stop it first."}
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return {"error": "busy", "detail": "The previous session is still shutting down."}

            try:
                self.load_model()
            except Exception as e:
                self.last_error = f"Model load failed: {e}"
                return {"error": self.last_error}
            if custom_params:
                self.update_config(custom_params)

            # Run ids have one-second resolution (run_YYYYmmdd_HHMMSS); never reuse a folder
            # from a run that started within the same second.
            stamp = datetime.now()
            while (ROOT_DIR / "data" / "runs" / f"run_{stamp:%Y%m%d_%H%M%S}").exists():
                stamp += timedelta(seconds=1)
            self.run_id = f"run_{stamp:%Y%m%d_%H%M%S}"
            self.run_dir = ROOT_DIR / "data" / "runs" / self.run_id
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self.source_desc = f"{source_type}:{redact_source(source_type, source)}"

            # fresh events per run, so a stale worker can never be un-stopped by a later start
            self._stop_event = threading.Event()
            self._pause_event = threading.Event()
            self._gen += 1
            gen, stop_event, pause_event = self._gen, self._stop_event, self._pause_event
            self.frames_processed = 0
            self.inferences_count = 0
            self.last_active_time = time.time()
            self.event_log.clear()
            self._prev_stage = "NORMAL"
            self.last_error = ""
            self.reconnects = 0
            self._reconnect_attempts = 0
            self.status = (
                STATUS_CONNECTING if source_type in LIVE_SOURCE_TYPES else STATUS_RUNNING
            )
            self.active_source_type = source_type

            self._worker_thread = threading.Thread(
                target=self._run_loop,
                args=(source, source_type, gen, stop_event, pause_event),
                daemon=True,
            )
            self._worker_thread.start()

            return {
                "status": "started",
                "run_id": self.run_id,
                "max_runtime": self.config["MAX_RUNTIME_SEC"],
            }

    def pause_session(self):
        with self.lock:
            if self.status == STATUS_RUNNING:
                self._pause_event.set()
                self.status = STATUS_PAUSED

    def resume_session(self):
        with self.lock:
            if self.status == STATUS_PAUSED:
                self._pause_event.clear()
                self.status = STATUS_RUNNING

    def stop_session(self):
        self._stop_event.set()
        worker = self._worker_thread
        if worker and worker.is_alive():
            worker.join(timeout=3.0)
        with self.lock:
            if worker is not None and worker.is_alive():
                # Still blocked (e.g. in a network open): it will set the final status itself
                # once it notices the stop request; start_session answers "busy" until then.
                return
            if self.status in ACTIVE_STATUSES:
                self.status = STATUS_COMPLETED

    @staticmethod
    def _open_stream(url: str):
        """Open a network stream with TCP transport (RTSP) and connect/read timeouts."""
        if url.lower().startswith("rtsp"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            ],
        )
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def _reconnect(self, cap, source, source_type, stop=None, gen=None):
        """Release a dead live capture and reopen it with exponential backoff.

        Returns the new capture, or None when stopped or after MAX_RECONNECTS consecutive failed
        recoveries (``last_error`` is then set). Attempts reset once a frame is read again.
        """
        stop = stop or self._stop_event
        current = lambda: gen is None or gen == self._gen  # noqa: E731
        safe_src = redact_source(source_type, source)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        while not stop.is_set():
            if self._reconnect_attempts >= MAX_RECONNECTS:
                if current():
                    self.last_error = (
                        f"Lost {source_type} source {safe_src}: giving up after "
                        f"{MAX_RECONNECTS} reconnect attempts"
                    )
                return None
            delay = min(
                RECONNECT_BACKOFF_CAP, RECONNECT_BACKOFF_BASE * (2 ** self._reconnect_attempts)
            )
            self._reconnect_attempts += 1
            if not current():
                return None
            self.reconnects += 1
            self.status = STATUS_RECONNECTING
            print(
                f"[Session] {source_type} stream lost; reconnect attempt "
                f"{self._reconnect_attempts}/{MAX_RECONNECTS} in {delay:.1f}s"
            )
            if stop.wait(delay):
                return None
            new_cap, _, _ = self._resolve_source_cap(source, source_type)
            if new_cap is not None and new_cap.isOpened() and not stop.is_set():
                return new_cap
            if new_cap is not None:
                new_cap.release()
        return None

    def _resolve_source_cap(self, source, source_type):
        if source_type == "client_stream":
            return None, 15.0, True

        if source_type == "webcam":
            try:
                idx = int(source)
            except (ValueError, TypeError):
                idx = 0
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
            return cap, 30.0, True

        if source_type in ("youtube", "yt"):
            try:
                import yt_dlp
                opts = {
                    "format": "best[height<=720]/best", 
                    "quiet": True,
                    "extractor_args": {"youtube": {"player_client": ["android", "web"]}}
                }
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(str(source), download=False)
                    stream_url = info.get("url")
                return self._open_stream(stream_url), 30.0, True
            except Exception as e:
                print(f"[YouTube] Error resolving stream: {e}")
                self.last_error = f"Could not resolve YouTube stream: {e}"
                return None, 30.0, True

        if source_type == "rtsp":
            return self._open_stream(str(source)), 30.0, True

        # File
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        return cap, fps, False

    def _run_loop(self, source, source_type, gen=None, stop=None, pause=None):
        stop = stop or self._stop_event
        pause = pause or self._pause_event
        gen = self._gen if gen is None else gen
        current = lambda: gen == self._gen  # noqa: E731
        run_id = self.run_id
        safe_src = redact_source(source_type, source)

        cap, fps, is_live = self._resolve_source_cap(source, source_type)
        if stop.is_set():  # stop requested while connecting
            if cap:
                cap.release()
            if current():
                self.last_error = ""
                self.status = STATUS_COMPLETED
            return
        if source_type != "client_stream" and (not cap or not cap.isOpened()):
            if cap:
                cap.release()
            if current():
                self.last_error = self.last_error or f"Could not open {source_type} source: {safe_src}"
                self.status = STATUS_ERROR
                print(f"[Session] Failed to open source: {safe_src} ({source_type}): {self.last_error}")
            return

        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280) if cap else 1280
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720) if cap else 720

        # Artifact paths
        csv_path = self.run_dir / "log.csv"
        video_path = self.run_dir / "output_dynamics.mp4"
        summary_path = self.run_dir / "summary.json"
        plot_path = self.run_dir / "count_moving_average.png"
        config_path = self.run_dir / "config.json"

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)

        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_header_written = False

        writer = None
        if self.config.get("SAVE_LIVE_VIDEO", True):
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh)
            )

        # Processing Engines
        rolling = RollingMetrics()
        grid_est = PerspectiveGridEstimator()
        tracker = FastCentroidTracker(
            max_displacement_scale=self.config["TRACK_MAX_DISPLACEMENT_SCALE"]
        )
        dynamics = CrowdDynamicsEngine((fh, fw))
        risk_clf = StampedeRiskClassifier()

        self.start_time = time.time()
        next_infer_t = 0.0
        log_interval = getattr(C, "LOG_INTERVAL", 0.25)

        last_boxes = np.empty((0, 4), np.float32)
        last_track_ids = np.empty(0, np.int64)
        last_velocities = np.empty((0, 2), np.float32)
        peak_crowd = 0.0
        max_risk = 0.0

        final_status = STATUS_COMPLETED
        fail_count = 0
        read_fail_limit = getattr(C, "READ_FAIL_LIMIT", READ_FAIL_LIMIT)

        try:
            while not stop.is_set():
                if pause.is_set():
                    time.sleep(0.05)
                    continue

                if source_type == "client_stream":
                    try:
                        raw_data = self.client_frame_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    if isinstance(raw_data, bytes):
                        np_arr = np.frombuffer(raw_data, np.uint8)
                        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    elif isinstance(raw_data, np.ndarray):
                        frame = raw_data
                    else:
                        frame = None

                    if frame is None:
                        continue

                else:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if not is_live:
                            break
                        fail_count += 1
                        if fail_count < read_fail_limit:
                            time.sleep(0.05)
                            continue
                        cap = self._reconnect(cap, source, source_type, stop, gen)
                        fail_count = 0
                        if cap is None:
                            if not stop.is_set():
                                final_status = STATUS_ERROR
                            break
                        continue
                    fail_count = 0
                    self._reconnect_attempts = 0
                    if current() and self.status in (STATUS_CONNECTING, STATUS_RECONNECTING):
                        self.status = STATUS_RUNNING

                cur_h, cur_w = frame.shape[:2]
                if cur_h != fh or cur_w != fw:
                    fh, fw = cur_h, cur_w
                    dynamics = CrowdDynamicsEngine((fh, fw))
                    if writer is not None:
                        writer.release()
                        writer = None
                    if self.config.get("SAVE_LIVE_VIDEO", True):
                        writer = cv2.VideoWriter(
                            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh)
                        )

                roi = self.roi_polygon  # read once per frame (set_roi may change it live)
                self.frames_processed += 1
                cur_wall = time.time()
                self.elapsed_time = cur_wall - self.start_time

                # Check runtime limit
                if self.elapsed_time >= self.config["MAX_RUNTIME_SEC"]:
                    print(f"[Session] Reached max runtime of {self.config['MAX_RUNTIME_SEC']}s. Stopping.")
                    break

                video_t = (
                    self.elapsed_time
                    if is_live
                    else (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
                )

                # Inference Tick
                if video_t >= next_infer_t:
                    self.inferences_count += 1
                    det = self.detector.predict(
                        frame,
                        conf=self.config["CONF"],
                        iou=self.config["IOU"],
                        imgsz=self.config["IMGSZ"],
                        max_det=self.config["MAX_DET"],
                    )
                    boxes = np.asarray(det.boxes, dtype=np.float32).reshape(-1, 4)
                    confs = np.asarray(det.confs, dtype=np.float32).reshape(-1)

                    # ── ROI Polygon Gating ──
                    if roi is not None and len(boxes) > 0:
                        abs_poly = (roi * np.array([fw, fh])).astype(np.int32)
                        c_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
                        c_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
                        inside_mask = np.array(
                            [
                                cv2.pointPolygonTest(
                                    abs_poly, (float(x), float(y)), False
                                ) >= 0
                                for x, y in zip(c_x, c_y)
                            ]
                        )
                        boxes = boxes[inside_mask]
                        confs = confs[inside_mask]

                    (
                        metrics,
                        dens,
                        U,
                        V,
                        pres,
                        track_ids,
                        velocities,
                        valid_boxes,
                    ) = extract_features(
                        boxes,
                        confs,
                        fh,
                        fw,
                        rolling,
                        grid_est,
                        tracker,
                        dynamics,
                        video_t,
                    )

                    metrics["time_sec"] = round(video_t, 3)
                    metrics.update(risk_clf.evaluate(metrics))
                    peak_crowd = max(peak_crowd, float(metrics.get("count_sma", 0) or 0))
                    max_risk = max(max_risk, float(metrics.get("risk_score_sma", 0) or 0))

                    # Event stage transitions
                    curr_stage = metrics.get("alert_name", "NORMAL")
                    if curr_stage != self._prev_stage:
                        event = {
                            "time": round(video_t, 1),
                            "stage": curr_stage,
                            "score": metrics.get("risk_score_sma", 0.0),
                            "count": metrics.get("count", 0),
                            "ts": time.time(),
                        }
                        self.event_log.append(event)
                        self.alerts.submit(event, run_id=self.run_id)
                        self._prev_stage = curr_stage

                    # CSV flush
                    if not csv_header_written:
                        header = ["time_sec", "sys_time"] + [
                            k
                            for k in metrics
                            if k not in ("time_sec", "sys_time")
                        ]
                        csv_writer.writerow(header)
                        csv_header_written = True

                    csv_writer.writerow([metrics.get(k, "") for k in header])
                    csv_file.flush()

                    last_boxes, last_track_ids, last_velocities = (
                        valid_boxes,
                        track_ids,
                        velocities,
                    )
                    self.latest_metrics = metrics
                    next_infer_t = video_t + log_interval

                # Render Canvas for Web Stream & Video Recording
                canvas = frame.copy()

                # Draw ROI Polygon if configured
                if roi is not None:
                    abs_poly = (roi * np.array([fw, fh])).astype(np.int32)
                    cv2.polylines(canvas, [abs_poly], True, (255, 200, 0), 2, cv2.LINE_AA)

                # Draw Overlay Entities
                if self.overlay_flags.get("boxes", True):
                    for i, b in enumerate(last_boxes):
                        tid = int(last_track_ids[i]) if i < len(last_track_ids) else 0
                        clr = tracker._get_color(tid)
                        cv2.rectangle(
                            canvas,
                            (int(b[0]), int(b[1])),
                            (int(b[2]), int(b[3])),
                            clr,
                            2,
                        )
                        if self.overlay_flags.get("track_ids", True) and i < len(last_track_ids):
                            cv2.putText(
                                canvas,
                                f"#{tid}",
                                (int(b[0]), int(b[1]) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.4,
                                clr,
                                1,
                            )
                        if self.overlay_flags.get("velocity", True) and i < len(last_velocities):
                            vx, vy = last_velocities[i]
                            if (vx * vx + vy * vy) > 36.0:
                                cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
                                cv2.arrowedLine(
                                    canvas,
                                    (cx, cy),
                                    (int(cx + vx * 0.18), int(cy + vy * 0.18)),
                                    clr,
                                    2,
                                    tipLength=0.35,
                                )

                if writer:
                    writer.write(canvas)

                # Encode JPEG for browser MJPEG feed
                ok_jpg, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_jpg:
                    self.latest_jpeg = buf.tobytes()

        except Exception as e:
            import traceback

            traceback.print_exc()
            if current():
                self.last_error = f"{type(e).__name__}: {e}"
            final_status = STATUS_ERROR
        finally:
            if cap:
                cap.release()
            if writer:
                writer.release()
            csv_file.close()

            # Auto-generate summary and publication graph
            try:
                generate_plot(str(csv_path), str(plot_path))
            except Exception as e:
                print(f"[Plot] Auto-plot error: {e}")

            self.alerts.flush(timeout=2.0)  # let in-flight webhook results land in the summary
            summary = {
                "run_id": run_id,
                "backend": self.backend,
                "reconnects": self.reconnects,
                "error": self.last_error if final_status == STATUS_ERROR else "",
                "source": f"{source_type}:{safe_src}",
                "elapsed_sec": round(self.elapsed_time, 2),
                "frames": self.frames_processed,
                "inferences": self.inferences_count,
                "peak_crowd": peak_crowd,
                "last_count": self.latest_metrics.get("count_sma", 0),
                "peak_density": self.latest_metrics.get("peak_density_sma", 0),
                "max_risk": max_risk,
                "last_risk": self.latest_metrics.get("risk_score_sma", 0),
                "final_stage": self.latest_metrics.get("alert_name", "NORMAL"),
                "events": self.event_log,
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            if current():
                self.status = final_status


# Global singleton instance
GLOBAL_SESSION = SessionManager()
