"""Backend factory, OpenVINO/ONNX Runtime parity and runtime backend switching."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from src import backend as backend_mod  # noqa: E402
from src.contracts import (  # noqa: E402
    BACKEND_ONNXRUNTIME,
    BACKEND_OPENVINO,
    BACKENDS,
    STATUS_COMPLETED,
    STATUS_CONNECTING,
    STATUS_PAUSED,
    STATUS_RECONNECTING,
    STATUS_RUNNING,
    Detections,
)
from src.session_manager import SessionManager  # noqa: E402
from synth_frames import make_crowd_frame, write_crowd_clip  # noqa: E402

PREDICT = dict(conf=0.25, iou=0.6, imgsz=1280, max_det=300)
# Largest allowed confidence gap between the FP16 OpenVINO IR and the FP32 ONNX model for the same box
# (unitless, scores are 0 to 1). 0.05 held on a Ryzen 7 8840HS; on an AVX-512 Linux server with
# OpenVINO 2026.4.1 one of 10 boxes differs by 0.054 (the others by 0.015 or less, IoU >= 0.99).
CONF_TOL = 0.06


@pytest.fixture(autouse=True)
def _no_webhook(monkeypatch):
    monkeypatch.delenv("CROWDSHIELD_ALERT_WEBHOOK", raising=False)
    monkeypatch.delenv("CROWDSHIELD_BACKEND", raising=False)


@pytest.fixture(scope="module")
def frame():
    return make_crowd_frame(1280, 720, people=80, seed=0)


@pytest.fixture(scope="module")
def detectors():
    return {b: backend_mod.create_detector(b, str(ROOT / "models")) for b in BACKENDS}


def test_available_backends_lists_both():
    assert backend_mod.available_backends(str(ROOT / "models")) == list(BACKENDS)


def test_resolve_model_path_exists():
    for b in BACKENDS:
        assert Path(backend_mod.resolve_model_path(b, str(ROOT / "models"))).exists()
    assert backend_mod.resolve_model_path(BACKEND_ONNXRUNTIME).endswith("head_yolov8.onnx")
    assert backend_mod.resolve_model_path(BACKEND_OPENVINO).endswith("head_yolov8_openvino_model")


def test_unknown_backend_and_missing_model(tmp_path):
    with pytest.raises(ValueError):
        backend_mod.create_detector("tensorrt")
    with pytest.raises(FileNotFoundError):
        backend_mod.create_detector(BACKEND_ONNXRUNTIME, str(tmp_path))
    assert backend_mod.available_backends(str(tmp_path)) == []


def test_env_default_and_fallbacks(monkeypatch):
    assert backend_mod.default_backend() == BACKEND_OPENVINO
    monkeypatch.setenv("CROWDSHIELD_BACKEND", "onnxruntime")
    assert backend_mod.default_backend() == BACKEND_ONNXRUNTIME
    monkeypatch.setenv("CROWDSHIELD_BACKEND", "bogus")
    assert backend_mod.default_backend() == BACKEND_OPENVINO
    monkeypatch.setenv("CROWDSHIELD_BACKEND", "onnxruntime")
    monkeypatch.setattr(backend_mod, "available_backends", lambda models_dir="models": [BACKEND_OPENVINO])
    assert backend_mod.default_backend() == BACKEND_OPENVINO


@pytest.mark.parametrize("name", BACKENDS)
def test_detector_returns_detections(detectors, frame, name):
    det = detectors[name]
    assert det.info.backend == name
    out = det.predict(frame, **PREDICT)
    assert isinstance(out, Detections)
    assert out.boxes.dtype == np.float32 and out.boxes.shape[1] == 4
    assert len(out) == len(out.confs) > 0
    assert np.all(out.boxes[:, 2] > out.boxes[:, 0]) and np.all(out.boxes[:, 3] > out.boxes[:, 1])
    assert np.all((out.confs >= PREDICT["conf"]) & (out.confs <= 1.0))
    # blank frame must not crash and returns an empty Detections
    assert len(det.predict(np.zeros((360, 640, 3), np.uint8), **PREDICT)) == 0


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def test_ir_matches_onnx_parity(detectors, frame):
    """The IR derived from the ONNX must reproduce the ONNX Runtime detections.

    Tolerance: every confident (>=0.30) OpenVINO box has an ORT box with IoU >= 0.90 and
    |conf delta| <= CONF_TOL, and the confident counts differ by at most 2 (FP16 weights and different
    kernels move scores slightly, so boxes near the threshold may flip).
    """
    ov = detectors[BACKEND_OPENVINO].predict(frame, **PREDICT)
    ort = detectors[BACKEND_ONNXRUNTIME].predict(frame, **PREDICT)
    ov_idx = [i for i in range(len(ov)) if ov.confs[i] >= 0.30]
    ort_idx = [i for i in range(len(ort)) if ort.confs[i] >= 0.30]
    assert len(ov_idx) >= 8, "frame should produce a meaningful number of detections"
    assert abs(len(ov_idx) - len(ort_idx)) <= 2
    for i in ov_idx:
        best_j = max(range(len(ort)), key=lambda j: _iou(ov.boxes[i], ort.boxes[j]))
        assert _iou(ov.boxes[i], ort.boxes[best_j]) >= 0.90
        assert abs(float(ov.confs[i]) - float(ort.confs[best_j])) <= CONF_TOL


def test_ir_metadata_loadable_by_ultralytics():
    import yaml

    meta = yaml.safe_load(open(ROOT / "models" / "head_yolov8_openvino_model" / "metadata.yaml"))
    assert meta["task"] == "detect" and meta["names"] == {0: "head"} and meta["imgsz"] == [1280, 1280]


def test_export_script_roundtrip(tmp_path, frame):
    from export_model import convert_onnx_to_ir

    out = tmp_path / "x_openvino_model"
    xml = convert_onnx_to_ir(ROOT / "models" / "head_yolov8.onnx", out)
    assert xml.exists() and (out / "head_yolov8.bin").exists() and (out / "metadata.yaml").exists()
    det = backend_mod.UltralyticsDetector(BACKEND_OPENVINO, str(out))
    assert len(det.predict(frame, **PREDICT)) > 0


# --- SessionManager integration -------------------------------------------------------


def test_set_backend_changes_loaded_model():
    mgr = SessionManager(backend=BACKEND_OPENVINO)
    mgr.load_model()
    assert mgr.detector.info.backend == BACKEND_OPENVINO
    assert Path(mgr.detector.info.model_path).is_dir()

    assert mgr.set_backend(BACKEND_ONNXRUNTIME) == {"backend": BACKEND_ONNXRUNTIME}
    assert mgr.detector is None  # dropped, reloaded lazily
    mgr.load_model()
    assert mgr.detector.info.backend == BACKEND_ONNXRUNTIME
    assert mgr.detector.info.model_path.endswith(".onnx")
    assert mgr.model is mgr.detector  # backwards-compatible alias

    assert mgr.set_backend(BACKEND_OPENVINO) == {"backend": BACKEND_OPENVINO}
    mgr.load_model()
    assert mgr.detector.info.backend == BACKEND_OPENVINO


def test_set_backend_validation_and_busy():
    mgr = SessionManager(backend=BACKEND_OPENVINO)
    assert "error" in mgr.set_backend("nope")
    for status in (STATUS_RUNNING, STATUS_PAUSED, STATUS_CONNECTING, STATUS_RECONNECTING):
        mgr.status = status
        res = mgr.set_backend(BACKEND_ONNXRUNTIME)
        assert "error" in res
        assert mgr.backend == BACKEND_OPENVINO


def test_session_env_default_backend(monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_BACKEND", "onnxruntime")
    assert SessionManager().backend == BACKEND_ONNXRUNTIME


def _run_session(mgr, source, timeout=120):
    res = mgr.start_session(str(source), "file")
    assert "error" not in res, res
    deadline = time.time() + timeout
    while time.time() < deadline and mgr.status in (STATUS_RUNNING, STATUS_CONNECTING):
        time.sleep(0.1)
    return mgr.run_dir


@pytest.mark.slow
@pytest.mark.parametrize("name", BACKENDS)
def test_session_summary_records_backend(tmp_path, name):
    clip = write_crowd_clip(tmp_path / "clip.mp4", frames=20, fps=10, width=640, height=360)
    mgr = SessionManager(backend=name)
    mgr.config["IMGSZ"] = 640  # instance config only; do not touch the global module config
    run_dir = _run_session(mgr, clip)
    try:
        assert mgr.status == STATUS_COMPLETED, mgr.last_error
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["backend"] == name
        assert summary["inferences"] > 0
        assert mgr.detector.info.backend == name
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


# --- end to end through the HTTP API (needs POST /api/backend from the server) ----------


def _http(addr, method, path, obj=None):
    import http.client

    conn = http.client.HTTPConnection(*addr, timeout=30)
    body = json.dumps(obj).encode() if obj is not None else None
    conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    try:
        return resp.status, json.loads(data)
    except ValueError:
        return resp.status, {}


@pytest.mark.slow
def test_api_backend_switch_changes_model_used(capfd):
    import threading

    import src.server as srv
    from src.session_manager import GLOBAL_SESSION

    server = srv.start_server(port=0, host="127.0.0.1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    addr = server.server_address[:2]
    videos = srv.SAMPLE_VIDEO_DIR
    videos.mkdir(parents=True, exist_ok=True)
    clip = videos / f"_backend_test_{int(time.time())}.mp4"
    original_backend = GLOBAL_SESSION.backend
    original_imgsz = GLOBAL_SESSION.config["IMGSZ"]
    run_dir = None
    try:
        status, _ = _http(addr, "POST", "/api/backend", {"backend": BACKEND_ONNXRUNTIME})
        if status == 404:
            pytest.skip("server has no POST /api/backend yet")
        assert status == 200
        assert _http(addr, "POST", "/api/backend", {"backend": "bogus"})[0] == 400
        _, state = _http(addr, "GET", "/api/health")
        assert state["backend"] == BACKEND_ONNXRUNTIME

        write_crowd_clip(clip, frames=20, fps=10, width=640, height=360)
        capfd.readouterr()
        GLOBAL_SESSION.config["IMGSZ"] = 640
        status, res = _http(addr, "POST", "/api/session/start",
                            {"source": str(clip), "source_type": "file"})
        assert status == 200, res
        run_dir = GLOBAL_SESSION.run_dir
        deadline = time.time() + 120
        while time.time() < deadline and GLOBAL_SESSION.status == STATUS_RUNNING:
            time.sleep(0.1)
        assert GLOBAL_SESSION.status == STATUS_COMPLETED, GLOBAL_SESSION.last_error
        assert json.loads((run_dir / "summary.json").read_text())["backend"] == BACKEND_ONNXRUNTIME
        assert "ONNX Runtime inference" in capfd.readouterr().out

        # switching back while a session is not active reloads the OpenVINO model
        assert _http(addr, "POST", "/api/backend", {"backend": BACKEND_OPENVINO})[0] == 200
        assert GLOBAL_SESSION.detector is None
    finally:
        GLOBAL_SESSION.set_backend(original_backend)
        GLOBAL_SESSION.config["IMGSZ"] = original_imgsz
        server.shutdown()
        server.server_close()
        clip.unlink(missing_ok=True)
        if run_dir:
            shutil.rmtree(run_dir, ignore_errors=True)
