"""Live-source ingest: fail-fast on a dead source, CONNECTING -> RUNNING, reconnect with backoff,
file EOF, browser-camera frames, and a real RTSP round trip against mediamtx (marked ``rtsp``)."""
import os
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.session_manager as sm  # noqa: E402
from ingest_helpers import (  # noqa: E402
    CaptureScript,
    FakeCapture,
    MediaMTX,
    StatusRecorder,
    StubDetector,
    docker_available,
    wait_for,
)
from src.contracts import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_CONNECTING,
    STATUS_ERROR,
    STATUS_RECONNECTING,
    STATUS_RUNNING,
)
from synth_frames import write_crowd_clip  # noqa: E402


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("CROWDSHIELD_ALERT_WEBHOOK", raising=False)
    monkeypatch.delenv("CROWDSHIELD_BACKEND", raising=False)


@pytest.fixture
def mgr():
    m = sm.SessionManager(detector=StubDetector())
    m.config["SAVE_LIVE_VIDEO"] = False
    runs = []
    yield m
    m.stop_session()
    if m.run_dir:
        shutil.rmtree(m.run_dir, ignore_errors=True)


def _fast_reconnect(monkeypatch, fail_limit=3, base=0.05, max_reconnects=5):
    monkeypatch.setattr(sm, "READ_FAIL_LIMIT", fail_limit)
    monkeypatch.setattr(sm, "RECONNECT_BACKOFF_BASE", base)
    monkeypatch.setattr(sm, "MAX_RECONNECTS", max_reconnects)


def _closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --- open failures ----------------------------------------------------------------------


def test_open_failure_sets_error_quickly(mgr, monkeypatch):
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(open_ok=False)))
    t0 = time.time()
    assert "error" not in mgr.start_session("rtsp://example.invalid/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 5)
    assert time.time() - t0 < 5
    assert "rtsp://example.invalid/x" in mgr.last_error
    assert mgr.get_status_extra()["last_error"] == mgr.last_error


def test_dead_rtsp_port_errors_within_15s_real_capture(mgr):
    """Real cv2/FFmpeg against a closed port (no docker): ERROR + reason, never stuck RUNNING."""
    rec = StatusRecorder(mgr)
    t0 = time.time()
    mgr.start_session(f"rtsp://127.0.0.1:{_closed_port()}/nothing", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 15)
    rec.stop()
    assert time.time() - t0 < 15
    assert mgr.last_error
    assert STATUS_RUNNING not in rec.seen
    assert mgr.frames_processed == 0


def test_missing_file_is_error(mgr, tmp_path):
    mgr.start_session(str(tmp_path / "nope.mp4"), "file")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 5)
    assert "nope.mp4" in mgr.last_error


def test_rtsp_open_uses_tcp_and_timeouts(mgr, monkeypatch):
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    script = CaptureScript(FakeCapture(open_ok=False))
    monkeypatch.setattr(sm.cv2, "VideoCapture", script)
    mgr.start_session("rtsp://host/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 5)
    (args, kwargs), = script.calls
    assert args[0] == "rtsp://host/x" and args[1] == cv2.CAP_FFMPEG
    params = args[2]
    assert cv2.CAP_PROP_OPEN_TIMEOUT_MSEC in params and cv2.CAP_PROP_READ_TIMEOUT_MSEC in params
    assert "rtsp_transport;tcp" in os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]


# --- CONNECTING -> RUNNING, drop -> reconnect ---------------------------------------------


def test_connecting_until_first_frame(mgr, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(frames=1000, gate=gate)))
    mgr.start_session("rtsp://host/x", "rtsp")
    assert mgr.status == STATUS_CONNECTING
    time.sleep(0.3)
    assert mgr.status == STATUS_CONNECTING and mgr.frames_processed == 0
    gate.set()
    assert wait_for(lambda: mgr.status == STATUS_RUNNING and mgr.frames_processed > 0, 5)


def test_drop_triggers_reconnect_and_recovers(mgr, monkeypatch):
    _fast_reconnect(monkeypatch)
    script = CaptureScript(FakeCapture(frames=8), FakeCapture(frames=100000))
    monkeypatch.setattr(sm.cv2, "VideoCapture", script)
    rec = StatusRecorder(mgr)
    mgr.start_session("rtsp://host/x", "rtsp")
    assert wait_for(lambda: mgr.reconnects >= 1 and mgr.status == STATUS_RUNNING
                    and mgr.frames_processed > 20, 10)
    rec.stop()
    assert STATUS_CONNECTING in rec.seen and STATUS_RECONNECTING in rec.seen
    assert rec.seen.index(STATUS_RECONNECTING) > rec.seen.index(STATUS_RUNNING)
    assert len(script.calls) >= 2  # initial open + reopen
    assert mgr.reconnects == 1
    mgr.stop_session()
    assert mgr.status == STATUS_COMPLETED


def test_gives_up_after_max_reconnects(mgr, monkeypatch):
    _fast_reconnect(monkeypatch, max_reconnects=3)
    script = CaptureScript(FakeCapture(frames=5), FakeCapture(open_ok=False))
    monkeypatch.setattr(sm.cv2, "VideoCapture", script)
    mgr.start_session("rtsp://host/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 10)
    assert mgr.reconnects == 3
    assert "giving up" in mgr.last_error and "rtsp://host/x" in mgr.last_error


def test_backoff_doubles_and_caps(mgr, monkeypatch):
    delays = []
    monkeypatch.setattr(sm, "READ_FAIL_LIMIT", 1)
    monkeypatch.setattr(sm, "MAX_RECONNECTS", 7)
    monkeypatch.setattr(sm, "RECONNECT_BACKOFF_BASE", 1.0)

    class RecordingEvent(threading.Event):  # start_session creates a fresh Event per run
        def wait(self, timeout=None):
            if timeout is not None and timeout > 0.5:
                delays.append(timeout)
                return False
            return super().wait(timeout)

    monkeypatch.setattr(sm.threading, "Event", RecordingEvent)
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(frames=1), FakeCapture(open_ok=False)))
    mgr.start_session("rtsp://host/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 10)
    assert delays == [1, 2, 4, 8, 15, 15, 15]


def test_stop_during_backoff_is_prompt(mgr, monkeypatch):
    monkeypatch.setattr(sm, "READ_FAIL_LIMIT", 1)
    monkeypatch.setattr(sm, "RECONNECT_BACKOFF_BASE", 30.0)
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(frames=2), FakeCapture(open_ok=False)))
    mgr.start_session("rtsp://host/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_RECONNECTING, 5)
    t0 = time.time()
    mgr.stop_session()
    assert time.time() - t0 < 3
    assert mgr.status == STATUS_COMPLETED


# --- file and browser-camera sources -------------------------------------------------------


def test_file_eof_completes(mgr, tmp_path):
    clip = write_crowd_clip(tmp_path / "c.mp4", frames=15, fps=10, width=320, height=180, people=5)
    mgr.start_session(clip, "file")
    assert wait_for(lambda: mgr.status == STATUS_COMPLETED, 30)
    assert mgr.frames_processed == 15 and mgr.reconnects == 0 and not mgr.last_error
    assert mgr.detector.calls > 0


def test_client_stream_frames(mgr):
    """Browser-camera path: JPEG frames pushed into the manager are processed."""
    assert "error" not in mgr.start_session("browser", "client_stream")
    assert mgr.status == STATUS_RUNNING  # no CONNECTING for push sources
    frame = np.full((180, 320, 3), 120, np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    for _ in range(5):
        assert mgr.push_client_frame(buf.tobytes())
        time.sleep(0.05)
    assert wait_for(lambda: mgr.frames_processed >= 3, 5)
    assert mgr.latest_jpeg
    assert wait_for(lambda: mgr.detector.calls >= 1, 5)


# --- real RTSP round trip ---------------------------------------------------------------------


@pytest.mark.rtsp
@pytest.mark.skipif(not docker_available(), reason="docker not available")
def test_rtsp_end_to_end_with_mediamtx(tmp_path, monkeypatch):
    clip = write_crowd_clip(tmp_path / "cam.mp4", frames=40, fps=10, width=640, height=360, people=30)
    monkeypatch.setattr(sm, "RECONNECT_BACKOFF_BASE", 0.5)
    mgr = sm.SessionManager(detector=StubDetector())
    mgr.config["SAVE_LIVE_VIDEO"] = False
    try:
        with MediaMTX() as srv:
            srv.publish(clip)
            time.sleep(2.0)  # publisher connects
            rec = StatusRecorder(mgr)
            mgr.start_session(srv.url, "rtsp")
            assert wait_for(lambda: mgr.status == STATUS_RUNNING and mgr.frames_processed > 3, 30), (
                mgr.status, mgr.last_error, srv.logs().stdout[-800:])
            assert wait_for(lambda: mgr.detector.calls >= 1, 10)
            frames_before = mgr.frames_processed

            srv.stop_publisher()  # stream drops
            assert wait_for(lambda: mgr.status == STATUS_RECONNECTING, 30), (mgr.status, mgr.last_error)
            assert mgr.reconnects >= 1

            srv.publish(clip)  # stream returns
            assert wait_for(lambda: mgr.status == STATUS_RUNNING and mgr.frames_processed > frames_before + 3, 40), (
                mgr.status, mgr.last_error)
            rec.stop()
            assert STATUS_CONNECTING in rec.seen and STATUS_RECONNECTING in rec.seen
            mgr.stop_session()
            assert mgr.status == STATUS_COMPLETED
    finally:
        mgr.stop_session()
        if mgr.run_dir:
            shutil.rmtree(mgr.run_dir, ignore_errors=True)


# --- stop during connect / generations / busy ------------------------------------------------


def test_stop_during_connect_leaves_no_second_session(mgr, monkeypatch, tmp_path):
    release = threading.Event()

    def blocking_capture(*a, **k):
        release.wait(15)  # a connect that ignores everything for a while
        return FakeCapture(open_ok=False)

    monkeypatch.setattr(sm.cv2, "VideoCapture", blocking_capture)
    assert "error" not in mgr.start_session("rtsp://10.255.255.1:554/x", "rtsp")
    time.sleep(0.3)
    t0 = time.time()
    mgr.stop_session()  # join times out after 3 s; the worker is still stuck in the open
    assert 2.5 < time.time() - t0 < 6
    assert mgr.status == STATUS_CONNECTING  # not forced to COMPLETED over a live worker

    clip = write_crowd_clip(tmp_path / "a.mp4", frames=10, fps=10, width=320, height=180, people=3)
    busy = mgr.start_session(clip, "file")
    assert busy["error"] == "busy" and busy["detail"]
    assert mgr.frames_processed == 0

    release.set()  # the stale worker finishes: it must report COMPLETED, not its open error
    assert wait_for(lambda: not mgr._worker_thread.is_alive(), 5)
    assert mgr.status == STATUS_COMPLETED and mgr.last_error == ""

    monkeypatch.undo()
    time.sleep(1.1)  # distinct run id (second resolution)
    assert "error" not in mgr.start_session(clip, "file")
    assert wait_for(lambda: mgr.status == STATUS_COMPLETED and mgr.frames_processed == 10, 30)
    assert mgr.last_error == ""
    shutil.rmtree(mgr.run_dir, ignore_errors=True)


def test_busy_error_shape_when_active(mgr):
    mgr.start_session("browser", "client_stream")
    res = mgr.start_session("browser", "client_stream")
    assert res["error"] == "busy"


# --- ROI validation and live update -----------------------------------------------------------

GOOD_ROI = [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]


@pytest.mark.parametrize("bad", [
    [[0, 0, 0], [1, 0, 0], [1, 1, 0]],           # 3-element points
    [[0.1, 0.1], [0.9, 0.1]],                    # too few
    [[0.1, 0.1], [0.9, 0.1], [0.5]],             # 1-element point
    [[0.1, 0.1], [0.9, 0.1], [0.5, 1.5]],        # out of range
    [[0.1, 0.1], [0.9, 0.1], [0.5, -0.1]],
    [[0.1, 0.1], [0.9, 0.1], [0.5, float("nan")]],
    [[0.1, 0.1], [0.9, 0.1], [0.5, float("inf")]],
    [[0.1, 0.1], [0.9, 0.1], ["a", 0.5]],
    [[0.1, 0.1], [0.9, 0.1], [True, 0.5]],
    5,
])
def test_set_roi_rejects_bad_input(bad):
    m = sm.SessionManager(detector=StubDetector())
    m.set_roi(GOOD_ROI)
    with pytest.raises(ValueError):
        m.set_roi(bad)
    assert m.roi_polygon is not None and m.roi_polygon.shape == (3, 2)  # unchanged


def test_set_roi_clear_and_accept():
    m = sm.SessionManager(detector=StubDetector())
    m.set_roi(GOOD_ROI)
    assert m.roi_polygon.dtype == np.float32
    m.set_roi([])
    assert m.roi_polygon is None
    m.set_roi(GOOD_ROI)
    m.set_roi(None)
    assert m.roi_polygon is None
    m.set_roi(np.array(GOOD_ROI))
    assert m.roi_polygon.shape == (3, 2)


class _BoxDetector(StubDetector):
    """One head in the frame centre, or in the top-left corner if ``corner``."""

    corner = False

    def predict(self, frame_bgr, *, conf, iou, imgsz, max_det):
        from src.contracts import Detections

        self.calls += 1
        h, w = frame_bgr.shape[:2]
        cx, cy = (w * 0.05, h * 0.1) if self.corner else (w * 0.5, h * 0.5)
        return Detections(
            np.array([[cx - 8, cy - 10, cx + 8, cy + 10]], np.float32), np.array([0.9], np.float32)
        )


def test_roi_can_change_live(monkeypatch):
    det = _BoxDetector()
    m = sm.SessionManager(detector=det)
    m.config["SAVE_LIVE_VIDEO"] = False
    m.set_roi([[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]])  # around the centre
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(frames=100000, size=(640, 360))))
    try:
        m.start_session("rtsp://host/x", "rtsp")
        assert wait_for(lambda: m.latest_metrics.get("count", 0) >= 1, 15)
        m.set_roi([[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]])  # excludes the centre head
        assert wait_for(lambda: m.latest_metrics.get("count", 1) == 0, 15)
    finally:
        m.stop_session()
        if m.run_dir:
            shutil.rmtree(m.run_dir, ignore_errors=True)


# --- summary peaks and redaction --------------------------------------------------------------


@pytest.mark.parametrize("src,expected", [
    ("rtsp://user:pass@cam.local:554/s1", "rtsp://***@cam.local:554/s1"),
    ("rtsp://user:p@ss@cam.local/s1", "rtsp://***@cam.local/s1"),
    ("http://tok@host/live.m3u8?a=b@c", "http://***@host/live.m3u8?a=b@c"),
    ("rtsp://cam.local:554/s1", "rtsp://cam.local:554/s1"),
])
def test_redact_url_credentials(src, expected):
    assert sm.redact_source("rtsp", src) == expected


def test_redact_file_basename():
    assert sm.redact_source("file", r"C:\Users\me\secret dir\clip.mp4") == "clip.mp4"
    assert sm.redact_source("file", "/home/me/data/uploads/clip.mp4") == "clip.mp4"


def test_summary_source_redacted_and_peaks_are_maxima(tmp_path, monkeypatch):
    import json

    class Ramp(StubDetector):
        def predict(self, frame_bgr, *, conf, iou, imgsz, max_det):
            from src.contracts import Detections

            self.calls += 1
            n = 12 if self.calls <= 6 else 0  # crowd, then empty
            xs = np.arange(n, dtype=np.float32) * 22 + 10
            boxes = np.stack([xs, np.full(n, 60.0), xs + 14, np.full(n, 84.0)], 1).astype(np.float32)
            return Detections(boxes.reshape(-1, 4), np.full(n, 0.9, np.float32))

    clip = write_crowd_clip(tmp_path / "secret_name.mp4", frames=60, fps=10, width=320, height=180, people=3)
    m = sm.SessionManager(detector=Ramp())
    m.config["SAVE_LIVE_VIDEO"] = False
    m.start_session(clip, "file")
    assert wait_for(lambda: m.status == STATUS_COMPLETED, 60)
    summ = json.loads((m.run_dir / "summary.json").read_text())
    try:
        assert summ["source"] == "file:secret_name.mp4"
        assert str(tmp_path) not in json.dumps(summ)
        assert summ["peak_crowd"] > summ["last_count"]
        assert summ["peak_crowd"] > 0
        assert summ["max_risk"] >= summ["last_risk"]
    finally:
        shutil.rmtree(m.run_dir, ignore_errors=True)


def test_error_text_redacts_credentials(mgr, monkeypatch):
    monkeypatch.setattr(sm.cv2, "VideoCapture", CaptureScript(FakeCapture(open_ok=False)))
    mgr.start_session("rtsp://admin:hunter2@cam.local/x", "rtsp")
    assert wait_for(lambda: mgr.status == STATUS_ERROR, 5)
    assert "hunter2" not in mgr.last_error and "hunter2" not in mgr.source_desc
