"""Env-only alert webhook: validation, delivery results, non-blocking queue, session hook."""
import json
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import src.session_manager as sm  # noqa: E402
from src.alerts import ENV_WEBHOOK, AlertDispatcher, validate_webhook_url  # noqa: E402
from src.contracts import STATUS_COMPLETED, STATUS_RUNNING, Detections, DetectorInfo  # noqa: E402
from synth_frames import write_crowd_clip  # noqa: E402


class Receiver:
    """Local HTTP server recording POSTed JSON bodies."""

    def __init__(self, status=200, delay=0.0):
        outer = self
        self.bodies, self.headers = [], []
        self.status, self.delay = status, delay

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if outer.delay:
                    time.sleep(outer.delay)
                outer.bodies.append(json.loads(body))
                outer.headers.append(dict(self.headers))
                self.send_response(outer.status)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def receiver():
    r = Receiver()
    yield r
    r.close()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV_WEBHOOK, raising=False)
    monkeypatch.delenv("CROWDSHIELD_BACKEND", raising=False)


def _event(stage="WARNING"):
    return {"time": 3.2, "stage": stage, "score": 0.61, "count": 42, "ts": 1700000000.0}


def test_disabled_without_env():
    d = AlertDispatcher()
    ev = _event()
    d.submit(ev, run_id="run_x")
    assert not d.enabled
    assert ev["delivery"] == {"status": "disabled"}


@pytest.mark.parametrize("bad", ["ftp://x/y", "javascript:alert(1)", "http://", "not a url", "file:///etc/passwd"])
def test_invalid_url_rejected(bad):
    with pytest.raises(ValueError):
        validate_webhook_url(bad)
    d = AlertDispatcher(url=bad)
    assert not d.enabled and d.config_error
    ev = _event()
    d.submit(ev)
    assert ev["delivery"]["status"] == "disabled"


def test_env_var_is_the_only_source(monkeypatch, receiver):
    monkeypatch.setenv(ENV_WEBHOOK, receiver.url)
    d = AlertDispatcher()
    assert d.enabled and d.url == receiver.url


def test_delivery_ok_payload(receiver):
    d = AlertDispatcher(url=receiver.url)
    ev = _event()
    d.submit(ev, run_id="run_20260101_000000")
    assert d.flush(5)
    assert ev["delivery"] == {"status": "ok", "http_status": 200}
    assert receiver.bodies == [
        {"run_id": "run_20260101_000000", "stage": "WARNING", "score": 0.61,
         "ts": 1700000000.0, "count": 42}
    ]
    assert receiver.headers[0]["Content-Type"] == "application/json"


def test_http_error_recorded():
    r = Receiver(status=500)
    try:
        d = AlertDispatcher(url=r.url)
        ev = _event()
        d.submit(ev)
        assert d.flush(5)
        assert ev["delivery"] == {"status": "error", "http_status": 500}
    finally:
        r.close()


def test_connection_refused_recorded():
    r = Receiver()
    url = r.url
    r.close()  # nothing listens on this port any more
    d = AlertDispatcher(url=url, timeout=2)
    ev = _event()
    d.submit(ev)
    assert d.flush(8)
    assert ev["delivery"]["status"] == "error" and ev["delivery"]["error"]


def test_slow_receiver_does_not_block_and_times_out():
    r = Receiver(delay=1.5)
    try:
        d = AlertDispatcher(url=r.url, timeout=0.3)
        events = [_event() for _ in range(5)]
        t0 = time.perf_counter()
        for e in events:
            d.submit(e)
        assert time.perf_counter() - t0 < 0.1  # submit only enqueues
        assert events[-1]["delivery"]["status"] in ("pending", "error")
        assert d.flush(15)
        assert all(e["delivery"]["status"] == "error" for e in events)
        assert "timed out" in events[0]["delivery"]["error"].lower() or "timeout" in events[0]["delivery"]["error"].lower()
    finally:
        r.close()


def test_queue_full_drops_instead_of_blocking(monkeypatch):
    import src.alerts as alerts

    monkeypatch.setattr(alerts, "QUEUE_SIZE", 2)
    d = AlertDispatcher(url="http://127.0.0.1:9/x")
    d._ensure_worker = lambda: None  # no consumer: queue fills up
    evs = [_event() for _ in range(4)]
    for e in evs:
        d.submit(e)
    assert [e["delivery"]["status"] for e in evs] == ["pending", "pending", "dropped", "dropped"]


# --- session hook ---------------------------------------------------------------------


class _StubDetector:
    info = DetectorInfo("openvino", "stub", "CPU")

    def predict(self, frame, *, conf, iou, imgsz, max_det):
        return Detections.empty()


class _FakeRisk:
    """Alternates NORMAL -> WARNING -> CRITICAL every 3 evaluations."""

    def __init__(self):
        self.n = 0

    def evaluate(self, metrics):
        stage = ["NORMAL", "WARNING", "CRITICAL"][(self.n // 3) % 3]
        self.n += 1
        return {"alert_name": stage, "risk_score_sma": 0.5}


def _run(mgr, clip):
    assert "error" not in mgr.start_session(str(clip), "file")
    deadline = time.time() + 60
    while time.time() < deadline and mgr.status == STATUS_RUNNING:
        time.sleep(0.05)
    return mgr.run_dir


def test_session_records_delivery_on_events(tmp_path, monkeypatch, receiver):
    monkeypatch.setattr(sm, "StampedeRiskClassifier", _FakeRisk)
    clip = write_crowd_clip(tmp_path / "c.mp4", frames=30, fps=10, width=320, height=180, people=5)
    mgr = sm.SessionManager(detector=_StubDetector(), alert_dispatcher=AlertDispatcher(url=receiver.url))
    run_dir = _run(mgr, clip)
    try:
        assert mgr.status == STATUS_COMPLETED, mgr.last_error
        assert len(mgr.event_log) >= 2
        assert all(e["delivery"] == {"status": "ok", "http_status": 200} for e in mgr.event_log)
        assert [b["stage"] for b in receiver.bodies] == [e["stage"] for e in mgr.event_log]
        assert all(b["run_id"] == mgr.run_id for b in receiver.bodies)
        summary = json.loads((run_dir / "summary.json").read_text())
        assert all(e["delivery"]["status"] == "ok" for e in summary["events"])
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def test_session_without_webhook_marks_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "StampedeRiskClassifier", _FakeRisk)
    clip = write_crowd_clip(tmp_path / "c.mp4", frames=30, fps=10, width=320, height=180, people=5)
    mgr = sm.SessionManager(detector=_StubDetector())
    run_dir = _run(mgr, clip)
    try:
        assert mgr.event_log and all(e["delivery"] == {"status": "disabled"} for e in mgr.event_log)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
