"""Upload -> session -> artifacts over HTTP.

The deterministic tests stub the detector (fixed boxes inside and outside the ROI); the real-model
test only checks that the real OpenVINO model runs end to end and writes every artifact."""
import csv
import json
import shutil
import time

import cv2
import numpy as np
import pytest

import src.server as srv
from src.contracts import DetectorInfo, Detections
from test_server import multipart, post_json, raw_request, get_json

pytestmark = pytest.mark.slow

class StubDetector:
    """Returns the same 20x24 head boxes (conf 0.9) for every frame."""

    def __init__(self, centers, size=(20.0, 24.0)):
        c = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
        w, h = size
        self.boxes = np.stack([c[:, 0] - w / 2, c[:, 1] - h / 2, c[:, 0] + w / 2, c[:, 1] + h / 2], axis=1)
        self.info = DetectorInfo(backend="openvino", model_path="stub", device="CPU")
        self.calls = 0

    def predict(self, frame_bgr, *, conf, iou, imgsz, max_det):
        self.calls += 1
        return Detections(self.boxes.copy(), np.full(len(self.boxes), 0.9, np.float32))


LEFT_HALF = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]
TINY_CORNER = [[0.90, 0.90], [0.95, 0.90], [0.95, 0.95], [0.90, 0.95]]


@pytest.fixture
def clean_session(monkeypatch, tmp_path):
    """Isolated upload dir, no leftover ROI/detector, and run folders removed afterwards."""
    sess = srv.GLOBAL_SESSION
    monkeypatch.setattr(srv, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()
    sess.stop_session()
    sess.set_roi(None)
    runs_before = {p.name for p in srv.RUNS_DIR.iterdir()}
    saved = (sess.detector, sess._detector_injected)
    yield sess
    sess.stop_session()
    sess.set_roi(None)
    sess.detector, sess._detector_injected = saved
    for p in srv.RUNS_DIR.iterdir():
        if p.name not in runs_before:
            shutil.rmtree(p, ignore_errors=True)


def upload(addr, video):
    headers, body = multipart("clip.mp4", video.read_bytes())
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 200
    return json.loads(payload)


def run_to_completion(addr, filepath, roi=None, timeout=90.0):
    req = {"source": filepath, "source_type": "file"}
    if roi:
        req["roi_polygon"] = roi
    status, body = post_json(addr, "/api/session/start", req)
    assert status == 200, body
    deadline = time.time() + timeout
    state = {}
    while time.time() < deadline:
        state = get_json(addr, "/api/state")[1]
        if state["status"] in ("COMPLETED", "ERROR"):
            break
        time.sleep(0.3)
    assert state["status"] == "COMPLETED", state.get("error") or state
    return body["run_id"], state


def read_csv(run_id):
    with open(srv.RUNS_DIR / run_id / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def test_stub_pipeline_artifacts_and_roi(http_server, clean_session, synthetic_video):
    stub = StubDetector([(40, 60), (100, 120), (220, 60), (260, 130)])  # two left, two right of x=160
    clean_session.model = stub
    info = upload(http_server, synthetic_video)
    assert info["resolution"] == "320x180"

    run_id, state = run_to_completion(http_server, info["filename"], roi=LEFT_HALF)
    run_dir = srv.RUNS_DIR / run_id
    for name in ("log.csv", "summary.json", "count_moving_average.png", "output_dynamics.mp4"):
        assert (run_dir / name).exists(), name

    rows = read_csv(run_id)
    assert len(rows) >= 5 and stub.calls == len(rows)
    header = list(rows[0].keys())
    assert header[0] == "time_sec" and "count" in header and "alert_name" in header
    print(f"CSV_COLUMNS={len(header)}")
    # Only the two heads inside the ROI are counted, on every logged row.
    assert {int(r["count"]) for r in rows} == {2}

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for key in ("run_id", "backend", "source", "frames", "inferences", "peak_crowd", "max_risk",
                "final_stage", "events", "elapsed_sec"):
        assert key in summary
    assert summary["run_id"] == run_id and summary["frames"] == 30
    assert summary["inferences"] == len(rows)

    cap = cv2.VideoCapture(str(run_dir / "output_dynamics.mp4"))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert abs(n - 30) <= 3
    assert (run_dir / "count_moving_average.png").stat().st_size > 1000

    # Served through the API
    status, headers, body = raw_request(http_server, "GET", f"/api/runs/{run_id}/download/csv")
    assert status == 200 and body.startswith(b"time_sec")
    assert any(r["run_id"] == run_id for r in get_json(http_server, "/api/runs")[1])


def test_stub_pipeline_roi_excludes_all_boxes(http_server, clean_session, synthetic_video):
    clean_session.model = StubDetector([(40, 60), (100, 120), (220, 60), (260, 130)])
    info = upload(http_server, synthetic_video)
    run_id, _ = run_to_completion(http_server, info["filename"], roi=TINY_CORNER)
    rows = read_csv(run_id)
    assert rows and {int(r["count"]) for r in rows} == {0}


def test_stub_pipeline_without_roi_counts_everything(http_server, clean_session, synthetic_video):
    clean_session.model = StubDetector([(40, 60), (100, 120), (220, 60), (260, 130)])
    info = upload(http_server, synthetic_video)
    run_id, _ = run_to_completion(http_server, info["filename"])
    assert {int(r["count"]) for r in read_csv(run_id)} == {4}


def test_real_model_pipeline_writes_artifacts(http_server, clean_session, synthetic_video):
    """Real OpenVINO model on the synthetic clip. Detections on synthetic frames are not asserted."""
    clean_session.detector = None
    clean_session._detector_injected = False
    info = upload(http_server, synthetic_video)
    run_id, state = run_to_completion(http_server, info["filename"], roi=LEFT_HALF)
    run_dir = srv.RUNS_DIR / run_id
    for name in ("log.csv", "summary.json", "count_moving_average.png", "output_dynamics.mp4"):
        assert (run_dir / name).exists(), name
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["backend"] == "openvino" and summary["inferences"] > 0
    assert len(read_csv(run_id)) == summary["inferences"]
