"""Review-driven hardening: source validation, ROI, streaming uploads, hosted caps, redaction."""
import io
import json

import pytest

import src.server as srv
from test_server import get_json, multipart, post_json, raw_request


@pytest.fixture
def addr(http_server):
    return http_server


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    up, runs, vids = tmp_path / "uploads", tmp_path / "runs", tmp_path / "videos"
    for d in (up, runs, vids):
        d.mkdir()
    monkeypatch.setattr(srv, "UPLOAD_DIR", up)
    monkeypatch.setattr(srv, "RUNS_DIR", runs)
    monkeypatch.setattr(srv, "SAMPLE_VIDEO_DIR", vids)
    return up, runs, vids


@pytest.fixture
def idle(monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "IDLE")
    started = []

    def fake_start(source, source_type="file", custom_params=None):
        started.append((source, source_type, custom_params))
        return {"status": "started", "run_id": "run_20260101_000000", "max_runtime": 1}

    monkeypatch.setattr(srv.GLOBAL_SESSION, "start_session", fake_start)
    monkeypatch.setattr(srv.GLOBAL_SESSION, "config", dict(srv.GLOBAL_SESSION.config))
    monkeypatch.setattr(srv, "storage_problem", lambda extra_bytes=0: None)
    return started


# -- live source validation (no local paths through rtsp/youtube/webcam) --------

@pytest.mark.parametrize("stype,source", [
    ("rtsp", "main.py"), ("rtsp", "/etc/passwd"), ("rtsp", "C:/Windows/win.ini"),
    ("rtsp", "file:///etc/passwd"), ("rtsp", "ftp://example.com/x"), ("rtsp", "rtsp://"),
    ("rtsp", "http://"), ("rtsp", 5), ("rtsp", None), ("rtsp", "rtsp://a b/x"),
    ("youtube", "main.py"), ("youtube", "rtsp://cam/x"), ("youtube", "https://evil.example/watch?v=1"),
    ("youtube", "https://notyoutube.com/x"), ("youtube", "http://127.0.0.1/x"),
    ("webcam", "main.py"), ("webcam", "-1"), ("webcam", "9999"), ("webcam", True), ("webcam", "1.5"),
])
def test_live_source_validation_rejects(addr, idle, stype, source):
    status, body = post_json(addr, "/api/session/start", {"source": source, "source_type": stype})
    assert status == 400 and "error" in body
    assert idle == []


@pytest.mark.parametrize("stype,source,expected", [
    ("rtsp", "rtsp://cam.example.com:554/stream", "rtsp://cam.example.com:554/stream"),
    ("rtsp", "https://cam.example.com/live.m3u8", "https://cam.example.com/live.m3u8"),
    ("youtube", "https://www.youtube.com/watch?v=abc", "https://www.youtube.com/watch?v=abc"),
    ("youtube", "https://youtu.be/abc", "https://youtu.be/abc"),
    ("webcam", "0", 0), ("webcam", 1, 1),
])
def test_live_source_validation_accepts(addr, idle, stype, source, expected):
    status, body = post_json(addr, "/api/session/start", {"source": source, "source_type": stype})
    assert status == 200
    assert idle[0][0] == expected and idle[0][1] == stype


@pytest.mark.parametrize("host", ["127.0.0.1", "10.1.2.3", "192.168.0.9", "169.254.169.254", "localhost",
                                  "[::1]", "0.0.0.0", "172.16.5.5"])
def test_block_private_sources(addr, idle, monkeypatch, host):
    monkeypatch.setenv("CROWDSHIELD_BLOCK_PRIVATE_SOURCES", "1")
    for url in (f"rtsp://{host}/x", f"http://{host}:8080/x"):
        status, body = post_json(addr, "/api/session/start", {"source": url, "source_type": "rtsp"})
        assert status == 400 and "public" in body["error"], url
    assert idle == []


def test_block_private_allows_public_ip_and_default_is_off(addr, idle, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_BLOCK_PRIVATE_SOURCES", "1")
    assert post_json(addr, "/api/session/start", {"source": "rtsp://8.8.8.8/x", "source_type": "rtsp"})[0] == 200
    monkeypatch.delenv("CROWDSHIELD_BLOCK_PRIVATE_SOURCES")
    assert post_json(addr, "/api/session/start", {"source": "rtsp://127.0.0.1/x", "source_type": "rtsp"})[0] == 200


def test_block_private_unresolvable_host_rejected(monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_BLOCK_PRIVATE_SOURCES", "1")

    def fail(*a, **k):
        raise OSError("nope")

    monkeypatch.setattr(srv.socket, "getaddrinfo", fail)
    assert srv.validate_source("rtsp", "rtsp://does-not-resolve.example/x")[0] is None


def test_block_private_checks_every_resolved_address(monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_BLOCK_PRIVATE_SOURCES", "1")
    fake = [(0, 0, 0, "", ("8.8.8.8", 0)), (0, 0, 0, "", ("10.0.0.1", 0))]
    monkeypatch.setattr(srv.socket, "getaddrinfo", lambda *a, **k: fake)
    assert srv.validate_source("rtsp", "rtsp://mixed.example/x")[0] is None


# -- ROI -------------------------------------------------------------------------

@pytest.mark.parametrize("roi", [
    [[0, 0], [1, 0]], [[0, 0], [1, 0], [2, 1]], [[0, 0], [1, 0], [-0.1, 1]], [[0, 0], [1, 0], ["a", 1]],
    [[0, 0], [1, 0], [0.5]], [[0, 0], [1, 0], [0.5, 0.5, 0.5]], "square", 5, {"a": 1},
    [[0, 0], [1, 0], [True, 1]], [[0, 0], [1, 0], [None, 1]],
])
def test_roi_validation_400_on_start_and_config(addr, idle, roi):
    status, body = post_json(addr, "/api/session/start", {"source": "0", "source_type": "webcam", "roi_polygon": roi})
    assert status == 400 and "roi_polygon" in body["error"]
    status, body = post_json(addr, "/api/config", {"roi_polygon": roi})
    assert status == 400 and idle == []


def test_roi_nan_rejected_via_raw_json(addr, idle):
    raw = b'{"source":"0","source_type":"webcam","roi_polygon":[[0,0],[1,0],[NaN,1]]}'
    status, body = post_json(addr, "/api/session/start", raw_body=raw)
    assert status == 400


def test_roi_start_always_applies_and_null_clears(addr, idle, monkeypatch):
    calls = []
    monkeypatch.setattr(srv.GLOBAL_SESSION, "set_roi", lambda pts: calls.append(pts))
    tri = [[0, 0], [1, 0], [0.5, 1]]
    base = {"source": "0", "source_type": "webcam"}
    post_json(addr, "/api/session/start", {**base, "roi_polygon": tri})
    post_json(addr, "/api/session/start", {**base, "roi_polygon": None})
    post_json(addr, "/api/session/start", {**base, "roi_polygon": []})
    post_json(addr, "/api/session/start", base)
    assert calls == [[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], None, None, None]


def test_roi_not_touched_when_busy(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "RUNNING")
    calls = []
    monkeypatch.setattr(srv.GLOBAL_SESSION, "set_roi", lambda pts: calls.append(pts))
    status, _ = post_json(addr, "/api/session/start",
                          {"source": "0", "source_type": "webcam", "roi_polygon": [[0, 0], [1, 0], [0.5, 1]]})
    assert status == 409 and calls == []


def test_live_roi_via_config_and_state(addr, monkeypatch):
    sess = srv.GLOBAL_SESSION
    monkeypatch.setattr(sess, "roi_polygon", None)
    tri = [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]
    status, body = post_json(addr, "/api/config", {"roi_polygon": tri})
    assert status == 200 and body["roi_polygon"] == tri
    assert get_json(addr, "/api/state")[1]["roi_polygon"] == tri
    status, body = post_json(addr, "/api/config", {"roi_polygon": None})
    assert status == 200 and body["roi_polygon"] is None
    assert get_json(addr, "/api/state")[1]["roi_polygon"] is None


def test_handler_errors_become_json_500(addr, monkeypatch):
    def boom():
        raise RuntimeError("kaboom")

    monkeypatch.setattr(srv.GLOBAL_SESSION, "pause_session", boom)
    status, headers, body = raw_request(addr, "POST", "/api/session/pause", headers={"Content-Length": "0"})
    assert status == 500 and json.loads(body)["error"]
    assert b"kaboom" not in body


# -- uploads ---------------------------------------------------------------------

def test_stream_parser_roundtrip_and_chunk_boundaries(tmp_path):
    payload = bytes(range(256)) * 700 + b"\r\n--cstestboundary-looking-data\r\n" + b"x" * 70000
    _, body = multipart("a.mp4", payload)
    boundary = b"----cstestboundary"
    pre = b"--" + boundary + b'\r\nContent-Disposition: form-data; name="note"\r\n\r\nhello\r\n'
    for data in (body, pre + body + b"epilogue"):
        out = tmp_path / "o.bin"
        name, n = srv.stream_multipart_file(io.BytesIO(data), len(data), boundary, out)
        assert name == "a.mp4" and n == len(payload) and out.read_bytes() == payload


def test_stream_parser_errors_remove_partial_file(tmp_path):
    boundary = b"----cstestboundary"
    out = tmp_path / "o.bin"
    _, body = multipart("a.mp4", b"x" * 1000)
    truncated = body[:500]
    with pytest.raises(srv.UploadError):
        srv.stream_multipart_file(io.BytesIO(truncated), len(truncated), boundary, out)
    assert not out.exists()
    with pytest.raises(srv.UploadError):
        srv.stream_multipart_file(io.BytesIO(b"junk"), 4, boundary, out)
    _, body = multipart("a.exe", b"MZ")
    with pytest.raises(srv.UploadError):
        srv.stream_multipart_file(io.BytesIO(body), len(body), boundary, out)
    assert not out.exists()


def test_upload_memory_stays_bounded(addr, dirs):
    import tracemalloc
    content = b"\x00" * (30 * 1024 * 1024)
    headers, body = multipart("big.mp4", content)
    tracemalloc.start()
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert status == 400                       # zeros are not a video: rejected and deleted
    assert not list(dirs[0].iterdir())         # no leftovers, including the temp part file
    # The client-side body (~30 MB) was allocated before tracing started; the server must not
    # buffer or copy it. Peak counts only allocations made while the request was handled.
    assert peak < 10 * 1024 * 1024, f"peak {peak / 1e6:.1f} MB"


def test_upload_unreadable_video_deleted(addr, dirs):
    headers, body = multipart("fake.mp4", b"this is not a video at all" * 100)
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 400 and "readable" in json.loads(payload)["error"]
    assert not list(dirs[0].iterdir())


def test_upload_response_has_no_server_path(addr, dirs, synthetic_video):
    headers, body = multipart("clip.mp4", synthetic_video.read_bytes())
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    info = json.loads(payload)
    assert status == 200 and "filepath" not in info
    assert str(dirs[0]) not in payload.decode()
    assert info["filename"].endswith("_clip.mp4")


def test_file_source_accepts_stored_name_only_inside_uploads(dirs):
    up, _, _ = dirs
    (up / "ab_clip.mp4").write_bytes(b"x")
    assert srv.resolve_file_source("ab_clip.mp4") == (up / "ab_clip.mp4").resolve()
    assert srv.resolve_file_source("../ab_clip.mp4") is None
    assert srv.resolve_file_source("missing.mp4") is None


def test_upload_rejected_when_disk_full(addr, dirs, monkeypatch):
    monkeypatch.setattr(srv, "storage_problem", lambda extra_bytes=0: "Insufficient disk space")
    headers, body = multipart("clip.mp4", b"abc")
    status, _, _ = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 507


# -- hosted caps -----------------------------------------------------------------

def test_disk_guard_blocks_start(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "IDLE")
    monkeypatch.setattr(srv.shutil, "disk_usage", lambda p: type("U", (), {"free": 100 * 1024 * 1024})())
    status, body = post_json(addr, "/api/session/start", {"source": "0", "source_type": "webcam"})
    assert status == 507 and body["error"] == "insufficient_storage" and "disk" in body["detail"]


def test_runs_size_cap(monkeypatch, dirs):
    _, runs, _ = dirs
    (runs / "run_20260101_000000").mkdir()
    (runs / "run_20260101_000000" / "log.csv").write_bytes(b"x" * (2 * 1024 * 1024))
    monkeypatch.setattr(srv.shutil, "disk_usage", lambda p: type("U", (), {"free": 10 ** 12})())
    assert srv.storage_problem() is None
    monkeypatch.setenv("CROWDSHIELD_MAX_RUNS_MB", "1")
    assert "CROWDSHIELD_MAX_RUNS_MB" in srv.storage_problem()


def test_record_live_disabled_forces_no_video_for_live_only(addr, idle, dirs, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_RECORD_LIVE", "0")
    monkeypatch.setattr(srv, "_SAVED_RECORD_FLAG", None)
    srv.GLOBAL_SESSION.config["SAVE_LIVE_VIDEO"] = True
    post_json(addr, "/api/session/start",
              {"source": "rtsp://cam.example.com/x", "source_type": "rtsp", "params": {"SAVE_LIVE_VIDEO": True}})
    assert idle[-1][2]["SAVE_LIVE_VIDEO"] is False
    (dirs[0] / "zz_clip.mp4").write_bytes(b"x")       # a later file session gets the old preference back
    post_json(addr, "/api/session/start", {"source": "zz_clip.mp4", "source_type": "file"})
    assert idle[-1][2] == {"SAVE_LIVE_VIDEO": True}


def test_record_live_default_leaves_params_alone(addr, idle, monkeypatch):
    monkeypatch.delenv("CROWDSHIELD_RECORD_LIVE", raising=False)
    post_json(addr, "/api/session/start", {"source": "rtsp://cam.example.com/x", "source_type": "rtsp"})
    assert idle[-1][2] is None


def test_record_live_disabled_blocks_reenable_during_live(addr, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_RECORD_LIVE", "0")
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "RUNNING")
    monkeypatch.setattr(srv.GLOBAL_SESSION, "active_source_type", "rtsp")
    monkeypatch.setattr(srv.GLOBAL_SESSION, "config", dict(srv.GLOBAL_SESSION.config))
    status, body = post_json(addr, "/api/config", {"params": {"SAVE_LIVE_VIDEO": True}})
    assert "SAVE_LIVE_VIDEO" in body["rejected"]


# -- redaction -------------------------------------------------------------------

def test_redact_helpers():
    assert srv.redact_source("file:C:\\srv\\data\\uploads\\ab_clip.mp4") == "file:ab_clip.mp4"
    assert srv.redact_source("file:/srv/data/uploads/ab_clip.mp4") == "file:ab_clip.mp4"
    assert srv.redact_source("rtsp:rtsp://user:pw@10.0.0.5:554/a/b?token=zzz") == "rtsp:rtsp://10.0.0.5:554/a/b"
    assert srv.redact_source("webcam:0") == "webcam:0"
    assert "pw" not in srv.redact_text("Could not open rtsp source: rtsp://user:pw@host/x")


def test_runs_and_summary_download_redact_source(addr, dirs):
    _, runs, _ = dirs
    rid = "run_20260101_120000"
    (runs / rid).mkdir()
    summary = {"run_id": rid, "source": "rtsp:rtsp://u:secret@cam.example.com/x?k=v",
               "error": "bad rtsp://u:secret@h/x"}
    (runs / rid / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    status, body = get_json(addr, "/api/runs")
    assert body[0]["source"] == "rtsp:rtsp://cam.example.com/x" and "secret" not in json.dumps(body)
    status, _, raw = raw_request(addr, "GET", f"/api/runs/{rid}/download/summary")
    assert status == 200 and b"secret" not in raw and b"cam.example.com" in raw


def test_state_error_is_redacted(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "last_error", "failed rtsp://u:secret@h/x", raising=False)
    status, body = get_json(addr, "/api/state")
    assert "secret" not in json.dumps(body)


def test_log_redacts_query_string(addr, capfd):
    raw_request(addr, "GET", "/api/state?token=supersecret")
    err = capfd.readouterr().err
    assert "supersecret" not in err and "/api/state?..." in err


# -- runtime cap env (subprocess: read at import) --------------------------------

def test_max_runtime_env_clamps_default_and_schema_max():
    import os
    import subprocess
    import sys
    code = ("import src.config as C, src.config_schema as s;"
            "p=s.PARAM_SCHEMA['MAX_RUNTIME_SEC'];"
            "print(C.MAX_RUNTIME_SEC,p['default'],p['max'],p['min']);"
            "print(sorted(s.validate_and_sanitize({'MAX_RUNTIME_SEC':900}).items()))")
    env = {**os.environ, "CROWDSHIELD_MAX_RUNTIME_SEC": "300"}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(srv.ROOT_DIR),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    line1, line2 = out.stdout.strip().splitlines()
    assert line1 == "300.0 300.0 300.0 30.0" and line2 == "[]"
    env.pop("CROWDSHIELD_MAX_RUNTIME_SEC")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(srv.ROOT_DIR),
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.splitlines()[0] == "86400.0 86400.0 864000.0 30.0"
