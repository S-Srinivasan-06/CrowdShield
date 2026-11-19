"""HTTP server tests: hardening (B1), state keys (B4). Raw sockets are used so the client
does not normalise paths such as /../main.py."""
import json
import socket

import pytest

import src.server as srv


def raw_request(addr, method, path, headers=None, body=b""):
    """Send a request line exactly as given. Returns (status, headers_dict, body_bytes)."""
    host, port = addr
    hdrs = {"Host": f"{host}:{port}", "Connection": "close"}
    hdrs.update(headers or {})
    if body and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall(head.encode("latin-1"))
        try:
            s.sendall(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        chunks = []
        try:
            while True:
                c = s.recv(65536)
                if not c:
                    break
                chunks.append(c)
        except ConnectionResetError:
            pass
    data = b"".join(chunks)
    head_b, _, payload = data.partition(b"\r\n\r\n")
    lines = head_b.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    out = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        out[k.strip().lower()] = v.strip()
    return status, out, payload


def get_json(addr, path, **kw):
    status, headers, body = raw_request(addr, "GET", path, **kw)
    return status, json.loads(body.decode("utf-8"))


def post_json(addr, path, obj=None, raw_body=None, content_type="application/json"):
    body = raw_body if raw_body is not None else json.dumps(obj or {}).encode("utf-8")
    headers = {"Content-Type": content_type} if content_type else {}
    status, _, payload = raw_request(addr, "POST", path, headers=headers, body=body)
    return status, json.loads(payload.decode("utf-8"))


def multipart(filename, content, field="file"):
    boundary = "----cstestboundary"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    return {"Content-Type": f"multipart/form-data; boundary={boundary}"}, body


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


# -- Path traversal -----------------------------------------------------------

TRAVERSAL_PATHS = [
    "/../main.py",
    "/web/../main.py",
    "/%2e%2e/main.py",
    "/%2E%2E/main.py",
    "/web/..%2fmain.py",
    "/web/%2e%2e/main.py",
    "/..%5cmain.py",
    "/web/..%5c..%5cmain.py",
    "/../../../../../../../../windows/win.ini",
    "/web/../src/server.py",
    "/src/server.py",
    "/main.py",
    "//main.py",
    "/%252e%252e/main.py",
    "/web/index.html/../../main.py",
    "/C:/Windows/win.ini",
    "/web/C:/Windows/win.ini",
    "/%00/main.py",
]


@pytest.mark.parametrize("path", TRAVERSAL_PATHS)
def test_static_traversal_blocked(addr, path):
    status, _, body = raw_request(addr, "GET", path)
    assert status in (404, 400)
    assert b"start_server" not in body
    assert b"[fonts]" not in body


def test_index_still_served(addr):
    for p in ("/", "/web/index.html", "/index.html"):
        status, headers, body = raw_request(addr, "GET", p)
        assert status == 200
        assert b"<html" in body.lower()


def test_resolve_static_contains_to_web():
    assert srv.resolve_static("/index.html") == (srv.WEB_DIR / "index.html").resolve()
    assert srv.resolve_static("/web/index.html") == (srv.WEB_DIR / "index.html").resolve()
    assert srv.resolve_static("/../main.py") is None
    assert srv.resolve_static("/web/..%2fmain.py") is None
    assert srv.resolve_static("/nope.txt") is None
    assert srv.resolve_static("/") is None


# -- Run ids and artifacts ----------------------------------------------------

@pytest.mark.parametrize("run_id", ["x", "run_1", "run_20260101_1200", "..", "run_20260101_120000x", "run_%2e%2e"])
def test_bad_run_id_rejected(addr, run_id):
    status, _, _ = raw_request(addr, "GET", f"/api/runs/{run_id}/download/csv")
    assert status == 400
    status, _, _ = raw_request(addr, "POST", f"/api/runs/{run_id}/delete")
    assert status == 400


def test_download_traversal_in_artifact(addr, dirs):
    status, _, body = raw_request(addr, "GET", "/api/runs/run_20260101_120000/download/..%2f..%2fmain.py")
    assert status in (400, 404)
    assert b"start_server" not in body
    status, _, _ = raw_request(addr, "GET", "/api/runs/run_20260101_120000/download/csv/../../x")
    assert status == 400


def test_download_artifact_and_delete(addr, dirs):
    _, runs, _ = dirs
    rid = "run_20260101_120000"
    (runs / rid).mkdir()
    (runs / rid / "log.csv").write_bytes(b"a,b\n1,2\n")
    status, headers, body = raw_request(addr, "GET", f"/api/runs/{rid}/download/csv")
    assert status == 200 and body == b"a,b\n1,2\n"
    assert rid in headers["content-disposition"]
    status, _, _ = raw_request(addr, "GET", f"/api/runs/{rid}/download/secret")
    assert status == 404
    status, _, _ = raw_request(addr, "GET", f"/api/runs/{rid}/download/plot")
    assert status == 404  # valid artifact name but file missing
    status, body = post_json(addr, f"/api/runs/{rid}/delete", {})
    assert status == 200 and not (runs / rid).exists()
    status, _ = post_json(addr, f"/api/runs/{rid}/delete", {})
    assert status == 404


# -- Uploads ------------------------------------------------------------------

def test_upload_oversized_413(addr, dirs, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_MAX_UPLOAD_MB", "1")
    headers, body = multipart("big.mp4", b"\0" * (2 * 1024 * 1024))
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 413
    assert not list(dirs[0].iterdir())


def test_upload_rejects_extension(addr, dirs):
    headers, body = multipart("evil.exe", b"MZ")
    status, _, _ = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 400
    assert not list(dirs[0].iterdir())


def test_upload_stores_inside_upload_dir(addr, dirs, synthetic_video):
    headers, body = multipart("../../evil name.MP4", synthetic_video.read_bytes())
    status, _, payload = raw_request(addr, "POST", "/api/upload", headers=headers, body=body)
    assert status == 200
    info = json.loads(payload)
    files = list(dirs[0].iterdir())
    assert len(files) == 1
    assert files[0].parent == dirs[0]
    assert info["filename"] == files[0].name and info["filename"].endswith(".mp4")
    assert info["resolution"] == "320x180"
    assert "filepath" not in info and srv.resolve_file_source(info["filename"]) == files[0].resolve()


def test_upload_requires_multipart(addr, dirs):
    status, _ = post_json(addr, "/api/upload", {"a": 1})
    assert status == 400


# -- JSON parsing / session start ---------------------------------------------

def test_session_start_invalid_json_400(addr):
    status, body = post_json(addr, "/api/session/start", raw_body=b"{not json")
    assert status == 400 and "JSON" in body["error"]
    status, body = post_json(addr, "/api/session/start", raw_body=b"[1, 2]")
    assert status == 400


def test_session_start_invalid_json_without_content_type(addr):
    status, body = post_json(addr, "/api/session/start", raw_body=b"{nope", content_type=None)
    assert status == 400


@pytest.mark.parametrize("source", ["main.py", "../main.py", "C:/Windows/win.ini", 0, None, "", "data/runs/../../main.py"])
def test_file_source_outside_allowed_dirs_400(addr, dirs, source):
    status, body = post_json(addr, "/api/session/start", {"source": source, "source_type": "file"})
    assert status == 400
    assert "uploaded file" in body["error"]


def test_file_source_abs_path_of_main_py_400(addr, dirs):
    status, _ = post_json(addr, "/api/session/start", {"source": str(srv.ROOT_DIR / "main.py"), "source_type": "file"})
    assert status == 400


def test_resolve_file_source_allows_uploads_and_videos(dirs):
    up, _, vids = dirs
    (up / "a.mp4").write_bytes(b"x")
    (vids / "b.mp4").write_bytes(b"x")
    assert srv.resolve_file_source(str(up / "a.mp4")) is not None
    assert srv.resolve_file_source(str(vids / "b.mp4")) is not None
    assert srv.resolve_file_source(str(up / "missing.mp4")) is None
    assert srv.resolve_file_source(str(up / ".." / "runs")) is None


def test_unknown_source_type_400(addr):
    status, _ = post_json(addr, "/api/session/start", {"source": "x", "source_type": "bogus"})
    assert status == 400


def test_busy_returns_409(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "RUNNING")
    status, body = post_json(addr, "/api/session/start", {"source": "x", "source_type": "rtsp"})
    assert status == 409 and body["error"] == "busy"


def test_config_post_parsed_without_content_type(addr, cfg_restore, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "config", dict(srv.GLOBAL_SESSION.config))
    status, body = post_json(addr, "/api/config", {"params": {"RISK_COUNT_FLOOR": 12}}, content_type=None)
    assert status == 200
    assert body["config"]["RISK_COUNT_FLOOR"] == 12


def test_config_invalid_json_400(addr):
    status, _ = post_json(addr, "/api/config", raw_body=b"{{")
    assert status == 400


# -- Health, state, CORS, token -----------------------------------------------

def test_health(addr):
    status, body = get_json(addr, "/api/health")
    assert status == 200 and body["ok"] is True
    assert isinstance(body["model_loaded"], bool)
    assert isinstance(body["backend"], str) and body["backend"]


def test_state_has_ingest_keys(addr):
    status, body = get_json(addr, "/api/state")
    assert status == 200
    for key in ("status", "events", "metrics", "config", "last_error", "reconnects", "backend"):
        assert key in body
    assert isinstance(body["reconnects"], int)


def test_state_reads_session_attributes(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "last_error", "boom", raising=False)
    monkeypatch.setattr(srv.GLOBAL_SESSION, "reconnects", 3, raising=False)
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "ERROR")
    status, body = get_json(addr, "/api/state")
    assert body["last_error"] == "boom" and body["reconnects"] == 3 and body["error"] == "boom"


def test_unknown_api_404(addr):
    status, _ = get_json(addr, "/api/nope")
    assert status == 404


def test_cors_same_origin_only(addr, monkeypatch):
    monkeypatch.delenv("CROWDSHIELD_CORS_ORIGINS", raising=False)
    status, headers, _ = raw_request(addr, "GET", "/api/state", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in headers
    status, headers, _ = raw_request(addr, "OPTIONS", "/api/config", headers={"Origin": "http://evil.example"})
    assert status == 204 and "access-control-allow-origin" not in headers


def test_cors_allowlist_env(addr, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_CORS_ORIGINS", "http://good.example, http://other.example")
    _, headers, _ = raw_request(addr, "GET", "/api/state", headers={"Origin": "http://good.example"})
    assert headers["access-control-allow-origin"] == "http://good.example"
    _, headers, _ = raw_request(addr, "GET", "/api/state", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in headers


def test_token_off_by_default(addr, monkeypatch):
    monkeypatch.delenv("CROWDSHIELD_TOKEN", raising=False)
    assert get_json(addr, "/api/state")[0] == 200


def test_token_required_when_set(addr, monkeypatch):
    monkeypatch.setenv("CROWDSHIELD_TOKEN", "s3cret")
    assert get_json(addr, "/api/state")[0] == 401
    assert get_json(addr, "/api/runs")[0] == 401
    assert get_json(addr, "/api/state", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert get_json(addr, "/api/state", headers={"Authorization": "Bearer s3cret"})[0] == 200
    assert get_json(addr, "/api/state?token=s3cret")[0] == 200
    assert get_json(addr, "/api/state?token=nope")[0] == 401
    assert post_json(addr, "/api/session/stop", {})[0] == 401
    assert get_json(addr, "/api/health")[0] == 200
    assert raw_request(addr, "GET", "/")[0] == 200  # static shell stays public
    assert raw_request(addr, "GET", "/video")[0] == 401


def test_client_frame_dropped_when_idle(addr):
    status, body = post_json(addr, "/api/client_frame", raw_body=b"\xff\xd8fakejpeg", content_type="image/jpeg")
    assert status == 200 and body["status"] in ("dropped", "ok")


# -- Backend selection (B6) ---------------------------------------------------

def test_backends_lists_both_and_active(addr):
    status, body = get_json(addr, "/api/backends")
    assert status == 200
    assert {"openvino", "onnxruntime"} <= set(body["available"])
    assert body["default"] == "openvino" and body["active"] in body["available"]


def test_backend_switch_when_idle(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "IDLE")
    monkeypatch.setattr(srv.GLOBAL_SESSION, "backend", "openvino")
    status, body = post_json(addr, "/api/backend", {"backend": "onnxruntime"})
    assert status == 200 and body["backend"] == "onnxruntime"
    assert get_json(addr, "/api/backends")[1]["active"] == "onnxruntime"
    status, body = post_json(addr, "/api/backend", {"backend": "openvino"})
    assert status == 200 and body["backend"] == "openvino"


def test_backend_switch_rejected_while_running(addr, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "status", "RUNNING")
    status, body = post_json(addr, "/api/backend", {"backend": "onnxruntime"})
    assert status == 400 and "error" in body
    assert get_json(addr, "/api/backends")[1]["locked"] is True


@pytest.mark.parametrize("name", ["tensorrt", "", None, 5])
def test_backend_invalid_name_400(addr, name):
    status, body = post_json(addr, "/api/backend", {"backend": name})
    assert status == 400 and "error" in body


def test_config_response_reports_rejections(addr, cfg_restore, monkeypatch):
    monkeypatch.setattr(srv.GLOBAL_SESSION, "config", dict(srv.GLOBAL_SESSION.config))
    status, body = post_json(addr, "/api/config", {"params": {"ALERT_WATCH": 0.2, "CONF": 9}})
    assert status == 200 and body["status"] == "partial"
    assert body["config"]["ALERT_WATCH"] == 0.2 and "CONF" in body["rejected"]
    status, body = post_json(addr, "/api/config", {"params": {"ALERT_WATCH": 0.9}})
    assert "ALERT_WATCH" in body["rejected"] and body["config"]["ALERT_WATCH"] == 0.2
