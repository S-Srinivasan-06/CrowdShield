"""CrowdShield Unified Web Backend & REST API Server.

Zero-dependency, multi-threaded HTTP + SSE + MJPEG server managing sessions,
multipart video uploads, dynamic schema queries, and run history.

Hardening notes:
  * static files are served only from web/ (containment check after resolve)
  * run ids and artifact names are validated against a strict pattern / allow-list
  * uploads are capped (CROWDSHIELD_MAX_UPLOAD_MB, default 200) and extension-checked
  * `file` sources must live in data/uploads or data/videos
  * CORS is same-origin only unless CROWDSHIELD_CORS_ORIGINS lists extra origins
  * optional CROWDSHIELD_TOKEN gate on /api/*, /stream and /video (not /api/health)
  * live sources are validated by scheme/host (CROWDSHIELD_BLOCK_PRIVATE_SOURCES=1 also rejects
    loopback/private/link-local/reserved addresses); local paths are only reachable as `file` sources
  * uploads are streamed to disk (bounded memory) and the absolute server path is never returned
  * hosted caps: CROWDSHIELD_MAX_RUNTIME_SEC, CROWDSHIELD_RECORD_LIVE, disk-space and runs-size guards
"""
import base64
import email.parser
import email.policy
import hmac
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import math

import cv2

try:
    import src.config_schema as schema
    from src import backend as backend_mod
    from src import contracts
    from src.session_manager import GLOBAL_SESSION, ROOT_DIR
except ImportError:
    import config_schema as schema
    import backend as backend_mod
    import contracts
    from session_manager import GLOBAL_SESSION, ROOT_DIR

WEB_DIR = ROOT_DIR / "web"
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ROOT_DIR / "data" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_VIDEO_DIR = ROOT_DIR / "data" / "videos"

RUN_ID_RE = re.compile(r"^run_\d{8}_\d{6}$")
ARTIFACTS = {
    "csv": ("log.csv", "{run_id}_log.csv"),
    "video": ("output_dynamics.mp4", "{run_id}_dynamics.mp4"),
    "plot": ("count_moving_average.png", "{run_id}_plot.png"),
    "config": ("config.json", "{run_id}_config.json"),
    "summary": ("summary.json", "{run_id}_summary.json"),
}
UPLOAD_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_JSON_BYTES = 1024 * 1024
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_DRAIN_BYTES = 16 * 1024 * 1024
ACTIVE_STATUSES = tuple(getattr(contracts, "ACTIVE_STATUSES", ("RUNNING", "PAUSED")))


def max_upload_bytes() -> int:
    """Upload cap in bytes (env CROWDSHIELD_MAX_UPLOAD_MB, default 200), read per request."""
    try:
        mb = float(os.environ.get("CROWDSHIELD_MAX_UPLOAD_MB", "200"))
    except ValueError:
        mb = 200.0
    return int(max(mb, 0.0) * 1024 * 1024)


def allowed_cors_origins() -> List[str]:
    raw = os.environ.get("CROWDSHIELD_CORS_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def resolve_static(raw_path: str) -> Optional[Path]:
    """Map a request path to an existing file strictly inside WEB_DIR, or None.

    The path is percent-decoded first, then anything that could climb out of the
    web root (parent segments, backslashes, drive letters, NUL) is rejected before
    the resolved path is checked for containment.
    """
    rel = unquote(raw_path)
    if "\0" in rel or "\\" in rel or ":" in rel:
        return None
    rel = rel.lstrip("/")
    if rel.startswith("web/"):
        rel = rel[4:]
    if not rel or any(p in ("..", ".") for p in rel.split("/")):
        return None
    root = WEB_DIR.resolve()
    try:
        candidate = (root / rel).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


def safe_upload_name(filename: str) -> Optional[str]:
    """Sanitised, collision-free destination name; None if the extension is not allowed."""
    name = Path(filename.replace("\\", "/")).name
    stem, ext = os.path.splitext(name)
    if ext.lower() not in UPLOAD_EXTENSIONS:
        return None
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "video"
    return f"{uuid.uuid4().hex[:8]}_{stem[:80]}{ext.lower()}"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str) -> Optional[float]:
    try:
        v = float(os.environ.get(name, ""))
    except ValueError:
        return None
    return v if v > 0 else None


def resolve_file_source(source) -> Optional[Path]:
    """A `file` source is a stored upload name, or a path inside data/uploads or data/videos."""
    if not isinstance(source, str) or not source.strip() or "\0" in source:
        return None
    candidates = []
    if "/" not in source and "\\" not in source and not os.path.isabs(source):
        candidates = [UPLOAD_DIR / source, SAMPLE_VIDEO_DIR / source]
    else:
        p = Path(source)
        candidates = [p if p.is_absolute() else ROOT_DIR / p]
    for cand in candidates:
        try:
            cand = cand.resolve()
        except (OSError, ValueError):
            continue
        for base in (UPLOAD_DIR, SAMPLE_VIDEO_DIR):
            if cand.is_relative_to(base.resolve()) and cand.is_file():
                return cand
    return None


def host_is_public(host: str) -> bool:
    """True only if every address the host resolves to is globally routable."""
    try:
        infos = [(None, None, None, None, (host, 0))] if _is_ip(host) else socket.getaddrinfo(host, None)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            return False
    return True


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        return True
    except ValueError:
        return False


def validate_source(source_type: str, source):
    """Returns (normalised_source, error). Local paths are only reachable through `file`."""
    if source_type == "file":
        resolved = resolve_file_source(source)
        if resolved is None:
            return None, "File source must be an uploaded file (or an existing file in data/videos)"
        return str(resolved), None

    if source_type == "client_stream":
        return "device_cam", None

    if source_type == "webcam":
        if isinstance(source, bool):
            return None, "Webcam source must be a device index"
        try:
            idx = int(str(source).strip())
        except (TypeError, ValueError):
            return None, "Webcam source must be a device index (integer)"
        if not 0 <= idx <= 32:
            return None, "Webcam device index out of range"
        return idx, None

    if source_type in ("rtsp", "youtube"):
        if not isinstance(source, str) or not source.strip() or any(c in source for c in "\0\r\n \t"):
            return None, f"{source_type} source must be a URL"
        try:
            u = urlparse(source.strip())
            host = u.hostname
            u.port  # raises ValueError on an invalid port
        except ValueError:
            return None, f"Invalid {source_type} URL"
        if source_type == "rtsp":
            if u.scheme not in ("rtsp", "rtsps", "http", "https"):
                return None, "Stream URL must start with rtsp://, rtsps://, http:// or https://"
        else:
            if u.scheme not in ("http", "https"):
                return None, "YouTube URL must start with http:// or https://"
            if not host or not (host in ("youtu.be", "youtube.com") or host.endswith(".youtube.com")):
                return None, "YouTube URL must be on youtube.com or youtu.be"
        if not u.netloc or not host:
            return None, f"Invalid {source_type} URL (no host)"
        if _env_flag("CROWDSHIELD_BLOCK_PRIVATE_SOURCES") and not host_is_public(host):
            return None, "Source host is not a public address (blocked by CROWDSHIELD_BLOCK_PRIVATE_SOURCES)"
        return source.strip(), None

    return None, f"Unknown source_type: {source_type!r}"


def validate_roi(roi):
    """Returns (points_or_None, error). None/[] clear the ROI; otherwise >= 3 finite [x, y] in [0, 1]."""
    if roi is None or roi == []:
        return None, None
    if not isinstance(roi, list) or len(roi) < 3 or len(roi) > 256:
        return None, "roi_polygon must be a list of at least 3 [x, y] points"
    pts = []
    for pt in roi:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None, "roi_polygon points must be [x, y] pairs"
        for v in pt:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
                return None, "roi_polygon coordinates must be finite numbers between 0 and 1"
        pts.append([float(pt[0]), float(pt[1])])
    return pts, None


_URL_CREDS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]*@")


def redact_text(text) -> str:
    """Strip credentials from any URL embedded in a message."""
    return _URL_CREDS_RE.sub(r"\1***@", str(text or ""))


def redact_source(desc) -> str:
    """`type:value` source description without server paths, credentials or query strings."""
    desc = str(desc or "")
    kind, sep, rest = desc.partition(":")
    if not sep:
        return redact_text(desc)
    if kind == "file":
        return "file:" + Path(rest.replace("\\", "/")).name
    if "://" in rest:
        try:
            u = urlparse(rest)
            host = u.hostname or ""
            port = f":{u.port}" if u.port else ""
            return f"{kind}:{u.scheme}://{host}{port}{u.path}"
        except ValueError:
            return f"{kind}:<url>"
    return desc


def min_free_bytes() -> int:
    mb = _env_float("CROWDSHIELD_MIN_FREE_MB")
    return int((mb if mb is not None else 500.0) * 1024 * 1024)


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def storage_problem(extra_bytes: int = 0) -> Optional[str]:
    """Message if the host is too full to start work (free disk, optional runs-size cap), else None."""
    try:
        free = shutil.disk_usage(RUNS_DIR).free
    except OSError:
        return None
    if free - extra_bytes < min_free_bytes():
        return f"Insufficient disk space ({free // (1024 * 1024)} MB free, need {min_free_bytes() // (1024 * 1024)} MB)"
    cap_mb = _env_float("CROWDSHIELD_MAX_RUNS_MB")
    if cap_mb is not None and dir_size_bytes(RUNS_DIR) > cap_mb * 1024 * 1024:
        return f"Stored runs exceed CROWDSHIELD_MAX_RUNS_MB ({cap_mb:g} MB); delete old runs first"
    return None


class UploadError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def stream_multipart_file(rfile, content_len: int, boundary: bytes, dest_path: Path):
    """Copy the first file part of a multipart body to dest_path without holding the body in memory.

    Returns (filename, bytes_written). Memory use is bounded by the chunk size plus the boundary.
    """
    delim = b"\r\n--" + boundary
    buf = b"\r\n"          # lets a boundary at the very start match the delimiter pattern
    remaining = content_len
    state = "seek"
    filename = None
    written = 0
    out = None

    def fill() -> bool:
        nonlocal buf, remaining
        if remaining <= 0:
            return False
        chunk = rfile.read(min(65536, remaining))
        if not chunk:
            remaining = 0
            return False
        remaining -= len(chunk)
        buf += chunk
        return True

    try:
        while True:
            if state == "seek":
                i = buf.find(delim)
                if i < 0:
                    buf = buf[-(len(delim) - 1):]
                    if not fill():
                        raise UploadError(400, "No valid video file uploaded")
                    continue
                after = buf[i + len(delim):]
                while len(after) < 2:
                    if not fill():
                        raise UploadError(400, "No valid video file uploaded")
                    after = buf[i + len(delim):]
                if after[:2] == b"--":
                    raise UploadError(400, "No valid video file uploaded")
                buf = after[2:]
                state = "headers"
            elif state == "headers":
                j = buf.find(b"\r\n\r\n")
                if j < 0:
                    if len(buf) > 16384 or not fill():
                        raise UploadError(400, "Malformed multipart body")
                    continue
                msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(buf[:j] + b"\r\n\r\n")
                buf = buf[j + 4:]
                filename = msg.get_filename()
                if filename:
                    if safe_upload_name(filename) is None:
                        raise UploadError(400, "Unsupported file type (allowed: " + ", ".join(UPLOAD_EXTENSIONS) + ")")
                    out = open(dest_path, "wb")
                    state = "body"
                else:
                    state = "seek"
            else:  # body
                i = buf.find(delim)
                if i >= 0:
                    out.write(buf[:i])
                    written += i
                    break
                safe = len(buf) - (len(delim) - 1)
                if safe > 0:
                    out.write(buf[:safe])
                    written += safe
                    buf = buf[safe:]
                if not fill():
                    raise UploadError(400, "Truncated upload")
    except BaseException:
        if out:
            out.close()
            out = None
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        if out:
            out.close()
    # Discard anything after the first file part so the socket is left clean.
    while remaining > 0:
        chunk = rfile.read(min(65536, remaining))
        if not chunk:
            break
        remaining -= len(chunk)
    if written == 0:
        dest_path.unlink(missing_ok=True)
        raise UploadError(400, "No valid video file uploaded")
    return filename, written


def _session_backend() -> str:
    return str(getattr(GLOBAL_SESSION, "backend", None)
               or os.environ.get("CROWDSHIELD_BACKEND", "")
               or getattr(contracts, "DEFAULT_BACKEND", "openvino"))


def _current_roi():
    roi = getattr(GLOBAL_SESSION, "roi_polygon", None)
    return None if roi is None else [[round(float(x), 5), round(float(y), 5)] for x, y in roi]


def _model_loaded() -> bool:
    for attr in ("detector", "model"):
        if getattr(GLOBAL_SESSION, attr, None) is not None:
            return True
    return False


_SAVED_RECORD_FLAG = None   # SAVE_LIVE_VIDEO value to restore after a live session when recording is disabled


def _record_live() -> bool:
    """CROWDSHIELD_RECORD_LIVE: default on; "0"/"false" stops live sources from writing the mp4."""
    return os.environ.get("CROWDSHIELD_RECORD_LIVE", "1").strip().lower() not in ("0", "false", "no", "off")


class UnifiedHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress routine log spam for streaming endpoints
        if any(p in self.path for p in ("/stream", "/video")):
            return
        msg = re.sub(r"\?[^\s\"]*", "?...", format % args)  # never log query strings (tokens)
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), msg))

    def send_response(self, code, message=None):
        self._started = True
        super().send_response(code, message)

    def _guarded(self, fn):
        """Run a route; turn unexpected errors into JSON 500s instead of dropped connections."""
        self._started = False
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self.close_connection = True
            if not self._started:
                try:
                    self._send_json(500, {"error": "Internal server error"}, close=True)
                except OSError:
                    pass

    # ── Helpers ──
    def _cors(self):
        """Same-origin by default; echo the Origin only if it is explicitly allowed."""
        origin = (self.headers.get("Origin") or "").rstrip("/")
        self.send_header("Vary", "Origin")
        if origin and origin in allowed_cors_origins():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, DELETE")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, code: int, data, close: bool = False):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path, filename: Optional[str] = None):
        if not file_path.exists():
            self._send_json(404, {"error": "File not found"})
            return
        mime_type, _ = mimetypes.guess_type(str(file_path))
        mime_type = mime_type or "application/octet-stream"
        file_size = file_path.stat().st_size

        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(file_size))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self._cors()
        self.end_headers()

        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                self.wfile.write(chunk)

    def _send_summary(self, file_path: Path, filename: str):
        """summary.json with the source redacted (no server paths or URL credentials)."""
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._send_json(404, {"error": "File not found"})
            return
        data["source"] = redact_source(data.get("source"))
        if data.get("error"):
            data["error"] = redact_text(data["error"])
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _split_path(self) -> Tuple[str, Dict]:
        """Raw path (no query, no fragment, not normalised) and parsed query."""
        raw = self.path.split("#", 1)[0]
        raw_path, _, query = raw.partition("?")
        return raw_path, parse_qs(query)

    def _authorized(self, path: str, query: Dict) -> bool:
        token = os.environ.get("CROWDSHIELD_TOKEN", "")
        if not token or path == "/api/health":
            return True
        if not (path.startswith("/api/") or path in ("/stream", "/video")):
            return True
        supplied = ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        elif query.get("token"):
            supplied = query["token"][0]
        return hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8"))

    def _content_length(self) -> Optional[int]:
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError:
            return None
        return n if n >= 0 else None

    def _read_json(self, content_len: int):
        """Returns (obj, error). Empty body -> ({}, None). Parsed regardless of Content-Type."""
        if content_len <= 0:
            return {}, None
        if content_len > MAX_JSON_BYTES:
            return None, "Request body too large"
        raw = self.rfile.read(content_len)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None, "Invalid JSON body"
        if not isinstance(obj, dict):
            return None, "JSON body must be an object"
        return obj, None

    def _drain(self, n: int):
        """Discard a small unread body so the client can read our error response."""
        if n > MAX_DRAIN_BYTES:
            return
        left = n
        while left > 0:
            chunk = self.rfile.read(min(65536, left))
            if not chunk:
                break
            left -= len(chunk)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    # ── GET ──
    def do_GET(self):
        self._guarded(self._route_get)

    def _route_get(self):
        raw_path, query = self._split_path()
        path = raw_path.rstrip("/")

        if not self._authorized(path, query):
            self._send_json(401, {"error": "Unauthorized"})
            return

        if path in ("", "/index.html", "/web", "/web/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return

        # ── API Endpoints ──
        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "backend": _session_backend(),
                "model_loaded": _model_loaded(),
            })
            return

        if path == "/api/backends":
            models_dir = getattr(GLOBAL_SESSION, "models_dir", "models")
            self._send_json(200, {
                "available": backend_mod.available_backends(models_dir),
                "active": _session_backend(),
                "default": getattr(contracts, "DEFAULT_BACKEND", "openvino"),
                "locked": GLOBAL_SESSION.status in ACTIVE_STATUSES,
            })
            return

        if path == "/api/config/schema":
            self._send_json(200, {
                "schema": schema.PARAM_SCHEMA,
                "presets": schema.PRESETS
            })
            return

        if path == "/api/state":
            status = GLOBAL_SESSION.status
            last_error = redact_text(getattr(GLOBAL_SESSION, "last_error", None) or "")
            self._send_json(200, {
                "status": status,
                "run_id": GLOBAL_SESSION.run_id,
                "elapsed_sec": round(GLOBAL_SESSION.elapsed_time, 1),
                "remaining_sec": max(
                    0.0,
                    GLOBAL_SESSION.config["MAX_RUNTIME_SEC"] - GLOBAL_SESSION.elapsed_time
                ),
                "frames": GLOBAL_SESSION.frames_processed,
                "inferences": GLOBAL_SESSION.inferences_count,
                "metrics": GLOBAL_SESSION.latest_metrics,
                "config": GLOBAL_SESSION.config,
                "overlays": GLOBAL_SESSION.overlay_flags,
                "events": GLOBAL_SESSION.event_log[-10:],
                "last_error": last_error,
                "error": last_error if status == getattr(contracts, "STATUS_ERROR", "ERROR") else "",
                "reconnects": int(getattr(GLOBAL_SESSION, "reconnects", 0) or 0),
                "backend": _session_backend(),
                "roi_polygon": _current_roi(),
            })
            return

        if path == "/api/runs":
            runs = []
            if RUNS_DIR.exists():
                for d in sorted(RUNS_DIR.iterdir(), reverse=True):
                    if d.is_dir():
                        s_file = d / "summary.json"
                        if s_file.exists():
                            try:
                                with open(s_file, "r", encoding="utf-8") as f:
                                    summary = json.load(f)
                                summary["source"] = redact_source(summary.get("source"))
                                if summary.get("error"):
                                    summary["error"] = redact_text(summary["error"])
                                runs.append(summary)
                            except Exception:
                                pass
            self._send_json(200, runs)
            return

        if path.startswith("/api/runs/") and "/download/" in path:
            parts = path.split("/")
            # e.g., /api/runs/run_20260820_213000/download/csv
            if len(parts) != 6 or parts[4] != "download":
                self._send_json(400, {"error": "Invalid download path"})
                return
            run_id, artifact = parts[3], parts[5]
            if not RUN_ID_RE.match(run_id):
                self._send_json(400, {"error": "Invalid run ID"})
                return
            if artifact not in ARTIFACTS:
                self._send_json(404, {"error": "Unknown artifact"})
                return
            fname, download_name = ARTIFACTS[artifact]
            if artifact == "summary":
                self._send_summary(RUNS_DIR / run_id / fname, download_name.format(run_id=run_id))
                return
            self._send_file(RUNS_DIR / run_id / fname, download_name.format(run_id=run_id))
            return

        if path.startswith("/api/"):
            self._send_json(404, {"error": "Endpoint not found"})
            return

        # ── Streaming Feeds ──
        if path == "/stream":
            self._handle_sse()
            return

        if path == "/video":
            self._handle_mjpeg()
            return

        # Static assets (contained in web/)
        static_file = resolve_static(raw_path)
        if static_file is not None:
            self._send_file(static_file)
            return

        self._send_json(404, {"error": "Not Found"})

    # ── POST ──
    def do_POST(self):
        self._guarded(self._route_post)

    def _route_post(self):
        raw_path, query = self._split_path()
        path = raw_path.rstrip("/")
        ctype = self.headers.get("Content-Type", "")

        if not self._authorized(path, query):
            self._send_json(401, {"error": "Unauthorized"}, close=True)
            return

        content_len = self._content_length()
        if content_len is None:
            self._send_json(400, {"error": "Invalid Content-Length"}, close=True)
            return

        # ── Multipart Video Upload ──
        if path == "/api/upload":
            self._handle_upload(content_len, ctype)
            return

        # ── Client Video Frame Upload (In-Browser / Phone Stream) ──
        if path == "/api/client_frame":
            if 0 < content_len <= MAX_FRAME_BYTES:
                frame_bytes = self.rfile.read(content_len)
                if "application/json" in ctype:
                    try:
                        data = json.loads(frame_bytes.decode("utf-8"))
                        b64 = data.get("image", "")
                        if "," in b64:
                            b64 = b64.split(",", 1)[1]
                        frame_bytes = base64.b64decode(b64)
                    except Exception:
                        frame_bytes = None
                if frame_bytes:
                    accepted = GLOBAL_SESSION.push_client_frame(frame_bytes)
                    self._send_json(200, {"status": "ok" if accepted else "dropped"})
                    return
            elif content_len > MAX_FRAME_BYTES:
                self._send_json(413, {"error": "Frame too large"}, close=True)
                return
            self._send_json(400, {"error": "Invalid frame payload"})
            return

        simple_actions = {
            "/api/session/pause": ("pause_session", {"status": "paused"}),
            "/api/session/resume": ("resume_session", {"status": "resumed"}),
            "/api/session/stop": ("stop_session", {"status": "stopped"}),
        }
        if path in simple_actions:
            self._drain(content_len)
            method, reply = simple_actions[path]
            getattr(GLOBAL_SESSION, method)()
            self._send_json(200, reply)
            return

        # ── Delete a specific run (dustbin button) ──
        if path.startswith("/api/runs/") and path.endswith("/delete"):
            self._drain(content_len)
            parts = path.split("/")
            run_id = parts[3] if len(parts) == 5 else ""
            if not RUN_ID_RE.match(run_id):
                self._send_json(400, {"error": "Invalid run ID"})
                return
            if run_id == GLOBAL_SESSION.run_id and GLOBAL_SESSION.status in ACTIVE_STATUSES:
                self._send_json(409, {"error": "busy", "detail": "Run is still active"})
                return
            target_dir = RUNS_DIR / run_id
            if target_dir.exists() and target_dir.is_dir():
                shutil.rmtree(target_dir, ignore_errors=True)
                self._send_json(200, {"status": "deleted", "run_id": run_id})
            else:
                self._send_json(404, {"error": "Run not found"})
            return

        # ── JSON endpoints ──
        if path in ("/api/config", "/api/overlays", "/api/session/start", "/api/backend"):
            body_json, err = self._read_json(content_len)
            if err:
                self._send_json(400, {"error": err}, close=content_len > MAX_JSON_BYTES)
                return

            if path == "/api/config":
                params = body_json.get("params", {})
                if not isinstance(params, dict):
                    self._send_json(400, {"error": "'params' must be an object"})
                    return
                self._handle_config(params, body_json)
                return

            if path == "/api/backend":
                res = GLOBAL_SESSION.set_backend(body_json.get("backend"))
                self._send_json(400 if "error" in res else 200, res)
                return

            if path == "/api/overlays":
                overlays = body_json.get("overlays", body_json)
                if not isinstance(overlays, dict):
                    self._send_json(400, {"error": "'overlays' must be an object"})
                    return
                GLOBAL_SESSION.overlay_flags.update(overlays)
                self._send_json(200, {"status": "ok", "overlays": GLOBAL_SESSION.overlay_flags})
                return

            self._handle_session_start(body_json)
            return

        self._drain(content_len)
        self._send_json(404, {"error": "Endpoint not found"})

    def _handle_config(self, params: Dict, body_json: Dict):
        """Apply config updates (and a live ROI change) and echo the effective values."""
        roi_given = "roi_polygon" in body_json
        roi = None
        if roi_given:
            roi, err = validate_roi(body_json["roi_polygon"])
            if err:
                self._send_json(400, {"error": err})
                return
        params = dict(params)
        extra_rejected = {}
        if (not _record_live() and "SAVE_LIVE_VIDEO" in params and params["SAVE_LIVE_VIDEO"]
                and GLOBAL_SESSION.status in ACTIVE_STATUSES
                and getattr(GLOBAL_SESSION, "active_source_type", "file") != "file"):
            params.pop("SAVE_LIVE_VIDEO")
            extra_rejected["SAVE_LIVE_VIDEO"] = "recording of live sources is disabled on this server"
        accepted, rejected = schema.validate_with_report(params)
        rejected = {**rejected, **extra_rejected}
        updated = GLOBAL_SESSION.update_config(params)
        if roi_given:
            res = GLOBAL_SESSION.set_roi(roi)
            if isinstance(res, dict) and "error" in res:
                self._send_json(400, res)
                return
        self._send_json(200, {
            "status": "ok" if not rejected else "partial",
            "config": updated,
            "applied": sorted(accepted),
            "rejected": rejected,
            "roi_polygon": _current_roi(),
        })

    def _handle_session_start(self, body_json: Dict):
        if GLOBAL_SESSION.status in ACTIVE_STATUSES:
            self._send_json(409, {
                "error": "busy",
                "detail": "A session is already active. Stop it first.",
                "status": GLOBAL_SESSION.status,
            })
            return

        source = body_json.get("source", 0)
        source_type = body_json.get("source_type", "file")
        params = body_json.get("params")
        if params is not None and not isinstance(params, dict):
            self._send_json(400, {"error": "'params' must be an object"})
            return
        if source_type not in ("file", "webcam", "rtsp", "youtube", "client_stream"):
            self._send_json(400, {"error": f"Unknown source_type: {source_type!r}"})
            return

        source, err = validate_source(source_type, source)
        if err:
            self._send_json(400, {"error": err})
            return
        roi, err = validate_roi(body_json.get("roi_polygon"))
        if err:
            self._send_json(400, {"error": err})
            return
        problem = storage_problem()
        if problem:
            self._send_json(507, {"error": "insufficient_storage", "detail": problem})
            return

        params = dict(params or {})
        if not _record_live():
            global _SAVED_RECORD_FLAG
            if source_type != "file":
                if _SAVED_RECORD_FLAG is None:
                    _SAVED_RECORD_FLAG = bool(GLOBAL_SESSION.config.get("SAVE_LIVE_VIDEO", True))
                params["SAVE_LIVE_VIDEO"] = False
            elif _SAVED_RECORD_FLAG is not None:
                params.setdefault("SAVE_LIVE_VIDEO", _SAVED_RECORD_FLAG)
                _SAVED_RECORD_FLAG = None

        set_res = GLOBAL_SESSION.set_roi(roi)   # always applied: null / [] clears a previous ROI
        if isinstance(set_res, dict) and "error" in set_res:
            self._send_json(400, set_res)
            return

        res = GLOBAL_SESSION.start_session(
            source=source,
            source_type=source_type,
            custom_params=params or None
        )
        if "error" in res:
            already = "already active" in str(res.get("error", ""))
            self._send_json(409 if already else 400, res)
        else:
            self._send_json(200, res)

    def _handle_upload(self, content_len: int, ctype: str):
        if "multipart/form-data" not in ctype:
            self._drain(content_len)
            self._send_json(400, {"error": "Expected multipart/form-data"})
            return
        limit = max_upload_bytes()
        if content_len <= 0:
            self._send_json(400, {"error": "Missing Content-Length"}, close=True)
            return
        if content_len > limit:
            self._drain(content_len)
            self._send_json(413, {
                "error": f"Upload too large (limit {limit // (1024 * 1024)} MB)",
            }, close=True)
            return

        problem = storage_problem(extra_bytes=content_len)
        if problem:
            self._drain(content_len)
            self._send_json(507, {"error": "insufficient_storage", "detail": problem}, close=True)
            return
        m = re.search(r'boundary="?([^";]+)"?', ctype)
        if not m:
            self._drain(content_len)
            self._send_json(400, {"error": "Missing multipart boundary"}, close=True)
            return

        tmp_path = UPLOAD_DIR / f".upload_{uuid.uuid4().hex}.part"
        try:
            filename, _size = stream_multipart_file(
                self.rfile, content_len, m.group(1).encode("latin-1", "ignore"), tmp_path
            )
        except UploadError as e:
            self._send_json(e.code, {"error": e.message}, close=True)
            return

        safe_name = safe_upload_name(filename)
        dest_path = UPLOAD_DIR / safe_name
        os.replace(tmp_path, dest_path)

        # Probe video metadata using OpenCV; unreadable files are deleted and rejected
        cap = cv2.VideoCapture(str(dest_path))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        readable = cap.isOpened() and fw > 0 and fh > 0 and cap.read()[0]
        cap.release()
        if not readable:
            dest_path.unlink(missing_ok=True)
            self._send_json(400, {"error": "The uploaded file is not a readable video"})
            return
        duration = round(frames / fps, 2) if fps > 0 and frames > 0 else 0.0

        self._send_json(200, {
            "status": "uploaded",
            "filename": safe_name,
            "size_mb": round(os.path.getsize(dest_path) / (1024 * 1024), 2),
            "resolution": f"{fw}x{fh}",
            "fps": round(fps, 1),
            "duration_sec": duration,
        })

    def _handle_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._cors()
        self.end_headers()

        try:
            while True:
                payload = {
                    "ts": time.time(),
                    "status": GLOBAL_SESSION.status,
                    "elapsed": round(GLOBAL_SESSION.elapsed_time, 1),
                    "remaining": max(0.0, GLOBAL_SESSION.config["MAX_RUNTIME_SEC"] - GLOBAL_SESSION.elapsed_time),
                    "metrics": GLOBAL_SESSION.latest_metrics,
                }
                msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._cors()
        self.end_headers()

        last_jpeg = None
        try:
            while True:
                jpeg = GLOBAL_SESSION.latest_jpeg
                if jpeg is not None and jpeg != last_jpeg:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                    self.wfile.flush()
                    last_jpeg = jpeg
                time.sleep(0.033)  # ~30 FPS
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


RUN_TTL_SEC = 15 * 60          # delete anything older than 15 minutes
CLEANUP_SWEEP_SEC = 60         # check every 60 seconds

def _cleanup_loop():
    """Background janitor: removes old artifacts and clears stuck RAM sessions."""
    while True:
        time.sleep(CLEANUP_SWEEP_SEC)
        try:
            now = time.time()

            # ── 1. Clear stuck sessions from RAM (60s idle timeout) ──
            if GLOBAL_SESSION.status in ("RUNNING", "PAUSED") and GLOBAL_SESSION.active_source_type == "client_stream":
                last_active = getattr(GLOBAL_SESSION, "last_active_time", now)
                if now - last_active > 60:
                    print("[Cleanup] Client idle for 60s. Wiping stuck session from RAM...")
                    GLOBAL_SESSION.stop_session()

            # ── 2. Clean old run directories from Disk ──
            active_run = GLOBAL_SESSION.run_id
            active_source = getattr(GLOBAL_SESSION, "source_desc", "") or ""

            if RUNS_DIR.exists():
                for d in list(RUNS_DIR.iterdir()):
                    if not d.is_dir() or not d.name.startswith("run_"):
                        continue
                    if d.name == active_run:
                        continue
                    if now - d.stat().st_mtime > RUN_TTL_SEC:
                        shutil.rmtree(d, ignore_errors=True)
                        print(f"[Cleanup] Auto-deleted old run: {d.name}")

            # ── 3. Clean old uploaded videos from Disk ──
            if UPLOAD_DIR.exists():
                for f in list(UPLOAD_DIR.iterdir()):
                    if not f.is_file():
                        continue
                    if str(f) in active_source:
                        continue
                    if now - f.stat().st_mtime > RUN_TTL_SEC:
                        f.unlink(missing_ok=True)
                        print(f"[Cleanup] Auto-deleted old upload: {f.name}")

        except Exception as e:
            print(f"[Cleanup] Error: {e}")

def start_server(port: int = 8000, host: str = "0.0.0.0"):
    """Starts the multi-threaded HTTP server on the given port."""
    server = ThreadingHTTPServer((host, port), UnifiedHandler)
    print(f"\n=======================================================")
    print(f"  CrowdShield Unified Web Platform")
    print(f"  Live Dashboard: http://localhost:{port}")
    print(f"=======================================================\n")
    threading.Thread(target=_cleanup_loop, daemon=True).start()
    return server
