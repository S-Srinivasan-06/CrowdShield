"""Helpers for the ingest tests: a scriptable fake cv2.VideoCapture, a stub detector, and a
throwaway mediamtx (RTSP server) docker container. Self-contained: no conftest dependency."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np

# bluenviron publishes a variant that bundles ffmpeg next to the server, so one container can
# both serve RTSP and run the publisher (host has no ffmpeg).
MEDIAMTX_IMAGE = "bluenviron/mediamtx:latest-ffmpeg"


# --- fakes ----------------------------------------------------------------------------


class StubDetector:
    """Satisfies contracts.Detector; returns no detections."""

    def __init__(self):
        from src.contracts import DetectorInfo

        self.info = DetectorInfo("openvino", "stub", "CPU")
        self.calls = 0

    def predict(self, frame_bgr, *, conf, iou, imgsz, max_det):
        from src.contracts import Detections

        self.calls += 1
        return Detections.empty()


class FakeCapture:
    """cv2.VideoCapture stand-in. Yields ``frames`` frames (one per ``interval`` s) then fails
    every read. ``open_ok=False`` makes isOpened() False. ``gate`` (threading.Event) blocks the
    constructor-equivalent first read until set, to observe CONNECTING."""

    def __init__(self, frames=10, open_ok=True, interval=0.01, gate=None, size=(320, 180)):
        self.frames, self.open_ok, self.interval, self.gate = frames, open_ok, interval, gate
        self.size = size
        self.released = False
        self.reads = 0

    def isOpened(self):
        return self.open_ok and not self.released

    def read(self):
        if self.gate is not None:
            self.gate.wait(10)
        time.sleep(self.interval)
        if self.reads >= self.frames:
            return False, None
        self.reads += 1
        w, h = self.size
        frame = np.full((h, w, 3), 90, np.uint8)
        return True, frame

    def get(self, prop):
        return 0.0

    def set(self, prop, value):
        return True

    def release(self):
        self.released = True


class CaptureScript:
    """Callable replacing cv2.VideoCapture: hands out the scripted captures in order (the last
    one repeats) and records every call's arguments."""

    def __init__(self, *captures):
        self.captures = list(captures)
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        idx = min(len(self.calls) - 1, len(self.captures) - 1)
        cap = self.captures[idx]
        if len(self.calls) > len(self.captures):  # repeat last: fresh instance of same config
            cap = FakeCapture(cap.frames, cap.open_ok, cap.interval)
        return cap


def wait_for(predicate, timeout=10.0, interval=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class StatusRecorder:
    """Polls manager.status in a thread so short-lived states (CONNECTING, RECONNECTING) can be
    asserted on afterwards."""

    def __init__(self, manager):
        self.seen = []
        self._m = manager
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            s = self._m.status
            if not self.seen or self.seen[-1] != s:
                self.seen.append(s)
            time.sleep(0.005)

    def stop(self):
        self._stop.set()
        self._t.join(1)


# --- docker / mediamtx ------------------------------------------------------------------


def _run(cmd, timeout=60, check=False):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return _run(["docker", "info"], timeout=20).returncode == 0
    except Exception:
        return False


class MediaMTX:
    """Context manager: a uniquely named mediamtx container on a docker-assigned free host port.
    The container is always removed on exit. ``publish(clip)`` loops an mp4 into /cam with the
    bundled ffmpeg; ``stop_publisher()`` kills it (path disappears -> clients see a drop)."""

    PATH = "cam"

    def __init__(self):
        self.name = f"crowdshield-rtsp-{uuid.uuid4().hex[:10]}"
        self.port = None
        self.started = False

    @property
    def url(self):
        return f"rtsp://127.0.0.1:{self.port}/{self.PATH}"

    def __enter__(self):
        try:
            r = _run(
                ["docker", "run", "-d", "--rm", "--name", self.name, "-p", "127.0.0.1::8554",
                 MEDIAMTX_IMAGE],
                timeout=300,
            )
            if r.returncode != 0:
                raise RuntimeError(f"docker run failed: {r.stderr.strip()}")
            self.started = True
            out = _run(["docker", "port", self.name, "8554/tcp"], timeout=20).stdout
            m = re.search(r":(\d+)\s*$", out.strip().splitlines()[0]) if out.strip() else None
            if not m:
                raise RuntimeError(f"could not read mapped port: {out!r}")
            self.port = int(m.group(1))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        # created-but-maybe-not-started containers are covered too: -f removes either way
        _run(["docker", "rm", "-f", self.name], timeout=60)
        self.started = False
        return False

    def publish(self, clip_path):
        r = _run(["docker", "cp", str(clip_path), f"{self.name}:/tmp/clip.mp4"], timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"docker cp failed: {r.stderr.strip()}")
        r = _run(
            ["docker", "exec", "-d", self.name, "ffmpeg", "-loglevel", "error", "-re",
             "-stream_loop", "-1", "-i", "/tmp/clip.mp4", "-c:v", "libx264", "-preset", "ultrafast",
             "-tune", "zerolatency", "-g", "10", "-pix_fmt", "yuv420p", "-f", "rtsp",
             "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/{self.PATH}"],
            timeout=60,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg publisher failed to start: {r.stderr.strip()}")

    def stop_publisher(self):
        _run(["docker", "exec", self.name, "pkill", "-f", "ffmpeg"], timeout=30)

    def logs(self):
        return _run(["docker", "logs", self.name], timeout=30)
