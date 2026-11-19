"""Shared fixtures. No autouse fixtures here: other test modules inherit this file."""
import copy
import threading
import types

import cv2
import numpy as np
import pytest


@pytest.fixture
def cfg_restore():
    """Snapshot every public attribute of src.config and restore it after the test."""
    import src.config as C

    snap = {
        k: copy.deepcopy(v)
        for k, v in vars(C).items()
        if not k.startswith("_") and not isinstance(v, types.ModuleType) and not callable(v)
    }
    before = set(vars(C))
    yield C
    for k, v in snap.items():
        setattr(C, k, v)
    for k in [k for k in vars(C) if k not in before]:
        delattr(C, k)


@pytest.fixture
def make_boxes():
    """make_boxes(centers, size) -> float32 (N, 4) xyxy array; size is (w, h) or a scalar."""

    def _make(centers, size=(20.0, 24.0)):
        w, h = (size, size) if np.isscalar(size) else size
        c = np.asarray(centers, dtype=np.float32).reshape(-1, 2)
        return np.stack(
            [c[:, 0] - w / 2, c[:, 1] - h / 2, c[:, 0] + w / 2, c[:, 1] + h / 2], axis=1
        ).astype(np.float32)

    return _make


@pytest.fixture
def synthetic_video(tmp_path):
    """Deterministic 10 fps, 3 s, 320x180 mp4 of moving rectangles (generated, not committed)."""
    path = tmp_path / "synthetic.mp4"
    w, h, fps, n = 320, 180, 10, 30
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "cv2.VideoWriter could not open mp4v"
    rng = np.random.RandomState(7)
    base = (rng.rand(h, w, 3) * 30 + 60).astype(np.uint8)
    for i in range(n):
        frame = base.copy()
        for j in range(6):
            x = int(20 + j * 45 + i * 3) % (w - 20)
            y = 20 + j * 22
            cv2.rectangle(frame, (x, y), (x + 14, y + 18), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def http_server():
    """Start the CrowdShield server on a free localhost port; yields (host, port)."""
    from src.server import start_server

    server = start_server(port=0, host="127.0.0.1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    yield host, port
    server.shutdown()
    server.server_close()
