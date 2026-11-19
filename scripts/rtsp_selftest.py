"""End-to-end RTSP check against a real server (needs Docker).

Starts a throwaway ``bluenviron/mediamtx:latest-ffmpeg`` container on a free localhost port,
publishes a looping synthetic clip to it, runs a SessionManager session on the RTSP URL with the
real detector, then kills the publisher to force a drop and restarts it to check the reconnect.
The container is always removed. Prints PASS/FAIL with frame, inference and reconnect counts.

    python scripts/rtsp_selftest.py [--backend openvino|onnxruntime]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from ingest_helpers import MediaMTX, docker_available, wait_for  # noqa: E402
from synth_frames import write_crowd_clip  # noqa: E402

import src.session_manager as sm  # noqa: E402
from src.contracts import STATUS_RECONNECTING, STATUS_RUNNING  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    args = ap.parse_args(argv)

    if not docker_available():
        print("SKIP: docker is not available")
        return 2

    sm.RECONNECT_BACKOFF_BASE = 0.5
    tmp = Path(tempfile.mkdtemp(prefix="rtsp_selftest_"))
    mgr = sm.SessionManager(backend=args.backend)
    mgr.config["SAVE_LIVE_VIDEO"] = False
    mgr.config["IMGSZ"] = 640
    ok = False
    try:
        clip = write_crowd_clip(tmp / "cam.mp4", frames=40, fps=10, width=640, height=360, people=30)
        with MediaMTX() as srv:
            print(f"[selftest] mediamtx container {srv.name} on 127.0.0.1:{srv.port}")
            srv.publish(clip)
            time.sleep(2.0)
            res = mgr.start_session(srv.url, "rtsp")
            if "error" in res:
                print("FAIL: could not start:", res)
                return 1
            up = wait_for(lambda: mgr.status == STATUS_RUNNING and mgr.inferences_count >= 1, 60)
            print(f"[selftest] live: status={mgr.status} frames={mgr.frames_processed} "
                  f"inferences={mgr.inferences_count} error={mgr.last_error!r}")
            frames_live = mgr.frames_processed

            srv.stop_publisher()
            dropped = wait_for(lambda: mgr.status == STATUS_RECONNECTING, 40)
            print(f"[selftest] after publisher killed: status={mgr.status} reconnects={mgr.reconnects}")

            srv.publish(clip)
            recovered = wait_for(
                lambda: mgr.status == STATUS_RUNNING and mgr.frames_processed > frames_live + 3, 60)
            print(f"[selftest] after publisher restart: status={mgr.status} "
                  f"frames={mgr.frames_processed} reconnects={mgr.reconnects}")
            ok = up and dropped and recovered and mgr.reconnects >= 1
        mgr.stop_session()
        print(f"{'PASS' if ok else 'FAIL'}: backend={mgr.backend} frames={mgr.frames_processed} "
              f"inferences={mgr.inferences_count} reconnects={mgr.reconnects}")
        return 0 if ok else 1
    finally:
        mgr.stop_session()
        if mgr.run_dir:
            shutil.rmtree(mgr.run_dir, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
