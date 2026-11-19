"""Benchmark inference FPS per backend and input size.

    python scripts/benchmark.py [--video clip.mp4] [--frames 60] [--imgsz 640 1280] \
        [--backends openvino onnxruntime] [--json out.json]

Each timed call is ``Detector.predict`` from src/backend.py (ultralytics letterbox + inference +
NMS + conversion to numpy), CPU only, one frame at a time, after 5 warm-up calls. Model loading is
not timed. Without ``--video`` a deterministic synthetic crowd frame sequence is used (see
scripts/synth_frames.py): it is a cartoon, so it says nothing about accuracy, but it has a
realistic resolution (1280x720) and object count.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import backend as backend_mod  # noqa: E402
from src.contracts import BACKENDS  # noqa: E402
from synth_frames import make_crowd_frame  # noqa: E402

WARMUP = 5
CONF, IOU, MAX_DET = 0.02, 0.6, 1500  # the app defaults (src/config.py)


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def machine_info() -> dict:
    import onnxruntime
    import openvino
    import ultralytics

    cores = os.cpu_count()
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
    except Exception:
        phys = None
    return {
        "date": date.today().isoformat(),
        "cpu": cpu_name(),
        "logical_cores": cores,
        "physical_cores": phys,
        "os": platform.platform(),
        "python": platform.python_version(),
        "openvino": openvino.get_version() if hasattr(openvino, "get_version") else openvino.__version__,
        "onnxruntime": onnxruntime.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "device": "cpu (no CUDA)",
    }


def load_frames(video, count: int):
    if video:
        cap = cv2.VideoCapture(str(video))
        frames = []
        while len(frames) < max(count, 1):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            raise SystemExit(f"could not read any frame from {video}")
        return frames
    return [make_crowd_frame(1280, 720, people=80, seed=0, shift=i * 3) for i in range(min(count, 10))]


def bench(detector, frames, n: int, imgsz: int) -> dict:
    kw = dict(conf=CONF, iou=IOU, imgsz=imgsz, max_det=MAX_DET)
    for i in range(WARMUP):
        detector.predict(frames[i % len(frames)], **kw)
    lat, dets = [], []
    for i in range(n):
        f = frames[i % len(frames)]
        t0 = time.perf_counter()
        out = detector.predict(f, **kw)
        lat.append((time.perf_counter() - t0) * 1000.0)
        dets.append(len(out))
    lat_sorted = sorted(lat)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))]
    mean = statistics.fmean(lat)
    return {
        "frames": n,
        "mean_ms": mean,
        "median_ms": statistics.median(lat),
        "p95_ms": p95,
        "fps": 1000.0 / mean,
        "mean_detections": statistics.fmean(dets),
    }


def to_markdown(info: dict, frame_desc: str, results: list) -> str:
    lines = [
        f"CPU: {info['cpu']} ({info['physical_cores']} physical / {info['logical_cores']} logical cores), "
        f"{info['os']}",
        f"Python {info['python']}, OpenVINO {info['openvino']}, ONNX Runtime {info['onnxruntime']}, "
        f"ultralytics {info['ultralytics']}, OpenCV {info['opencv']}",
        f"Input: {frame_desc}; conf={CONF}, iou={IOU}; {WARMUP} warm-up calls then timed calls",
        "",
        "| Backend | imgsz | Frames | Mean ms | Median ms | p95 ms | FPS (1/mean) | Mean dets |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['backend']} | {r['imgsz']} | {r['frames']} | {r['mean_ms']:.1f} | {r['median_ms']:.1f} "
            f"| {r['p95_ms']:.1f} | {r['fps']:.2f} | {r['mean_detections']:.1f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=60, help="timed frames per backend/imgsz")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280])
    ap.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    frames = load_frames(args.video, max(args.frames, WARMUP))
    h, w = frames[0].shape[:2]
    frame_desc = (f"{args.video} ({w}x{h})" if args.video
                  else f"synthetic crowd frame {w}x{h}, 80 people, {len(frames)} distinct frames cycled")
    info = machine_info()
    results = []
    for name in args.backends:
        det = backend_mod.create_detector(name)
        for imgsz in args.imgsz:
            print(f"[bench] {name} imgsz={imgsz} ...", file=sys.stderr, flush=True)
            r = bench(det, frames, args.frames, imgsz)
            r.update(backend=name, imgsz=imgsz)
            results.append(r)
    print(to_markdown(info, frame_desc, results))
    if args.json:
        args.json.write_text(json.dumps({"machine": info, "input": frame_desc, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
