# Inference benchmark: OpenVINO vs ONNX Runtime (CPU)

Measured with `scripts/benchmark.py` on 2026-11-19. Raw numbers: `docs/benchmark_results.json`.

```
python scripts/benchmark.py --frames 60 --imgsz 640 1280 --json docs/benchmark_results.json
```

## Setup

- CPU: AMD Ryzen 7 8840HS w/ Radeon 780M Graphics (8 physical / 16 logical cores), Windows 11, laptop, no CUDA.
  Inference ran on the CPU only (OpenVINO CPU plugin, ONNX Runtime `CPUExecutionProvider`).
- Python 3.13.15, OpenVINO 2026.4.1, ONNX Runtime 1.32.0, ultralytics 8.4.215, OpenCV 5.1.0.
- Model: `models/head_yolov8.onnx` for ONNX Runtime; the OpenVINO IR (FP16 weights) derived from it
  by `scripts/export_model.py`, both loaded through `src/backend.py`.
- Input: a deterministic synthetic 1280x720 frame (`scripts/synth_frames.py`): 80 cartoon people
  (ellipse head and torso, perspective-scaled) on a noisy gradient background; 10 shifted variants
  cycled. conf=0.02, iou=0.6, max_det=1500 (the app defaults).
- Timing: `time.perf_counter()` around `Detector.predict` (ultralytics letterbox, inference, NMS and
  conversion to numpy), one frame at a time, 5 warm-up calls, then 60 timed calls per row. Model
  loading is not timed. FPS = 1000 / mean latency.

## Results

| Backend | imgsz | Mean ms | Median ms | p95 ms | FPS | Mean detections |
|---|---|---|---|---|---|---|
| openvino | 640 | 21.5 | 20.9 | 25.4 | 46.49 | 1.3 |
| onnxruntime | 640 | 34.6 | 33.8 | 38.9 | 28.92 | 1.3 |
| openvino | 1280 | 84.5 | 82.5 | 97.8 | 11.83 | 35.9 |
| onnxruntime | 1280 | 123.2 | 122.2 | 136.2 | 8.12 | 35.5 |

OpenVINO was about 1.6x faster than ONNX Runtime at imgsz 640 and about 1.5x faster at imgsz 1280
on this machine.

## Caveats

- One run on one laptop (power plan and thermal state not controlled). Treat the ratios as indicative.
- The frame is synthetic. The heads in it are small, so at imgsz 640 the model finds almost none
  (1.3 per frame), meaning the 640 rows mostly measure the network, not NMS on many candidates.
  Detection counts here say nothing about accuracy.
- Only `predict` latency is measured, not the rest of the pipeline (tracking, density, drawing,
  JPEG encoding), so end-to-end FPS in a session is lower.
- ONNX Runtime is the portable option and OpenVINO is tuned for Intel CPUs; this machine is AMD,
  so the gap on Intel hardware may differ. No GPU/DirectML provider was benchmarked.
