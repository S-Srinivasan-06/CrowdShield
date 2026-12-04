# CrowdShield - Real-Time Crowd Dynamics and Early Stampede Warning

CPU-only computer vision platform for crowd density estimation, crowd pressure mapping,
motion tracking and early stampede-risk alerts, from an uploaded video, a webcam, a live
stream or a CCTV camera (RTSP).

A YOLOv8 head detector, exported to ONNX and compiled to OpenVINO IR, finds heads in each
frame. Heads inside a user-drawn region of interest are tracked, turned into a density and
pressure field, and scored by a risk classifier whose thresholds are configurable live. Stage
changes raise alerts in the dashboard and, optionally, on a webhook.

---

## 1. Architecture

```text
+-----------------------------------------------------------------------------------------+
|  BROWSER  (web/index.html)                                                              |
|   upload / webcam / RTSP / YouTube    ROI polygon editor    live sliders and presets    |
|   telemetry cards    alert event list    backend selector    run history and downloads  |
+--------------------------------------------+--------------------------------------------+
                                             | HTTP REST + SSE (10 Hz) + MJPEG
                                             v
+-----------------------------------------------------------------------------------------+
|  src/server.py        REST API, SSE telemetry, MJPEG stream, static files (web/ only)   |
|  src/session_manager.py                                                                 |
|     ingest: file, webcam, browser camera, RTSP/HTTP (TCP, timeouts, reconnect), YouTube |
|     ROI filter (cv2.pointPolygonTest) before tracking, per-run artifacts                |
|  src/backend.py       Detector factory: OpenVINO (default) or ONNX Runtime              |
|  src/features.py      tracker, KDE density, Helbing pressure, momentum, risk classifier |
|  src/alerts.py        optional webhook delivery on a background queue                   |
|  src/contracts.py     shared detector interface and session status values               |
+-----------------------------------------------------------------------------------------+
```

## 2. Model pipeline

```text
models/head_yolov8.onnx  ──openvino.convert_model (FP16)──>  models/head_yolov8_openvino_model/
        │                                                              │
        └── ONNX Runtime backend                                       └── OpenVINO backend (default)
```

- `models/head_yolov8.onnx` is the committed source of truth.
  `python scripts/export_model.py` rebuilds the OpenVINO IR from it
  (`--fp32` for full precision, `--from-pt PATH` to start from a PyTorch checkpoint).
- A parity test runs both backends on the same frame and checks that they find the same
  heads (IoU ≥ 0.9, confidence within 0.06).
- Model provenance and limits are in [models/MODEL_CARD.md](models/MODEL_CARD.md). The
  original `.pt` checkpoint is no longer downloadable, so the committed artifacts are the
  canonical weights.
- The OpenVINO directory name must end in `_openvino_model`; ultralytics detects the format
  from it.

### Backends and benchmark

Pick the backend in the dashboard, through `POST /api/backend`, or with
`CROWDSHIELD_BACKEND=openvino|onnxruntime`. Detector latency on an AMD Ryzen 7 8840HS
(CPU only), from `python scripts/benchmark.py`:

| Backend | Input size | Mean latency | FPS |
|---|---|---|---|
| OpenVINO | 640 | 21.5 ms | 46.5 |
| ONNX Runtime | 640 | 34.6 ms | 28.9 |
| OpenVINO | 1280 | 84.5 ms | 11.8 |
| ONNX Runtime | 1280 | 123.2 ms | 8.1 |

OpenVINO is about 1.5x faster on this CPU. ONNX Runtime is there for portability (any
platform with an ONNX Runtime build). These are single-run numbers on one laptop measuring
detector latency only; method and caveats are in [docs/BENCHMARK.md](docs/BENCHMARK.md).

## 3. Core models

### Perspective scale field S(y)
Decouples perspective distortion using median head heights per horizontal grid row, smoothed
with an exponential moving average:
$$S_t(y) = (1 - \alpha) S_{t-1}(y) + \alpha \cdot \operatorname{median}(h_i)$$

Ground-normalised density:
$$\text{density\_score} = \sum_{i} \left(\frac{S(y_i)}{S(y_{\text{bottom}})}\right)^2$$

### Centroid tracker with coasting
Constant-velocity projection of each track:
$$\hat{\mathbf{c}}_{t} = \mathbf{c}_{t-\Delta t} + \mathbf{v}_{t-\Delta t} \cdot \Delta t$$
Detections are matched to projected positions. Tracks survive up to 6 missed ticks
(1.5 s) and velocity is computed from the last observed position. The search radius grows
with speed:
$$d_{\text{max}} = \max\left(\text{scale} \cdot S(y), 0.7 \cdot \text{scale} \cdot S(y) + 0.5 \cdot \|\mathbf{v}_{\text{prev}}\| \cdot \Delta t\right)$$

### Scale-adaptive Gaussian KDE
$$\rho(\mathbf{x}) = \sum_i \frac{1}{2\pi \sigma_i^2} \exp\left(-\frac{\|\mathbf{x} - \mathbf{c}_i\|^2}{2\sigma_i^2}\right), \quad \sigma_i = \max\left(\frac{\gamma \cdot S(y_i)}{\text{scale\_down}}, 1.5\right)$$

### Helbing crowd pressure
$$P(\mathbf{x}) = \rho(\mathbf{x}) \cdot \operatorname{Var}(\mathbf{v})(\mathbf{x})$$
$$\operatorname{Var}(\mathbf{v}) = \frac{\sum w_i \|\mathbf{v}_i\|^2}{\sum w_i} - \left[\left(\frac{\sum w_i u_i}{\sum w_i}\right)^2 + \left(\frac{\sum w_i v_i}{\sum w_i}\right)^2\right]$$

### Momentum and flow coherence
$$\mathbf{M}(\mathbf{x}) = (M_x, M_y) = (\rho U, \rho V), \qquad \Phi = \frac{\sqrt{\left(\sum M_x\right)^2 + \left(\sum M_y\right)^2}}{\sum \|\mathbf{M}\| + \epsilon}$$
$\Phi \approx 1$ means aligned motion; $\Phi \to 0$ means opposing or chaotic motion.

### Risk classifier
Smoothed 20-tick indicators are scored against saturation limits:
$$s_{\text{score}} = \min\left(\frac{\text{peak\_density\_sma}}{\text{RISK\_DENS\_CRIT}}, 1\right)$$
$$d_{\text{score}} = \min\left(\frac{\text{max\_pressure\_sma}}{\text{RISK\_P\_CRIT}}, 1\right) \cdot (1 - \text{flow\_coherence\_sma}) \cdot \min\left(1 + \frac{\text{turbulence\_index\_sma}}{\text{RISK\_TURB\_CRIT}}, 2\right)$$
$$\text{raw\_risk} = w \cdot s_{\text{score}} + (1 - w) \cdot d_{\text{score}}, \qquad \text{risk\_score} = \frac{1}{1 + e^{-k(\text{raw\_risk} - \text{mid})}}$$

with $w$ = `RISK_WEIGHT_DENSITY` (default 0.35). Below `RISK_COUNT_FLOOR` heads the stage is
always `NORMAL`.

## 4. Configurable alerts

| Parameter | Default | Meaning |
|---|---|---|
| `ALERT_WATCH` / `ALERT_WARNING` / `ALERT_CRITICAL` | 0.30 / 0.55 / 0.80 | risk score cut-offs; must stay strictly increasing |
| `RISK_WEIGHT_DENSITY` | 0.35 | weight of density vs. dynamics in the raw risk |
| `RISK_P_CRIT`, `RISK_DENS_CRIT`, `RISK_TURB_CRIT` | see schema | saturation limits |
| `RISK_SIGMOID_K`, `RISK_SIGMOID_MID` | see schema | steepness and midpoint of the score curve |
| `ALERT_MIN_DWELL_SEC` | 0 (off) | an escalation is reported only after the raw stage has held this long |
| `ALERT_COOLDOWN_SEC` | 0 (off) | minimum time before de-escalating |

- Every parameter has bounds and a type in `src/config_schema.py`, can be changed while a
  session runs (dashboard sliders or `POST /api/config`), and invalid values are rejected
  with the reason. The response always carries the effective values.
- Presets include detection profiles (High-Recall CCTV, Dense Crowd / Chokepoint,
  Webcam / Close-Range, High-Precision) and alert profiles (Sensitive, Conservative).
- Each stage change is added to the dashboard's Alert Events list with time, stage and score,
  and the banner flashes.
- **Webhook:** set `CROWDSHIELD_ALERT_WEBHOOK=https://...` and each stage change is POSTed as
  JSON `{run_id, stage, score, ts, count}`. Delivery runs on a background queue with a 5 s
  timeout, so it never slows inference, and each event records whether delivery succeeded.
  The URL can only be set through the environment.

## 5. Video sources

| Source | How |
|---|---|
| Uploaded file | drag and drop (mp4, avi, mov, mkv, webm; size cap `CROWDSHIELD_MAX_UPLOAD_MB`, default 200, 50 in Docker) |
| CCTV / IP camera | `rtsp://...` or `http(s)://...` stream URL |
| YouTube Live | stream URL, resolved with yt-dlp |
| Webcam on the server | camera index such as `0` |
| Browser camera | the "Device camera" tab streams frames from the viewer's browser, which also works on the hosted demo |

Live sources start as `CONNECTING` and switch to `RUNNING` on the first frame. RTSP uses TCP
with 5 s open and read timeouts, so a dead camera fails with an error message within seconds
instead of hanging. If a live stream drops, the session goes to `RECONNECTING` and retries
with backoff (1, 2, 4, 8, then 15 s); after 5 failed recoveries it stops with `ERROR`. The
dashboard shows the status, the error text and the reconnect count. This path is tested
end to end against a real RTSP server (mediamtx in Docker), including a publisher restart.

## 6. Running locally

Requirements: Python 3.12 or 3.13 (the versions tested; the Docker image uses 3.12), an
x86_64 CPU. No GPU is needed.

```bash
git clone https://github.com/S-Srinivasan-06/CrowdShield.git
cd CrowdShield
python -m venv .venv
. .venv/bin/activate                      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python main.py                            # http://localhost:8000
```

The models are committed, so no download is needed. `setup_model.py` runs on startup and
only verifies them (or rebuilds the OpenVINO IR from the ONNX if it is missing).

### Docker

```bash
docker build -t crowdshield .
docker run -p 8000:8000 crowdshield
```

The image installs CPU-only PyTorch (about 3 GB instead of 13 GB with the default CUDA
wheels), uses 640 px inference, disables ultralytics' runtime auto-install so nothing is
downloaded after start, and has a health check on `/api/health`. It runs with
`--network none`. `railway.json` builds the same Dockerfile and uses the same health check.

The image is set up as a public demo: sessions stop after 5 minutes, uploads are capped at
50 MB, live streams are not recorded to disk, and stream URLs pointing at internal addresses
are refused. Override the `CROWDSHIELD_*` variables to change this.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 8000 | HTTP port |
| `CROWDSHIELD_BACKEND` | `openvino` | `openvino` or `onnxruntime` |
| `CROWDSHIELD_IMGSZ` | 1280 (640 in Docker) | inference input size |
| `CROWDSHIELD_MAX_UPLOAD_MB` | 200 | upload size cap |
| `CROWDSHIELD_ALERT_WEBHOOK` | unset | alert webhook URL |
| `CROWDSHIELD_TOKEN` | unset | when set, `/api/*`, `/stream` and `/video` need `Authorization: Bearer <token>` or `?token=` (`/api/health` stays public) |
| `CROWDSHIELD_CORS_ORIGINS` | unset | extra allowed origins; same-origin only by default |
| `CROWDSHIELD_MAX_RUNTIME_SEC` | unset (300 in Docker) | caps session length, including the slider maximum |
| `CROWDSHIELD_RECORD_LIVE` | `1` (`0` in Docker) | whether live sources are recorded to `output_dynamics.mp4` |
| `CROWDSHIELD_BLOCK_PRIVATE_SOURCES` | unset (`1` in Docker) | reject stream URLs that resolve to loopback, private or link-local addresses |
| `CROWDSHIELD_MAX_RUNS_MB` | unset | refuse new sessions once `data/runs` exceeds this size |
| `CROWDSHIELD_MIN_FREE_MB` | 500 | refuse uploads and sessions (HTTP 507) when free disk drops below this |

## 7. Security

- Static files are served only from `web/`. Paths are decoded first, and `..`, backslashes,
  drive letters and NUL bytes are rejected before a resolved-path containment check. The
  tests send 18 raw traversal paths over a socket.
- Run ids and artifact names are validated against an allow-list. File sources must be inside
  `data/uploads` or `data/videos`. Stream sources must be `rtsp`, `rtsps`, `http` or `https`
  URLs, YouTube sources must be YouTube URLs, and webcam sources must be a camera index, so a
  stream field cannot be used to read local files. With `CROWDSHIELD_BLOCK_PRIVATE_SOURCES=1`,
  URLs that resolve to internal addresses are refused as well (checked when the session
  starts; DNS rebinding after the check and HTTP redirects followed by FFmpeg are not
  covered). On the hosted demo this means only publicly reachable cameras can be used.
- Uploads are size-capped before the body is read and streamed to disk, so memory use stays
  flat. Only video extensions are accepted, and files OpenCV cannot decode are rejected.
- Session region-of-interest points are validated (at least 3 points, normalised
  coordinates). Query strings are redacted from access logs, and API responses never include
  absolute server paths or stream credentials.
- Only one analysis session runs at a time; a second start returns 409.
- CORS is same-origin unless configured. The optional token gates the API for a public
  deployment.

## 8. API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | liveness, active backend, whether the model is loaded |
| `GET` | `/api/state` | status, elapsed time, metrics, alert events, `last_error`, `reconnects`, `backend` |
| `GET` | `/api/config/schema` | parameter schema, bounds and presets |
| `POST` | `/api/config` | update parameters live; returns `applied`, `rejected` and the effective `config` |
| `GET` | `/api/backends` | available, active and default backends |
| `POST` | `/api/backend` | switch backend (not while a session is running) |
| `POST` | `/api/overlays` | toggle boxes, track ids and velocity arrows |
| `POST` | `/api/upload` | multipart video upload with an OpenCV probe |
| `POST` | `/api/session/start` | start a session with a source and an optional ROI polygon |
| `POST` | `/api/session/pause`, `/resume`, `/stop` | session control |
| `POST` | `/api/client_frame` | JPEG frame from the browser camera |
| `GET` | `/stream` | SSE telemetry at 10 Hz |
| `GET` | `/video` | MJPEG stream with overlays |
| `GET` | `/api/runs` | run history |
| `GET` | `/api/runs/{run_id}/download/{artifact}` | `csv`, `video`, `plot`, `config`, `summary` |

## 9. Run artifacts

Every session is saved under `data/runs/run_YYYYMMDD_HHMMSS/` with `log.csv`,
`output_dynamics.mp4`, `count_moving_average.png`, `config.json` and `summary.json`
(including the backend, reconnect count and any error).

`log.csv` has 44 columns logged every 0.25 s:

| Category | Columns |
|---|---|
| Time | `time_sec`, `sys_time` |
| Instantaneous | `count`, `density_score`, `peak_density`, `danger_area_pct`, `crowd_entropy`, `max_pressure`, `mean_momentum`, `turbulence_index`, `flow_coherence` |
| Rolling mean (20 ticks) | `*_sma` for the 9 metrics |
| Rolling std (20 ticks) | `*_std` for the 9 metrics |
| Rolling z-score | `*_z` for the 9 metrics |
| Risk | `risk_score_5s`, `risk_score_sma`, `alert_stage`, `alert_name`, `p_sma5s`, `dens_sma5s` |

## 10. Tests

```bash
pytest -q                 # 330 tests
pytest -q -m "not rtsp"   # skip the Docker-based RTSP test
```

- Tracker, density, dynamics and risk logic, with synthetic detections.
- Config schema: types, bounds, presets, alert-threshold ordering.
- HTTP server security and every endpoint.
- Both backends and ONNX/OpenVINO parity.
- Ingest, including RTSP reconnect against a real mediamtx server.
- Alert webhook delivery, failures and back-pressure.
- An end-to-end run from upload to artifacts, with a stub detector to check that the ROI
  includes and excludes the right heads, plus one run with the real model.

## 11. Repository layout

```text
main.py                  server entry point
setup_model.py           verifies the models, or derives the OpenVINO IR from the ONNX
scripts/                 export_model.py, benchmark.py, rtsp_selftest.py
src/                     server, session manager, backends, features, alerts, config
web/index.html           dashboard
models/                  head_yolov8.onnx, head_yolov8_openvino_model/, MODEL_CARD.md
docs/BENCHMARK.md        benchmark method and results
tests/                   pytest suite
legacy/                  earlier OpenCV-window pipeline, kept for reference and not used by main.py
```

## 12. Limitations

- The head detector's original training data is not documented (see the model card), and
  no accuracy figures are claimed for it.
- Risk thresholds are heuristics to tune per scene, not validated against real crush events.
- One analysis session at a time per server.
- The dashboard loads Tailwind from a CDN, so it needs internet access to be styled.
