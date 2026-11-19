FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=8000 \
    # Hosted demo: smaller inference size, OpenVINO on CPU.
    CROWDSHIELD_IMGSZ=640 \
    CROWDSHIELD_BACKEND=openvino \
    # Public-demo limits: short sessions, small uploads, no recording of live streams,
    # and no stream URLs that point at private or internal addresses.
    CROWDSHIELD_MAX_RUNTIME_SEC=300 \
    CROWDSHIELD_MAX_UPLOAD_MB=50 \
    CROWDSHIELD_RECORD_LIVE=0 \
    CROWDSHIELD_BLOCK_PRIVATE_SOURCES=1 \
    # Never let ultralytics pip-install or download anything at runtime.
    YOLO_AUTOINSTALL=false \
    YOLO_OFFLINE=true \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

# OpenCV runtime libraries (the opencv wheel bundles its own ffmpeg).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first, so ultralytics does not pull the multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Models are committed. This only verifies them, or derives the OpenVINO IR from the ONNX.
RUN python setup_model.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/api/health', timeout=4)"

CMD ["python", "main.py"]
