"""Make sure the head-detection model artifacts exist.

ONNX (models/head_yolov8.onnx) is the source of truth; the OpenVINO IR is derived from it with
scripts/export_model.py. The original .pt is no longer downloadable (see models/MODEL_CARD.md).
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGET_VINO = os.path.join(ROOT, "models", "head_yolov8_openvino_model")
TARGET_ONNX = os.path.join(ROOT, "models", "head_yolov8.onnx")
HF_REPO = "keremberke/yolov8n-head-detection"


def _ir_ready() -> bool:
    return os.path.isdir(TARGET_VINO) and any(f.endswith(".xml") for f in os.listdir(TARGET_VINO))


def setup():
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    have_onnx = os.path.isfile(TARGET_ONNX)

    if _ir_ready() and have_onnx:
        print("Models already exist. Skipping.")
        return

    if have_onnx:
        print("OpenVINO IR missing; deriving it from the ONNX model...")
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from export_model import convert_onnx_to_ir

        convert_onnx_to_ir(TARGET_ONNX, TARGET_VINO)
        print("Done. Models ready in models/")
        return

    print(f"No ONNX model found; trying to download weights from {HF_REPO} ...")
    try:
        from huggingface_hub import hf_hub_download

        pt_path = hf_hub_download(repo_id=HF_REPO, filename="best.pt")
    except Exception as e:
        raise RuntimeError(
            f"models/head_yolov8.onnx is missing and the weights download failed ({e}). "
            "The HuggingFace repo is no longer available. Restore models/head_yolov8.onnx from "
            "git, or rebuild from your own weights with: "
            "python scripts/export_model.py --from-pt <your.pt>"
        ) from e

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from export_model import convert_onnx_to_ir, export_pt_to_onnx

    export_pt_to_onnx(pt_path, TARGET_ONNX)
    convert_onnx_to_ir(TARGET_ONNX, TARGET_VINO)
    print("Done. Models ready in models/")


if __name__ == "__main__":
    setup()
