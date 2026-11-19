"""Derive the OpenVINO IR from the ONNX head detector (ONNX is the source of truth).

    python scripts/export_model.py --from-onnx models/head_yolov8.onnx \
        --out models/head_yolov8_openvino_model [--fp32]

    python scripts/export_model.py --from-pt path/to/best.pt   # .pt -> ONNX -> IR

The IR is written as ``<out>/<onnx stem>.xml/.bin`` plus ``metadata.yaml`` so that
``ultralytics.YOLO(<out>, task="detect")`` loads it. Class names, stride, imgsz and task are
read from the metadata ultralytics embedded in the ONNX file itself.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX = ROOT / "models" / "head_yolov8.onnx"
DEFAULT_OUT = ROOT / "models" / "head_yolov8_openvino_model"


def read_onnx_metadata(onnx_path: Path) -> dict:
    """Return the ultralytics metadata stored in the ONNX model (parsed to python types)."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    meta = {}
    for prop in model.metadata_props:
        try:
            meta[prop.key] = ast.literal_eval(prop.value)
        except (ValueError, SyntaxError):
            meta[prop.key] = prop.value
    return meta


def convert_onnx_to_ir(onnx_path: Path, out_dir: Path, fp16: bool = True) -> Path:
    """Convert ONNX -> OpenVINO IR and write metadata.yaml. Returns the .xml path."""
    import openvino as ov

    onnx_path = Path(onnx_path)
    out_dir = Path(out_dir)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ov_model = ov.convert_model(str(onnx_path))
    xml_path = out_dir / f"{onnx_path.stem}.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=fp16)

    meta = read_onnx_metadata(onnx_path)
    meta.setdefault("task", "detect")
    meta.setdefault("names", {0: "head"})
    meta.setdefault("imgsz", [1280, 1280])
    meta.setdefault("stride", 32)
    meta["args"] = {
        "data": None,
        "batch": 1,
        "quantize": 16 if fp16 else None,
        "dynamic": True,
        "nms": False,
        "source": f"converted from {onnx_path.name} with openvino.convert_model",
    }
    with open(out_dir / "metadata.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, default_flow_style=False)
    return xml_path


def export_pt_to_onnx(pt_path: Path, onnx_out: Path, imgsz: int = 1280) -> Path:
    """.pt -> ONNX via ultralytics (dynamic axes, opset 12, simplified)."""
    from ultralytics import YOLO

    exported = YOLO(str(pt_path)).export(
        format="onnx", imgsz=imgsz, dynamic=True, simplify=True, opset=12
    )
    exported = Path(exported)
    onnx_out = Path(onnx_out)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != onnx_out.resolve():
        exported.replace(onnx_out)
    return onnx_out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from-onnx", type=Path, help="source ONNX (default models/head_yolov8.onnx)")
    src.add_argument("--from-pt", type=Path, help="ultralytics .pt; exported to ONNX first")
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX,
                    help="where --from-pt writes the intermediate ONNX")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="IR output directory")
    ap.add_argument("--fp32", action="store_true", help="keep FP32 weights (default FP16)")
    args = ap.parse_args(argv)

    if args.from_pt:
        onnx_path = export_pt_to_onnx(args.from_pt, args.onnx_out)
        print(f"[export] {args.from_pt} -> {onnx_path}")
    else:
        onnx_path = args.from_onnx or DEFAULT_ONNX
    xml = convert_onnx_to_ir(onnx_path, args.out, fp16=not args.fp32)
    print(f"[export] {onnx_path} -> {xml} ({'FP32' if args.fp32 else 'FP16'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
