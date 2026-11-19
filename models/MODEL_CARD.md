# Head detector model card

## What it is

A YOLOv8 object detector with a single class, `head` (`names: {0: head}`), used by CrowdShield to
find heads in video frames. The ONNX metadata describes it as "Ultralytics head_YOLOv8 model
trained on mydata.yaml", exported with ultralytics 8.4.118 (task `detect`, stride 32, nominal
export size 1280x1280, 1 class). The ONNX graph has an input of shape `[batch, 3, height, width]` and an output of shape `[batch, 5, anchors]`
(4 box values + 1 class score, no NMS inside the graph; NMS is done by ultralytics at inference).

## Files

| File | Role |
|---|---|
| `head_yolov8.onnx` | Source of truth (dynamic batch/height/width, opset 12). Used directly by the ONNX Runtime backend. SHA-256 `5777a87f...87814ef4`. |
| `head_yolov8_openvino_model/` | OpenVINO IR (`head_yolov8.xml`, `head_yolov8.bin`, `metadata.yaml`) derived from the ONNX with FP16 weights. Used by the OpenVINO backend (default). |

## How the artifacts are derived

```
python scripts/export_model.py --from-onnx models/head_yolov8.onnx --out models/head_yolov8_openvino_model
```

This runs `openvino.convert_model()` on the ONNX file and `openvino.save_model(..., compress_to_fp16=True)`
(add `--fp32` for full precision), then writes `metadata.yaml` using the metadata that ultralytics
embedded in the ONNX (names, stride, imgsz, task), so `ultralytics.YOLO(<dir>, task="detect")`
loads it. `setup_model.py` runs this automatically if the IR is missing but the ONNX is present.
On this repo's ONNX the regenerated IR produced the same detections (same boxes and confidences)
as the IR that was previously committed. `tests/test_backend.py::test_ir_matches_onnx_parity` checks
that OpenVINO and ONNX Runtime agree on a fixed frame.

## Provenance (what is and is not known)

- `setup_model.py` was written to download `best.pt` from the HuggingFace repo
  `keremberke/yolov8n-head-detection`. That download returns HTTP 401 today, and the original `.pt`
  file is not available in this repository. The ONNX file is therefore the only surviving form of
  the weights.
- The embedded metadata says ultralytics 8.4.118 and `mydata.yaml`, which is not a publicly named
  dataset. It has not been verified that these weights are identical to the HuggingFace repo
  above or how they were trained.
- This card makes no claim about the training data, training procedure, or accuracy (no
  evaluation set is included, no mAP/recall numbers have been measured). The synthetic frames used
  in the tests and benchmark are cartoons for exercising the pipeline, not an accuracy check.

## Intended use and limits

Counting and tracking heads in overhead or oblique crowd video as an input to density and motion
features. Small, distant, heavily occluded or low-light heads may be missed; the app defaults to a
low confidence threshold (0.02) with scale-adaptive gating to favour recall. The output is a
decision-support signal, not a safety system.

## License

The metadata states AGPL-3.0 (ultralytics). Redistributing or serving the model over a network
carries AGPL-3.0 obligations; check them before commercial use.
