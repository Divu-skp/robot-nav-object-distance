"""Export a trained model to edge-friendly formats.

    python -m navdet.optimize.export --weights runs/detect/yolo26n_navdet/weights/best.pt

Produces next to the weights:
    best.onnx                    ONNX FP32           (ONNX Runtime: CPU everywhere, also ARM)
    best_openvino_model/         OpenVINO FP32 IR    (Intel CPUs / iGPU / NPU)
    best_int8_openvino_model/    OpenVINO INT8 IR    post-training quantisation with NNCF, calibrated
                                                     on images from the training set
GPU FP16 needs no export: PyTorch runs the .pt with half=True (see benchmark.py). TensorRT
(format="engine") is the natural next step on a Jetson; it is not installed on this Windows box.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from navdet.config import load_yaml


def export_all(weights: str, imgsz: int = 640, data: str | None = None, formats=("onnx", "openvino", "int8")):
    from ultralytics import YOLO

    data = os.path.expanduser(data or load_yaml("train.yaml")["data"])
    w = Path(weights)
    out = {}
    if "onnx" in formats:
        out["onnx"] = YOLO(str(w)).export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    if "openvino" in formats:
        out["openvino"] = YOLO(str(w)).export(format="openvino", imgsz=imgsz, half=False)
    if "int8" in formats:
        # Ultralytics writes <stem>_int8_openvino_model when int8=True
        out["int8"] = YOLO(str(w)).export(format="openvino", imgsz=imgsz, int8=True, data=data, fraction=0.05)
    for k, v in out.items():
        print(f"{k:9s} -> {v}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--data", default=None)
    p.add_argument("--formats", nargs="*", default=["onnx", "openvino", "int8"])
    args = p.parse_args()
    export_all(args.weights, args.imgsz, args.data, args.formats)


if __name__ == "__main__":
    main()
