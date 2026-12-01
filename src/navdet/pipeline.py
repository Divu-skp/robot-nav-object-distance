"""Detector + distance estimator + annotation, as one reusable object.

    from navdet.pipeline import NavPerception
    nav = NavPerception("runs/detect/yolo26n_navdet/weights/best.pt")
    dets = nav(frame_bgr)                 # list[Detection]
    vis = nav.annotate(frame_bgr, dets)   # boxes labelled e.g. "Cone, 1.5m"

Works with any weights format Ultralytics can load (.pt, ONNX, OpenVINO dir, TensorRT .engine),
so the same code runs the optimised edge models.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from navdet.config import display_name, load_yaml
from navdet.distance.geometry import Camera, DistanceEstimate, DistanceEstimator

# BGR colours, one per class (colour-blind friendly-ish, high contrast on road scenes)
PALETTE = {
    "person": (60, 76, 231), "rider": (34, 126, 230), "car": (219, 152, 52), "truck": (182, 89, 155),
    "bus": (156, 188, 26), "bicycle": (15, 196, 241), "motorcycle": (113, 204, 46),
    "traffic_light": (0, 215, 255), "traffic_sign": (240, 240, 240), "stop_sign": (43, 57, 192),
    "traffic_cone": (0, 140, 255), "barrier": (255, 0, 255),
}


@dataclass
class Detection:
    name: str
    conf: float
    xyxy: tuple[float, float, float, float]
    distance: DistanceEstimate | None

    @property
    def label(self) -> str:
        d = f", {self.distance.distance_m:.1f}m" if self.distance else ""
        return f"{display_name(self.name)}{d}"


class NavPerception:
    def __init__(self, weights: str, camera_cfg: str | dict = "camera.yaml", priors: str | dict = "objects.yaml",
                 conf: float = 0.3, imgsz: int = 640, device=None, classes: list[str] | None = None,
                 dedup_iou: float = 0.7):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.dedup_iou = dedup_iou
        self.camera_cfg = load_yaml(camera_cfg) if isinstance(camera_cfg, str) else camera_cfg
        self.priors = load_yaml(priors) if isinstance(priors, str) else priors
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.keep = set(classes) if classes else None
        self._estimators: dict[tuple[int, int], DistanceEstimator] = {}

    def estimator(self, w: int, h: int) -> DistanceEstimator:
        if (w, h) not in self._estimators:  # intrinsics rescaled to this frame size
            self._estimators[(w, h)] = DistanceEstimator(Camera.from_config(self.camera_cfg, w, h), self.priors)
        return self._estimators[(w, h)]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        import torch
        from torchvision.ops import batched_nms

        h, w = frame.shape[:2]
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        est = self.estimator(w, h)
        b = r.boxes
        # YOLO26 is NMS-free (one-to-one head); after a short fine-tune it still emits the occasional
        # near-identical duplicate, so a cheap class-wise NMS at a high IoU removes only those.
        keep = batched_nms(b.xyxy.float().cpu(), b.conf.float().cpu(), b.cls.cpu().long(), self.dedup_iou)
        keep = sorted(keep.tolist())
        dets = []
        for c, s, box in zip(b.cls[keep].tolist(), b.conf[keep].tolist(), b.xyxy[keep].tolist()):
            name = r.names[int(c)]
            if self.keep and name not in self.keep:
                continue
            dets.append(Detection(name, s, tuple(box), est.estimate(box, name)))
        return dets

    @staticmethod
    def annotate(frame: np.ndarray, dets: list[Detection], show_conf: bool = False) -> np.ndarray:
        img = frame.copy()
        scale = max(img.shape[:2]) / 1280
        th, fs = max(1, round(2 * scale)), 0.55 * max(scale, 0.6)
        # draw far objects first so near ones end up on top
        for d in sorted(dets, key=lambda d: -(d.distance.distance_m if d.distance else 1e9)):
            x1, y1, x2, y2 = map(int, d.xyxy)
            col = PALETTE.get(d.name, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
            text = d.label + (f" {d.conf:.2f}" if show_conf else "")
            (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ty = y1 - 4 if y1 - tht - 6 > 0 else y2 + tht + 4
            cv2.rectangle(img, (x1, ty - tht - 3), (x1 + tw + 4, ty + base - 1), col, -1)
            lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
            cv2.putText(img, text, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (0, 0, 0) if lum > 140 else (255, 255, 255), 1, cv2.LINE_AA)
        return img
