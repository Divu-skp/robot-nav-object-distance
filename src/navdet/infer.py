"""Run detection + distance estimation on images, a folder, a video or a webcam.

    python -m navdet.infer --weights runs/detect/yolo26n_navdet/weights/best.pt --source path/to/img_or_dir
    python -m navdet.infer --weights best.pt --source drive.mp4 --bev          # video with bird's-eye inset
    python -m navdet.infer --weights best_openvino_model --source 0 --show      # webcam, OpenVINO model

Writes annotated outputs to --out (default runs/infer) and a detections.jsonl with the numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from navdet.config import PROJECT_ROOT
from navdet.distance.bev import draw_bev
from navdet.pipeline import PALETTE, NavPerception

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def compose(frame: np.ndarray, vis: np.ndarray, nav: NavPerception, dets, bev: bool) -> np.ndarray:
    if not bev:
        return vis
    cam = nav.estimator(frame.shape[1], frame.shape[0]).camera
    b = draw_bev(frame, cam, dets, palette=PALETTE)
    b = cv2.resize(b, (int(b.shape[1] * vis.shape[0] / b.shape[0]), vis.shape[0]))
    return np.hstack([vis, b])


def records(name: str, dets) -> dict:
    return {"source": name, "detections": [
        {"class": d.name, "label": d.label, "conf": round(d.conf, 3), "xyxy": [round(v, 1) for v in d.xyxy],
         **({"distance_m": round(d.distance.distance_m, 2), "x_m": round(d.distance.x_m, 2),
             "z_m": round(d.distance.z_m, 2), "sigma_m": round(d.distance.sigma_m, 2),
             "method": d.distance.method} if d.distance else {})} for d in dets]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="image, folder, video file, or webcam index")
    p.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "infer"))
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--classes", nargs="*", help="only keep these class names")
    p.add_argument("--camera", default="camera.yaml")
    p.add_argument("--bev", action="store_true", help="append a bird's-eye-view panel")
    p.add_argument("--show", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="max images from a folder (0 = all)")
    args = p.parse_args()

    nav = NavPerception(args.weights, camera_cfg=args.camera, conf=args.conf, imgsz=args.imgsz,
                        device=args.device, classes=args.classes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.source)
    log = open(out / "detections.jsonl", "w", encoding="utf-8")

    if src.is_dir() or src.suffix.lower() in IMG_EXT:
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
        files = files[: args.limit] if args.limit else files
        for f in files:
            frame = cv2.imread(str(f))
            dets = nav(frame)
            vis = compose(frame, nav.annotate(frame, dets), nav, dets, args.bev)
            cv2.imwrite(str(out / f.name), vis)
            log.write(json.dumps(records(f.name, dets)) + "\n")
            if args.show:
                cv2.imshow("navdet", vis)
                if cv2.waitKey(0) == 27:
                    break
        print(f"{len(files)} images -> {out}")
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        writer, n, t0 = None, 0, time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = nav(frame)
            vis = compose(frame, nav.annotate(frame, dets), nav, dets, args.bev)
            fps = (n + 1) / (time.perf_counter() - t0)
            cv2.putText(vis, f"{fps:.1f} FPS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if writer is None:
                name = "webcam.mp4" if args.source.isdigit() else Path(args.source).stem + "_navdet.mp4"
                writer = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 30, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            log.write(json.dumps(records(f"frame_{n:06d}", dets)) + "\n")
            n += 1
            if args.show:
                cv2.imshow("navdet", vis)
                if cv2.waitKey(1) == 27:
                    break
        cap.release()
        if writer:
            writer.release()
        print(f"{n} frames -> {out}")
    log.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
