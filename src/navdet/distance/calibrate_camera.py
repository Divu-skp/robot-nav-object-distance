"""Calibrate a real robot camera with a printed checkerboard (Zhang's method, OpenCV).

    python -m navdet.distance.calibrate_camera --images calib/*.jpg --pattern 9 6 --square 0.025 \
        --camera-height 0.30 --out configs/camera_robot.yaml

Take ~15-25 photos of the board at different positions/tilts filling the frame. --pattern is the
number of INNER corners (columns rows), --square the square size in metres.

The output is a drop-in replacement for configs/camera.yaml (pass --camera camera_robot.yaml to
navdet.infer). The horizon row is derived from the mounting pitch you measure (0 = level camera);
camera height is measured with a tape. Lens distortion is reported; for wide-angle lenses undistort
frames (cv2.undistort) before detection so the pinhole model used for distance holds.
"""
from __future__ import annotations

import argparse
import glob
import math

import cv2
import numpy as np
import yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="glob, e.g. 'calib/*.jpg'")
    p.add_argument("--pattern", type=int, nargs=2, default=[9, 6], metavar=("COLS", "ROWS"))
    p.add_argument("--square", type=float, default=0.025, help="square size in metres")
    p.add_argument("--camera-height", type=float, required=True, help="lens height above the floor (m)")
    p.add_argument("--pitch-deg", type=float, default=0.0, help="downward tilt of the camera (deg)")
    p.add_argument("--out", default="configs/camera_robot.yaml")
    args = p.parse_args()

    cols, rows = args.pattern
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    files = sorted(glob.glob(args.images))
    for f in files:
        gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if ok:
            obj_pts.append(obj)
            img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
    print(f"board found in {len(obj_pts)}/{len(files)} images")
    if len(obj_pts) < 5:
        raise SystemExit("need at least 5 good views")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    horizon = cy - fy * math.tan(math.radians(args.pitch_deg))
    print(f"RMS reprojection error {rms:.3f} px | fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    print(f"distortion k1..k3,p1,p2 = {np.round(dist.ravel(), 4).tolist()}")
    cfg = {
        "reference_size": list(size), "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        "camera_height_m": args.camera_height, "horizon_y": float(horizon),
        "bottom_edge_sigma_px": 4.0, "camera_height_sigma_m": 0.02,
        "distortion": [float(x) for x in dist.ravel()], "rms_reprojection_px": float(rms),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
