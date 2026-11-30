"""Bird's-eye view via the ground-plane homography (extra credit: homography / perspective transform).

The camera model gives the homography G that maps road coordinates (X, Z) in metres to pixels
(see Camera.ground_homography). Composing its inverse with a metric "canvas" transform A,
    pixel_bev = A @ G^-1 @ pixel_image,     A = [[s, 0, W/2], [0, -s, H_bev], [0, 0, 1]]
warps the road into a top-down map at s pixels per metre, camera at the bottom centre. Detections
are drawn at the (X, Z) the distance estimator produced, so the map and the labels agree.
"""
from __future__ import annotations

import cv2
import numpy as np

from navdet.distance.geometry import Camera


def bev_canvas_transform(width_px: int, height_px: int, px_per_m: float) -> np.ndarray:
    return np.array([[px_per_m, 0, width_px / 2], [0, -px_per_m, height_px], [0, 0, 1.0]])


def warp_to_bev(frame: np.ndarray, cam: Camera, max_range_m: float = 40.0, half_width_m: float = 12.0,
                px_per_m: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns (bev image, 3x3 transform ground (X, Z, 1) -> bev pixel)."""
    W, H = int(2 * half_width_m * px_per_m), int(max_range_m * px_per_m)
    A = bev_canvas_transform(W, H, px_per_m)
    M = A @ np.linalg.inv(cam.ground_homography())
    # mask out everything above (just below) the horizon, where the inverse projection blows up
    src = frame.copy()
    src[: int(min(frame.shape[0], max(0, cam.horizon_y + 0.02 * frame.shape[0])))] = 0
    return cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR), A


def draw_bev(frame: np.ndarray, cam: Camera, dets, max_range_m: float = 40.0, half_width_m: float = 12.0,
             px_per_m: float = 10.0, palette: dict | None = None) -> np.ndarray:
    bev, A = warp_to_bev(frame, cam, max_range_m, half_width_m, px_per_m)
    bev = (bev * 0.6).astype(np.uint8)
    H, W = bev.shape[:2]
    for r in range(5, int(max_range_m) + 1, 5):  # range rings every 5 m
        cv2.circle(bev, (W // 2, H), int(r * px_per_m), (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(bev, f"{r}m", (W // 2 + 3, H - int(r * px_per_m) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (160, 160, 160), 1, cv2.LINE_AA)
    for d in dets:
        if d.distance is None:
            continue
        p = A @ np.array([d.distance.x_m, d.distance.z_m, 1.0])
        u, v = int(p[0]), int(p[1])
        if 0 <= u < W and 0 <= v < H:
            col = (palette or {}).get(d.name, (255, 255, 255))
            cv2.circle(bev, (u, v), 5, col, -1, cv2.LINE_AA)
            cv2.circle(bev, (u, v), 5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(bev, (W // 2, H - 4), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)
    return bev
