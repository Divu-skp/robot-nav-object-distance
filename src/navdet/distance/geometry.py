"""Monocular distance estimation from a bounding box, using only pinhole-camera geometry.

Coordinate frames
-----------------
* Camera frame: x right, y down, z along the optical axis.
* Level frame:  same origin, but z is horizontal (the camera frame rotated up by the pitch).
  The ground is the plane y = +H (H = camera height above the road).

Two independent estimates
-------------------------
1. Known size (similar triangles). An object of real height H_obj that spans h pixels lies at
   depth  Z = f_y * H_obj / h.  Works for every class, but inherits the spread of real sizes.

2. Ground plane (contact point). For an object standing on the road, the bottom edge of its box
   is where it touches the ground. The ray through that pixel hits the plane y = H at
       Z = H / tan(alpha + theta),   alpha = atan((v_bottom - c_y) / f_y),   theta = pitch
   which, for a level camera, is the classic  Z = f_y * H / (v_bottom - v_horizon).
   It does not care how big the object is, but its error grows ~Z^2 (one pixel near the horizon
   is many metres), and it is invalid when the bottom edge is cut off by the frame.

The two are fused by inverse-variance weighting, which automatically trusts the ground plane
up close and the size prior far away.

The reported distance is the horizontal range from the camera to the object, sqrt(X^2 + Z^2),
where X is the lateral offset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from navdet.config import load_yaml

EDGE_MARGIN_PX = 2.0  # a box this close to the frame border is treated as truncated


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    cam_height: float  # metres above ground
    pitch: float  # radians, positive = tilted down
    bottom_sigma_px: float = 4.0
    cam_height_sigma: float = 0.10

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg: dict | str = "camera.yaml", width: int | None = None,
                    height: int | None = None) -> "Camera":
        """Build a camera for a frame of size (width, height), rescaling the reference intrinsics."""
        if isinstance(cfg, str):
            cfg = load_yaml(cfg)
        ref_w, ref_h = cfg["reference_size"]
        width, height = width or ref_w, height or ref_h
        sx, sy = width / ref_w, height / ref_h
        fy = cfg["fy"] * sy
        cy = cfg["cy"] * sy
        horizon = cfg.get("horizon_y")
        horizon = cy if horizon is None else horizon * sy
        pitch = math.atan2(cy - horizon, fy)  # horizon above centre -> camera tilted down
        return cls(
            fx=cfg["fx"] * sx, fy=fy, cx=cfg["cx"] * sx, cy=cy, width=width, height=height,
            cam_height=cfg["camera_height_m"], pitch=pitch,
            bottom_sigma_px=cfg.get("bottom_edge_sigma_px", 4.0) * sy,
            cam_height_sigma=cfg.get("camera_height_sigma_m", 0.10),
        )

    # ------------------------------------------------------------------ matrices
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        """Rotation level-frame -> camera-frame (camera tilted down by `pitch`)."""
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    @property
    def horizon_y(self) -> float:
        return self.cy - self.fy * math.tan(self.pitch)

    def ground_homography(self) -> np.ndarray:
        """3x3 homography mapping ground coordinates (X, Z, 1) [metres] -> image pixels (u, v, 1).

        A ground point in the level frame is (X, H, Z) = M @ (X, Z, 1) with M = [[1,0,0],[0,0,H],[0,1,0]],
        so the full projection is  K @ R @ M.  Its inverse maps pixels back onto the road (used for the
        ground-plane distance and for the bird's-eye view).
        """
        M = np.array([[1, 0, 0], [0, 0, self.cam_height], [0, 1, 0]], dtype=float)
        return self.K @ self.R @ M

    # ------------------------------------------------------------------ geometry
    def pixel_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
        """Intersect the ray through pixel (u, v) with the road. Returns (X, Z) metres or None above horizon."""
        if v <= self.horizon_y + 1.0:
            return None
        g = np.linalg.solve(self.ground_homography(), np.array([u, v, 1.0]))
        X, Z = g[0] / g[2], g[1] / g[2]
        return (float(X), float(Z)) if Z > 0 else None

    def backproject(self, u: float, v: float, depth: float) -> np.ndarray:
        """Point at optical-axis depth `depth` along pixel (u, v), expressed in the level frame."""
        p_cam = depth * np.linalg.solve(self.K, np.array([u, v, 1.0]))
        return self.R.T @ p_cam


@dataclass
class DistanceEstimate:
    distance_m: float  # horizontal range sqrt(X^2 + Z^2)
    x_m: float  # lateral offset, + = right of camera
    z_m: float  # forward distance
    sigma_m: float  # 1-sigma uncertainty of distance_m
    method: str  # "size", "ground" or "fused"
    parts: dict = field(default_factory=dict)  # individual estimates, for debugging / the README


class DistanceEstimator:
    def __init__(self, camera: Camera, priors: dict | str = "objects.yaml"):
        self.camera = camera
        self.priors = load_yaml(priors) if isinstance(priors, str) else priors

    # Each helper returns (X, Z, sigma_range) or None.
    def _size_estimate(self, box, prior):
        cam = self.camera
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        cut_top, cut_bottom = y1 <= EDGE_MARGIN_PX, y2 >= cam.height - EDGE_MARGIN_PX
        cut_left, cut_right = x1 <= EDGE_MARGIN_PX, x2 >= cam.width - EDGE_MARGIN_PX
        if prior.get("side", "height") == "max":
            # Use the longer side, unless that side is truncated by the frame.
            use_h = h >= w
            if use_h and (cut_top or cut_bottom):
                use_h = False
            if not use_h and (cut_left or cut_right):
                use_h = True
        else:
            use_h = True
        if use_h and (cut_top or cut_bottom):
            return None  # visible height is only a lower bound -> distance would be overestimated
        if not use_h and (cut_left or cut_right):
            return None
        px, f = (h, cam.fy) if use_h else (w, cam.fx)
        if px < 2:
            return None
        depth = f * prior["height_m"] / px
        p = cam.backproject((x1 + x2) / 2, (y1 + y2) / 2, depth)
        X, Z = float(p[0]), float(p[2])
        rng = math.hypot(X, Z)
        return X, Z, prior["rel_sigma"] * rng

    def _ground_estimate(self, box):
        cam = self.camera
        x1, y1, x2, y2 = box
        if y2 >= cam.height - EDGE_MARGIN_PX:
            return None  # contact point not visible
        g = cam.pixel_to_ground((x1 + x2) / 2, y2)
        if g is None:
            return None
        X, Z = g
        rng = math.hypot(X, Z)
        # dZ/dv = Z^2 / (f*H) for a level camera; plus relative error from the camera-height prior.
        s_px = rng ** 2 * cam.bottom_sigma_px / (cam.fy * cam.cam_height)
        s_h = rng * cam.cam_height_sigma / cam.cam_height
        return X, Z, math.hypot(s_px, s_h)

    def estimate(self, box_xyxy, class_name: str) -> DistanceEstimate | None:
        prior = self.priors.get(class_name)
        if prior is None:
            return None
        box = [float(v) for v in box_xyxy]
        size = self._size_estimate(box, prior)
        ground = self._ground_estimate(box) if prior.get("ground") else None
        parts = {}
        if size:
            parts["size"] = math.hypot(size[0], size[1])
        if ground:
            parts["ground"] = math.hypot(ground[0], ground[1])

        if size and ground:
            w_s, w_g = 1 / size[2] ** 2, 1 / ground[2] ** 2
            X = (w_s * size[0] + w_g * ground[0]) / (w_s + w_g)
            Z = (w_s * size[1] + w_g * ground[1]) / (w_s + w_g)
            return DistanceEstimate(math.hypot(X, Z), X, Z, (w_s + w_g) ** -0.5, "fused", parts)
        if size or ground:
            X, Z, s = size or ground
            return DistanceEstimate(math.hypot(X, Z), X, Z, s, "size" if size else "ground", parts)
        return None
