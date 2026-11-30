"""Synthetic checks: project an object of known size at a known position, then recover its distance."""
import math

import numpy as np
import pytest

from navdet.distance.geometry import Camera, DistanceEstimator

CFG = {
    "reference_size": [1280, 720], "fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0,
    "camera_height_m": 1.35, "horizon_y": 340.0,  # horizon above centre -> camera pitched down ~1.1 deg
}
PRIORS = {
    "person": {"height_m": 1.70, "side": "height", "rel_sigma": 0.10, "ground": True},
    "stop_sign": {"height_m": 0.76, "side": "max", "rel_sigma": 0.15, "ground": False},
}


def project(cam: Camera, pts_level: np.ndarray) -> np.ndarray:
    p = (cam.K @ cam.R @ pts_level.T).T
    return p[:, :2] / p[:, 2:3]


def box_for(cam: Camera, X: float, Z: float, height: float, width: float, bottom_y: float) -> list[float]:
    """Image box of an upright rectangle whose base is at level-frame y = bottom_y."""
    corners = np.array([[X + dx, bottom_y - dy, Z] for dx in (-width / 2, width / 2) for dy in (0, height)])
    uv = project(cam, corners)
    return [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]


@pytest.mark.parametrize("X,Z", [(0.0, 5.0), (1.5, 12.0), (-3.0, 25.0), (2.0, 40.0)])
def test_person_on_ground(X, Z):
    cam = Camera.from_config(CFG)
    est = DistanceEstimator(cam, PRIORS)
    box = box_for(cam, X, Z, 1.70, 0.5, cam.cam_height)
    d = est.estimate(box, "person")
    truth = math.hypot(X, Z)
    assert d.method == "fused"
    assert d.distance_m == pytest.approx(truth, rel=0.02)
    assert d.parts["ground"] == pytest.approx(truth, rel=0.01)  # ground plane is exact for exact boxes


def test_stop_sign_size_only():
    cam = Camera.from_config(CFG)
    est = DistanceEstimator(cam, PRIORS)
    box = box_for(cam, 2.5, 18.0, 0.76, 0.76, bottom_y=cam.cam_height - 2.1)  # mounted 2.1 m high
    d = est.estimate(box, "stop_sign")
    assert d.method == "size"
    assert d.distance_m == pytest.approx(math.hypot(2.5, 18.0), rel=0.03)


def test_intrinsics_rescale_with_resolution():
    full, half = Camera.from_config(CFG, 1280, 720), Camera.from_config(CFG, 640, 360)
    box = box_for(full, 1.0, 10.0, 1.70, 0.5, full.cam_height)
    d_full = DistanceEstimator(full, PRIORS).estimate(box, "person")
    d_half = DistanceEstimator(half, PRIORS).estimate([v / 2 for v in box], "person")
    assert d_half.distance_m == pytest.approx(d_full.distance_m, rel=1e-6)


def test_truncated_bottom_disables_ground_and_height():
    cam = Camera.from_config(CFG)
    est = DistanceEstimator(cam, PRIORS)
    assert est.estimate([600, 400, 700, 720], "person") is None  # height cut by frame, contact not visible


def test_above_horizon_has_no_ground_point():
    cam = Camera.from_config(CFG)
    assert cam.pixel_to_ground(640, cam.horizon_y - 10) is None


def test_ground_homography_roundtrip():
    cam = Camera.from_config(CFG)
    for X, Z in [(0, 4), (3, 9), (-5, 30)]:
        uv = cam.ground_homography() @ np.array([X, Z, 1.0])
        g = cam.pixel_to_ground(uv[0] / uv[2], uv[1] / uv[2])
        assert g == pytest.approx((X, Z), abs=1e-6)
