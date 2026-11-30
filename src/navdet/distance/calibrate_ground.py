"""Fit the horizon row and camera height of the BDD100K dashcams from labelled car boxes.

Why this works (level camera, pinhole model)
-------------------------------------------
For a car of real height H_car standing on the road at depth Z, seen by a camera mounted H_cam above
the road:
    box height        h   = f * H_car / Z
    bottom-edge row   v_b = v_h + f * H_cam / Z           (v_h = horizon row)
Eliminating Z and f:
    h = (H_car / H_cam) * (v_b - v_h)  =  k * v_b - k * v_h
so a straight-line fit of box height against bottom-edge row over thousands of cars gives
    slope k     -> H_cam = H_car / k
    intercept   -> v_h   = -intercept / k
The focal length cancels, which is why it cannot be recovered this way and stays an assumption.

BDD100K dashcams are mounted at different angles (and roads are hilly), so the horizon row v_h
changes from image to image. Pooling all cars into one regression treats that as noise in v_b,
which biases the slope towards zero (errors-in-variables attenuation). Instead we fit a
*fixed-effects* model: every image i gets its own horizon, the camera height is shared:
    h_ij = k * v_b,ij - k * v_h,i
Subtracting the per-image means removes v_h,i entirely:
    h_ij - mean_i(h) = k * (v_b,ij - mean_i(v_b))
so k comes from the within-image spread of cars only. The per-image horizons are then recovered as
v_h,i = mean_i(v_b) - mean_i(h) / k and summarised by their median.

Only cars that are neither occluded nor truncated are used, only images with >= 3 such cars, and
the fit is made robust to outliers (SUVs vs. sedans, cars on slopes, label noise) by iterative trimming.

    python -m navdet.distance.calibrate_ground --labels-zip bdd100k_labels.zip --write
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from pathlib import Path

import numpy as np

from navdet.config import CONFIG_DIR, PROJECT_ROOT, load_yaml


def collect_cars(labels_zip: str, n_images: int, seed: int = 0, min_px: float = 12.0, min_cars: int = 3):
    """Return arrays (image_index, v_b, h) for clean car boxes in images with >= min_cars of them."""
    with zipfile.ZipFile(labels_zip) as z:
        members = [m for m in z.namelist() if m.endswith(".json") and "/train/" in m]
        random.Random(seed).shuffle(members)
        img, v_b, h = [], [], []
        n_img = 0
        for m in members[:n_images]:
            d = json.loads(z.read(m))
            cars = []
            for fr in d.get("frames") or []:
                for o in fr.get("objects") or []:
                    if o.get("category") != "car" or "box2d" not in o:
                        continue
                    a = o.get("attributes") or {}
                    if a.get("occluded") or a.get("truncated"):
                        continue
                    b = o["box2d"]
                    bh, bw = b["y2"] - b["y1"], b["x2"] - b["x1"]
                    if bh < min_px or bw < min_px or b["y2"] > 715:
                        continue
                    cars.append((b["y2"], bh))
            if len(cars) >= min_cars:
                for vb, bh in cars:
                    img.append(n_img)
                    v_b.append(vb)
                    h.append(bh)
                n_img += 1
    return np.array(img), np.array(v_b, float), np.array(h, float)


def _demean(x: np.ndarray, groups: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sums = np.bincount(groups[keep], weights=x[keep], minlength=groups.max() + 1)
    cnts = np.bincount(groups[keep], minlength=groups.max() + 1)
    means = sums / np.maximum(cnts, 1)
    return x - means[groups], means


def fixed_effects_fit(groups, v_b, h, iters: int = 6, k_mad: float = 2.5):
    """Within-image slope k with iterative outlier trimming. Returns k, per-image horizons, keep mask."""
    keep = np.ones_like(v_b, dtype=bool)
    for _ in range(iters):
        cnts = np.bincount(groups[keep], minlength=groups.max() + 1)
        keep &= cnts[groups] >= 2  # need >= 2 cars per image to have within-image spread
        xd, _ = _demean(v_b, groups, keep)
        yd, _ = _demean(h, groups, keep)
        k = float(np.sum(xd[keep] * yd[keep]) / np.sum(xd[keep] ** 2))
        r = yd - k * xd
        mad = np.median(np.abs(r[keep])) * 1.4826
        keep = np.abs(r) < k_mad * mad
    _, mean_vb = _demean(v_b, groups, keep)
    _, mean_h = _demean(h, groups, keep)
    valid = np.bincount(groups[keep], minlength=groups.max() + 1) >= 2
    horizons = (mean_vb - mean_h / k)[valid]
    return k, horizons, keep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels-zip", required=True)
    p.add_argument("--n-images", type=int, default=15000)
    p.add_argument("--car-height", type=float, default=1.50, help="assumed mean real car height (m)")
    p.add_argument("--write", action="store_true", help="update camera_height_m / horizon_y in configs/camera.yaml")
    p.add_argument("--plot", default=str(PROJECT_ROOT / "docs" / "figures" / "ground_calibration.png"))
    args = p.parse_args()

    groups, v_b, h = collect_cars(args.labels_zip, args.n_images)
    k, horizons, keep = fixed_effects_fit(groups, v_b, h)
    horizon = float(np.median(horizons))
    cam_h = args.car_height / k
    q25, q75 = np.percentile(horizons, [25, 75])
    print(f"cars used: {keep.sum()} / {len(v_b)} in {len(horizons)} images (after outlier trimming)")
    print(f"within-image slope k = {k:.4f}  ->  camera height = {args.car_height} / k = {cam_h:.2f} m")
    print(f"horizon row (1280x720): median {horizon:.1f} px, IQR {q25:.0f}-{q75:.0f} px")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        xd, _ = _demean(v_b, groups, keep)
        yd, _ = _demean(h, groups, keep)
        in_fit = (np.bincount(groups[keep], minlength=groups.max() + 1) >= 2)[groups]  # image still in the fit
        out = ~keep & in_fit
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), dpi=130)
        ax1.scatter(xd[out], yd[out], s=2, c="#bbbbbb", label="trimmed outliers")
        ax1.scatter(xd[keep], yd[keep], s=2, c="#2a6fdb", alpha=0.3, label="cars used")
        xs = np.array([xd[keep].min(), xd[keep].max()])
        ax1.plot(xs, k * xs, c="#d6402b", lw=2, label=f"slope k = {k:.3f}  ->  H_cam = {cam_h:.2f} m")
        ax1.set_xlabel("v_b - mean_image(v_b)  [px]")
        ax1.set_ylabel("h - mean_image(h)  [px]")
        ax1.set_title("Within-image fit (horizon removed)")
        ax1.legend(loc="upper left", fontsize=8, markerscale=4)
        ax2.hist(horizons, bins=60, range=(150, 550), color="#2a6fdb", alpha=0.8)
        ax2.axvline(horizon, c="#d6402b", lw=2, label=f"median horizon = {horizon:.0f} px")
        ax2.set_xlabel("per-image horizon row v_h [px, 1280x720]")
        ax2.set_ylabel("images")
        ax2.set_title("Horizon varies between dashcams")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot)
        print(f"plot -> {args.plot}")

    if args.write:
        path = CONFIG_DIR / "camera.yaml"
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(camera_height_m:\s*)[\d.]+", rf"\g<1>{cam_h:.2f}", text)
        text = re.sub(r"(horizon_y:\s*)[\d.]+", rf"\g<1>{horizon:.1f}", text)
        path.write_text(text, encoding="utf-8")
        assert abs(load_yaml(path)["camera_height_m"] - round(cam_h, 2)) < 1e-9
        print(f"updated {path}")


if __name__ == "__main__":
    main()
