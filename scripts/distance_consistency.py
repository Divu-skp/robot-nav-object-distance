"""Self-consistency check of the two distance estimates on BDD100K val cars.

BDD100K has no metric ground truth, so absolute accuracy cannot be measured here. What can be checked
is that the two *independent* estimates (known size vs. ground-plane contact point) agree, and that their
disagreement grows with distance as the error model predicts (ground plane ~Z^2, size prior ~Z).

    python scripts/distance_consistency.py      -> docs/figures/distance_consistency.png + numbers
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from navdet.config import PROJECT_ROOT, class_names, load_yaml
from navdet.distance.geometry import Camera, DistanceEstimator


def main() -> None:
    root = Path(os.path.expanduser("~/datasets/navdet"))
    car = class_names().index("car")
    cam = Camera.from_config("camera.yaml", 640, 360)
    est = DistanceEstimator(cam)
    prior = est.priors["car"]
    zs, zg = [], []
    for f in sorted((root / "labels_bdd" / "val").glob("*.txt")):
        for line in f.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            if int(c) != car:
                continue
            cx, cy, w, h = float(cx) * 640, float(cy) * 360, float(w) * 640, float(h) * 360
            if h < 8:
                continue
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            s, g = est._size_estimate(box, prior), est._ground_estimate(box)
            if s and g:
                zs.append(math.hypot(s[0], s[1]))
                zg.append(math.hypot(g[0], g[1]))
    zs, zg = np.array(zs), np.array(zg)
    ratio = zg / zs
    bins = [0, 10, 20, 30, 50, 80]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (zs >= lo) & (zs < hi)
        if m.sum() > 20:
            q25, q50, q75 = np.percentile(ratio[m], [25, 50, 75])
            rows.append({"range_m": f"{lo}-{hi}", "n": int(m.sum()), "median_ratio": round(float(q50), 3),
                         "iqr_ratio": [round(float(q25), 3), round(float(q75), 3)]})
    out = {"cars": int(len(zs)), "median_ground_over_size": round(float(np.median(ratio)), 3), "by_range": rows}
    print(json.dumps(out, indent=2))
    (PROJECT_ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "docs" / "results" / "distance_consistency.json").write_text(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=130)
    a1.scatter(zs, zg, s=2, alpha=0.25, c="#2a6fdb")
    a1.plot([1, 120], [1, 120], c="#d6402b", lw=1.5, label="agreement")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(2, 120); a1.set_ylim(2, 400)
    a1.set_xlabel("size-prior distance [m]"); a1.set_ylabel("ground-plane distance [m]")
    a1.set_title(f"{len(zs)} val cars: two independent estimates"); a1.legend(fontsize=8)
    centers = [np.mean([float(r["range_m"].split("-")[0]), float(r["range_m"].split("-")[1])]) for r in rows]
    a2.plot(centers, [r["median_ratio"] for r in rows], "o-", c="#2a6fdb", label="median ground/size")
    a2.fill_between(centers, [r["iqr_ratio"][0] for r in rows], [r["iqr_ratio"][1] for r in rows],
                    color="#2a6fdb", alpha=0.2, label="interquartile range")
    a2.axhline(1, c="#d6402b", lw=1)
    a2.set_xlabel("distance (size prior) [m]"); a2.set_ylabel("ratio")
    a2.set_title("Ground plane agrees < 20 m, biased short beyond"); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "docs" / "figures" / "distance_consistency.png")


if __name__ == "__main__":
    main()
