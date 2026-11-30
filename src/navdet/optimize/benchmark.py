"""Speed (FPS) and accuracy (mAP) of every model variant, on CPU and GPU, on the same images.

    python -m navdet.optimize.benchmark --variants configs/benchmark.yaml

Each variant is {name, weights, device, half}. For every variant we report
    * latency per stage (pre-process / inference / post-process, ms) and end-to-end FPS at batch 1,
      measured over --n real validation frames after --warmup frames (what a robot loop would see);
    * mAP50 and mAP50-95 on the validation split, computed WITH that exact model / precision / device,
      so quantisation or pruning losses show up honestly;
    * file size on disk.
Results go to docs/results/benchmark.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from navdet.config import PROJECT_ROOT, load_yaml


def dir_size_mb(p: Path) -> float:
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def bench_variant(v: dict, frames: list[Path], warmup: int, data: str, imgsz: int, do_map: bool) -> dict:
    import cv2
    import torch
    from ultralytics import YOLO

    weights = str(PROJECT_ROOT / v["weights"]) if not Path(v["weights"]).is_absolute() else v["weights"]
    device, half = v.get("device", "cpu"), bool(v.get("half", False))
    if device == "cpu":
        torch.set_num_threads(os.cpu_count())
    model = YOLO(weights, task="detect")
    imgs = [cv2.imread(str(f)) for f in frames]
    kw = dict(imgsz=imgsz, device=device, half=half, verbose=False, conf=0.25)
    for im in imgs[:warmup]:
        model.predict(im, **kw)
    pre, inf, post = [], [], []
    t0 = time.perf_counter()
    for im in imgs[warmup:]:
        r = model.predict(im, **kw)[0]
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    if device != "cpu":
        torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / max(1, len(imgs) - warmup)
    res = {
        "name": v["name"], "weights": v["weights"], "device": "GPU" if device != "cpu" else "CPU",
        "precision": v.get("precision", "FP16" if half else "FP32"),
        "pre_ms": float(np.mean(pre)), "inf_ms": float(np.mean(inf)), "post_ms": float(np.mean(post)),
        "fps_e2e": 1.0 / wall, "fps_inference": 1000.0 / float(np.mean(inf)),
        "size_mb": dir_size_mb(Path(weights)),
    }
    if do_map:
        m = YOLO(weights, task="detect").val(data=data, imgsz=imgsz, batch=1 if device == "cpu" else 16,
                                             device=device, half=half, plots=False, verbose=False)
        res.update(mAP50=float(m.box.map50), mAP50_95=float(m.box.map))
    print(json.dumps(res))
    return res


def to_markdown(rows: list[dict]) -> str:
    hdr = "| Variant | Device | Precision | Size (MB) | Inference (ms) | End-to-end FPS | mAP50 | mAP50-95 |\n"
    hdr += "|---|---|---|---:|---:|---:|---:|---:|\n"
    lines = []
    for r in rows:
        lines.append(f"| {r['name']} | {r['device']} | {r['precision']} | {r['size_mb']:.1f} | {r['inf_ms']:.1f} | "
                     f"{r['fps_e2e']:.1f} | {r.get('mAP50', float('nan')):.3f} | {r.get('mAP50_95', float('nan')):.3f} |")
    return hdr + "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", default="benchmark.yaml")
    p.add_argument("--n", type=int, default=300, help="timed frames per variant (after warm-up)")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--no-map", action="store_true", help="speed only")
    p.add_argument("--only", nargs="*", help="run only these variant names")
    p.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "results" / "benchmark"))
    args = p.parse_args()

    cfg = load_yaml(args.variants)
    data = os.path.expanduser(load_yaml("train.yaml")["data"])
    val_dir = Path(os.path.expanduser(load_yaml(data)["path"])) / "images" / "val"
    frames = sorted(val_dir.glob("*.jpg"))[: args.n + args.warmup]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    def key(v: dict) -> str:  # same model can be benchmarked on CPU and GPU
        dev = v.get("device", "cpu")
        return f"{v['name']}|{'CPU' if dev in ('cpu', 'CPU') else 'GPU'}|{v.get('precision', 'FP16' if v.get('half') else 'FP32')}"

    prev = {}
    if out.with_suffix(".json").exists():
        prev = {f"{r['name']}|{r['device']}|{r['precision']}": r
                for r in json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))}
    for v in cfg["variants"]:
        if args.only and v["name"] not in args.only:
            continue
        if not (PROJECT_ROOT / v["weights"]).exists() and not Path(v["weights"]).exists():
            print(f"skip {v['name']}: {v['weights']} not found")
            continue
        prev[key(v)] = bench_variant(v, frames, args.warmup, data, args.imgsz, not args.no_map)
        rows = [prev[key(x)] for x in cfg["variants"] if key(x) in prev]  # keep config order
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        out.with_suffix(".md").write_text(to_markdown(rows), encoding="utf-8")
    print(out.with_suffix(".md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
