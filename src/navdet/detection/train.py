"""Fine-tune a pretrained YOLO detector on the navdet dataset (transfer learning).

    python -m navdet.detection.train                                  # uses configs/train.yaml
    python -m navdet.detection.train model=weights/yolo26s.pt name=yolo26s_navdet epochs=30
    python -m navdet.detection.train --eval runs/detect/yolo26n_navdet/weights/best.pt split=test

Any ``key=value`` pair overrides configs/train.yaml (same keys as the Ultralytics trainer).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from navdet.config import PROJECT_ROOT, load_yaml


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)  # "30" -> 30, "true" -> True, "a.pt" -> "a.pt"
    return out


def resolve_paths(cfg: dict) -> dict:
    cfg = dict(cfg)
    cfg["data"] = os.path.expanduser(str(cfg["data"]))
    for key in ("model", "project"):
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key] = str(PROJECT_ROOT / cfg[key])
    return cfg


def train(cfg: dict):
    from ultralytics import YOLO

    cfg = resolve_paths(cfg)
    model = YOLO(cfg.pop("model"))
    model.train(**cfg)
    return model


def evaluate(weights: str, overrides: dict) -> dict:
    """Validate a trained model; writes per-class AP to <run>/metrics_<split>.json."""
    from ultralytics import YOLO

    base = resolve_paths(load_yaml("train.yaml"))
    split = overrides.pop("split", "val")
    m = YOLO(weights)
    r = m.val(data=base["data"], split=split, imgsz=overrides.pop("imgsz", base["imgsz"]),
              batch=overrides.pop("batch", 16), plots=True, **overrides)
    per_class = {m.names[c]: float(ap) for c, ap in zip(r.box.ap_class_index, r.box.maps[r.box.ap_class_index])}
    out = {"weights": weights, "split": split, "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
           "precision": float(r.box.mp), "recall": float(r.box.mr), "per_class_mAP50_95": per_class}
    path = Path(weights).resolve().parent.parent / f"metrics_{split}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="train.yaml")
    p.add_argument("--eval", metavar="WEIGHTS", help="evaluate these weights instead of training")
    p.add_argument("overrides", nargs="*", help="key=value overrides")
    args = p.parse_args()
    over = parse_overrides(args.overrides)
    if args.eval:
        evaluate(args.eval, over)
    else:
        train({**load_yaml(args.config), **over})


if __name__ == "__main__":
    main()
