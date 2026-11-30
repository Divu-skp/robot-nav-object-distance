"""Magnitude pruning of the detector, with a sparsity sweep and mask-preserving fine-tuning.

    python -m navdet.optimize.prune sweep    --weights runs/detect/yolo26n_navdet/weights/best.pt
    python -m navdet.optimize.prune finetune --weights ... --sparsity 0.4 --epochs 5

What it does
------------
Global L1 *unstructured* pruning: across all Conv2d weights, the fraction `sparsity` of weights with
the smallest |w| is set to zero (torch.nn.utils.prune.global_unstructured).

* sweep     one-shot pruning at several sparsities, no retraining -> mAP vs. sparsity curve.
* finetune  prune once, then fine-tune for a few epochs while re-applying the zero mask after every
            optimiser step, so the network recovers accuracy without "un-pruning" itself.

Honest caveat (also in the README): dense GPU/CPU kernels do not skip zeros, so unstructured sparsity
reduces the *compressed* model size but not latency. Speed-ups need structured (channel) pruning or a
sparse-aware runtime; the lightweight-backbone and INT8 experiments are what move FPS here.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

from navdet.config import PROJECT_ROOT, load_yaml

OUT = PROJECT_ROOT / "docs" / "results"


def conv_params(model: nn.Module):
    return [(m, "weight") for m in model.modules() if isinstance(m, nn.Conv2d)]


def apply_global_pruning(model: nn.Module, sparsity: float) -> dict[nn.Module, torch.Tensor]:
    """Prune in place, make it permanent, return {module: bool mask of kept weights}."""
    params = conv_params(model)
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=sparsity)
    masks = {}
    for m, name in params:
        masks[m] = getattr(m, name + "_mask").detach().bool().clone()
        tprune.remove(m, name)  # bake zeros into .weight, drop the reparametrisation
    return masks


def sparsity_of(model: nn.Module) -> float:
    tot = zeros = 0
    for m, _ in conv_params(model):
        tot += m.weight.numel()
        zeros += (m.weight == 0).sum().item()
    return zeros / max(tot, 1)


def gz_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save({k: v.half() for k, v in model.state_dict().items()}, buf)
    return len(gzip.compress(buf.getvalue(), 6)) / 1e6


def data_yaml() -> str:
    return os.path.expanduser(load_yaml("train.yaml")["data"])


def cmd_sweep(args):
    from ultralytics import YOLO

    rows = []
    for s in args.sparsities:
        y = YOLO(args.weights)
        if s > 0:
            apply_global_pruning(y.model, s)
        m = y.val(data=data_yaml(), imgsz=640, batch=16, plots=False, verbose=False, half=True)
        r = {"sparsity_target": s, "sparsity_actual": sparsity_of(y.model), "mAP50": float(m.box.map50),
             "mAP50_95": float(m.box.map), "fp16_gzip_mb": gz_size_mb(y.model)}
        print(json.dumps(r))
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prune_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_sweep(rows)


def plot_sweep(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=130)
    x = [r["sparsity_actual"] * 100 for r in rows]
    ax.plot(x, [r["mAP50_95"] for r in rows], "o-", c="#2a6fdb", label="mAP50-95 (one-shot, no fine-tune)")
    ft = OUT / "prune_finetune.json"
    if ft.exists():
        f = json.loads(ft.read_text(encoding="utf-8"))
        ax.plot([f["sparsity_actual"] * 100], [f["mAP50_95"]], "*", ms=14, c="#d6402b",
                label=f"after {f['epochs']}-epoch masked fine-tune")
    ax.set_xlabel("conv weights pruned [%]")
    ax.set_ylabel("mAP50-95 (val)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Global L1 magnitude pruning")
    fig.tight_layout()
    (PROJECT_ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(PROJECT_ROOT / "docs" / "figures" / "pruning.png")


def cmd_finetune(args):
    from ultralytics import YOLO

    y = YOLO(args.weights)
    masks = apply_global_pruning(y.model, args.sparsity)
    name_masks = {}
    named = dict(y.model.named_modules())
    for n, mod in named.items():
        if mod in masks:
            name_masks[n] = masks[mod]
    pruned_pt = Path(args.weights).with_name(f"pruned{int(args.sparsity * 100)}_oneshot.pt")
    y.save(str(pruned_pt))

    def reapply(trainer):
        """Zero pruned weights in both the training model and its EMA copy after every step."""
        for mdl in (trainer.model, getattr(trainer.ema, "ema", None)):
            if mdl is None:
                continue
            mods = dict(mdl.named_modules())
            with torch.no_grad():
                for n, mask in name_masks.items():
                    if n in mods:
                        mods[n].weight.mul_(mask.to(mods[n].weight.device, mods[n].weight.dtype))

    t = YOLO(str(pruned_pt))
    t.add_callback("on_train_batch_end", reapply)
    t.add_callback("on_fit_epoch_end", reapply)
    name = f"{Path(args.weights).parents[1].name}_pruned{int(args.sparsity * 100)}"
    t.train(data=data_yaml(), epochs=args.epochs, imgsz=640, batch=16, lr0=args.lr0, warmup_epochs=0,
            close_mosaic=args.epochs, project=str(PROJECT_ROOT / "runs" / "detect"), name=name, exist_ok=True,
            workers=8, plots=False, fraction=args.fraction)
    best = PROJECT_ROOT / "runs" / "detect" / name / "weights" / "best.pt"
    f = YOLO(str(best))
    m = f.val(data=data_yaml(), imgsz=640, batch=16, plots=False, verbose=False, half=True)
    r = {"weights": str(best.relative_to(PROJECT_ROOT)), "sparsity_target": args.sparsity,
         "sparsity_actual": sparsity_of(f.model), "epochs": args.epochs, "mAP50": float(m.box.map50),
         "mAP50_95": float(m.box.map), "fp16_gzip_mb": gz_size_mb(f.model)}
    print(json.dumps(r, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prune_finetune.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    if (OUT / "prune_sweep.json").exists():
        plot_sweep(json.loads((OUT / "prune_sweep.json").read_text(encoding="utf-8")))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--weights", required=True)
    s.add_argument("--sparsities", type=float, nargs="*", default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    s.set_defaults(fn=cmd_sweep)
    f = sub.add_parser("finetune")
    f.add_argument("--weights", required=True)
    f.add_argument("--sparsity", type=float, default=0.4)
    f.add_argument("--epochs", type=int, default=5)
    f.add_argument("--lr0", type=float, default=0.002)
    f.add_argument("--fraction", type=float, default=1.0, help="fraction of the train set (smoke tests)")
    f.set_defaults(fn=cmd_finetune)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
