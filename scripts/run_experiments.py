"""Run every experiment in the README end to end, in order, with one log per step.

    python scripts/run_experiments.py                 # everything
    python scripts/run_experiments.py --from export   # resume from a step

Steps are skipped when their output already exists, so the script can be re-run after an interruption.
Logs: runs/logs/<step>.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "detect"
N, S = RUN / "yolo26n_navdet" / "weights" / "best.pt", RUN / "yolo26s_navdet" / "weights" / "best.pt"
TEST_IMAGES = Path(os.path.expanduser("~/datasets/navdet/images/test"))
PY = sys.executable

# Ordered so that everything about the main (lightweight) model is ready first; the larger YOLO26s
# backbone for the comparison trains afterwards, and the full benchmark runs last.
STEPS = [
    ("train_n", [PY, "-m", "navdet.detection.train"], N),
    ("eval_n_val", [PY, "-m", "navdet.detection.train", "--eval", str(N), "split=val"], N.parents[1] / "metrics_val.json"),
    ("eval_n_test", [PY, "-m", "navdet.detection.train", "--eval", str(N), "split=test"], N.parents[1] / "metrics_test.json"),
    ("samples", [PY, "-m", "navdet.infer", "--weights", str(N), "--source", str(TEST_IMAGES), "--limit", "60",
                 "--bev", "--out", str(ROOT / "runs/infer/test_samples")], ROOT / "runs/infer/test_samples/detections.jsonl"),
    ("export", [PY, "-m", "navdet.optimize.export", "--weights", str(N)], N.parent / "best_int8_openvino_model"),
    ("prune_sweep", [PY, "-m", "navdet.optimize.prune", "sweep", "--weights", str(N)], ROOT / "docs/results/prune_sweep.json"),
    ("prune_finetune", [PY, "-m", "navdet.optimize.prune", "finetune", "--weights", str(N), "--sparsity", "0.4",
                        "--epochs", "4"], ROOT / "docs/results/prune_finetune.json"),
    ("train_s", [PY, "-m", "navdet.detection.train", "model=weights/yolo26s.pt", "name=yolo26s_navdet"], S),
    ("eval_s_val", [PY, "-m", "navdet.detection.train", "--eval", str(S), "split=val"], S.parents[1] / "metrics_val.json"),
    ("eval_s_test", [PY, "-m", "navdet.detection.train", "--eval", str(S), "split=test"], S.parents[1] / "metrics_test.json"),
    ("benchmark", [PY, "-m", "navdet.optimize.benchmark"], ROOT / "docs/results/benchmark.md"),
]


def train_state(best: Path) -> str:
    """'done' | 'partial' | 'new' for a training run, judged from its last.pt checkpoint.

    Ultralytics strips the optimizer state from last.pt only when training finishes (also on early
    stopping), so a checkpoint that still has it means the run was interrupted and can be resumed.
    """
    last = best.with_name("last.pt")
    if not last.exists():
        return "new"
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return "done" if ckpt.get("optimizer") is None else "partial"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="start", default=None, help="first step to run")
    p.add_argument("--only", nargs="*", help="run only these steps")
    p.add_argument("--force", action="store_true", help="re-run even if outputs exist")
    args = p.parse_args()

    logs = ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    names = [s[0] for s in STEPS]
    started = args.start is None
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for name, cmd, output in STEPS:
        started = started or name == args.start
        if not started or (args.only and name not in args.only):
            continue
        if name.startswith("train_") and not args.force:
            state = train_state(output)
            if state == "done":
                print(f"[skip] {name}: training already finished", flush=True)
                continue
            if state == "partial":  # interrupted (e.g. the launching session ended): continue where it stopped
                cmd = [PY, "-m", "navdet.detection.train", f"model={output.with_name('last.pt')}", "resume=true"]
        elif output.exists() and not args.force:
            print(f"[skip] {name}: {output.relative_to(ROOT) if output.is_relative_to(ROOT) else output} exists", flush=True)
            continue
        t0 = time.time()
        print(f"[run ] {name}: {' '.join(cmd[1:])}", flush=True)
        with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"[{'done' if rc == 0 else 'FAIL'}] {name} in {(time.time() - t0) / 60:.1f} min (log: runs/logs/{name}.log)",
              flush=True)
        if rc != 0:
            sys.exit(rc)
    print("all steps finished", flush=True)


if __name__ == "__main__":
    main()
