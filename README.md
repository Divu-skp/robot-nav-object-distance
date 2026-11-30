# Object Detection + Distance Estimation for Robot Navigation

Detect navigation-relevant objects (cones, barriers, stop signs, plus traffic signs/lights, people and
vehicles), estimate how far each one is from the camera **using pinhole geometry**, and make the model fast
enough for edge hardware.

<!-- RESULTS:HERO -->

## Contents

1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [Data: BDD100K, and filling the classes it does not have](#1-data)
4. [Object detection (transfer learning)](#2-object-detection)
5. [Distance estimation (geometry)](#3-distance-estimation)
6. [Optimisation for edge devices](#4-optimisation-for-edge-devices)
7. [Extra credit](#5-extra-credit)
8. [Limitations and next steps](#6-limitations-and-next-steps)

## Quick start

```powershell
pip install -e ".[edge,dev]"                     # Python 3.10, PyTorch 2.5 + CUDA 12.1 tested
pytest -q                                        # geometry unit tests

# 1) data: BDD100K zips -> YOLO format (subset), then pseudo-label the classes BDD lacks
python -m navdet.data.bdd_to_yolo --images-zip bdd100k_images_100k.zip --labels-zip bdd100k_labels.zip --out ~/datasets/navdet
python -m navdet.data.pseudo_label mine  --data ~/datasets/navdet --images-zip bdd100k_images_100k.zip --labels-zip bdd100k_labels.zip --cone-conf 0.40
python -m navdet.data.pseudo_label label --data ~/datasets/navdet

# 2) fit camera height / horizon from BDD car boxes (writes configs/camera.yaml)
python -m navdet.distance.calibrate_ground --labels-zip bdd100k_labels.zip --write

# 3) fine-tune (configs/train.yaml) and evaluate
python -m navdet.detection.train
python -m navdet.detection.train --eval runs/detect/yolo26n_navdet/weights/best.pt split=test

# 4) detect + distance on images / video / webcam  ->  boxes labelled "Cone, 1.5m"
python -m navdet.infer --weights runs/detect/yolo26n_navdet/weights/best.pt --source path/to/images --bev

# 5) edge optimisation
python -m navdet.optimize.export   --weights runs/detect/yolo26n_navdet/weights/best.pt
python -m navdet.optimize.prune sweep    --weights runs/detect/yolo26n_navdet/weights/best.pt
python -m navdet.optimize.prune finetune --weights runs/detect/yolo26n_navdet/weights/best.pt --sparsity 0.4
python -m navdet.optimize.benchmark
```

Pretrained weights (`yolo26n.pt`, `yolo26s.pt`, `yolo26s.pt` as COCO teacher, `yoloe-11s-seg-pf.pt`) go in
`weights/`; datasets, weights and runs are git-ignored.

## Repository layout

```
configs/
  classes.yaml        class list (single source of truth), BDD -> our class mapping, display names
  camera.yaml         pinhole intrinsics, camera height, horizon (fitted), noise model
  objects.yaml        real-world size priors per class (MUTCD etc.)
  train.yaml          fine-tuning recipe
  benchmark.yaml      model variants for the CPU/GPU comparison
src/navdet/
  data/bdd_to_yolo.py        BDD100K zips -> YOLO dataset (streams from the zips, resizes, subsets)
  data/pseudo_label.py       stop-sign relabelling (COCO teacher) + cones/barriers (open-vocab teacher)
  detection/train.py         transfer-learning wrapper + evaluation (per-class AP -> JSON)
  distance/geometry.py       Camera model, size / ground-plane / fused distance estimates
  distance/calibrate_ground.py   camera height + horizon from labelled cars (fixed-effects regression)
  distance/calibrate_camera.py   checkerboard intrinsics for a real robot camera
  distance/bev.py            bird's-eye view via ground homography (extra credit)
  pipeline.py                NavPerception: detector + distance + annotation ("Cone, 1.5m")
  infer.py                   CLI for images / folders / video / webcam
  optimize/export.py         ONNX, OpenVINO FP32, OpenVINO INT8 (NNCF post-training quantisation)
  optimize/prune.py          global L1 pruning: sparsity sweep + mask-preserving fine-tune
  optimize/benchmark.py      FPS (CPU and GPU) + mAP for every variant -> docs/results/
tests/test_geometry.py       synthetic projection tests for the distance maths
docs/geometry.md             derivations (distance, calibration, epipolar / disparity-depth)
docs/figures/, docs/results/ plots, sample outputs, benchmark tables
```

<!-- RESULTS:BODY -->
