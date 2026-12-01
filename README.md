# Object Detection + Distance Estimation for Robot Navigation

Detect navigation-relevant objects (cones, barriers, stop signs, plus traffic signs/lights, people and
vehicles), estimate how far each one is from the camera **using pinhole geometry**, and make the model fast
enough for edge hardware.

![Detections annotated with geometric distance, with a bird's-eye view from the ground homography](docs/figures/showcase.jpg)
*Held-out BDD100K frames, YOLO26n (5.4 MB). Each box is labelled `Class, distance`; the right-hand panel is
the road warped to a bird's-eye view, with each detection plotted at its estimated (X, Z).*

**Results at a glance** (laptop: i5-12450HX CPU, RTX 3050 6 GB GPU, batch 1, 640 px)

| | Result |
|---|---|
| Detector | YOLO26n fine-tuned from COCO on 20.8k BDD100K images, 12 classes. **val mAP50 0.432** (mAP50-95 0.258). YOLO26s: 0.538 |
| Stop sign / cone (val mAP50-95) | 0.441 / 0.249. Measured against teacher-generated labels, see [Data](#1-data) |
| Distance | Pinhole geometry: known-size and ground-plane estimates, fused by uncertainty. Camera height (1.40 m) and horizon fitted from 22k labelled cars |
| GPU speed | **106 FPS** end to end (YOLO26n, PyTorch FP32) |
| CPU speed | 19.6 FPS PyTorch → **39.1 FPS** with ONNX Runtime or OpenVINO INT8 (2.0×) |
| INT8 quantisation | 3× smaller (10.0 → 3.3 MB), 1.5× faster than OpenVINO FP32, −0.014 mAP50-95 |
| Pruning | 40% of conv weights zeroed, −0.010 mAP50-95 after a masked fine-tune; no speed-up (unstructured, see below) |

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

Or run every experiment below in order, resumable after an interruption: `python scripts/run_experiments.py`.

Pretrained weights go in `weights/`: `yolo26n.pt` and `yolo26s.pt` (COCO; `yolo26s.pt` also serves as the
stop-sign teacher) and `yoloe-11s-seg-pf.pt` (open-vocabulary teacher), all from the Ultralytics v8.4.0
release assets. Datasets, weights and runs are git-ignored.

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
scripts/run_experiments.py   every experiment end to end (skips finished steps, resumes training)
scripts/distance_consistency.py  size vs ground-plane agreement on val cars
tests/test_geometry.py       synthetic projection tests for the distance maths
docs/geometry.md             derivations (distance, calibration, epipolar / disparity-depth)
docs/figures/, docs/results/ plots, sample outputs, benchmark tables
```

## 1. Data

### BDD100K, and what it is missing

BDD100K (100k dashcam frames, 1280×720) labels 10 box classes: car, truck, bus, train, person, rider, bike,
motor, traffic light, traffic sign. It has **no cone or barrier class**, and stop signs are lumped into
"traffic sign". These are exactly the objects the brief asks for, so they had to come from somewhere else.

Open Images V7 was the first candidate, but its 600 box classes include Stop sign and Traffic sign and
**neither traffic cones nor barriers**. Hand-labelling was not feasible in two days, so the missing classes
are **pseudo-labelled by pretrained "teacher" models** and then distilled into the small student detector
([`pseudo_label.py`](src/navdet/data/pseudo_label.py)):

| Class | Teacher | Rule |
|---|---|---|
| `stop_sign` | YOLO26s pretrained on COCO, which has a supervised "stop sign" class | A BDD `traffic sign` box is relabelled when a COCO stop-sign detection overlaps it (IoU ≥ 0.4). No boxes are invented |
| `traffic_cone` | YOLOE-11S prompt-free (open vocabulary, 4,585 classes) | "traffic cone" or "cone", conf ≥ 0.30 |
| `barrier` | same YOLOE pass | "barrier" or "barricade", conf ≥ 0.18, **and** ≥ 15% high-visibility orange/red pixels; dropped if it overlaps a BDD vehicle/person box |

Thresholds were chosen by eye from contact sheets of teacher detections binned by confidence
([cones](docs/figures/teacher_preview_traffic_cone.jpg), [barriers](docs/figures/teacher_preview_barrier.jpg)).
Cones are reliable above 0.3 and also pick up orange-and-white channelizer drums, which a robot should avoid
just the same. The teacher's "barrier" was mostly fences, bike racks and dumpsters. Construction barricades are
high-visibility orange by regulation, hence the colour test. Concrete jersey barriers are knowingly left out.

![Pseudo-label examples: cones, stop signs, barriers](docs/figures/pseudo_label_examples.jpg)
*Spot check of pseudo-labels (rows: cones, stop signs, barriers). Cones and stop signs look right. Barriers
are roughly half right (bottom row: a real barricade and a row of drums, but also a road plate and a debris pile).*

Two practical problems came up on the way:
- The newer `yoloe-26l-seg-pf.pt` checkpoint returns nonsense labels under Ultralytics 8.4.72 ("dye",
  "daffodil" at confidence 1.0 on Ultralytics' own `bus.jpg`). The YOLOE-11 checkpoint works.
- Cones are rare in random frames (about 1%), so the 50k BDD train images not in the random subset were scanned,
  and the **779 frames** with a confident cone or barrier were added ("mining").

### Final dataset

Images are resized to 640×360 when converted: streamed straight from the zips, labels normalised.

| Split | Images | Source | Stop signs relabelled | Cones added | Barriers added |
|---|---:|---|---:|---:|---:|
| train | 20,779 | 20,000 random from BDD train + 779 mined | 263 | 1,235 | 63 |
| val | 2,000 | random from BDD val | 35 | 29 | 4 |
| test | 1,000 | random from BDD test (labels included in this release) | 22 | 25 | 0 |

**Caveat for the metrics:** for the three pseudo-labelled classes, val/test "ground truth" is also teacher
output, so their AP measures agreement with the teacher, not with humans. With only 4 barriers in val, the
barrier AP is not meaningful.

## 2. Object detection

**Model: YOLO26n**, COCO-pretrained, fine-tuned end to end with a new 12-class head
([`train.py`](src/navdet/detection/train.py), recipe in [`configs/train.yaml`](configs/train.yaml)).
YOLO26 was chosen because it is the newest Ultralytics family and is NMS-free: one prediction per object, no
post-processing step. That is attractive on edge devices and exports cleanly to ONNX, OpenVINO and TensorRT.
Training: 640 px, batch 16, AMP, cosine LR, mosaic switched off for the last 5 epochs, 20 epochs (~10 min each on
the laptop, limited by data loading). YOLO26s was trained with the identical recipe for the backbone comparison.

| Model | Weights file | val mAP50 | val mAP50-95 | test mAP50 | test mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **YOLO26n** | 5.4 MB | **0.432** | **0.258** | 0.381 | 0.212 |
| YOLO26s | 20.3 MB | 0.538 | 0.326 | 0.514 | 0.299 |

Per-class val mAP50-95 for YOLO26n: stop sign 0.441, car 0.400, bus 0.335, truck 0.307, traffic cone 0.249,
traffic sign 0.216, person 0.197, traffic light 0.140, motorcycle 0.137, rider 0.097, bicycle 0.092
(barrier 0.490 on 4 instances). Full numbers: [`docs/results/`](docs/results/); curves:
[training](docs/figures/training_curves_yolo26n.png), [confusion matrix](docs/figures/confusion_matrix_yolo26n.png).

The absolute numbers are modest, for known reasons. BDD100K is a hard benchmark: night, rain, many tiny
objects. Training ran at half resolution (640 px wide) for only 20 epochs. Small classes (lights, bicycles,
distant cones) suffer most from the downscaling. YOLO26n's val mAP had levelled off by epoch 17, so the small
model, not the schedule, is the limit. The larger YOLO26s, still improving at epoch 20, gains +0.10 mAP50 at no
GPU-latency cost (see section 4).

At inference, [`pipeline.py`](src/navdet/pipeline.py) adds a class-wise NMS at IoU 0.7. After a short
fine-tune the NMS-free head still emitted the occasional identical duplicate box. This removes only those.

## 3. Distance estimation

Full derivations: **[docs/geometry.md](docs/geometry.md)**. Code: [`geometry.py`](src/navdet/distance/geometry.py).

Each box gets two independent, purely geometric estimates:

1. **Known size (similar triangles):** `Z = f_y · H_real / h_px`, with real heights per class in
   [`configs/objects.yaml`](configs/objects.yaml) (stop sign 0.76 m and road cone 0.71 m per MUTCD, car 1.50 m, ...).
2. **Ground plane (contact point):** for objects standing on the road, the bottom edge of the box is where they touch
   the ground: `Z = H_cam / tan(α + θ)`, i.e. `f·H_cam / (v_bottom − v_horizon)` for a level camera. It is computed
   with the road homography `G = K·R(θ)·M`, which also gives the lateral offset X.

They are fused by **inverse-variance weighting**. The size estimate has error ∝ Z (spread of real sizes), the
ground-plane estimate has error ∝ Z² (one pixel near the horizon is many metres). So the ground plane dominates
up close and the size prior far away. Signs and lights use size only. A box cut off by the frame border disables the
estimate that depends on the cut side. The label is the horizontal range √(X² + Z²), e.g. **`Cone, 6.8m`**.

**Camera parameters.** BDD100K ships no calibration. The camera height and horizon are *fitted from the data*
([`calibrate_ground.py`](src/navdet/distance/calibrate_ground.py)). For cars on a flat road, box height is
linear in bottom-edge row, `h = (H_car/H_cam)(v_b − v_h)`, with the focal length cancelling. A pooled fit gave an
impossible 8 m camera height, because each dashcam has its own horizon (errors-in-variables). A per-image
(fixed-effects) regression over 22k clean cars gives **H_cam = 1.40 m** and a median horizon at row 333/720.
The focal length cannot be recovered from pixel ratios. It is **assumed** (1000 px at 1280 px width, a 65°
horizontal FOV, typical for dashcams). On a real robot it comes from a checkerboard calibration
([`calibrate_camera.py`](src/navdet/distance/calibrate_camera.py)).

![Ground-plane calibration](docs/figures/ground_calibration.png)

**Validation.** BDD100K has no metric ground truth, so two checks stand in for it:
- *Synthetic:* [`tests/test_geometry.py`](tests/test_geometry.py) projects objects of known size at known 3-D
  positions through the camera model and recovers their distance within 2% from 5 to 40 m, including pitch,
  resolution rescaling and truncated boxes (9 tests).
- *Self-consistency on 12.5k val cars* ([script](scripts/distance_consistency.py)): the two independent estimates
  agree up close (median ground/size ratio 1.11 at 0–10 m, 0.94 at 10–20 m). Beyond 20 m the ground plane drifts
  short (0.39 at 50–80 m): the per-camera horizon varies by ±45 px, and far cars whose bottom edge falls above the
  assumed horizon get no ground estimate at all, which biases the survivors short. The fusion already discounts the
  ground plane there (at 30 m it gets ~1/28 of the size estimate's weight). On a rigidly mounted robot camera the
  horizon is fixed and the ground plane becomes the stronger of the two.

![Size vs ground-plane distance on val cars](docs/figures/distance_consistency.png)

## 4. Optimisation for edge devices

Every variant was timed on the same 300 val frames after 20 warm-up frames, at batch 1 (one camera frame at a
time, as on a robot). Its mAP was computed **with that exact model, precision and device**
([`benchmark.py`](src/navdet/optimize/benchmark.py)). CPU: Intel i5-12450HX (12 threads). GPU: RTX 3050 Laptop
6 GB. End-to-end FPS includes pre- and post-processing.

| Variant | Device | Precision | Size (MB) | Inference (ms) | End-to-end FPS | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|
| YOLO26s (PyTorch) | GPU | FP32 | 20.3 | 7.8 | 111.2 | 0.538 | 0.326 |
| **YOLO26n (PyTorch)** | GPU | FP32 | 5.4 | 8.3 | **106.4** | 0.432 | 0.258 |
| YOLO26n FP16 (PyTorch) | GPU | FP16 | 5.4 | 8.9 | 99.4 | 0.432 | 0.259 |
| YOLO26s FP16 (PyTorch) | GPU | FP16 | 20.3 | 9.1 | 97.4 | 0.538 | 0.326 |
| YOLO26s (PyTorch) | CPU | FP32 | 20.3 | 92.0 | 10.7 | 0.538 | 0.326 |
| YOLO26n (PyTorch) | CPU | FP32 | 5.4 | 49.9 | 19.6 | 0.432 | 0.258 |
| **YOLO26n ONNX Runtime** | CPU | FP32 | 9.8 | 23.0 | **39.1** | 0.419 | 0.249 |
| YOLO26n OpenVINO | CPU | FP32 | 10.0 | 35.6 | 26.2 | 0.419 | 0.248 |
| **YOLO26n OpenVINO INT8** | CPU | INT8 | **3.3** | 23.2 | **39.1** | 0.407 | 0.234 |
| YOLO26n pruned 40% (PyTorch) | GPU | FP32 | 5.4 | 7.9 | 106.1 | 0.413 | 0.248 |
| YOLO26n pruned 40% (PyTorch) | CPU | FP32 | 5.4 | 49.9 | 19.4 | 0.413 | 0.248 |

What the numbers say:

- **Lightweight backbone (n vs s).** On the CPU, YOLO26n is 1.8× faster than YOLO26s (19.6 vs 10.7 FPS) and 3.8×
  smaller, for −0.10 mAP50. On this GPU both take ~8 ms per frame: at batch 1 such small networks are bound by
  kernel-launch overhead, not compute. So on a GPU-equipped robot the larger model is effectively free, and the
  backbone choice only matters on CPU-class hardware.
- **Runtime and export.** The same FP32 weights run **2× faster** on the CPU in ONNX Runtime than in PyTorch.
  The small mAP difference (0.258 → 0.249) comes from evaluation pre-processing, not numerics: the exported models
  have a fixed 640×640 input, while PyTorch evaluation uses tighter 640×384 letterboxing.
- **Quantisation (INT8, before vs after).** OpenVINO post-training quantisation (NNCF, calibrated on 5% of the
  training set) makes the model 3× smaller (10.0 → 3.3 MB) and 1.5× faster than OpenVINO FP32 (26.2 → 39.1 FPS),
  for −0.014 mAP50-95 (0.248 → 0.234). On this Intel CPU, plain ONNX Runtime FP32 is equally fast, so INT8's main win
  here is memory. On ARM boards or NPUs, where INT8 kernels are much faster than FP32, the speed gain is larger.
- **FP16 on GPU** gives nothing at batch 1 for the same overhead reason. It pays off with TensorRT or larger batches.
- **Pruning (before vs after).** Global L1 magnitude pruning of all conv weights
  ([`prune.py`](src/navdet/optimize/prune.py)):

  ![Pruning sweep](docs/figures/pruning.png)

  Up to 30% of weights can be zeroed one-shot with no loss. At 40% the one-shot model loses 0.022 mAP50-95, and a
  4-epoch fine-tune that re-applies the zero mask after every step recovers to 0.248 (−0.010 vs dense). The
  compressed FP16 checkpoint shrinks 4.45 → 3.30 MB. **FPS is unchanged, as expected:** dense CPU/GPU kernels
  multiply zeros like any other number. Real speed-ups need structured (channel) pruning or a sparse-aware runtime.

**Recommendation.** On a CPU-only robot: YOLO26n in ONNX Runtime FP32 (39 FPS), or OpenVINO INT8 when memory is
tight. On a robot with an NVIDIA GPU or Jetson: YOLO26s, ideally through TensorRT FP16. It is 10 mAP points better
for the same latency.

## 5. Extra credit

- **Homography / bird's-eye view: done.** [`bev.py`](src/navdet/distance/bev.py) builds the road-plane homography
  from the camera model (the same `G` used for ground-plane distance) and warps each frame top-down with
  `cv2.warpPerspective`, drawing 5 m range rings and every detection at its estimated (X, Z). It is the right-hand
  panel of every image above (`python -m navdet.infer ... --bev`). A row of cones shows up as a curved line of dots,
  which is a quick visual sanity check of the distance estimates.
- **Epipolar geometry: derived** in [docs/geometry.md](docs/geometry.md#extra-credit-epipolar-geometry-and-the-disparitydepth-relation):
  for a rectified stereo pair the epipolar lines are image rows and `Z = f·B/d`, with `σ_Z = Z²·σ_d/(f·B)`. That is
  the same Z² error growth as the monocular ground-plane method, which is triangulation with the camera height as
  the baseline.
- **Optical flow:** not done. BDD100K's 100k set is single frames. The natural extension is to track boxes across
  video frames with Lucas–Kanade flow, which would also smooth the distance over time.

## 6. Limitations and next steps

- **Pseudo-labels.** Cone, barrier and stop-sign labels come from teacher models, and their metrics measure agreement
  with those teachers. Barrier labels are about half correct, with only 63 training instances. Next step: hand-verify
  the ~1,300 pseudo-boxes, or add a dedicated cone/barrier dataset.
- **Focal length is assumed** (65° FOV). All distances scale with it; a real robot needs a checkerboard calibration.
- **Flat-road assumption** for the ground-plane estimate. On slopes, the pitch/horizon changes per frame.
- **Small objects.** Training at 640 px width costs recall on distant cones and lights. Higher resolution or tiling would help.
- **Speed measured on a laptop**, not the target board. TensorRT (Jetson) and structured pruning are the next
  optimisation steps.
- **Training budget:** 20 epochs on a 6 GB laptop GPU. YOLO26n had plateaued; YOLO26s would likely gain from more epochs.
