# Distance estimation: the geometry

All of this is implemented in [`src/navdet/distance/geometry.py`](../src/navdet/distance/geometry.py) and checked
by synthetic tests in [`tests/test_geometry.py`](../tests/test_geometry.py).

## Camera model

Pinhole camera with intrinsics

```
      | fx  0  cx |
K  =  |  0 fy  cy |        a 3-D point (X, Y, Z) in the camera frame projects to  u = fx·X/Z + cx,  v = fy·Y/Z + cy
      |  0  0   1 |
```

Camera frame: x right, y down, z forward. The camera sits `H` metres above a flat road and is pitched down
by `θ`; the *level frame* is the camera frame rotated up by `θ`, in which the road is the plane `y = +H`.
The horizon (the image of points infinitely far away on the road) is the row `v_h = c_y − f_y·tan θ`.

Intrinsics are stored for a reference resolution (1280×720) and rescaled with the frame (`f` and `c` scale
linearly with image size), so the same config serves full-resolution frames and the 640×360 training images.

## Estimate 1: known object size (similar triangles)

An object of real height `H_obj` at depth `Z` spans `h = f_y · H_obj / Z` pixels, so

```
Z_size = f_y · H_obj / h
```

`H_obj` comes from a per-class prior in [`configs/objects.yaml`](../configs/objects.yaml) (stop sign 0.76 m by
MUTCD, road cone 0.71 m, car 1.50 m, ...). For classes that can appear rotated (traffic lights, signs) the
longer box side is used. If the measured side is cut by the frame border the visible extent is only a lower
bound, which would *over*-estimate distance, so the estimate is dropped. The uncertainty is proportional to
the spread of real sizes: `σ_size = rel_sigma · Z`.

## Estimate 2: ground-plane contact point

For an object standing on the road, the bottom edge of its box is where it touches the ground. The ray
through that pixel makes an angle `α = atan((v_b − c_y)/f_y)` with the optical axis, i.e. `α + θ` below the
horizontal, so it hits the road at

```
Z_ground = H / tan(α + θ)          (level camera, θ = 0:   Z_ground = f_y · H / (v_b − v_h))
```

In code this is done with the ground homography `G = K · R(θ) · M`, `M = [[1,0,0],[0,0,H],[0,1,0]]`, which maps
road coordinates `(X, Z, 1)` to pixels; `G⁻¹` maps the bottom-centre pixel back to `(X, Z)`, which also gives the
lateral offset. This estimate does not depend on the object's size at all, but differentiating gives

```
dZ/dv = Z² / (f_y · H)     ->   σ_ground ≈ Z² · σ_v / (f_y · H)   (+ Z · σ_H / H from the camera-height prior)
```

so its error grows with the square of distance: one pixel near the horizon is many metres.

## Fusion

The two estimates are independent, so they are combined by inverse-variance weighting:

```
Z = (Z_size/σ_size² + Z_ground/σ_ground²) / (1/σ_size² + 1/σ_ground²),    σ = (1/σ_size² + 1/σ_ground²)^(-1/2)
```

This automatically trusts the ground plane up close (small `Z²` term) and the size prior far away. Elevated
objects (signs, lights) use the size estimate only. The reported distance is the horizontal range
`√(X² + Z²)` from the camera, and boxes are annotated as e.g. `Cone, 1.5m`.

## Ground-plane calibration from data (camera height and horizon)

BDD100K comes from crowd-sourced dashcams and ships no per-image calibration. For a car of height `H_car`
standing on the road, combining `h = f·H_car/Z` with `v_b = v_h + f·H/Z` eliminates both `Z` and `f`:

```
h = (H_car / H) · (v_b − v_h)
```

so box height is a straight line in bottom-edge row. The dashcams are mounted at different angles, so `v_h`
differs per image; a pooled regression treats that as noise in `v_b` and its slope collapses towards zero
(errors-in-variables attenuation: our first attempt gave a physically impossible 8 m camera height). The fix
is a **fixed-effects (within-image) regression**: subtract per-image means,

```
h_ij − mean_i(h) = k · (v_bij − mean_i(v_b)),      k = H_car / H
```

which removes every image's horizon. Over 22k clean (non-occluded, non-truncated) cars in 6.3k images this
gives `k = 1.071`, i.e. **camera height ≈ 1.40 m** (a windscreen dashcam), and a median horizon at row 333 of
720 (cameras pitched ≈ 1.5° down). See [`figures/ground_calibration.png`](figures/ground_calibration.png).

The focal length cancels in every ratio of pixel measurements, so it cannot be recovered this way; it is
assumed (`f = 1000 px` at 1280 px width, a 65° horizontal field of view, typical for dashcams). On a real robot
it comes from a checkerboard calibration (`python -m navdet.distance.calibrate_camera`). A wrong focal length
scales every distance by the same factor; it does not change their ordering.

## Extra credit: epipolar geometry and the disparity–depth relation

For two identical cameras with parallel optical axes separated by a baseline `B` along x (a rectified stereo
pair), a point at `(X, Y, Z)` in the left camera frame is at `(X − B, Y, Z)` in the right one. Projecting:

```
u_L = f·X/Z + c_x,        u_R = f·(X − B)/Z + c_x,        v_L = v_R = f·Y/Z + c_y
```

The last equality is the epipolar constraint for this configuration: the epipolar lines are the image rows,
so matching is a 1-D search along the same row. (In general, `x_Rᵀ F x_L = 0` with the fundamental matrix
`F = K⁻ᵀ [t]ₓ R K⁻¹`; for `R = I`, `t = (B, 0, 0)` this reduces to `v_L = v_R`.) Subtracting the u's gives the
disparity

```
d = u_L − u_R = f·B / Z        ⇔        Z = f·B / d
```

Depth is inversely proportional to disparity, and differentiating gives `σ_Z = Z² · σ_d / (f·B)`. That is
the same `Z²` error growth as the ground-plane method above, because both triangulate. Monocular
ground-plane ranging is really "stereo" with the camera height `H` as the baseline. With a stereo camera the
size prior becomes unnecessary: the disparity inside each box gives `Z` directly.
