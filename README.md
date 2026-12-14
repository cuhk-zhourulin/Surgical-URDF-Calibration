# Surgical URDF Calibration

[中文说明](docs/README.zh-CN.md) · [Algorithm in Chinese](docs/METHOD.md) · [Adding a tool](#adding-a-tool)

Fit **one camera-to-robot alignment for an entire video** using a surgical instrument's URDF, its measured joint trajectory and its observed silhouettes. V5 estimates a fixed 4×4 transform from the robot root to the camera. After calibration, joint measurements alone drive the tool motion.

This research implementation includes a CPU solver, an optional CUDA backend, a synthetic example generator and a video overlay script. No training or model weights are required. You supply the masks and an approximate initial camera pose.

## Quick start

Use Linux or macOS with Python 3.10+ and a C++11 compiler available as `c++`. The CPU rasterizer builds in a temporary directory. Run the commands below in the same terminal. Each output path must be new.

```bash
git clone https://github.com/cuhk-zhourulin/Surgical-URDF-Calibration.git
cd Surgical-URDF-Calibration
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python v5.py check
```

Generate 24 synthetic frames, perturb the initial pose, fit a single transform and replay the actions. The ground truth is written separately and never passed to the optimizer.

```bash
work="$(mktemp -d)"
python v5.py synthetic --tool 420006 --arm PSM1 --frames 24 \
  --out "$work/demo.npz" --truth-out "$work/truth.npy"
python v5.py calibrate --tool 420006 --arm PSM1 --input "$work/demo.npz" \
  --out "$work/fit" --device cpu
python v5.py replay --calibration "$work/fit/calibration.npz" \
  --actions "$work/demo.npz" --out "$work/projection.npy"
```

`replay` reads only the `raw` array from the input archive. For a separate action sequence, pass an `N×7` NPY file instead. To accelerate fitting, install CuPy for your CUDA environment and pass `--device cuda`. The final full-mesh scoring and replay both use the CPU renderer.

## Supported instruments

Each instrument has one model with two arm-specific XML exports. Select the physical arm using `--arm PSM1` or `--arm PSM2`. The file pairs differ only in their arm names.

| Tool ID | Instrument | URDF |
|---|---|---|
| 420006 | Large Needle Driver | [PSM1](assets/urdf/generated/Si_420006_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420006_PSM2.urdf) |
| 420049 | Cadière Forceps | [PSM1](assets/urdf/generated/Si_420049_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420049_PSM2.urdf) |
| 420093 | ProGrasp Forceps | [PSM1](assets/urdf/generated/Si_420093_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420093_PSM2.urdf) |
| 420172 | Maryland Bipolar Forceps | [PSM1](assets/urdf/generated/Si_420172_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420172_PSM2.urdf) |
| 420327 | Medium-Large Clip Applier | [PSM1](assets/urdf/generated/Si_420327_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420327_PSM2.urdf) |

## Calibrate your own clip

Use one physical arm and one fixed camera per run. Align the camera and controller timestamps before fitting. Preserve frame order and include empty mask frames. Undistort the images in advance or supply distortion coefficients. Apply the same crop and resize to the camera intrinsics and masks.

| NPZ key | Shape | Meaning |
|---|---|---|
| `raw` | N × 7 | yaw, pitch, insertion, roll, wrist pitch, wrist yaw, total jaw opening. Insertion is in meters, angles in radians. |
| `masks` | N × 360 × 640 | Binary target-arm silhouettes. Background is 0, foreground is 1 or 255. At least two frames and one nonempty mask are required. |
| `K` | 3 × 3 | Zero-skew camera matrix in pixels at 640 × 360. |
| `T0` | 4 × 4 | Initial root-to-camera rigid transform. Translation in meters. Projection must overlap the target. |
| `d` | 5, optional | OpenCV distortion coefficients k1, k2, p1, p2, k3. Default zero. |
| `aperture` | 360 × 640, optional | Fixed binary field of view. Default full frame. |
| `params` | 8, optional | Lag in frames, roll and two wrist biases in radians, opening bias in radians, opening gain, insertion bias in millimeters, base pitch bias in radians. Default `[0,0,0,0,0,1,0,0]`. |

```python
import numpy as np

np.savez_compressed(
    "clip.npz",
    raw=np.load("actions.npy"),
    masks=np.load("target_masks.npy"),
    K=np.load("K.npy"),
    T0=np.load("T0.npy"),
)
```

```bash
python v5.py calibrate --tool 420172 --arm PSM1 --input clip.npz --out fit
python v5.py replay --calibration fit/calibration.npz --actions actions.npy --out masks.npy
python scripts/overlay.py --calibration fit/calibration.npz --actions actions.npy \
  --video aligned.mp4 --out overlay.mp4
```

The optional overlay blends the projected silhouette at 50% opacity. Use a synchronized 16:9 video with the same field of view and frame count. Output is silent.

The `fit` directory contains three files.

- `calibration.npz` holds a single `T`, camera parameters, fixed action corrections, shape coefficients, tool and arm metadata and a geometry fingerprint. Read the transform with `np.load("fit/calibration.npz")["T"]`.
- `metrics.json` records whole-clip mean IoU, minimum IoU, frame counts and solver diagnostics.
- `frames.csv` records intersection, union and IoU per frame.

## How the fit works

For frame t, the calibrated transform for each link is `T_camera_root @ FK_root_link(q(t + lag))`. Joint readings are interpolated at one fixed time offset, corrected and clipped to the URDF limits, including mimic joints. Depth-tested silhouettes are compared to the observed mask distance fields. Jaw contours get a weight of 1.12 and shaft and wrist contours get 1.00. A coarse and a fine pass accumulate all frames into a shared optimization problem. The final candidate is selected by the unweighted whole-clip mean IoU. An empty union scores zero.

By default, the solver can refine a single set of encoder corrections, bounded shape coefficients and camera intrinsics alongside the extrinsic. Use `--lock-K --lock-action --lock-shape` to optimize only the six pose parameters. Nonzero distortion automatically locks K. Keep the full calibration archive to reproduce the default fit.

A good silhouette fit alone cannot establish 3D accuracy. The masks used for fitting also supply the reported IoU. Validate on independent motions or a measured reference for your intended application. The renderer models self-occlusion only. A moving camera, unmodeled occluders or unsynchronized streams can invalidate the fit. No clinical validation is claimed.

## Adding a tool

Place `Si_<six-digit ID>_<arm>.urdf` in a `generated` directory and keep its referenced meshes within the parent directory. Use `--urdf-dir /path/to/generated` for `check`, `synthetic`, `calibrate` and `replay`. External IDs do not need a catalog entry. Prefer triangulated OBJ meshes. Other formats may need `trimesh`.

The solver expects the same seven input joints and the five visible links used in the examples. Different wrist pivots, jaw drives or link conventions may require changes to both kinematics and optimizer derivatives. See the [geometry checklist in Chinese](docs/NEW_URDF.md). V5 does not train a learned initializer or a segmentation network.

## Tests

```bash
python -B tests/smoke.py
```

This covers all five models on both arms. Each six-frame synthetic test starts from a perturbed pose, checks replay from actions alone, expects IoU above 0.95 and rejects a time-varying transform or incorrect geometry fingerprint. These are self-consistency checks. Real videos, controller logs and fitted examples are excluded.

## License

Original code is licensed under [Apache-2.0](LICENSE). The bundled dVRK models retain their [MIT license](assets/urdf/dvrk_model_upstream/LICENSE). See [NOTICE](NOTICE).
