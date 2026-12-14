<h1 align="center"><img src="docs/media/icons/mark.svg" width="37" align="absmiddle" alt=""> Surgical URDF Calibration</h1>

<p align="center">
  <strong>One fixed transform per arm. Joint measurements drive every frame.</strong>
</p>

<p align="center">
  <a href="docs/README.zh-CN.md"><img src="docs/media/icons/language.svg" width="21" align="absmiddle" alt="">中文</a> &nbsp; · &nbsp;
  <a href="#quick-start"><img src="docs/media/icons/start.svg" width="21" align="absmiddle" alt="">Quick start</a> &nbsp; · &nbsp;
  <a href="#supported-instruments"><img src="docs/media/icons/models.svg" width="21" align="absmiddle" alt="">Instruments</a> &nbsp; · &nbsp;
  <a href="#calibrate-your-own-clip"><img src="docs/media/icons/video.svg" width="21" align="absmiddle" alt="">Your own video</a> &nbsp; · &nbsp;
  <a href="#how-the-fit-works"><img src="docs/media/icons/method.svg" width="21" align="absmiddle" alt="">Method</a>
</p>

<p align="center">
  <img src="docs/media/smarts-overlay.gif" width="100%" alt="SMARTS suturing on a training pad, synchronized gold and cyan URDF projections, and the 50% calibrated overlay">
</p>

<p align="center">
  <sub>SMARTS · Two Large Needle Drivers (420006) · 44 synchronized frames · 4.4 s</sub>
</p>

V5 fits a **single 4×4 root-to-camera transform** to a clip of instrument masks and joint readings. Supply the camera intrinsics and an approximate pose. Once calibrated, replay the instrument from its joint readings alone. No training or model weights are required.

<details>
<summary><strong>How to read the overlay</strong></summary>

Both arms are shown at the same video time. Each arm has its own fixed transform and uses the same camera intrinsics. Gold marks PSM1 and cyan marks PSM2. Watch the jaw tips as they close around the suture.

The center panel shows the depth-tested meshes. The right panel blends the same render over the video at 50% opacity. The demonstration combines two single-arm fits. The included `scripts/overlay.py` produces a single-arm silhouette overlay.

</details>

## <img src="docs/media/icons/start.svg" width="30" align="absmiddle" alt="">Quick start

**Python 3.10+** · **Linux or macOS** · **C++11** · **CPU or CUDA**

### 1. Install

Make sure `c++` is on your path. The CPU rasterizer builds in a temporary directory.

```bash
git clone https://github.com/cuhk-zhourulin/Surgical-URDF-Calibration.git
cd Surgical-URDF-Calibration
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python v5.py check
```

### 2. Fit and replay a synthetic clip

Run these commands in the same terminal. The generator writes 24 frames and a perturbed initial pose. The optimizer never reads the separate ground-truth file.

```bash
work="$(mktemp -d)"
python v5.py synthetic --tool 420006 --arm PSM1 --frames 24 \
  --out "$work/demo.npz" --truth-out "$work/truth.npy"
python v5.py calibrate --tool 420006 --arm PSM1 --input "$work/demo.npz" \
  --out "$work/fit" --device cpu
python v5.py replay --calibration "$work/fit/calibration.npz" \
  --actions "$work/demo.npz" --out "$work/projection.npy"
```

`replay` reads only the `raw` array from the input archive. For a separate action sequence, pass an `N×7` NPY file instead.

**Optional GPU support.** To accelerate fitting, install CuPy for your CUDA environment and pass `--device cuda`. The final full-mesh scoring and replay both use the CPU renderer.

## <img src="docs/media/icons/models.svg" width="30" align="absmiddle" alt="">Supported instruments

Select the instrument with `--tool` and the physical arm with `--arm`. Each model has two URDF exports that differ only in their arm names.

| Mesh preview | ID | Instrument | URDF files |
|:---:|:---|:---|:---|
| <img src="docs/media/420006.png" width="165" alt="Large Needle Driver"> | `420006` | **Large Needle Driver** | [PSM1](assets/urdf/generated/Si_420006_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420006_PSM2.urdf) |
| <img src="docs/media/420049.png" width="165" alt="Cadière Forceps"> | `420049` | **Cadière Forceps** | [PSM1](assets/urdf/generated/Si_420049_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420049_PSM2.urdf) |
| <img src="docs/media/420093.png" width="165" alt="ProGrasp Forceps"> | `420093` | **ProGrasp Forceps** | [PSM1](assets/urdf/generated/Si_420093_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420093_PSM2.urdf) |
| <img src="docs/media/420172.png" width="165" alt="Maryland Bipolar Forceps"> | `420172` | **Maryland Bipolar Forceps** | [PSM1](assets/urdf/generated/Si_420172_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420172_PSM2.urdf) |
| <img src="docs/media/420327.png" width="165" alt="Medium-Large Clip Applier"> | `420327` | **Medium-Large Clip Applier** | [PSM1](assets/urdf/generated/Si_420327_PSM1.urdf) · [PSM2](assets/urdf/generated/Si_420327_PSM2.urdf) |

[Add an instrument](#adding-a-tool) · [Check the geometry and joint conventions (中文)](docs/NEW_URDF.md)

## <img src="docs/media/icons/video.svg" width="30" align="absmiddle" alt="">Calibrate your own clip

Use one physical arm and one fixed camera per run. Align the camera and controller timestamps before fitting. Preserve frame order and include empty mask frames. Undistort the images in advance or supply distortion coefficients. Apply the same crop and resize to the camera intrinsics and masks.

### Input arrays

| NPZ key | Shape | Meaning |
|---|---|---|
| `raw` | N × 7 | yaw, pitch, insertion, roll, wrist pitch, wrist yaw, total jaw opening. Insertion is in meters, angles in radians. |
| `masks` | N × 360 × 640 | Binary target-arm silhouettes. Background is 0, foreground is 1 or 255. At least two frames and one nonempty mask are required. |
| `K` | 3 × 3 | Zero-skew camera matrix in pixels at 640 × 360. |
| `T0` | 4 × 4 | Initial root-to-camera rigid transform. Translation in meters. Projection must overlap the target. |
| `d` | 5, optional | OpenCV distortion coefficients k1, k2, p1, p2, k3. Default zero. |
| `aperture` | 360 × 640, optional | Fixed binary field of view. Default full frame. |
| `params` | 8, optional | Lag in frames, roll and two wrist biases in radians, opening bias in radians, opening gain, insertion bias in millimeters, base pitch bias in radians. Default `[0,0,0,0,0,1,0,0]`. |

### Prepare the input and run the solver

Choose new output paths for each run.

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

### Outputs

| File | Contents |
|---|---|
| `calibration.npz` | Fixed transform `T`, camera parameters, action and shape corrections, tool and arm metadata, and geometry fingerprint |
| `metrics.json` | Whole-clip mean IoU, minimum IoU, frame counts and solver diagnostics |
| `frames.csv` | Intersection, union and IoU for each frame |

Read the extrinsic with `np.load("fit/calibration.npz")["T"]`. Keep the full archive to reproduce the projection.

## <img src="docs/media/icons/method.svg" width="30" align="absmiddle" alt="">How the fit works

```text
T_camera_link(t) = T_camera_root @ FK_root_link(q(t + lag))
```

1. **Align the actions.** Interpolate joint readings at one constant time offset, apply shared corrections and respect the URDF joint and mimic limits.
2. **Match the silhouettes.** Compare depth-tested contours with mask distance fields. Jaw contours have weight 1.12 and shaft and wrist contours have weight 1.00.
3. **Select one fit for the clip.** Coarse and fine passes pool all frames into a shared optimization. The final candidate maximizes the unweighted mean IoU across frames. An empty union scores zero.

To fit **only the six pose parameters**, add `--lock-K --lock-action --lock-shape`. The default fit can also refine one set of encoder corrections, bounded shape coefficients and camera intrinsics. Nonzero distortion automatically locks K.

> **Interpretation.** The reported IoU uses the same masks as the fit. Validate 3D accuracy with independent motions or a measured reference. The single-arm solver models self-occlusion only. Camera motion, external occlusion or poor synchronization can degrade the result. This research software has no clinical validation.

## <img src="docs/media/icons/add.svg" width="30" align="absmiddle" alt="">Adding a tool

Place `Si_<six-digit ID>_<arm>.urdf` in a `generated` directory and keep its referenced meshes within the parent directory. Use `--urdf-dir /path/to/generated` for `check`, `synthetic`, `calibrate` and `replay`. External IDs do not need a catalog entry. Prefer triangulated OBJ meshes. Other formats may need `trimesh`.

The solver expects the same seven input joints and the five visible links used in the examples. Different wrist pivots, jaw drives or link conventions may require changes to both kinematics and optimizer derivatives. See the [geometry checklist in Chinese](docs/NEW_URDF.md). V5 does not train a learned initializer or a segmentation network.

## <img src="docs/media/icons/tests.svg" width="30" align="absmiddle" alt="">Tests

```bash
python -B tests/smoke.py
```

This covers all five models on both arms. Each six-frame synthetic test starts from a perturbed pose, checks replay from actions alone, expects IoU above 0.95 and rejects a time-varying transform or incorrect geometry fingerprint. These are self-consistency checks. The source recordings, controller logs and fitted calibration files are excluded.

## <img src="docs/media/icons/license.svg" width="30" align="absmiddle" alt="">License

Original code is licensed under [Apache-2.0](LICENSE). The bundled dVRK models retain their [MIT license](assets/urdf/dvrk_model_upstream/LICENSE). See [NOTICE](NOTICE).

The GIF includes a short training-pad excerpt from SMARTS / SurgSync-stitch-coldcut, episode `000501`. The software license does not cover the source footage.
