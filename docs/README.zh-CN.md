# URDF Calibration V5 · 整段固定外参标定

**给定一段视频中某一条臂的关节记录、二值 Mask、内参和初始外参，输出一个 4×4 的 `T_camera_root`。** 整段共用它。回放时只需标定文件、匹配的 URDF 网格和后续关节序列。V5 不需要训练或下载权重。它需要合理的初值，未包含视频分割和从零寻找相机位姿的网络。

[English](../README.md) · [算法与坐标约定](METHOD.md) · [接入新 URDF](NEW_URDF.md)

## 5 种器械，每种支持双臂安装

按型号计是 **5 套 URDF**。每套导出 PSM1 和 PSM2 两份文件，合计 10 份。逐对去掉臂号前缀后，五对 XML 内容完全一致，同一型号共用网格和运动链。标定一条臂只选一份文件。`--arm` 选择真实物理臂，画面左右位置不能决定臂号。`--tool` 填六位编号。

| 型号 | 器械 | PSM1 文件 | PSM2 文件 |
|---|---|---|---|
| 420006 | Large Needle Driver，大型持针器 | [Si_420006_PSM1.urdf](../assets/urdf/generated/Si_420006_PSM1.urdf) | [Si_420006_PSM2.urdf](../assets/urdf/generated/Si_420006_PSM2.urdf) |
| 420049 | Cadière Forceps，Cadière 抓钳 | [Si_420049_PSM1.urdf](../assets/urdf/generated/Si_420049_PSM1.urdf) | [Si_420049_PSM2.urdf](../assets/urdf/generated/Si_420049_PSM2.urdf) |
| 420093 | ProGrasp Forceps，ProGrasp 抓钳 | [Si_420093_PSM1.urdf](../assets/urdf/generated/Si_420093_PSM1.urdf) | [Si_420093_PSM2.urdf](../assets/urdf/generated/Si_420093_PSM2.urdf) |
| 420172 | Maryland Bipolar Forceps，Maryland 双极钳 | [Si_420172_PSM1.urdf](../assets/urdf/generated/Si_420172_PSM1.urdf) | [Si_420172_PSM2.urdf](../assets/urdf/generated/Si_420172_PSM2.urdf) |
| 420327 | Medium-Large Clip Applier，中大号施夹器 | [Si_420327_PSM1.urdf](../assets/urdf/generated/Si_420327_PSM1.urdf) | [Si_420327_PSM2.urdf](../assets/urdf/generated/Si_420327_PSM2.urdf) |

保留 `assets/urdf` 下的相对目录。附 [dVRK 模型许可](../assets/urdf/dvrk_model_upstream/LICENSE)。标定使用五个远端可见 link 的真实三角网格，不需要纹理。

## 快速开始

在仓库根目录运行，使用 Python 3.10+、Linux 或 macOS，需 `c++` 支持 C++11。每个进程在临时目录编译 CPU 渲染器。已具备依赖可跳过虚拟环境。新输出文件或目录不得已存在。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 v5.py list
python3 v5.py check
```

**从合成输入走通一次标定**。以下命令生成一段有初值误差的输入，执行标定，再只读取 `raw` 回放。可把型号和臂号换成上表中的任意组合。

```bash
WORK="$(mktemp -d)"
python3 v5.py synthetic --tool 420006 --arm PSM1 --frames 24 --out "$WORK/demo.npz"
python3 v5.py calibrate --tool 420006 --arm PSM1 --input "$WORK/demo.npz" \
  --device cpu --out "$WORK/fit"
python3 v5.py replay --calibration "$WORK/fit/calibration.npz" \
  --actions "$WORK/demo.npz" --out "$WORK/projection.npy"
cat "$WORK/fit/metrics.json"
```

CUDA 可加速拟合。用与 CUDA 运行环境匹配的 CuPy，例如 CUDA 12 环境中安装 `cupy-cuda12x`，将 `--device cpu` 改为 `--device cuda`。最终评分及回放始终使用 CPU 全网格。大段视频的 Mask、距离场和投影占用内存与帧数成正比。

## 标定自己的视频

按同一相机眼别和同一时间轴准备一个 NPZ。数组必须是数值类型，保存时不要包装为 Python 字典对象。

| 数组 | 形状与单位 | 说明 |
|---|---|---|
| `raw` | N×7 | 依次为 yaw、pitch、insertion、roll、wrist_pitch、wrist_yaw、jaw。插入量为米，其余为弧度，jaw 是总开合角。 |
| `masks` | N×360×640 | 单个目标臂可见区域，背景为 0，前景为 1 或 255。至少两帧，保留空帧，不能合并两臂。 |
| `K` | 3×3 | 对应 640×360 的零偏斜相机内参，单位为像素。 |
| `T0` | 4×4 | 单个从 URDF 根 `world` 到 OpenCV 相机坐标的初值，平移单位为米。需让投影和目标有重叠。 |
| `d` | 5，可选 | OpenCV 的 k1、k2、p1、p2、k3。已校正图像使用零，默认全零。 |
| `aperture` | 360×640，可选 | 整段不变的有效视野，默认全图有效。 |
| `params` | 8，可选 | [固定动作参数](METHOD.md)，默认 `[0,0,0,0,0,1,0,0]`。 |

先按时间戳对齐图像与动作，处理角度跨越 ±π 的跳变。若缩放图像，用最近邻缩放 Mask，并对焦距和主点应用相同的裁剪、缩放变换。固定延迟只补偿整段的时间偏移，不能替代丢帧和时钟漂移的处理。可用已有静态标定、机器人安装几何或经过同一坐标约定验证的预测提供 `T0`。只有相机与基座关系不变时才能复用之前的视频外参。

```python
import numpy as np
np.savez_compressed("clip.npz",
    raw=np.load("actions.npy"), masks=np.load("target_masks.npy"),
    K=np.load("K.npy"), T0=np.load("T0.npy"))
```

以 420172 的 PSM1 为例，标定和回放命令如下。

```bash
python3 v5.py calibrate --tool 420172 --arm PSM1 --input clip.npz --out fit_420172
python3 v5.py replay --calibration fit_420172/calibration.npz \
  --actions actions.npy --out projected_420172.npy
python3 scripts/overlay.py --calibration fit_420172/calibration.npz \
  --actions actions.npy --video aligned.mp4 --out overlay_50.mp4
```

最后一行可选，需要与动作帧数一致、视野相同的 16∶9 视频。以 50% 透明度覆盖青色 URDF 轮廓内部，输出无音轨 MP4。

- `calibration.npz` 保存唯一的 `T`、`K`、`d`、`aperture`、`params`、`shape`、型号、臂号、腕偏航符号和几何哈希。`np.load("fit_420172/calibration.npz")["T"]` 即最终外参。
- `metrics.json` 保存整段均值、最小值、达标帧数、动作参数和优化曲线。`frames.csv` 只记录帧号、交集、并集和 IoU。
- 若只允许外参变化，追加 `--lock-K --lock-action --lock-shape`。默认允许优化一组整段共享的辅助参数。仅当控制器的腕偏航符号与 URDF 相反时指定 `--wrist-yaw-sign -1`。
- 每次调用处理一个物理臂。双臂各自有独立根坐标系时需分别标定。要让双臂共享同一个世界外参，还需已知两臂相对安装变换并进行联合建模。

## 许可

原创代码使用 [Apache-2.0](../LICENSE)，dVRK 资产保留 [MIT 许可](../assets/urdf/dvrk_model_upstream/LICENSE)。
