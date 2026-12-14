<h1 align="center"><img src="media/icons/mark.svg" width="37" align="absmiddle" alt=""> 手术器械 URDF 标定</h1>

<p align="center">
  <strong>每条臂整段只用一个固定外参，逐帧动作由关节记录驱动。</strong>
</p>

<p align="center">
  <a href="../README.md"><img src="media/icons/language.svg" width="21" align="absmiddle" alt="">English</a> &nbsp; · &nbsp;
  <a href="#快速开始"><img src="media/icons/start.svg" width="21" align="absmiddle" alt="">快速开始</a> &nbsp; · &nbsp;
  <a href="#支持的器械"><img src="media/icons/models.svg" width="21" align="absmiddle" alt="">器械一览</a> &emsp;·&emsp;&nbsp;
  <a href="#标定自己的视频"><img src="media/icons/video.svg" width="21" align="absmiddle" alt="">标定自己的视频</a> &nbsp;·&nbsp;
  <a href="METHOD.md"><img src="media/icons/method.svg" width="21" align="absmiddle" alt="">算法原理</a> &nbsp;·&nbsp;
  <a href="NEW_URDF.md"><img src="media/icons/add.svg" width="21" align="absmiddle" alt="">新增器械</a>
</p>

<p align="center">
  <img src="media/smarts-overlay.gif" width="100%" alt="SMARTS 训练垫缝合视频、金色和青色的双臂 URDF 投影、50% 透明度标定叠加">
</p>

<p align="center">
  <sub>SMARTS 训练垫缝合 · 双臂均使用 420006 大型持针器 · 44 帧同步画面 · 4.4 秒</sub>
</p>

V5 用整段视频的器械轮廓和关节记录，拟合**一个从器械根坐标系到相机坐标系的 4×4 外参**。标定时需要提供相机内参和大致的初始位姿。标定完成后，用关节序列即可回放，无需训练或下载权重。

<details>
<summary><strong>如何看这张动图</strong></summary>

从左到右依次是训练垫实拍、三维网格投影和 50% 透明度叠加。金色代表 PSM1，青色代表 PSM2。观察钳口闭合时的尖端位置，可以判断投影能否跟随器械运动。

两臂使用同一组相机内参，各自拟合一个固定外参。中间和右侧共用同一帧的网格渲染结果，并按深度处理两臂遮挡。动图合并了两条臂的标定结果，仓库中的 `scripts/overlay.py` 用于单臂轮廓叠加。

</details>

## <img src="media/icons/start.svg" width="30" align="absmiddle" alt="">快速开始

**Python 3.10+** · **Linux 或 macOS** · **C++11** · **CPU 或 CUDA**

### 1. 安装依赖

确保终端能调用 `c++`。每个进程会在临时目录编译 CPU 渲染器。

```bash
git clone https://github.com/cuhk-zhourulin/Surgical-URDF-Calibration.git
cd Surgical-URDF-Calibration
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 v5.py list
python3 v5.py check
```

### 2. 用合成片段标定和回放

在同一个终端依次运行。示例使用 24 帧合成数据，包含一个有偏差的初始位姿。回放时只读取输入包的 `raw` 关节序列。

```bash
WORK="$(mktemp -d)"
python3 v5.py synthetic --tool 420006 --arm PSM1 --frames 24 --out "$WORK/demo.npz"
python3 v5.py calibrate --tool 420006 --arm PSM1 --input "$WORK/demo.npz" \
  --device cpu --out "$WORK/fit"
python3 v5.py replay --calibration "$WORK/fit/calibration.npz" \
  --actions "$WORK/demo.npz" --out "$WORK/projection.npy"
cat "$WORK/fit/metrics.json"
```

**可选 GPU 加速。** 用与 CUDA 运行环境匹配的 CuPy，例如 CUDA 12 环境中安装 `cupy-cuda12x`，将 `--device cpu` 改为 `--device cuda`。最终评分及回放始终使用 CPU 全网格。大段视频的 Mask、距离场和投影占用内存与帧数成正比。

## <img src="media/icons/models.svg" width="30" align="absmiddle" alt="">支持的器械

用 `--tool` 指定六位型号，用 `--arm` 指定真实物理臂。每种器械有两份 XML，只有臂号前缀不同，网格和运动链相同。请保留 `assets/urdf` 的相对目录结构。

| 网格预览 | 型号 | 器械 | URDF 文件 |
|:---:|:---|:---|:---|
| <img src="media/420006.png" width="165" alt="大型持针器"> | `420006` | **大型持针器** | [PSM1](../assets/urdf/generated/Si_420006_PSM1.urdf) · [PSM2](../assets/urdf/generated/Si_420006_PSM2.urdf) |
| <img src="media/420049.png" width="165" alt="Cadière 抓钳"> | `420049` | **Cadière 抓钳** | [PSM1](../assets/urdf/generated/Si_420049_PSM1.urdf) · [PSM2](../assets/urdf/generated/Si_420049_PSM2.urdf) |
| <img src="media/420093.png" width="165" alt="ProGrasp 抓钳"> | `420093` | **ProGrasp 抓钳** | [PSM1](../assets/urdf/generated/Si_420093_PSM1.urdf) · [PSM2](../assets/urdf/generated/Si_420093_PSM2.urdf) |
| <img src="media/420172.png" width="165" alt="Maryland 双极钳"> | `420172` | **Maryland 双极钳** | [PSM1](../assets/urdf/generated/Si_420172_PSM1.urdf) · [PSM2](../assets/urdf/generated/Si_420172_PSM2.urdf) |
| <img src="media/420327.png" width="165" alt="中大号施夹器"> | `420327` | **中大号施夹器** | [PSM1](../assets/urdf/generated/Si_420327_PSM1.urdf) · [PSM2](../assets/urdf/generated/Si_420327_PSM2.urdf) |

[接入新 URDF](NEW_URDF.md) · [坐标系、动作修正与求解原理](METHOD.md)

## <img src="media/icons/video.svg" width="30" align="absmiddle" alt="">标定自己的视频

### 输入数组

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

### 打包输入并运行

每次运行请使用新的输出路径。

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

### 输出文件

| 文件 | 内容 |
|---|---|
| `calibration.npz` | 唯一外参 `T`、相机参数、整段动作修正、形状系数、型号、臂号、腕偏航符号和几何哈希 |
| `metrics.json` | 整段平均 IoU、最小值、达标帧数、动作参数和优化曲线 |
| `frames.csv` | 每帧的帧号、交集、并集和 IoU |

用 `np.load("fit_420172/calibration.npz")["T"]` 读取外参。复现投影时请保留完整的标定文件。

## <img src="media/icons/method.svg" width="30" align="absmiddle" alt="">标定与回放

```text
T_camera_link(t) = T_camera_root @ FK_root_link(q(t + lag))
```

1. **对齐动作。** 按整段固定的时间偏移插值关节记录，应用共享修正量，并按 URDF 主动关节和从动关节的限位裁剪。
2. **匹配轮廓。** 将投影轮廓与 Mask 距离场比较。钳口权重为 1.12，杆和腕部权重为 1.00。
3. **整段选解。** 粗、细两轮优化都使用全段数据，最终按不加权的逐帧平均 IoU 选择一组参数。并集为空的帧计 0 分。

若**只求外参的六个自由度**，追加 `--lock-K --lock-action --lock-shape`。默认会联合优化一组整段共享的辅助参数。畸变非零时内参自动锁定。仅当控制器腕偏航符号与 URDF 相反时指定 `--wrist-yaw-sign -1`。

每次调用处理一条物理臂。若两臂使用独立根坐标系，需分别标定。要让两臂共享世界坐标系下的同一个外参，还需已知两臂的相对安装变换并联合建模。

> **如何解读 IoU**　拟合与评分使用同一批 Mask。验证三维精度时，应使用独立动作或已知的三维参考。单臂求解器只处理自身遮挡，镜头移动、外部遮挡和时间不同步都会影响结果。本项目用于研究，未经过临床验证。

## <img src="media/icons/tests.svg" width="30" align="absmiddle" alt="">自测

```bash
python3 -B tests/smoke.py
```

测试覆盖五种型号和两条臂，使用带初值误差的合成数据，检查仅凭动作回放能否复现投影，并拒绝逐帧外参和不匹配的几何哈希。

## <img src="media/icons/license.svg" width="30" align="absmiddle" alt="">许可

原创代码使用 [Apache-2.0](../LICENSE)，dVRK 资产保留 [MIT 许可](../assets/urdf/dvrk_model_upstream/LICENSE)。

动图使用 SMARTS / SurgSync-stitch-coldcut 的 `000501` 训练垫片段。软件许可不涵盖原始视频。
