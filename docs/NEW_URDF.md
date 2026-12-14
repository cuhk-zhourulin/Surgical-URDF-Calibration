# 新增一种器械

先确定用途。**用 V5 固定外参标定只需接入几何和动作映射。** 当前公开版不包含学习型初始化器或分割网络，新增兼容型号无需训练。

## 1. 准备模型

保留五种内置模型。另建目录，将真实的 Si URDF 及其引用的三角网格按相对路径放在一起。下方的 `123456` 只是六位型号占位符，需替换为自己的编号。只使用 PSM1 时可先准备 PSM1 这一份。

```text
new_tool/
  generated/
    Si_123456_PSM1.urdf
    Si_123456_PSM2.urdf
  meshes/
    ...
```

- 每份 XML 应只有一个根。关节名加对应臂前缀，如 `PSM1_yaw`。七通道按 `yaw pitch insertion roll wrist_pitch wrist_yaw jaw` 排列。URDF 使用米、弧度。控制器输出半角或角度时先转换为总开合弧度。
- 可见 link 后缀为 `roll_link`、`wrist_pitch_link`、`wrist_yaw_link`、`jaw_1_link`、`jaw_2_link`。visual 用例如 `../meshes/jaw_1.obj` 的相对路径，网格须位于 `new_tool` 内。优先用三角化 OBJ。其他格式需要安装兼容的 `trimesh` 并核对读取后的单位和坐标。
- 现有求解器假设腕俯仰中心与 roll 原点重合，腕部绕局部 z 转动，钳口由一个通道驱动。支持双钳反向开合及共用的局部 y 向滑块。腕部俯仰件沿局部 x、钳口沿局部 y 延伸。其他拓扑需要同步修改 `src/geometry.py`、`src/shape.py`、`src/cpu.py` 和 `src/contour.cu` 的几何及导数，并重做测试。仅改文件名无法获得新器械几何。
- 外部型号通过 `--urdf-dir` 直接指定，不受内置五型号列表限制。长期收录时将新文件并入 `assets/urdf` 并在 `assets/instruments.json` 增加对应中英文名。几何哈希变化后旧标定会被拒绝，需重新标定。

## 2. 先生成带真值的合成样例

以下命令在 V5 根目录执行。`check` 会解析两份 XML 并打印面数、有效开合上限及几何哈希。若只准备一条臂，给 `check` 加 `--arm PSM1` 并只运行该臂。

```bash
DIR="$PWD/new_tool/generated"
TOOL=123456
WORK="$(mktemp -d)"
python3 v5.py check --tool "$TOOL" --urdf-dir "$DIR"
for ARM in PSM1 PSM2; do
  python3 v5.py synthetic --tool "$TOOL" --arm "$ARM" --urdf-dir "$DIR" \
    --frames 24 --out "$WORK/$ARM.npz" --truth-out "$WORK/${ARM}_truth.npy"
  python3 v5.py calibrate --tool "$TOOL" --arm "$ARM" --urdf-dir "$DIR" \
    --input "$WORK/$ARM.npz" --out "$WORK/${ARM}_fit" --lock-K --lock-shape --lock-action
  python3 v5.py replay --urdf-dir "$DIR" --calibration "$WORK/${ARM}_fit/calibration.npz" \
    --actions "$WORK/$ARM.npz" --out "$WORK/${ARM}_projection.npy"
done
```

程序在一条固定的关节轨迹上渲染二值轮廓，并对真实相机位姿施加确定性扰动得到 `T0`。真值 `*_truth.npy` 单独保存，求解器只读输入 NPZ。这个测试只验证自洽性。一条重复轨迹不足以训练网络。

## 3. 核对运动和真实标定

用真实动作检查开合、插入量和正负号，特别是最大开口、闭合与大角度腕转。确认视野中的钳尖方向、杆宽、遮挡和动作时间一致。以下是内置模型有效的总开合角范围，角度单位为弧度。

| 型号 | 有效 jaw | 关节特点 |
|---|---|---|
| 420006、420172 | 0 至 1.396260 | 两钳按 +0.5、−0.5 倍开合 |
| 420049 | 0 至 0.698132 | 主关节上限 1.5708，第二钳 mimic 下限 −0.349066 进一步约束开合 |
| 420093 | 0 至约 1.047198 | 两钳按 −0.5、+0.5 倍开合，滑块约 −2.100845 毫米/弧度 |
| 420327 | 0 至 0.733038 | 施夹器有独立的开合上限 |

按 [真实输入约定](README.zh-CN.md#标定自己的视频) 准备 `clip.npz`，把上面 `calibrate` 的输入换成真实片段，保留新器械的 `--tool`、`--arm` 和 `--urdf-dir`。若打算估计固定动作偏差和尺寸，可去掉相应的锁定选项。建议留出独立片段复核投影。
