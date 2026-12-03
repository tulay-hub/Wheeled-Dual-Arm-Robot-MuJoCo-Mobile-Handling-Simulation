# H7 / H75 Pro 轮式双臂搬运仿真

让 H7 轮式底盘和双 H75 Pro 机械臂在 MuJoCo 中搬运 L67 工装。在前桌取件，把四根定位销放入后桌底座的四个孔，再把工装送回前桌。工装和后桌底座都可以用鼠标移动。

当前流程使用 RGB-D、位置反馈和指尖触觉。底盘从桌边预设观察点找标记，识别后才决定工作停靠位。前桌用两块黑布找工装，后桌用黑十字找底座。窗口同时显示三路相机、识别标注、底盘坐标和下一步动作。

[使用方法](docs/USAGE.md) · [控制原理](docs/PRINCIPLES.md) · [模型来源与发布范围](docs/ASSETS.md) · [随机位置原速演示](demo/fixture_random_positions_1x.mp4)

## 快速开始

推荐 Ubuntu、Python 3.12 和可用的桌面 OpenGL/EGL 环境。在仓库根目录执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r openlet_sim/requirements.txt
.venv/bin/python scripts/setup_assets.py
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -u openlet_sim/fixture_shuttle.py \
  --rebuild --view --speed 1
```

打开窗口后双击物体，再用 `Ctrl + Shift` 和鼠标右键拖动。按 **`P`** 直接播放。按 **`+`** 加速，按 **`-`** 减速，按 **`0`** 回到原速。

公开仓库通过 `scripts/setup_assets.py` 获取固定版本的 H75 Pro 网格和 OpenLET 场景资源。随交付提供的本地 ZIP 已补齐这部分模型资源。脚本会校验已有资源的哈希并跳过下载。

## 当前交付

| 内容 | 位置 |
|---|---|
| L67 主流程、传感接口、查看器 | [`openlet_sim/`](openlet_sim/) |
| H7、双臂、X5 夹爪和相机的整机描述 | [`整机urdf/`](整机urdf/) |
| 场景资源版本与校验和 | [`scripts/assets.json`](scripts/assets.json) |
| 使用、算法原理和实机接入说明 | [`docs/`](docs/) |
| 小件上料、搬箱和 ACT 历史实验代码 | [`openlet_sim/README.md`](openlet_sim/README.md) |

这是仿真项目。实机接入需提供标定后的相机、底盘定位、腕反馈、夹持状态和执行器适配。视频录自较早的视觉寻位版本，用于展示随机摆放、几何对准和界面。当前版在此基础上增加了指尖传感接口和放置后复拍。
