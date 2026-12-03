# 使用方法

## 安装和启动

在仓库或 ZIP 解压后的项目根目录运行以下命令。ZIP 仍需安装 Python 依赖。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r openlet_sim/requirements.txt
.venv/bin/python scripts/setup_assets.py
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -u openlet_sim/fixture_shuttle.py \
  --rebuild --view --speed 1
```

首次运行或移动项目目录后保留 `--rebuild`，这样生成的 MJCF 会指向当前目录下的网格和纹理。以后可省略 `--rebuild`。Ubuntu 上若 `venv`、EGL 或 GLFW 系统库缺失，可按情况安装 `python3-venv`、`libegl1`、`libgl1` 和 `libglfw3`。中文状态栏使用 Noto CJK 字体，可安装 `fonts-noto-cjk`。

## 摆放、查看和播放

| 操作 | 按键或手势 |
|---|---|
| 移动前桌工装或后桌四孔底座 | 双击物体后按住 `Ctrl + Shift`，用右键沿桌面拖动 |
| 播放当前摆放 | `P` |
| 结束后返回编辑 | `E` |
| 恢复两件物体的默认摆放 | `R` |
| 切换双桌俯视、前桌俯视、后桌俯视和全景 | `V` |
| 调整速度 | `+` 加速、`-` 减速、`0` 恢复 1 倍速 |

灰框提示从中间通道可以稳定靠近的摆放区域。灰框外也可以直接按 `P` 播放。取放失败时查看顶部状态，再调整摆放。右侧头部识别帧会标出两块黑布或黑十字，随后回到实时画面。

## 无界面运行与仿真评分

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -u openlet_sim/fixture_shuttle.py \
  --rebuild --json openlet_sim/outputs/fixture/run_report.json
```

`visual_placement` 是复拍得到的平面位置、高度和朝向误差。显式请求 JSON 会额外记录 `simulation_evaluation` 和每趟的 `simulation_pin_metrics`，包括仿真里的销尖误差和支撑接触。这些评分数据不输入控制流程。

## 其他场景

项目还保留原始的小件抓放、循环上料、双臂搬箱及 ACT 训练脚本。入口与各自的动作、状态定义见 [仿真历史说明](../openlet_sim/README.md)。历史实验用过不同的虚拟环境和输出路径，新安装时用当前 `.venv` 路径替换示例中的环境路径。ACT 依赖另配 PyTorch 与 LeRobot，历史数据集和权重需要自行重新采集或取得。
