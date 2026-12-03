# 轮式双臂机器人｜H7 + H75 Pro 的 MuJoCo 移动操作仿真

**Wheeled Dual-Arm Robot for RGB-D Mobile Manipulation**

一台带有两只机械臂的轮式机器人，把前桌上的 **L67 工装**双手托起，搬到后桌，将四根定位销插入对应的孔，再把工装搬回第一次识别到的位置。你可以移动工装和四孔底座，观察机器人怎样用相机找它们、怎样调整停车位置，以及怎样抓取和对孔。

[快速运行](#快速运行) · [搬运流程](#搬运流程) · [实现原理](#实现原理) · [实机接入](#实机接入) · [原速演示 MP4](demo/fixture_random_positions_1x.mp4)

[![MuJoCo 中的 H7 轮式双臂机器人、两张错位工作台和三路相机画面](demo/l67-workcell.jpg)](demo/fixture_random_positions_1x.mp4)

点击画面打开演示。视频使用随机摆放的前桌工装和后桌底座，保留了整段 1 倍速往返、相机画面和阶段提示。视频拍摄于视觉寻位版本。当前代码在此基础上加入了指尖传感器接口和放件后复拍确认。

## 项目要做什么

这个项目把**移动底盘、双臂协作和视觉定位**接成一条完整的搬运流程。底盘负责在工位间换位，头部相机找出工件和底座的实际位置，双臂负责水平侧托与垂直下放。它适合用来观察工装转运、工位对接和双手协同，也可作为接入实机传感器之前的仿真基线。

| 模块 | 在项目中负责什么 |
| --- | --- |
| H7 轮式底盘 | 在两张错位桌之间往返，先到观察区，再靠到双臂能操作的位置 |
| 双 H75 Pro 机械臂 + X5 平行夹爪 | 从工装两边水平进爪，用下指托住上盘，再对孔下放 |
| 头部 RGB-D 相机 | 通过黑布识别工装位姿，通过黑十字识别底座位姿 |
| 左腕、右腕相机 | 提供夹爪进出和放件时的观察画面 |
| L67 工装 + 四孔底座 | 构成取件、运输、四柱入座和返程任务 |

两张办公桌的桌面均为 1400 × 1200 mm，高 756 mm。面对的桌边净距为 1900 mm，桌中心横向错开 700 mm。工件和底座可以在各自的桌面上拖动。灰框提示桌边常用的摆放区域，摆放在桌面深处时可能超出相机或机械臂的工作范围。

## 快速运行

推荐 **Ubuntu、Python 3.12** 和可用的桌面 OpenGL/EGL 环境。

```bash
git clone https://github.com/tulay-hub/h7-l67-mobile-manipulator.git
cd h7-l67-mobile-manipulator
python3 -m venv .venv
.venv/bin/python -m pip install -r openlet_sim/requirements.txt
.venv/bin/python scripts/setup_assets.py
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -u openlet_sim/fixture_shuttle.py \
  --rebuild --view --speed 1
```

从本地交付 ZIP 启动时，在解压后的项目根目录从创建虚拟环境开始。`setup_assets.py` 会校验 H75 Pro 网格和 OpenLET 场景资源，已有且校验正确的文件会被复用。首次启动或移动目录时保留 `--rebuild`，生成适配当前路径的 MJCF。 [环境安装与故障排查](docs/USAGE.md)

| 想做什么 | 操作 |
| --- | --- |
| 移动工件或放置点 | 双击前桌工装或后桌带黑十字的四孔底座，按住 `Ctrl + Shift` 用右键沿桌面拖动 |
| 运行这次搬运 | 按 `P` 直接播放当前摆放 |
| 调整速度 | `+` 加速，`-` 减速，`0` 回到 1 倍速 |
| 切换视角 | `V` 循环切换双桌俯视、前桌俯视、后桌俯视和全景 |
| 改位置或恢复默认 | `E` 回到摆放，`R` 恢复两个物体的默认位置 |

## 搬运流程

```mermaid
flowchart TD
    A[前桌外侧观察两块黑布] --> B{识别到工装位姿}
    B -->|未找到| A1[沿中间通道换观察点]
    A1 --> A
    B -->|找到| C[根据视觉结果靠桌并复拍]
    C --> D[双臂水平进爪并确认指尖接触]
    D --> E[托起工装并驶向后桌外侧]
    E --> F{识别到黑十字}
    F -->|未找到| F1[换观察点继续搜索]
    F1 --> F
    F -->|找到| G[调整停靠位并复拍十字交点]
    G --> H[补偿柱组偏移并对孔下放]
    H --> I[退爪后相机复拍确认]
    I --> J[重新取件并搬回前桌原位]
```

观察点是根据桌面地图预先设置的。扫描完观察点仍找不到标记时，本轮停止。观看时可以重点看两处：**后桌先停在外侧让相机找黑十字**，以及**识别后底盘再换位，机械臂在孔上方校正后下放**。顶部显示底盘坐标、最近的识别坐标和下一步动作。右侧头部画面会短暂保留带标注的识别帧。

![头部 RGB-D 识别黑十字，两条轴线与交点叠加在相机画面上](demo/black-cross-detection.jpg)

## 实现原理

| 阶段 | 实际输入 | 输出与控制方式 |
| --- | --- | --- |
| 识别工装 | 头部 RGB-D、桌面地图、两块布的几何间距 | 把深度像素反投影到地图坐标系，对深色连通区域配对，以两块黑布的中点和连线求工装中心及朝向 |
| 识别底座 | 头部 RGB-D、底座标记高度 | 分别拟合黑十字的两条轴线，以交点定位孔组，并用线条方向确定朝向 |
| 底盘停靠 | 视觉测得的目标位姿、底盘定位反馈 | 先在中间通道转向换位，再直行靠桌，核对停靠误差后进入抓放阶段 |
| 双臂动作 | 工装或底座的目标位姿、腕位姿和升降反馈 | 对两腕目标插值，逐步求逆运动学得到关节目标，使夹爪从两侧水平进入，并保持工装姿态 |
| 夹持确认与放件 | 四指接触力、腕位姿和放件后 RGB-D 复拍 | 接触力达到条件后托起。下放时补偿柱组相对上盘的偏移，松爪后复拍检查工装的位置、朝向和高度 |

拖动坐标用于仿真初始化，控制器从预设观察位读取相机数据。孔底接触和真实销尖误差只在显式导出仿真评分时记录。当前控制采用几何识别、规则流程和逆运动学。抓取确认后的仿真搬运带有夹持辅助约束，该约束根据视觉估计和腕反馈建立。 [坐标、反馈与控制接口详解](docs/PRINCIPLES.md)

### 从哪里读代码

| 入口 | 适合了解的内容 |
| --- | --- |
| [`openlet_sim/fixture_shuttle.py`](openlet_sim/fixture_shuttle.py) | 场景、标记识别、停靠规划、双臂动作和 `run()` 往返主循环 |
| [`openlet_sim/fixture_sensor_io.py`](openlet_sim/fixture_sensor_io.py) | RGB-D 反投影、底盘位姿、升降、手腕和指尖接触反馈接口 |
| [`openlet_sim/office_box_move.py`](openlet_sim/office_box_move.py) | 两张桌子的工位配置与底盘通道换位 |
| [`openlet_sim/fixture_viewer_overlay.py`](openlet_sim/fixture_viewer_overlay.py) | 三路相机、黑十字标注和顶部状态栏 |
| [`整机urdf/`](整机urdf/) | H7 底盘、双 H75 Pro、X5 夹爪与相机的整机描述 |

## 仿真结果与复现

公开包在干净目录安装依赖、下载并校验 22 个外部运行资源后，完成了默认摆放的双向搬运。下面的数值来自这一次 MuJoCo 验收。

| 检查项 | 结果 |
| --- | --- |
| 后桌放置 | 四根柱全部接触各自孔底，放置后复拍的平面误差约 1.40 mm |
| 回到前桌 | 四柱接触桌面，放回后复拍的平面误差约 3.05 mm |
| 仿真接触采样 | 机器人碰工位和碰工装突起的采样均为 0 |

按以下命令重新生成本地 JSON 报告。

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -u openlet_sim/fixture_shuttle.py \
  --rebuild --json openlet_sim/outputs/fixture/run_report.json
```

## 实机接入

当前执行器连接 MuJoCo。移植到轮式双臂实机时，可沿着 `FixtureSensorInputs` 的接口，把仿真反馈替换为实际设备数据。

| 实机模块 | 要接入的内容 |
| --- | --- |
| 轮式底盘 | 地图定位、停车状态、导航命令、控制权交接与急停 |
| 双臂和升降 | 关节编码器、正运动学、工具坐标系及关节控制接口 |
| RGB-D | 对齐的彩色和深度、相机内外参、与底盘和机器人姿态的时间同步 |
| 夹爪和工位 | 有效的夹持反馈、实物负载与接触阈值、入座确认方式 |

目前的验证覆盖 MuJoCo。真机还需要接好传感器与执行器，并独立验证夹持、整机避碰和四柱入座。 [实机接口边界](docs/PRINCIPLES.md)

## 模型资源和延伸实验

公开仓库提供整机 URDF、仿真代码、X5 等可随包提供的资源及标注过来源的运行依赖清单。H75 Pro 网格和 OpenLET 场景文件从固定上游版本取得，并逐个校验 SHA-256。仓库另保留小件抓放、循环上料、双臂搬箱和 ACT 实验代码。 [模型来源与发布范围](docs/ASSETS.md) · [历史仿真实验](openlet_sim/README.md)

---

**English summary** · A MuJoCo project for a wheeled dual-arm robot built around the H7 mobile base, two H75 Pro arms, and X5 grippers. The L67 task demonstrates RGB-D perception, vision-guided docking, bimanual fixture transfer, and four-pin insertion in simulation. Move both the fixture and its socket base in the viewer, then press `P` to run a new placement.
