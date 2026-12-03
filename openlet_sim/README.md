# H7 + H75 Pro 的 OpenLET 小件抓放仿真

这是用本项目整机模型做的本地物理仿真工位。任务取自 OpenLET 工业赛 Task 1 的小件抓放流程。以固定底盘、右臂、一个随机摆放的小件和一个桌面目标区开始。每次试验用同一套 H7 模型、接触和评分规则运行。

## 运行

在 `轮式双臂人形整机` 项目根目录执行。测试环境为 Python 3.12 和 MuJoCo 3.3.7。

```bash
/usr/bin/python3 -m venv openlet_sim/.venv
openlet_sim/.venv/bin/python -m pip install -r openlet_sim/requirements.txt

openlet_sim/.venv/bin/python openlet_sim/build_scene.py
OPENBLAS_NUM_THREADS=1 openlet_sim/.venv/bin/python openlet_sim/parts_pick.py \
  --seeds 0 1 2 3 4 --json openlet_sim/outputs/scripted.json \
  --trace-dir openlet_sim/outputs/traces

OPENBLAS_NUM_THREADS=1 openlet_sim/.venv/bin/python openlet_sim/parts_pick.py \
  --policy idle --seeds 0 1 2 3 4 --json openlet_sim/outputs/idle.json
```

需要查画面时，在评测命令追加 `--snapshot-dir openlet_sim/outputs/snapshots`。无桌面显示环境可设置 `MUJOCO_GL=egl`。场景可在 MuJoCo Viewer 打开 `openlet_sim/outputs/parts_pick.xml`。原始模型为 `整机urdf/urdf/h7_h75_whole_body.urdf`，生成器一次处理网格路径，导出时保留机械臂、底座、夹爪、固定坐标系和惯量。D435 的 COLLADA 外观在 MuJoCo 中由 URDF 自带外壳盒替代。相机本阶段输出仿真 RGB，尚未做内外参标定。

## 操作接口、记录与评分

- `PartsPick.reset(seed)` 初始化工件的平面位置和偏航。`observe(renderer)` 返回 8 维 `observation.state`，并在提供渲染器时返回头部和右腕 RGB。`step(action)` 接收 7 个右臂关节位置目标和 1 个 X5 开合目标，每次推进 0.1 秒仿真时间。
- 状态和动作的顺序都是 `R1_Joint` 到 `R7_Joint`（弧度），再接双指对称的单指行程（米，0 为闭合，0.044 为最大张开）。图像键沿用官方 Task 1 的 `observation.images.head_cam_h` 和 `observation.images.wrist_cam_r`。观测用实测仿真关节位置，动作记录实际送给执行器的目标。
- `--trace-dir` 导出按 10 Hz 对齐的状态和动作 NPZ，便于核对维数、量纲和时序。训练数据还需把同一时刻的视频和轨迹封装成 LeRobot Dataset v3。
- 抬物达到 50 mm 记 30 分。工件完全进入目标区域、脱离夹爪、仅接触工作台并持续稳定 0.5 秒，再记 70 分。报告同时记录工件最终误差和机器人碰桌的仿真步数。这套评分只用于本地 H7 工位。
- 脚本基线使用已知的随机初始工件位置设计路点，实际动作通过关节执行器和夹爪接触完成。仿真启用重力补偿、屏蔽机器人各部件之间的自碰撞，并保留机器人与工位、工件的碰撞。当前结果用于打通流程和回归，真实摩擦、夹持力、相机与本体动力学仍需测量。

## 本地验证

种子 0–9 全部抓放成功，本地评分 100/100，工件距离目标中心 0.80–1.43 mm，机器人未接触桌面。相同种子的空动作对照 0/10，得分均为 0。每条成功轨迹有 106 帧 8 维状态和动作，采样频率为 10 Hz。

## 复用边界

| 模块 | 可复用内容 | H7 对接 |
|---|---|---|
| MuJoCo 场景 | 官方 Task 1 的单臂抓放、顶/腕视角与随机摆放方法。Leju 公开案例可参考场景组织和策略部署。 | 当前工位是按 H7 工作空间搭建的本地模型。官方工业赛数据仓库提供三项任务的示范数据，公开检出内容里没有对应工位 XML 和独立计分器。 |
| rosbag → LeRobot | LeTools 的字段配置、时间对齐、分段、图像与 Dataset v3 写入流程。 | Kuavo 转换器直接读取 ROS 1 `rosbag`。H7 车端项目使用 ROS 2 Humble，本机安装了 ROS 2 Jazzy，需要基于实际记录的 bag 和话题映射使用 `rosbag2_py`；录制项至少包括实际关节状态、控制目标、夹爪状态和两路图像。 |
| ACT / DP | LeTools `kuavo_model/train.py --policy act` 或 `--policy diffusion`，以及对应 `configs/train/lerobot/` 配置。 | 教师轨迹和训练数据应用 H7 的动作空间重新采集。官方 Task 1 的 Kuavo 动作为 18 维（7 轴右臂、11 维 SG100），当前 H7 是 8 维。需要使用 LeTools 配套的 LeRobot 0.5.2 环境，并为 H7 数据重建归一化统计。 |
| 仿真部署与评测 | 可参考 LeTools 的按回合重置、策略客户端、10 Hz 调度及结果聚合。公开的 Kuavo 自动评测客户端通过 ROS 话题得到仿真成功信号。 | 本地用 `reset/observe/step` 接策略、用物理状态做评分。当前闭环验证对象为脚本基线，ACT/DP checkpoint 接入和对比仍待验证。 |
| 真机接口与认证 | LeTools 的仿真/真机环境分层和实机运行流程可作为参考。 | H75 Pro 用本项目 LBot API，轮式底盘用现有 H7 接口，并需绑定实际夹爪驱动和传感器。Kuavo SDK 和赛事认证属于对应本体及赛事流程，H7 真机适配与实测另行进行。 |

先用本地抓放做稳定演示，再从同一组观测、动作和评分接口接 ACT。箱体搬运涉及双臂协作与底盘动作，可用官方 Task 2 案例作为后续参考。连续上料可在当前工位基础上增加多个零件、重置和时序判分。

## 核对的公开来源

- [OpenLET 官网页](https://openlet.openatom.tech/events/openlet)与[开放数据说明](https://openlet.openatom.tech/data/embodied-data-manipulation-challenge?taskId=embodied-data-manipulation-challenge)。
- [官方数据仓库](https://gitcode.com/OpenLET/Embodied-Data-Manipulation-Challenge)，核对提交 `a360ac7` 中三个 `lerobot/meta/info.json` 文件。Task 1、Task 2、Task 3 的状态/动作维数分别为 18/18、36/39、18/21，采样均为 10 Hz。
- [LeTools-Learning](https://github.com/LejuRobotics/LeTools-Learning/tree/8647bc58770ef8e79ba9526334d25a2259d505f9)，核对 ROS 数据转换、ACT、Diffusion Policy、仿真评测和真机接口。该仓库使用 GPL-3.0，本目录的工作台和评分器独立实现。
- [乐聚的天池公开部署案例](https://github.com/LejuRobotics/kuavo_data_challenge/tree/opensource/tianchi)和[OpenLET 的 MuJoCo 技术交流案例](https://openlet.openatom.tech/explore/journalism/detail/571578629063053312)。

## 小件循环上料与 ACT

本地 Task 3 工位以固定底盘、H75 Pro 右臂和 X5 夹爪为基础。每回合把方块、长方块和六角柱依次从桌面放到同一个上料区。三件都在回合开始时出现。训练回合会随机轻微移动各零件和目标区，改变工件偏航与灯光。本工位使用 10 Hz、双相机和 8 维动作，位置扰动按 H75 可达范围设置。头部视角在仿真中对准工位中心，真机仍需标定。官方任务规则见[天池赛题说明](https://tianchi.aliyun.com/competition/entrance/532515/information)。

在项目根目录运行场景和采集。演示文件按种子编号，每条 268 帧。脚本仅将成功且无碰桌的回合保存为训练样本。

```bash
openlet_sim/.venv/bin/python openlet_sim/build_scene.py --loop-feed
OPENBLAS_NUM_THREADS=1 openlet_sim/.venv/bin/python openlet_sim/loop_feed.py \
  --seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl openlet_sim/.venv/bin/python \
  openlet_sim/record_loop_feed.py --episodes 48
```

训练环境使用 Python 3.12 和 LeRobot 的 `a07f22e22ce88cddff1f6eddced9ea008fbfc37c` 提交，和 LeTools-Learning 锁定的 0.5.2 对应。以下命令假设已安装到 `.act-venv`。当前训练环境已实测 PyTorch 2.11.0+cu128，LeRobot v3 回读使用匹配的 TorchCodec 0.11.0+cpu。ACT 使用双相机、关节状态、16 帧动作块以及时间集成。首轮采用确定性动作回归的 ACT（关闭 VAE），保存权重、特征归一化和显存记录。

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 openlet_sim/.act-venv/bin/python \
  openlet_sim/train_loop_act.py train --episodes 48 --steps 1800
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl openlet_sim/.act-venv/bin/python \
  openlet_sim/train_loop_act.py eval --checkpoint openlet_sim/outputs/loop_act/step_001800 \
  --json openlet_sim/outputs/loop_act_eval.json
env -u PYTHONPATH openlet_sim/.act-venv/bin/python openlet_sim/record_loop_feed.py \
  --export openlet_sim/outputs/loop_feed_v3
```

脚本演示使用仿真初始化时的工件坐标规划动作。ACT 评测只从渲染图像和关节状态产生动作。评测种子 1000–1009 与训练回合分离。局部评分参考比赛的逐件抓取、转运、放置和全完成奖励分值，用于本地仿真比较。上料稳定性要求工件完全进入目标区并由桌面独立支撑，半秒内的位姿变化小于设定阈值。

### ACT 学到的是哪部分

本项目用模仿学习，用脚本专家生成演示。每个 10 Hz 时刻采样两路 RGB（160 × 112）、右臂七轴实际位置与夹爪行程，模型预测后续 16 步的八维执行器目标。ResNet-18 提取图像特征，ACT 使用 3 层 Transformer 编码器和 1 层解码器。训练采用归一化动作的掩码 L1 误差，回合末尾的填充位置不计入误差。本次基线关闭 VAE，评测默认使用动作时间集成。

评分用于筛选示范和闭环衡量抓、搬、放。训练过程按离线示范更新参数。评测阶段根据双摄和关节观测连续控制 MuJoCo，训练用的物体坐标和评分信号无需输入策略。


### 循环上料训练结果

训练使用 48 条本地成功演示，共 12,864 个双相机控制时刻。模型只用图像和 8 维机器人状态。脚本专家在保留种子 1000–1009 上为 10/10，空动作 0/10。ACT 烟测 1,800 步在同一组为 5/10，独立训练 6,000 步为 10/10，平均本地分数为 100.0，合计稳定放置 30/30 件。

6,000 步权重、配置和归一化参数位于 `outputs/loop_act_extended/step_006000/`。逐回合评测在 `outputs/loop_act_extended_eval.json`。LeRobot v3 数据集位于 `outputs/loop_feed_v3/`，已重新读回首回合和末回合的双摄帧。当前结果覆盖小范围随机扰动的固定工位仿真。

## 双臂协同搬箱（任务二）

官方赛事手册指定使用 `kuavo-ros-opensource` 的
`opensource/openlet_embodied_ai_challenge_2026` 分支。任务二入口是
`run-scene2.sh`，真实场景 XML 是 `src/data_challenge_simulator/models/biped_s400062/xml/task2.xml`。
本目录保存了官方提交 `62de744c3de933ad269833a3d39545481e316ecf` 的
原始 XML 和随机化配置。来源见[赛事手册](https://openlet.openatom.tech/events/openlet)与
[官方场景分支](https://github.com/LejuRobotics/kuavo-ros-opensource/tree/opensource/openlet_embodied_ai_challenge_2026)。

本地生成器 `box_move.py` 直接读取官方工作台、开口箱、带面和护边的几何与材料，
并按 H7 固定工位缩放、重排。两个取箱台有不同高度，使用 H75 Pro 左右臂和 X5 侧提手物理夹持，
在两段静止的绿色带面分别放稳。官方 Kuavo 控制器、底盘移动、运行中的传送带与正式判分由上游流程提供。
当前 H7 结果针对本地任务，不使用官方比赛分数。

训练随机化在各自的取放区域内施加下列最大偏移，同时约束两箱不重叠及水平工作空间。

| 参数 | 训练布置 | 扩大范围评测 |
|---|---:|---:|
| 箱子前后偏移 | ±25 mm | ±39 mm |
| 箱子左右偏移 | ±35 mm | ±52 mm |
| 各箱取箱高度 | ±23 mm | ±32 mm |
| 箱子偏航 | ±11° | ±17° |
| 放置区前后、左右 | ±16、±23 mm | ±23、±35 mm |

采集只保存两箱完全搬运并放稳、且机器人未与工位发生扣分接触的轨迹。
ACT 输入头部、左腕和右腕相机与 16 维机器人状态，输出 14 个关节目标和两只夹爪开合量。
每回合控制频率为 10 Hz，策略每帧接收观测。物体真值供脚本老师和评分器使用。

```bash
openlet_sim/.act-venv/bin/python openlet_sim/box_move.py --build --seeds 0 1 2 3 4
env -u PYTHONPATH MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  openlet_sim/.act-venv/bin/python openlet_sim/train_box_act.py record --episodes 112
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  openlet_sim/.act-venv/bin/python openlet_sim/train_box_act.py train --episodes 112 \
  --steps 8000 --save-every 2000
env -u PYTHONPATH MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  openlet_sim/.act-venv/bin/python openlet_sim/train_box_act.py eval \
  --checkpoint openlet_sim/outputs/box_act/step_008000 --episodes 12 --start 7000 --stress \
  --json openlet_sim/outputs/box_act_stress.json
```


### 搬箱验证结果

官方 `task2.xml` 和随机化配置按原件保存。H7 场景从中读取并缩放工作台、箱壳和绿色带面。
带面在当前双臂学习工位中静止。H7 执行器、侧提手、固定底盘布局与传送带最终放置判定属于本地适配。

共有 182 个采集候选，录取了 112 个完整成功回合，每回合 164 个控制时刻。
三相机 ACT 训练 8,000 步，优化用时约 147 秒，峰值分配显存 3.5 GiB。
校准后的 RGB-D 方案使用头部相机图像与深度、已知相机标定和双臂逆运动学，
使用固定的蓝/绿箱体与带面外观条件。位置及姿态标注只在校准和评分环节使用。

| 策略 | 训练范围留出 12 组 | 扩大范围留出 12 组 |
|---|---:|---:|
| 知道箱位的脚本对照 | 9/12 | 6/12 |
| 8,000 步 ACT | 9/12 | 3/12 |
| RGB-D 标定 + 双臂 IK | 10/12 | 6/12 |

ACT 权重位于 `outputs/box_act/step_008000/`，逐回合结果为
`outputs/box_act_nominal.json` 和 `outputs/box_act_stress.json`。
RGB-D 标定文件为 `outputs/box_rgbd_layout.npz`，逐回合结果为
`outputs/box_rgbd_nominal.json` 和 `outputs/box_rgbd_stress.json`。
这些分数用于本地 H7 固定工位，最大偏移受两箱间距和本体能达到的取箱姿态约束。

### 原尺寸任务二工位

`build_official_box_scene.py` 把 H7 整机插入官方 `task2.xml`。桌面、侧置长传送带、两只箱子与场地几何保留官方坐标、尺寸和质量。生成文件是 `outputs/box_move_official_h7.xml`。地面、墙面、材质、光照和场景物理参数均沿用官方提交。

```bash
openlet_sim/.act-venv/bin/python openlet_sim/build_official_box_scene.py --view
```

该入口当前用于原尺寸场景预览。之前的搬箱 ACT 权重使用固定底盘的紧凑工位；原尺寸搬运需要独立的底盘停靠和绕行、双臂抓取以及传送带联动验证。

### 办公室双臂搬箱

办公室版使用全白桌、黑色交错条纹地毯和 H7 整机。两张桌子均为 0.756 m 高，桌面横向 1.400 m、前后 1.200 m。两桌前后相对的桌边净距为
1.900 m，桌中心相对房间中线横向各偏 0.350 m，总错位为半张桌宽 0.700 m。相比此前 0.636 m 工位，H75 升降座抬高 0.120 m，待机和携箱点同步上调。
两处底盘停靠位为 `(0.67, 0.35, 0)` 与 `(-0.67, -0.35, π)`，单位为米和弧度，朝向各自的桌子。
演示顺序是两箱依次送到后桌，再各自搬回前桌。双臂逆运动学控制抓放，箱子由夹爪的物理接触支撑。
底盘使用平面驱动，依次直行、倒车或转向。

```bash
openlet_sim/.act-venv/bin/python openlet_sim/office_box_move.py --rebuild --json openlet_sim/outputs/office/round_trip_check.json
openlet_sim/.act-venv/bin/python openlet_sim/office_box_move.py --view --speed 2.2
```

查看器会自动播放，按 `R` 从头重播。四趟载箱的停靠和放箱结果存于 `outputs/office/round_trip_check.json`。

### L67 工装视觉侧托

`fixture_shuttle.py` 使用 756 mm 高、1400 × 1200 mm 的前后错开办公桌。
取物桌是裸白桌，工件四脚直接放在桌面；放置桌上设一个四孔底座，底座顶面有黑十字。
上盘为约 260 × 200 mm 的矩形。按背面照片方向，左排黑柱中心到板边为 30 mm，右排为 50 mm。据此将两排中心距设为 120 mm，同排两柱的中心距约为 170 mm。柱组中心相对上盘中心向左偏 10 mm，后桌孔距与柱距一致。
后桌仍用黑十字定位四孔中心，放置时按柱组相对上盘的偏移换算上盘目标。漏斗外缘直径约 46 mm，小孔直径约 13.4 mm，这些尺寸从照片估读。
放置底座按实测建成 350 × 220 × 80 mm，横纵两条黑线均宽 20 mm；
两块黑布各为 45 × 35 mm，铺在 3 mm 深的实体凹槽内。黑布厚度暂按 0.8 mm 建模。
按正面和斜拍照片建模四处突起。7A 为带圆头槽的高支架，外缘与上盘左边和上边齐平。L7 为有中间定位凸块的弧形托，L6 为浅圆槽和四个卡扣。7B 方座、开口圆托和导向条以导向条内端为基准等比缩放到原尺寸的 88%，右侧距上盘边缘约 1.6 mm。突起尺寸按照片估读，并参与仿真碰撞检测。
工件按 Bambu Studio 的 PLA Basic 预设估重。密度取 1.26 g/cm³，工艺取 0.20 mm 层高、两道外壁、五层顶壳、三层底壳和 15% 稀疏填充。工件组装后的仿真质量约 469 g，待实物称重校准。

头部 RGB-D 相机根据两块黑布测量盘的位置和摆角。夹爪沿水平路径从两侧进入，读取四指法向接触力确认夹持。仿真抓持约束使用相机位姿与腕反馈生成，卸载前解除。
到达后桌后，从预设观察点用头部相机寻找黑十字。识别后按视觉结果调整外侧停靠位，停稳复拍，再近距停靠并对孔下放。
返程重新识别后桌盘子的黑布，放回前桌时使用首次拍到的盘位。

```bash
MUJOCO_GL=egl openlet_sim/.act-venv/bin/python openlet_sim/fixture_shuttle.py --rebuild --json openlet_sim/outputs/fixture/fixture_black_mark_check.json
MUJOCO_GL=egl openlet_sim/.act-venv/bin/python openlet_sim/fixture_shuttle.py --view --speed 2.4
```

查看器打开后显示两张桌子的俯视图。双击前桌工件或后桌四孔底座选中，按住 `Ctrl + Shift` 用鼠标右键拖动，可在各自桌面上摆放。
窗口右侧显示头部 RGB-D、左腕和右腕相机。头部识别成功后短暂显示原始识别帧，用色框标黑布、用双色线和亮点标黑十字及其交点。顶部透明文字显示底盘世界坐标、最近检测坐标、当前阶段和下一步动作。
灰框分别标出工件中心前后 120 mm、左右 720 mm，以及底座中心前后 80 mm、左右 720 mm 的常用区域。摆放时可用整件外轮廓与灰框比较，左上角分别提示取件和放件是否在框内。
拖动坐标只进入仿真摆放和验收。控制流程从预设观察点搜索桌面，找不到标记时沿中间通道换观察点。前桌识别两块黑布，后桌识别黑十字，两个工位的实际停靠和抓放位姿都用识别结果计算。未识别到标记时停止当轮动作。
按 `P` 直接在窗口播放当前摆放的搬运流程。灰框用于提示已验证的摆放范围。播放遇到视觉或可达性问题时会保留摆放位置，方便继续拖动。
完成后按 `P` 重播，按 `E` 返回摆放，按 `R` 恢复两件物体的默认位置。按 `V` 循环切换双桌俯视、前桌俯视、后桌俯视和全景。
摆放和播放时都可按 `+` 加速、`-` 减速、`0` 恢复 1 倍原速。小键盘的加减键也可用，顶部状态显示当前播放速度。
自由视角使用左键拖动旋转、右键拖动平移、滚轮缩放。
第一次靠桌前，先把两只张开的夹爪抬到工件外侧，靠稳后再水平伸入。
控制器从 `fixture_sensor_io.py` 获取传感输入。底盘读取定位，升降读取关节反馈，腕位姿在实机可由编码器正运动学和底盘定位组合，视觉使用经过标定的同步 RGB-D。放下后复拍检查位置、角度和高度。实机还需要绑定传感器和执行器，并校准接触力阈值与确认入座的方法。
窗口播放只使用上述反馈作判断。显式使用 `--json` 运行时会额外输出仿真评分，包含真实销尖误差和孔底接触，供离线验收。
