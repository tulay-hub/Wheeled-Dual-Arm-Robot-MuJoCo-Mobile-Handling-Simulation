# 模型来源与发布范围

## 随公开源码提供

- 整机 URDF、项目使用的 H7 底盘几何和相机安装几何、L67 工装及工位生成代码。
- RoboDojo ARX X5 夹爪网格及原始 Apache-2.0 许可，见 [X5 来源](../整机urdf/meshes/robodojo_x5/SOURCE.md) 和 [X5 许可](../整机urdf/meshes/robodojo_x5/LICENSE)。RealSense 外观目录附原始许可文件。 [RealSense 许可](../整机urdf/meshes/realsense/LICENSE)
- 一段项目 MuJoCo 原速演示，见 [演示视频](../demo/fixture_random_positions_1x.mp4)。

## 从上游获取

| 材料 | 来源及固定版本 |
|---|---|
| H75 Pro 双臂网格 | 灵心创客 LBot 仓库 `4b5bf6ee4734766cb9d729b02b08383597786a17` 中 `lk_h75_pro_dual_arm_description/meshes/`。 [LBot 原厂仓库](https://gitee.com/meng_fan_ji/lbot_arm_api) |
| OpenLET Task 2 XML、随机化配置和房间纹理 | 乐聚仓库 `62de744c3de933ad269833a3d39545481e316ecf`，路径和版本见项目记录。 [OpenLET 场景来源](../openlet_sim/official_scene2/SOURCE.md) |

[`scripts/assets.json`](../scripts/assets.json) 固定这些运行依赖的下载地址、路径和 SHA-256。脚本从原始上游下载，也可以从已持有的对应工作区复制。原厂 SDK、私有 H7 导航工作区、设备手册、机器专用配置、历史演示数据集和训练权重不进入公开仓库。历史脚本和方法保留在仿真目录。

公开交付保留第三方文件的原有条款。仓库可公开查看，项目自有部分的后续授权条款另行确定。本地 ZIP 只额外补齐了用户已有的仿真运行依赖，便于脱离上游下载运行。
