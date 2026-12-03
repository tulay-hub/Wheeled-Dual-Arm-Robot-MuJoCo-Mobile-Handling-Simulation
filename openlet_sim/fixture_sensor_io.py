"""L67 控制器的传感器接口和 MuJoCo 适配。"""

from dataclasses import dataclass
from typing import Protocol
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


BASE_STATE = ("fixture_sense_x", "fixture_sense_y", "fixture_sense_yaw")
LIFT_STATE = "fixture_sense_lift"
TIP_NAMES = tuple(f"{side}_gripper_{finger}" for side in ("L", "R") for finger in ("left", "right"))


@dataclass(frozen=True)
class RGBDFrame:
    color: np.ndarray
    depth: np.ndarray  # 与彩色图对齐的轴向深度，单位米。
    focal: tuple[float, float]
    principal: tuple[float, float]
    position: np.ndarray
    rotation: np.ndarray  # 相机坐标到地图坐标，约定相机向本地 -Z 看，Y 向上。

    def point_cloud(self):
        height, width = self.depth.shape
        fx, fy = self.focal
        cx, cy = self.principal
        u, v = np.meshgrid((np.arange(width)-cx)/fx, (cy-np.arange(height))/fy)
        camera_xyz = np.stack((u*self.depth, v*self.depth, -self.depth),axis=-1)
        return camera_xyz @ self.rotation.T + self.position

    def project(self, point):
        relative = (point-self.position) @ self.rotation
        return np.asarray(self.principal)+np.asarray(self.focal)*relative[:2]*[1.,-1.]/(-relative[2])


class FixtureSensorInputs(Protocol):
    """实机端提供同一地图坐标系下的同步图像、校准位姿、定位与接触反馈。"""

    def base_pose(self) -> np.ndarray: ...  # x、y、yaw，单位米和弧度。
    def lift_height(self) -> float: ...
    def left_wrist(self) -> tuple[np.ndarray, np.ndarray]: ...  # 地图中的位置和旋转矩阵。
    def fingertip_forces(self) -> np.ndarray: ...  # 2 × 2，左臂/右臂，每臂两指，单位 N。
    def head_rgbd(self) -> RGBDFrame: ...


def add_fixture_sensors(scene, robot):
    sensor = scene.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(scene,"sensor")
    for name, joint in zip(BASE_STATE, ("office_base_x","office_base_y","office_base_yaw")):
        ET.SubElement(sensor,"jointpos",name=name,joint=joint)
    ET.SubElement(sensor,"jointpos",name=LIFT_STATE,joint="h75_mount_joint")
    for label,kind,obj in (("head","camera","head"),("wrist","xbody","L8_Link")):
        ET.SubElement(sensor,"framepos",name=f"fixture_sense_{label}_pos",objtype=kind,objname=obj)
        ET.SubElement(sensor,"framequat",name=f"fixture_sense_{label}_quat",objtype=kind,objname=obj)

    for finger in TIP_NAMES:
        # 传感区域跟随手指。MuJoCo 只对与该指尖刚体接触的法向力求和。
        geom = robot.geom(f"{finger}_collision_0")
        mesh = int(geom.dataid[0])
        start = robot.mesh_vertadr[mesh]
        vertices = robot.mesh_vert[start:start+robot.mesh_vertnum[mesh]]
        basis = np.empty(9)
        mujoco.mju_quat2Mat(basis,geom.quat)
        points = vertices @ basis.reshape(3,3).T + geom.pos
        lo, hi = points.min(axis=0), points.max(axis=0)
        site = f"fixture_touch_{finger}"
        body = scene.find(f".//body[@name='{finger}']")
        ET.SubElement(body,"site",name=site,type="box",rgba="0 0 0 0",group="5",
                      pos=" ".join(map(str,(lo+hi)/2)),size=" ".join(map(str,(hi-lo)/2+.004)))
        ET.SubElement(sensor,"touch",name=site,site=site)


class MujocoFixtureSensors:
    def __init__(self, model, data, renderer=None):
        self.model = model
        self.data = data
        self.renderer = renderer

    def _read(self, name):
        return self.data.sensor(name).data.copy()

    def _frame(self, name):
        position = self._read(f"fixture_sense_{name}_pos")
        basis = np.empty(9)
        mujoco.mju_quat2Mat(basis,self._read(f"fixture_sense_{name}_quat"))
        return position,basis.reshape(3,3)

    def base_pose(self):
        return np.array([self._read(name)[0] for name in BASE_STATE])

    def lift_height(self):
        return float(self._read(LIFT_STATE)[0])

    def left_wrist(self):
        return self._frame("wrist")

    def fingertip_forces(self):
        return np.array([self._read(f"fixture_touch_{name}")[0] for name in TIP_NAMES]).reshape(2,2)

    def head_rgbd(self):
        r = self.renderer
        r.update_scene(self.data,camera="head")
        color = r.render().copy()
        r.enable_depth_rendering()
        try:
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        height,width = depth.shape
        focal = (height/2)/np.tan(np.deg2rad(self.model.camera("head").fovy[0])/2)
        position,basis = self._frame("head")
        return RGBDFrame(color,depth,(focal,focal),((width-1)/2,(height-1)/2),position,basis)
