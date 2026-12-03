"""Two-box bimanual transport with physical X5 contacts and layout randomization."""

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from build_scene import HERE, urdf_to_mjcf, URDF
from parts_pick import APPROACH_SEED, RATE

SCENE = HERE / "outputs" / "box_move.xml"
OFFICIAL_SCENE = HERE / "official_scene2" / "task2.xml"
SUFFIXES = ("low", "high")
ARM_NAMES = tuple(f"{side}{i}_Joint" for side in "LR" for i in range(1, 8))
FINGER_NAMES = tuple(f"{side}_gripper_{finger}_joint" for side in "LR" for finger in ("left", "right"))
CAMERAS = ("head", "wrist_left", "wrist_right")
ACTION_NAMES = (*ARM_NAMES, "left_gripper_travel", "right_gripper_travel")
OPEN, CLOSED = .027, .001
BOX_X, BOX_Y, HANDLE_Y, HANDLE_Z = .040, .080, .182, .038
HEIGHTS = (.090, .090)
SOURCE_X = (.378, .501)
SOURCE_Y = (0., 0.)
SOURCE_Z = (.630, .755)
TARGET_X = (.266, .152)
TARGET_Y = (0., 0.)
TARGET_Z = .610
PHASE_STEPS = (11, 9, 7, 10, 13, 10, 7, 10)
STEPS = sum(PHASE_STEPS) * 2 + 10
TRAIN_RANGE = dict(source_x=.025, source_y=.035, source_z=.023, yaw=11, goal_x=.016, goal_y=.023)
STRESS_RANGE = dict(source_x=.039, source_y=.052, source_z=.032, yaw=17, goal_x=.023, goal_y=.035)
HOME_XYZ = np.array([.145, 0., .775])
HOME_SEED = np.array([.99081, -.76489, -2.21544, 1.80021, 2.23710, .00707, -.7999])


def values(seq):
    return " ".join(f"{float(v):.8g}" for v in seq)


def frame_at(eye, target):
    view = np.asarray(target) - eye
    view /= np.linalg.norm(view)
    right = np.cross(view, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    return np.column_stack((right, up, -view))


def build_scene(path: Path = SCENE):
    scene = urdf_to_mjcf(URDF)
    scene.set("model", "h7_bimanual_box_move")
    scene.find("compiler").set("fusestatic", "false")
    ET.SubElement(scene, "option", timestep="0.002", integrator="implicitfast", cone="elliptic",
                  iterations="80", gravity="0 0 -9.81")
    ET.SubElement(ET.SubElement(scene, "visual"), "global", offwidth="800", offheight="640")
    default = ET.SubElement(scene, "default")
    ET.SubElement(default, "geom", solref="0.010 1", solimp="0.94 0.995 0.001")
    world = scene.find("worldbody")
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    for geom in world.iter("geom"):
        if "_collision_" in geom.get("name", ""):
            geom.attrib.update(contype="1", conaffinity="6", group="3", friction="1.35 0.017 0.001", condim="4")
    ET.SubElement(world, "light", name="key", pos="0.4 -0.2 2.8", dir="-.12 .1 -1",
                  directional="true", diffuse=".86 .86 .86")
    ET.SubElement(world, "light", name="fill", pos="1.4 1.4 2.0", dir="-1 -1 -1",
                  directional="true", diffuse=".30 .33 .37", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .1",
                  rgba=".23 .27 .30 1", contype="2", conaffinity="5")
    eye = np.array([1.77, -1.66, 1.69])
    basis = frame_at(eye, [.32, -.12, .78])
    ET.SubElement(world, "camera", name="workcell", pos=values(eye),
                  xyaxes=values(np.r_[basis[:, 0], basis[:, 1]]), fovy="43")

    upstream = ET.parse(OFFICIAL_SCENE).getroot()
    original_world = upstream.find("worldbody")
    original_materials = {m.get("name"): m for m in upstream.find("asset").findall("material")}
    for name in ("table_top_mat", "table_leg_mat", "conveyor_belt_mat", "conveyor_edge_mat",
                 "box_1_mat", "box_2_mat"):
        scene.find("asset").append(deepcopy(original_materials[name]))

    bench = ET.SubElement(world, "body", name="bench", pos=".44 -.12 0")
    official_worktable = original_world.find("body[@name='work_table']")
    table_scale = np.array([.28/.48, .30/.58, .598/.60])
    for index, source_geom in enumerate(official_worktable.findall("geom")):
        pos = (np.fromstring(source_geom.get("pos"), sep=" ") - [0, .10, 0])*table_scale
        size = np.fromstring(source_geom.get("size"), sep=" ")*table_scale
        ET.SubElement(bench, "geom", name="bench_top" if index == 0 else source_geom.get("name"),
                      type="box", pos=values(pos), size=values(size), material=source_geom.get("material"),
                      contype="2" if index == 0 else "0", conaffinity="5" if index == 0 else "0")
    for index, suffix in enumerate(SUFFIXES):
        pedestal = ET.SubElement(world, "body", name=f"source_{suffix}")
        ET.SubElement(pedestal, "geom", name=f"source_top_{suffix}", type="box",
                      pos="0 0 -.019", size=".054 .094 .019", rgba=".61 .57 .46 1",
                      contype="2", conaffinity="5", friction="1.2 .01 .001")
        ET.SubElement(pedestal, "geom", name=f"source_post_{suffix}", type="box", pos="0 0 -.05",
                      size=".057 .075 .04", rgba=".51 .49 .43 1", contype="0", conaffinity="0")
    official_conveyor = original_world.find("body[@name='destination_conveyor']")
    belt = official_conveyor.find("geom[@name='destination_conveyor_belt']")
    rail = official_conveyor.find("geom[@name='destination_conveyor_edge_left']")
    belt_scale = np.array([.056/.90, .096/.44, .018/.01])
    for suffix in SUFFIXES:
        target = ET.SubElement(world, "body", name=f"drop_{suffix}")
        ET.SubElement(target, "geom", name=f"drop_top_{suffix}", type="box", pos="0 0 -.018",
                      size=values(np.fromstring(belt.get("size"), sep=" ")*belt_scale),
                      material=belt.get("material"), contype="2", conaffinity="5",
                      friction="1.15 .015 .001")
        for sign in (-1, 1):
            ET.SubElement(target, "geom", type="box", pos=values((0, sign*.100, -.004)),
                          size=values(np.fromstring(rail.get("size"), sep=" ")*[belt_scale[0],belt_scale[1],.55]),
                          material=rail.get("material"), contype="0", conaffinity="0")
        ET.SubElement(target, "geom", type="box", pos="0 0 -.064", size=".044 .070 .045",
                      material="table_leg_mat", contype="0", conaffinity="0")
    colors = (".20 .48 .78 1", ".23 .68 .42 1")
    for index, suffix in enumerate(SUFFIXES):
        height = HEIGHTS[index]
        box = ET.SubElement(world, "body", name=f"box_{suffix}")
        ET.SubElement(box, "joint", type="free", name=f"box_{suffix}_free", damping=".007")
        upstream_box = original_world.find(f"body[@name='box_{index+1}']")
        size_scale = np.array([BOX_X/.32, BOX_Y/.22, height/.12])
        for geom, label, mass in zip(upstream_box.findall("geom"), ("base","front","rear","left","right"),
                                     (.17,.033,.033,.044,.044)):
            pos = np.fromstring(geom.get("pos"), sep=" ")*size_scale
            size = np.fromstring(geom.get("size"), sep=" ")*size_scale
            ET.SubElement(box, "geom", name=f"{suffix}_{label}", type="box", pos=values(pos),
                          size=values(size), mass=str(mass), material=geom.get("material"),
                          contype="4", conaffinity="7", friction="1.18 .016 .002", condim="4")
        for sign, side in ((1, "L"), (-1, "R")):
            ET.SubElement(box, "geom", name=f"{suffix}_handle_{side}", type="box",
                          pos=values((0, sign*HANDLE_Y, height+HANDLE_Z)), size=".035 .014 .014",
                          mass=".035", rgba=colors[index], contype="4", conaffinity="7",
                          friction="1.78 .03 .005", condim="4")
            for x in (-.046, .046):
                ET.SubElement(box, "geom", type="box", pos=values((x, sign*(BOX_Y+HANDLE_Y)/2, height+.017)),
                              size=values((.009, (HANDLE_Y-BOX_Y)/2, .020)), mass=".014",
                              rgba=colors[index], contype="4", conaffinity="7", friction="1.1 .01 .001")
    bodies = {body.get("name"): body for body in world.iter("body")}
    for camera, optical in (("head", "d435_head_optical"), ("wrist_left", "d435_left_wrist_optical"),
                            ("wrist_right", "d435_right_wrist_optical")):
        ET.SubElement(bodies[optical], "camera", name=camera, xyaxes="1 0 0 0 -1 0",
                      fovy="68" if camera == "head" else "61")
    for side in "LR":
        ET.SubElement(bodies[f"{side}8_Link"], "site", name=f"{side}_tcp", pos="0 0 -0.146", size=".002",
                      rgba=".9 .2 .2 0")
    joints = {joint.get("name"): joint for joint in world.iter("joint")}
    actuators = ET.SubElement(scene, "actuator")
    for name in (*ARM_NAMES, "h75_mount_joint", *FINGER_NAMES):
        joint = joints[name]
        finger = name in FINGER_NAMES
        lift = name == "h75_mount_joint"
        kp, kv, force = (2600, 22, 35) if finger else (20000, 900, 2500) if lift else (390, 31, 120)
        joint.set("armature", ".002" if finger or lift else ".04")
        ET.SubElement(actuators, "position", name=name, joint=name, ctrlrange=joint.attrib["range"],
                      forcerange=values((-force, force)), kp=str(kp), kv=str(kv))
    ET.indent(scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(scene).write(path, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(path))


class IK:
    """Bounded Cartesian pose solver for both arms, with independent seeds."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_ids = np.array([[model.joint(f"{side}{i}_Joint").id for i in range(1, 8)] for side in "LR"])
        self.qpos = model.jnt_qposadr[self.joint_ids]
        self.dofs = model.jnt_dofadr[self.joint_ids]
        self.limits = model.jnt_range[self.joint_ids]
        self.tcp = [model.site(f"{side}_tcp").id for side in "LR"]
        self.jp = np.empty((3, model.nv))
        self.jr = np.empty_like(self.jp)

    def solve(self, side, point, yaw, initial, *, roll=0.):
        low, high = self.limits[side].T
        q = np.asarray(initial).copy()
        c_yaw, s_yaw = np.cos(yaw/2), np.sin(yaw/2)
        c_roll, s_roll = np.cos(roll/2), np.sin(roll/2)
        wanted = np.array([c_yaw*c_roll, c_yaw*s_roll, s_yaw*s_roll, s_yaw*c_roll])
        current, inverse, diff, angle = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
        site = self.tcp[side]
        for _ in range(180):
            self.data.qpos[self.qpos[side]] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            dx = point - self.data.site_xpos[site]
            mujoco.mju_mat2Quat(current, self.data.site_xmat[site])
            mujoco.mju_negQuat(inverse, current)
            mujoco.mju_mulQuat(diff, wanted, inverse)
            mujoco.mju_quat2Vel(angle, diff, 1.)
            if np.linalg.norm(dx) < .0008 and np.linalg.norm(angle) < .004:
                return q
            mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, site)
            jac = np.vstack((self.jp[:, self.dofs[side]], .24 * self.jr[:, self.dofs[side]]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5*np.eye(6), np.r_[dx, .24*angle])
            q = np.clip(q + np.clip(dq, -.16, .16), low + 1e-4, high - 1e-4)
        if np.linalg.norm(dx) <= .0025 and np.linalg.norm(angle) < .015:
            return q
        raise RuntimeError(f"IK {'LR'[side]} point={point.round(4).tolist()} yaw={yaw:.3f} err={np.linalg.norm(dx):.4f}")

    def pair(self, center, yaw, initial, *, half_span=HANDLE_Y):
        delta = half_span * np.array([-np.sin(yaw), np.cos(yaw), 0])
        nominal = np.array([-HOME_SEED, HOME_SEED])
        result = []
        for side, point in enumerate((center + delta, center - delta)):
            failure = None
            for guess in (initial[side], nominal[side]):
                try:
                    result.append(self.solve(side, point, yaw, guess))
                    break
                except RuntimeError as error:
                    failure = error
            else:
                raise failure
        return np.asarray(result)


class BoxMove:
    def __init__(self, model, *, pickup_supports=None, drop_supports=None,
                 extra_supports=("bench_top",), home_point=HOME_XYZ,
                 payload_suffixes=SUFFIXES, grasp_geoms=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ik = IK(model)
        self.arm_actuators = [model.actuator(name).id for name in ARM_NAMES]
        self.finger_actuators = np.array([model.actuator(name).id for name in FINGER_NAMES]).reshape(2, 2)
        self.finger_qpos = np.array([int(model.joint(name).qposadr[0]) for name in FINGER_NAMES]).reshape(2, 2)
        self.finger_geoms = [{model.geom(f"{side}_gripper_{finger}_collision_0").id for finger in ("left", "right")}
                             for side in "LR"]
        self.box_bodies = [model.body(f"box_{suffix}").id for suffix in payload_suffixes]
        self.boxes_qpos = [int(model.joint(f"box_{suffix}_free").qposadr[0]) for suffix in payload_suffixes]
        if grasp_geoms is None:
            grasp_geoms = tuple(tuple(f"{suffix}_handle_{side}" for side in "LR") for suffix in payload_suffixes)
        self.handles = [[model.geom(name).id for name in group] for group in grasp_geoms]
        pickup_supports = pickup_supports or tuple(f"source_top_{suffix}" for suffix in SUFFIXES)
        drop_supports = drop_supports or tuple(f"drop_top_{suffix}" for suffix in SUFFIXES)
        self.target_geoms = [model.geom(name).id for name in drop_supports]
        self.source_geoms = [model.geom(name).id for name in pickup_supports]
        self.forbidden = {*self.target_geoms, *self.source_geoms, *(model.geom(name).id for name in extra_supports)}
        self.home = self.ik.pair(home_point, 0., np.array([-HOME_SEED, HOME_SEED]))
        self.substeps = round(1 / (RATE * model.opt.timestep))
        self.box_geoms = [set(np.flatnonzero(model.geom_bodyid == body)) for body in self.box_bodies]
        head_body = self.model.cam_bodyid[self.model.camera("head").id]
        mujoco.mj_forward(model, self.data)
        camera_basis = frame_at(self.data.xpos[head_body], [.33, 0., .72])
        local = self.data.xmat[head_body].reshape(3, 3).T @ camera_basis
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, local.ravel())
        self.model.camera("head").quat[:] = quaternion

    def reset(self, seed, *, stress=False):
        rng = np.random.default_rng(seed)
        bounds = STRESS_RANGE if stress else TRAIN_RANGE
        mujoco.mj_resetData(self.model, self.data)
        sx, sy = bounds["source_x"], bounds["source_y"]
        # Two independent pick locations, with both crates starting non-overlapping.
        while True:
            self.sources = np.column_stack((
                np.array(SOURCE_X)+rng.uniform(-sx, sx, 2), np.array(SOURCE_Y)+rng.uniform(-sy, sy, 2),
                np.array(SOURCE_Z)+rng.uniform(-bounds["source_z"], bounds["source_z"], 2),
            ))
            if self.sources[1, 0]-self.sources[0, 0] >= .113 and self.sources[0, 0] >= .345 and self.sources[1, 0] <= .528:
                break
        self.yaw = np.deg2rad(rng.uniform(-bounds["yaw"], bounds["yaw"], 2))
        goal_x = rng.uniform(-bounds["goal_x"], bounds["goal_x"])
        goal_y = np.asarray(TARGET_Y) + rng.uniform(-bounds["goal_y"], bounds["goal_y"])
        self.destinations = np.column_stack((np.array(TARGET_X)+goal_x, goal_y,
                                             np.repeat(TARGET_Z, 2)))
        for suffix, goal in zip(SUFFIXES, self.destinations):
            self.model.body(f"drop_{suffix}").pos[:] = goal
        light = rng.uniform(.70, .98)
        self.model.light("key").diffuse[:] = [light, light, light]
        for suffix, qpos, source, yaw in zip(SUFFIXES, self.boxes_qpos, self.sources, self.yaw):
            self.model.body("source_"+suffix).pos[:] = source
            self.data.qpos[qpos:qpos+7] = [source[0], source[1], source[2]+.001,
                                          np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        for suffix, source in zip(SUFFIXES, self.sources):
            post = self.model.geom(f"source_post_{suffix}").id
            height = source[2]-.598-.025
            self.model.geom_size[post, 2] = max(height/2, .008)
            self.model.geom_pos[post, 2] = -max(height/2, .008)-.025
        self.reset_manipulator()

    def reset_manipulator(self):
        self.data.qpos[self.ik.qpos] = self.home
        self.data.ctrl[self.arm_actuators] = self.home.ravel()
        self.data.qpos[self.finger_qpos] = OPEN
        self.data.ctrl[self.finger_actuators] = OPEN
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=260)
        self.lifted = np.zeros(2, bool)
        self.transferred = np.zeros(2, bool)
        self.support = [deque(maxlen=5) for _ in SUFFIXES]
        self.table_contacts = 0

    def state(self):
        return np.r_[self.data.qpos[self.ik.qpos].ravel(), self.data.qpos[self.finger_qpos].mean(axis=1)]

    def observe(self, renderer):
        frames = []
        for name in CAMERAS:
            renderer.update_scene(self.data, camera=name)
            frames.append(renderer.render().copy())
        return np.stack(frames), self.state()

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected 14 arm targets and two gripper openings.")
        ctrl_range = self.model.actuator_ctrlrange[self.arm_actuators]
        self.data.ctrl[self.arm_actuators] = np.clip(action[:14], ctrl_range[:, 0], ctrl_range[:, 1])
        self.data.ctrl[self.finger_actuators] = np.clip(action[14:, None], 0, .044)
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.update_score()

    def update_score(self):
        contacts = {}
        for contact in self.data.contact:
            a, b = contact.geom1, contact.geom2
            contacts.setdefault(a, set()).add(b)
            contacts.setdefault(b, set()).add(a)
            if (a in self.forbidden and self.model.geom_contype[b] == 1
                    or b in self.forbidden and self.model.geom_contype[a] == 1):
                self.table_contacts += 1
        for i, body in enumerate(self.box_bodies):
            xyz = self.data.xpos[body]
            both = all(contacts.get(handle, set()) & fingers for handle, fingers in zip(self.handles[i], self.finger_geoms))
            self.lifted[i] |= both and xyz[2] > self.sources[i, 2] + .027
            goal = self.destinations[i]
            inside = np.all(np.abs(xyz[:2]-goal[:2]) < [.044, .035])
            self.transferred[i] |= self.lifted[i] and both and inside and xyz[2] > goal[2]+.035
            support = set.union(set(), *(contacts.get(g, set()) for g in self.box_geoms[i]))
            rotation = self.data.xmat[body].reshape(3, 3)
            level = rotation[2, 2] > .981
            if self.transferred[i] and inside and level and support == {self.target_geoms[i]}:
                self.support[i].append(xyz.copy())
            else:
                self.support[i].clear()

    def result(self):
        placed = sum(len(h) == 5 and np.max(np.linalg.norm(np.asarray(h)-h[-1], axis=1)) < .0025
                     for h in self.support)
        lifted, moved = int(self.lifted.sum()), int(self.transferred.sum())
        success = bool(placed == 2)
        return dict(picked=lifted, moved=moved, placed=int(placed), success=success,
                    score=10*lifted+20*moved+15*int(placed)+10*success,
                    table_contacts=self.table_contacts,
                    xyz=[self.data.xpos[body].round(4).tolist() for body in self.box_bodies])

    def plan(self, observed_layout=None, *, order=(1, 0), landing_clearance=.050, lateral_early=True):
        if observed_layout is None:
            if np.any(np.linalg.norm(self.data.xpos[self.box_bodies]-self.sources, axis=1) > .008):
                raise RuntimeError("A box is not seated on its source shelf.")
            sources, yaw_angles, destinations = self.sources, self.yaw, self.destinations
        else:
            sources, yaw_angles, destinations = observed_layout
        guess = self.home
        command = np.r_[guess.ravel(), [OPEN, OPEN]]
        actions = []
        last_point, last_yaw = HOME_XYZ, 0.
        for i in order:
            source, goal, yaw, height = sources[i], destinations[i], yaw_angles[i], HEIGHTS[i]
            grasp = source + [0, 0, height+HANDLE_Z]
            destination = goal + [0, 0, height+HANDLE_Z+.003]
            clear = max(grasp[2], destination[2])+(.049 if i == 1 else .048)
            drop_clear = destination[2]+landing_clearance
            points = [
                (np.r_[grasp[:2], clear], yaw), (grasp, yaw), (grasp, yaw),
                (np.r_[grasp[:2], clear], yaw), (np.r_[destination[:2], drop_clear], 0.),
                (destination, 0.), (destination, 0.), (np.r_[destination[:2], drop_clear], 0.),
            ]
            for progress, ((point, angle), length) in enumerate(zip(points, PHASE_STEPS)):
                grip = CLOSED if 2 <= progress <= 5 else OPEN
                start_grip = command[-2:].copy()
                for frame in range(1, length+1):
                    f = frame/length
                    alpha = f*f*(3-2*f)
                    if progress not in (2, 6):
                        center = last_point+(point-last_point)*alpha
                        if progress == 4:
                            lateral = min(1., f*1.5) if lateral_early else max(0., (f-.20)/.80)
                            lateral = lateral*lateral*(3-2*lateral)
                            center[1] = last_point[1]+(point[1]-last_point[1])*lateral
                            if i == 1:
                                fall = max(0., (f-.52)/.48)
                                fall = fall*fall*(3-2*fall)
                                center[2] = last_point[2]+(point[2]-last_point[2])*fall
                        heading = last_yaw+(angle-last_yaw)*alpha
                        try:
                            guess = self.ik.pair(center, heading, guess)
                        except RuntimeError as error:
                            raise RuntimeError(f"crate {i}, phase {progress}: {error}") from error
                    command = np.r_[guess.ravel(), start_grip+(grip-start_grip)*alpha]
                    actions.append(command)
                last_point, last_yaw = point, angle
        actions.extend([command]*10)
        return np.asarray(actions, dtype=np.float32)


def make_env():
    model = mujoco.MjModel.from_xml_path(str(SCENE)) if SCENE.exists() else build_scene()
    return BoxMove(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    args = parser.parse_args()
    env = BoxMove(build_scene()) if args.build else make_env()
    for seed in args.seeds:
        env.reset(seed, stress=args.stress)
        try:
            for action in env.plan():
                env.step(action)
        except RuntimeError as error:
            print(json.dumps(dict(seed=seed, error=str(error))), flush=True)
        else:
            print(json.dumps(dict(seed=seed, **env.result())), flush=True)


if __name__ == "__main__":
    main()
