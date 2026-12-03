"""H7 dual-arm box transfer between two white office desks."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from box_move import BoxMove, CLOSED, HANDLE_Y, HANDLE_Z, HEIGHTS, HERE, HOME_XYZ, OPEN, SUFFIXES, build_scene, frame_at, values
from parts_pick import RATE

OFFICE_DIR = HERE / "outputs" / "office"
SCENE = OFFICE_DIR / "office_box_move.xml"
TABLE_HEIGHT = .756
TABLE_WIDTH = 1.400
TABLE_DEPTH = 1.200
TABLE_CLEARANCE = 1.900
TABLE_NEAR_EDGE = TABLE_CLEARANCE / 2
TABLE_LATERAL_OFFSET = TABLE_WIDTH / 2
ARM_RAISE = TABLE_HEIGHT - .636
HOME_POINT = HOME_XYZ + [0., 0., ARM_RAISE]
DOCK_EDGE_CLEARANCE = .280
DOCK_X = TABLE_NEAR_EDGE - DOCK_EDGE_CLEARANCE
DOCK_Y = TABLE_LATERAL_OFFSET / 2
DOCKS = np.array(((DOCK_X, DOCK_Y, 0.), (-DOCK_X, -DOCK_Y, np.pi)))
SLOT_X = (.355, .477)
CARRY_POINT = np.array((.229, 0., .869 + ARM_RAISE))
BASE_JOINTS = ("office_base_x", "office_base_y", "office_base_yaw")
TABLE_NAMES = ("pickup_desk", "delivery_desk")
WORKSTATION_COLOR = ".92 .93 .93 1"


def make_carpet(path: Path) -> None:
    """Create a repeating charcoal carpet with alternating quarter-turn tiles."""
    rng = np.random.default_rng(414)
    n = 192
    mosaic = np.empty((n * 4, n * 4), dtype=np.float64)
    x = np.arange(n)
    for row in range(4):
        for column in range(4):
            phase = rng.uniform(0, 2*np.pi)
            ribs = np.cos(x*.94 + phase + .24*np.sin(x*.27+phase))
            base = rng.uniform(35, 44)
            tile = base + 10*ribs[None, :] + rng.normal(0, 4, (n, n))
            tile += rng.normal(0, 2, (n, 1))
            tile[[0, -1], :] *= .63
            tile[:, [0, -1]] *= .63
            if (row+column) % 2:
                tile = np.rot90(tile)
            mosaic[row*n:(row+1)*n, column*n:(column+1)*n] = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(mosaic[..., None]+np.array([-1., 0., 2.]), 0, 255).astype("uint8")
    Image.fromarray(rgb).save(path)


def rotation(yaw):
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.array(((cosine, -sine), (sine, cosine)))


def slot_world(desk, slot):
    dock = DOCKS[desk]
    return np.r_[dock[:2] + rotation(dock[2]) @ [SLOT_X[slot], 0.], TABLE_HEIGHT]


def angle_delta(target, current):
    return (target-current+np.pi) % (2*np.pi)-np.pi


def add_mobile_base(scene, robot, floor):
    # The transfer uses a planar base model with forward/reverse and turning
    # phases. Z is constrained to the floor, so wheel-ground contact is omitted.
    ET.SubElement(robot, "inertial", pos="0 0 .075", mass=".25", diaginertia=".020 .020 .020")
    for name, kind, axis, kp, kv, strength in zip(
        BASE_JOINTS, ("slide", "slide", "hinge"), ("1 0 0", "0 1 0", "0 0 1"),
        (14000, 14000, 1250), (1120, 1120, 140), (2800, 2800, 380),
    ):
        ET.SubElement(robot, "joint", name=name, type=kind, axis=axis, limited="false")
        ET.SubElement(scene.find("actuator"), "position", name=name, joint=name, kp=str(kp), kv=str(kv),
                      forcelimited="true", forcerange=values((-strength, strength)))
    floor.attrib.update(contype="16", conaffinity="4")


def add_desk(world, name, x_bounds, y_bounds):
    x_0, x_1 = x_bounds
    y_0, y_1 = y_bounds
    desk = ET.SubElement(world, "body", name=name)
    center = ((x_0+x_1)/2, (y_0+y_1)/2, TABLE_HEIGHT-.013)
    size = ((x_1-x_0)/2, (y_1-y_0)/2, .013)
    ET.SubElement(desk, "geom", name=f"{name}_top", type="box", pos=values(center),
                  size=values(size), material="office_desk_white", contype="2",
                  conaffinity="5", friction="1.16 .015 .001")
    for i, x in enumerate((x_0+.055, x_1-.055)):
        for j, y in enumerate((y_0+.043, y_1-.043)):
            height = TABLE_HEIGHT-.026
            ET.SubElement(desk, "geom", name=f"{name}_leg_{i}_{j}", type="box",
                          pos=values((x, y, height/2)), size=values((.021, .020, height/2)),
                          material="office_desk_white", contype="2", conaffinity="5")
    return desk


def build_office(output: Path = SCENE) -> mujoco.MjModel:
    with TemporaryDirectory() as tmp:
        robot_fixture = Path(tmp) / "baseline.xml"
        build_scene(robot_fixture)
        model = ET.parse(robot_fixture).getroot()
    model.set("model", "H7 - Offset office desks")
    assets = model.find("asset")
    carpet = output.parent / "charcoal_carpet.png"
    make_carpet(carpet)
    ET.SubElement(assets, "texture", name="charcoal_carpet", type="2d",
                  file=str(carpet.resolve()))
    ET.SubElement(assets, "material", name="office_floor", texture="charcoal_carpet",
                  texrepeat=".55 .55", texuniform="true", shininess=".01",
                  specular=".03", reflectance="0")
    ET.SubElement(assets, "material", name="office_desk_white", rgba=WORKSTATION_COLOR,
                  shininess=".09", specular=".16")
    ET.SubElement(assets, "material", name="office_wall", rgba=".78 .80 .81 1",
                  shininess=".03", specular=".04")
    ET.SubElement(assets, "material", name="office_skirt", rgba=".59 .61 .64 1")
    ET.SubElement(assets, "material", name="office_window", rgba=".66 .75 .83 1",
                  shininess=".2", specular=".25")
    ET.SubElement(assets, "material", name="office_frame", rgba=".40 .43 .47 1")

    world = model.find("worldbody")
    for body in list(world.findall("body")):
        if body.get("name").startswith(("source_", "drop_", "bench")):
            world.remove(body)
    floor = world.find("geom[@name='floor']")
    floor.attrib.pop("rgba", None)
    floor.set("material", "office_floor")
    floor.set("size", "2.7 2.2 .1")
    floor.set("friction", "1.08 .010 .001")
    add_mobile_base(model, world.find("body[@name='base_footprint']"), floor)
    arm_support = world.find(".//body[@name='h75_base_link']")
    support_position = np.fromstring(arm_support.attrib["pos"], sep=" ")
    lift = arm_support.find("joint[@name='h75_mount_joint']")
    low, high = np.fromstring(lift.attrib["range"], sep=" ")
    if not low <= ARM_RAISE <= high:
        raise ValueError(f"Office arm height requires {ARM_RAISE:.3f} m of lift, outside [{low}, {high}].")
    # Bake the raised posture into qpos0. The lift retains its physical stroke.
    arm_support.set("pos", values(support_position + [0., 0., ARM_RAISE]))
    lift.set("ref", str(ARM_RAISE))

    for index, side in enumerate((1., -1.)):
        x_bounds = sorted((side*TABLE_NEAR_EDGE, side*(TABLE_NEAR_EDGE + TABLE_DEPTH)))
        y = DOCKS[index, 1]
        add_desk(world, TABLE_NAMES[index], x_bounds, (y-TABLE_WIDTH/2, y+TABLE_WIDTH/2))

    room = (
        ("back_wall", (-2.53, 0, 1.30), (.028, 2.2, 1.30), "office_wall"),
        ("side_wall", (-.025, 1.54, 1.30), (2.515, .028, 1.30), "office_wall"),
        ("back_skirt", (-2.495, 0, .046), (.009, 2.2, .046), "office_skirt"),
        ("side_skirt", (-.025, 1.507, .046), (2.515, .009, .046), "office_skirt"),
        ("window_frame", (-2.493, .54, 1.60), (.014, .75, .51), "office_frame"),
        ("window_glass", (-2.473, .54, 1.60), (.008, .71, .47), "office_window"),
        ("window_mullion", (-2.458, .54, 1.60), (.009, .012, .47), "office_frame"),
    )
    for name, pos, size, material in room:
        ET.SubElement(world, "geom", name=name, type="box", pos=values(pos), size=values(size),
                      material=material, contype="0", conaffinity="0")
    for light in world.findall("light"):
        light.attrib.update(diffuse=".60 .60 .60", ambient=".075 .075 .075")
    visual = model.find("visual")
    ET.SubElement(visual, "headlight", ambient=".20 .20 .20",
                  diffuse=".42 .42 .42", specular=".10 .10 .10")

    camera = world.find("camera[@name='workcell']")
    eye = np.array([3.48, -3.85, 3.25])
    basis = frame_at(eye, [0, -.02, .70])
    camera.attrib.update(pos=values(eye), xyaxes=values(np.r_[basis[:,0],basis[:,1]]), fovy="44")
    for index, suffix in enumerate(SUFFIXES):
        world.find(f"body[@name='box_{suffix}']").set("pos", values(slot_world(0, index)))

    ET.indent(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(model).write(output, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(output))


class OfficeTransfer(BoxMove):
    drive_speed = .36
    turn_speed = 1.5

    def __init__(self, model, *, payload_suffixes=SUFFIXES, grasp_geoms=None):
        super().__init__(model, pickup_supports=(TABLE_NAMES[0]+"_top",),
                         drop_supports=(TABLE_NAMES[1]+"_top",)*2, extra_supports=(),
                         home_point=HOME_POINT, payload_suffixes=payload_suffixes, grasp_geoms=grasp_geoms)
        self.lift_actuator = model.actuator("h75_mount_joint").id
        self.lift_qpos = int(model.joint("h75_mount_joint").qposadr[0])
        self.base_qpos = [int(model.joint(name).qposadr[0]) for name in BASE_JOINTS]
        self.base_actuators = [model.actuator(name).id for name in BASE_JOINTS]
        self.table_tops = [model.geom(f"{name}_top").id for name in TABLE_NAMES]
        self.desk_geoms = set(np.flatnonzero(np.isin(model.geom_bodyid, [model.body(name).id for name in TABLE_NAMES])))

    def reset(self, *, front_poses=None):
        mujoco.mj_resetData(self.model, self.data)
        initial = DOCKS[0].copy()
        self.data.qpos[self.base_qpos] = initial
        self.data.ctrl[self.base_actuators] = initial
        for index, qpos in enumerate(self.boxes_qpos):
            position = slot_world(0,index) if front_poses is None else front_poses[index]
            self.data.qpos[qpos:qpos+7] = [*position, 1., 0., 0., 0.]
            self.data.qpos[qpos+2] += .001
        self.data.ctrl[self.lift_actuator] = self.model.qpos0[self.lift_qpos]
        self.reset_manipulator()
        self.arm_command = np.r_[self.home.ravel(), OPEN, OPEN]
        self.local_point = HOME_POINT.copy()
        self.local_yaw = 0.
        self.arm_span = HANDLE_Y
        self.base_command = initial.copy()
        self.tick_count = 0

    def update_score(self):
        for contact in self.data.contact:
            a, b = contact.geom1, contact.geom2
            if ((a in self.desk_geoms and self.model.geom_contype[b] == 1)
                    or (b in self.desk_geoms and self.model.geom_contype[a] == 1)):
                self.table_contacts += 1

    def actual_base(self):
        return self.data.qpos[self.base_qpos]

    def local_coordinates(self, point):
        # 将世界点的 XY 转到底盘平面坐标。Z 仍用世界高度，供机械臂比较桌高和抓取高度。
        base = self.actual_base()
        return np.r_[rotation(-base[2]) @ (point[:2]-base[:2]), point[2]]

    def tick(self, viewer=None):
        if viewer is None:
            self.step(self.arm_command)
        else:
            if not viewer.is_running():
                raise InterruptedError("Viewer closed.")
            with viewer.lock():
                self.step(self.arm_command)
            viewer.sync()
            sleep(max(0., self.start + (self.tick_count+1)/(RATE*self.playback_speed) - monotonic()))
        self.tick_count += 1

    def arm_move(self, point, yaw, grip, count, viewer, *, half_span=HANDLE_Y):
        start_point, start_yaw = self.local_point.copy(), self.local_yaw
        start_grip = self.arm_command[-1]
        guess = self.arm_command[:14].reshape(2, 7).copy()
        for fraction in np.linspace(0, 1, count+1)[1:]:
            alpha = fraction*fraction*(3-2*fraction)
            target = start_point+(point-start_point)*alpha
            angle = start_yaw+angle_delta(yaw,start_yaw)*alpha
            span = self.arm_span+(half_span-self.arm_span)*alpha
            guess = self.ik.pair(target, angle, guess, half_span=span)
            travel = start_grip+(grip-start_grip)*alpha
            self.arm_command = np.r_[guess.ravel(), travel, travel]
            self.tick(viewer)
        self.local_point = np.asarray(point).copy()
        self.local_yaw = yaw
        self.arm_span = half_span

    def hold(self, count, viewer):
        for _ in range(count):
            self.tick(viewer)

    def move_base(self, target, frames, viewer):
        start = self.base_command.copy()
        for fraction in np.linspace(0, 1, frames+1)[1:]:
            alpha = fraction**3 * (10+fraction*(-15+6*fraction))
            self.data.ctrl[self.base_actuators] = start+(target-start)*alpha
            self.tick(viewer)
        self.base_command = target.copy()
        self.hold(5, viewer)

    def turn(self, yaw, viewer):
        target = self.base_command.copy()
        travel = angle_delta(yaw, target[2])
        target[2] += travel
        self.move_base(target, max(2, int(np.ceil(abs(travel)*1.875*RATE/self.turn_speed))), viewer)

    def drive(self, x, y, viewer):
        # 目标用世界 XY 表示。底盘沿当前车头方向前进或倒车，横向换位前先用 turn 改变航向。
        target = np.r_[x,y,self.base_command[2]]
        meters = np.linalg.norm(target[:2]-self.base_command[:2])
        local = rotation(-target[2]) @ (target[:2] - self.base_command[:2])
        assert abs(local[1]) < 1e-6, "Route segment would require sideways chassis translation."
        self.move_base(target, max(2, int(np.ceil(meters*1.875*RATE/self.drive_speed))), viewer)

    def shuttle(self, desk, viewer, *, dock=None):
        # dock 是世界坐标 (x, y, yaw)。L67 可用摆放位置选一个不同于默认点的观察停靠位。
        # 路线先进入中间通道 X=0，转向沿 Y 换位，再转回面向目的桌的方向并直行停靠。
        if dock is None:
            dock = DOCKS[desk]
        self.drive(0, self.base_command[1], viewer)
        lateral = dock[1] - self.base_command[1]
        if abs(lateral) > 1e-6:
            self.turn(np.copysign(np.pi/2, lateral), viewer)
            self.drive(0, dock[1], viewer)
        self.turn(dock[2], viewer)
        self.drive(dock[0], dock[1], viewer)
        # 命令到达不代表底盘实际到位。用物理关节反馈检查位置和朝向，再返回停靠实测值。
        actual = self.actual_base()
        if np.linalg.norm(actual[:2]-dock[:2]) > .010 or abs(angle_delta(dock[2],actual[2])) > .025:
            raise RuntimeError(f"Base failed to dock at desk {desk+1}: {actual.round(4)}")
        return actual.copy()

    def contact_ids(self, geom_ids):
        others = set()
        for c in self.data.contact:
            if c.geom1 in geom_ids:
                others.add(c.geom2)
            if c.geom2 in geom_ids:
                others.add(c.geom1)
        return others

    def check_carried(self, box):
        if not all(self.contact_ids({handle}) & fingers
                   for handle, fingers in zip(self.handles[box], self.finger_geoms)):
            raise RuntimeError(f"Box {box+1} is not held by both grippers.")
        if self.data.xpos[self.box_bodies[box],2] < TABLE_HEIGHT+.048:
            raise RuntimeError(f"Box {box+1} did not clear the source desk.")

    def pick_box(self, box, viewer):
        body = self.box_bodies[box]
        source = self.local_coordinates(self.data.xpos[body])
        orientation = self.data.xmat[body].reshape(3,3)
        yaw = angle_delta(np.arctan2(orientation[1,0],orientation[0,0]),self.actual_base()[2])
        grasp = source+[0,0,HEIGHTS[box]+HANDLE_Z]
        hover = grasp+[0,0,.050]
        self.arm_move(hover, yaw, OPEN, 11, viewer)
        self.arm_move(grasp, yaw, OPEN, 9, viewer)
        self.arm_move(grasp, yaw, CLOSED, 8, viewer)
        self.arm_move(hover, yaw, CLOSED, 10, viewer)
        self.arm_move(CARRY_POINT, 0., CLOSED, 13, viewer)
        self.check_carried(box)

    def place_box(self, box, desk, slot, viewer):
        goal = slot_world(desk,slot)
        drop = self.local_coordinates(goal)+[0,0,HEIGHTS[box]+HANDLE_Z+.003]
        hover = drop+[0,0,.047]
        self.arm_move(hover, 0., CLOSED, 12, viewer)
        self.arm_move(drop, 0., CLOSED, 12, viewer)
        self.arm_move(drop, 0., OPEN, 8, viewer)
        self.arm_move(hover, 0., OPEN, 11, viewer)
        self.arm_move(HOME_POINT, 0., OPEN, 11, viewer)
        self.hold(8, viewer)
        xyz = self.data.xpos[self.box_bodies[box]]
        if (self.contact_ids(self.box_geoms[box]) != {self.table_tops[desk]}
                or np.linalg.norm(xyz-goal) > .026):
            raise RuntimeError(f"Box {box+1} did not settle on desk {desk+1}: {xyz.round(4)}")
        return xyz.round(4).tolist()


def run(env: OfficeTransfer, viewer=None, speed=1.):
    if viewer is None:
        env.reset()
    else:
        with viewer.lock():
            env.reset()
        viewer.sync()
    env.playback_speed = speed
    env.start = monotonic()
    transfers = []
    # Near crate first, far destination first. Reverse that order after both
    # crates arrive. An empty return separates the two loaded trips each way.
    current = 0
    for box, source, destination, slot in ((0,0,1,1),(1,0,1,0),(1,1,0,1),(0,1,0,0)):
        if current != source:
            env.shuttle(source, viewer)
        env.pick_box(box, viewer)
        base = env.shuttle(destination, viewer)
        env.check_carried(box)
        position = env.place_box(box,destination,slot,viewer)
        transfers.append({"box":box+1,"from":source+1,"to":destination+1,
                          "dock":base.round(4).tolist(),"xyz":position})
        print(json.dumps(transfers[-1]),flush=True)
        current = destination
    return {"sim_seconds": env.tick_count/RATE, "success":len(transfers)==4,
            "round_trips": len(transfers)//2, "transfers":transfers, "table_contacts":env.table_contacts}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--speed", type=float, default=1.6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    model = build_office() if args.rebuild or not SCENE.exists() else mujoco.MjModel.from_xml_path(str(SCENE))
    env = OfficeTransfer(model)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    if not args.view:
        result = run(env)
        print(json.dumps(result), flush=True)
        if args.json:
            args.json.write_text(json.dumps(result,indent=2)+"\n")
        return

    from mujoco import viewer
    from threading import Event

    replay = Event()
    replay.set()
    env.reset()
    with viewer.launch_passive(model, env.data, show_left_ui=False, show_right_ui=False,
                               key_callback=lambda key: replay.set() if key == ord("R") else None) as handle:
        with handle.lock():
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            handle.cam.fixedcamid = model.camera("workcell").id
            handle.opt.geomgroup[3] = 0
        handle.sync()
        print("OFFICE_VIEWER_READY", flush=True)
        while handle.is_running():
            if replay.wait(.1):
                replay.clear()
                sleep(1.2)
                try:
                    print(json.dumps(run(env, handle, args.speed)), flush=True)
                except InterruptedError:
                    break
            else:
                handle.sync()


if __name__ == "__main__":
    main()
