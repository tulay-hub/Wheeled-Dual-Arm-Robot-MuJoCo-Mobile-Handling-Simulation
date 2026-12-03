"""Replace only the Kuavo robot in the OpenLET Task 2 workcell with H7."""

import argparse
from pathlib import Path
from time import sleep
from xml.etree import ElementTree as ET

import mujoco

from build_scene import ACTUATED, FINGER_JOINTS, HERE, URDF, urdf_to_mjcf

OFFICIAL_DIR = HERE / "official_scene2"
SCENE = HERE / "outputs" / "box_move_official_h7.xml"


def build(output: Path = SCENE) -> mujoco.MjModel:
    scene = ET.parse(OFFICIAL_DIR / "task2.xml").getroot()
    scene.remove(scene.find("include"))
    scene.set("model", "OpenLET Task 2 - H7")

    h7 = urdf_to_mjcf(URDF, lock_chassis=False)
    compiler = h7.find("compiler")
    compiler.set("angle", "radian")
    compiler.set("fusestatic", "false")
    scene.insert(0, compiler)

    assets = scene.find("asset")
    for texture in assets.findall("texture[@file]"):
        filename = Path(texture.attrib["file"]).name
        texture.set("file", str((OFFICIAL_DIR / "textures" / filename).resolve(strict=True)))
    assets.extend(h7.find("asset"))

    robot = h7.find("worldbody")
    robot_bodies = {body.attrib["name"]: body for body in robot.iter("body")}
    for body in robot_bodies.values():
        body.set("gravcomp", "1")
    for geom in robot.iter("geom"):
        if "_collision_" in geom.get("name", ""):
            # Match the robot bit already accepted by official task geometry.
            geom.attrib.update(contype="8", conaffinity="1", group="3")
    for name, optical in (
        ("head", "d435_head_optical"),
        ("wrist_left", "d435_left_wrist_optical"),
        ("wrist_right", "d435_right_wrist_optical"),
    ):
        ET.SubElement(robot_bodies[optical], "camera", name=name, xyaxes="1 0 0 0 -1 0", fovy="58")
    for side in ("L", "R"):
        ET.SubElement(robot_bodies[f"{side}8_Link"], "site", name=f"{side}_tcp",
                      pos="0 0 -.146", size=".002", rgba=".9 .2 .2 0")
    scene.find("worldbody").extend(robot)

    joints = {joint.attrib["name"]: joint for joint in robot.iter("joint")}
    actuators = ET.SubElement(scene, "actuator")
    for name in ACTUATED:
        finger = name in FINGER_JOINTS
        lift = name == "h75_mount_joint"
        kp, kv, effort = (2600, 22, 35) if finger else (20000, 900, 2500) if lift else (390, 31, 120)
        joint = joints[name]
        joint.set("armature", ".002" if lift or finger else ".04")
        ET.SubElement(actuators, "position", name=name, joint=name, ctrllimited="true",
                      ctrlrange=joint.attrib["range"], forcelimited="true", forcerange=f"{-effort} {effort}",
                      kp=str(kp), kv=str(kv))
    ET.indent(scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(scene).write(output, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(output))


def set_overview(camera: mujoco.MjvCamera) -> None:
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [.55, .52, .67]
    camera.azimuth = 180
    camera.elevation = -32.5
    camera.distance = 3.4


def set_view_lighting(model: mujoco.MjModel) -> None:
    """Brighten the viewer using its camera light."""
    model.vis.headlight.ambient[:] = [.18, .21, .23]
    model.vis.headlight.diffuse[:] = [.54, .59, .64]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCENE)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    model = build(args.output)
    print(f"Built {args.output}; cameras={model.ncam}; joints={model.njnt}", flush=True)
    if not args.view:
        return

    from mujoco import viewer

    set_view_lighting(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as handle:
        with handle.lock():
            set_overview(handle.cam)
            handle.opt.geomgroup[3] = 0
        handle.sync()
        print("Original-layout H7 MuJoCo window opened.", flush=True)
        while handle.is_running():
            handle.sync()
            sleep(.08)


if __name__ == "__main__":
    main()
