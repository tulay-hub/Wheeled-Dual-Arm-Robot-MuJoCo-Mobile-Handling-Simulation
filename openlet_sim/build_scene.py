"""Build the local OpenLET-inspired parts-pick workcell from the H7 URDF."""

import argparse
from copy import deepcopy
from math import cos, pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco

HERE = Path(__file__).resolve().parent
URDF = HERE.parent / "整机urdf" / "urdf" / "h7_h75_whole_body.urdf"
DEFAULT_SCENE = HERE / "outputs" / "parts_pick.xml"
LOOP_SCENE = HERE / "outputs" / "loop_feed.xml"
TABLE_Z = 0.69
PART_HALF = 0.021
TABLE_X = 0.57
PICK_XY = (0.438, -0.27)
GOAL_XY = (0.45, -0.36)
LOOP_PICKS = ((0.422, -0.145), (0.422, -0.222), (0.422, -0.300))
LOOP_SLOTS = ((0.399, -0.487), (0.399, -0.428), (0.399, -0.369))
LOOP_PARTS = (
    ("box", (0.017, 0.017, 0.018), "0.91 0.60 0.13 1"),
    ("box", (0.022, 0.014, 0.018), "0.18 0.52 0.96 1"),
    ("hex", (0.017, 0.018), "0.88 0.31 0.37 1"),
)
LOOP_GOAL_HALF = (0.033, 0.092)
ARM_JOINTS = tuple(f"{side}{i}_Joint" for side in ("L", "R") for i in range(1, 8))
FINGER_JOINTS = tuple(f"{side}_gripper_{finger}_joint" for side in ("L", "R") for finger in ("left", "right"))
ACTUATED = ARM_JOINTS + ("h75_mount_joint",) + FINGER_JOINTS


def urdf_to_mjcf(urdf_path: Path, *, lock_chassis: bool = True) -> ET.Element:
    """Keep fixed frames, while resolving URDF-local mesh and camera assets."""
    robot = ET.parse(urdf_path).getroot()
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", strippath="false", discardvisual="false", fusestatic="false")
    source_assets: dict[str, Path] = {}
    for link in robot.findall("link"):
        link_name = link.attrib["name"]
        for role in ("visual", "collision"):
            for index, geom in enumerate(link.findall(role)):
                geom.set("name", f"{link_name}_{role}_{index}")
                mesh = geom.find("geometry/mesh")
                if mesh is None:
                    continue
                path = (urdf_path.parent / mesh.attrib["filename"]).resolve(strict=True)
                if path.suffix.lower() == ".dae":
                    # MuJoCo does not import COLLADA; keep the URDF's matching housing.
                    housing = link.find("collision")
                    if role != "visual" or housing is None or housing.find("geometry/box") is None:
                        raise ValueError(f"Expected a camera housing box for {path}")
                    for tag in ("origin", "geometry"):
                        element = geom.find(tag)
                        replacement = housing.find(tag)
                        if element is not None:
                            geom.remove(element)
                        if replacement is not None:
                            geom.append(deepcopy(replacement))
                    material = ET.SubElement(geom, "material", name="d435_housing_sim")
                    ET.SubElement(material, "color", rgba="0.17 0.18 0.20 1")
                else:
                    name = path.stem + path.suffix.lower()
                    if name in source_assets and source_assets[name] != path:
                        raise ValueError(f"Duplicate mesh filename: {name}")
                    source_assets[name] = path
                    mesh.set("filename", name)
    for joint in robot.findall("joint"):
        # Fixed-base station: preserve wheel meshes and transforms, lock rolling axes.
        if lock_chassis and joint.attrib["name"].startswith("chassis_"):
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                element = joint.find(tag)
                if element is not None:
                    joint.remove(element)
    assets = {name: path.read_bytes() for name, path in source_assets.items()}
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), assets)
    with TemporaryDirectory() as tmp:
        intermediate = Path(tmp) / "robot.xml"
        mujoco.mj_saveLastXML(str(intermediate), model)
        scene = ET.parse(intermediate).getroot()
    for mesh in scene.find("asset").findall("mesh"):
        mesh.set("file", str(source_assets[mesh.attrib["file"]]))
    return scene


def build_scene(output: Path, urdf_path: Path = URDF, *, loop_feed: bool = False) -> mujoco.MjModel:
    root = urdf_to_mjcf(urdf_path)
    root.set("model", "h7_h75_loop_feed" if loop_feed else "h7_h75_parts_pick")
    compiler = root.find("compiler")
    compiler.set("fusestatic", "false")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic")
    ET.SubElement(root, "visual").append(ET.Element("global", offwidth="640", offheight="480"))
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", solref="0.012 1", solimp="0.93 0.99 0.001")
    world = root.find("worldbody")
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    for geom in world.iter("geom"):
        if "_collision_" in geom.get("name", ""):
            geom.attrib.update(contype="1", conaffinity="6", group="3", friction="1.25 0.01 0.001", condim="4")
    ET.SubElement(world, "light", pos="0.2 0 2.6", dir="0 0 -1", directional="true")
    ET.SubElement(world, "camera", name="workcell", pos="1.45 -1.65 1.55", xyaxes="0.73 0.68 0 -0.28 0.30 0.91")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 0.1", rgba="0.25 0.27 0.30 1",
                  contype="2", conaffinity="5")
    table = ET.SubElement(world, "body", name="workbench", pos=f"{TABLE_X} {-0.35} {TABLE_Z}")
    ET.SubElement(table, "geom", name="tabletop", type="box", pos="0 0 -0.025", size="0.205 0.245 0.025",
                  rgba="0.43 0.47 0.49 1", contype="2", conaffinity="5", friction="0.95 0.01 0.001")
    for x in (-0.17, 0.17):
        for y in (-0.2, 0.2):
            ET.SubElement(table, "geom", type="box", pos=f"{x} {y} -0.37", size="0.023 0.023 0.32",
                          rgba="0.29 0.32 0.35 1", contype="0", conaffinity="0")
    goal_xy = (LOOP_SLOTS[1] if loop_feed else GOAL_XY)
    goal_half = LOOP_GOAL_HALF if loop_feed else (0.051, 0.049)
    ET.SubElement(world, "site", name="target_zone", type="box",
                  pos=f"{goal_xy[0]} {goal_xy[1]} {TABLE_Z + .0007}",
                  size=f"{goal_half[0]} {goal_half[1]} 0.0005", rgba="0.19 0.75 0.45 0.62")
    picks = LOOP_PICKS if loop_feed else (PICK_XY,)
    parts = LOOP_PARTS if loop_feed else (("box", (PART_HALF,) * 3, "0.88 0.56 0.13 1"),)
    for i, (xy, (shape, half_sizes, color)) in enumerate(zip(picks, parts)):
        name = "part" if i == 0 else f"part_{i}"
        part = ET.SubElement(world, "body", name=name, pos=f"{xy[0]} {xy[1]} {TABLE_Z + half_sizes[-1]}")
        if loop_feed:
            ET.SubElement(part, "joint", type="free", name=f"{name}_free", damping="0.002")
        else:
            ET.SubElement(part, "freejoint", name=f"{name}_free")
        if shape == "hex":
            radius, half_height = half_sizes
            vertices = []
            for z in (-half_height, half_height):
                for k in range(6):
                    angle = k * pi / 3
                    vertices.extend((radius * cos(angle), radius * sin(angle), z))
            ET.SubElement(root.find("asset"), "mesh", name="feed_hex",
                          vertex=" ".join(f"{v:.8g}" for v in vertices))
            geometry = {"type": "mesh", "mesh": "feed_hex"}
        else:
            geometry = {"type": shape, "size": " ".join(map(str, half_sizes))}
        ET.SubElement(part, "geom", name=f"{name}_geom", **geometry,
                      mass="0.035", rgba=color, friction="1.45 0.02 0.001",
                      contype="4", conaffinity="3", condim="4")
    body_map = {body.get("name"): body for body in world.iter("body")}
    for name, optical in (
        ("head", "d435_head_optical"),
        ("wrist_left", "d435_left_wrist_optical"),
        ("wrist_right", "d435_right_wrist_optical"),
    ):
        axes = "1 0 0 0 -1 0"
        if loop_feed and name == "head":
            axes = "0.7200305 0.4906908 -0.490692 0.5860232 -0.8086721 0.0512472"
        ET.SubElement(body_map[optical], "camera", name=name, xyaxes=axes, fovy="58")
    for side in ("L", "R"):
        ET.SubElement(body_map[f"{side}8_Link"], "site", name=f"{side}_tcp", pos="0 0 -0.146", size="0.003",
                      rgba="0.96 0.2 0.2 0")
    joints = {joint.get("name"): joint for joint in world.iter("joint")}
    actuators = ET.SubElement(root, "actuator")
    for name in ACTUATED:
        joint = joints[name]
        span = joint.attrib["range"]
        finger = name in FINGER_JOINTS
        lift = name == "h75_mount_joint"
        kp, kv, effort = (2400, 20, 35) if finger else (16000, 850, 2500) if lift else (275, 26, 95)
        joint.set("armature", "0.035" if not finger and not lift else "0.002")
        ET.SubElement(actuators, "position", name=name, joint=name, ctrllimited="true", ctrlrange=span,
                      forcelimited="true", forcerange=f"{-effort} {effort}", kp=str(kp), kv=str(kv))
    ET.indent(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--loop-feed", action="store_true")
    args = parser.parse_args()
    output = args.output or (LOOP_SCENE if args.loop_feed else DEFAULT_SCENE)
    model = build_scene(output, loop_feed=args.loop_feed)
    print(f"Built {output} | bodies={model.nbody}, joints={model.njnt}, actuators={model.nu}, cameras={model.ncam}")


if __name__ == "__main__":
    main()
