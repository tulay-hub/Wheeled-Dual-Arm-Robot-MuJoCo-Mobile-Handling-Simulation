"""OpenLET-style three-part feeding environment and scripted demonstrations."""

import argparse
from collections import deque
import json
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from build_scene import LOOP_GOAL_HALF, LOOP_PARTS, LOOP_PICKS, LOOP_SCENE, LOOP_SLOTS, TABLE_Z, build_scene
from parts_pick import CLOSE, PartsPick, RIGHT_FINGERS

EPISODE_STEPS = 268
FEED_OPEN = 0.026


class Part(NamedTuple):
    body: int
    geom: int
    qpos: int
    shape: str
    half_sizes: tuple[float, ...]


class LoopFeed(PartsPick):
    """Three parts start on the bench and share a target zone with three slots."""

    def __init__(self, model: mujoco.MjModel):
        super().__init__(model)
        self.parts = []
        for i, (shape, half_sizes, _) in enumerate(LOOP_PARTS):
            name = "part" if i == 0 else f"part_{i}"
            joint = model.joint(f"{name}_free")
            self.parts.append(Part(model.body(name).id, model.geom(f"{name}_geom").id,
                                   int(joint.qposadr[0]), shape, half_sizes))
        self.finger_geoms = {model.geom(f"{name.removesuffix('_joint')}_collision_0").id for name in RIGHT_FINGERS}

    def reset(self, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.picks = np.asarray(LOOP_PICKS) + rng.uniform([-0.007, -0.006], [0.007, 0.006], size=(3, 2))
        offset = rng.uniform([-0.004, -0.004], [0.004, 0.004])
        self.slots = np.asarray(LOOP_SLOTS) + offset
        self.goal = self.slots[1]
        self.model.site("target_zone").pos[:2] = self.goal
        self.model.light_diffuse[0] = rng.uniform(0.62, 0.94)
        for part, xy in zip(self.parts, self.picks):
            yaw = rng.uniform(-0.14, 0.14)
            self.data.qpos[part.qpos:part.qpos + 7] = [
                *xy, TABLE_Z + part.half_sizes[-1] + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
            ]
        self.reset_controls(FEED_OPEN)
        self.picked = np.zeros(len(self.parts), dtype=bool)
        self.transferred = np.zeros_like(self.picked)
        self.settled = [deque(maxlen=5) for _ in self.parts]
        return self.observe()

    def update_task_contacts(self) -> None:
        # Update metrics at 10 Hz in update_task_stability.
        pass

    def update_task_stability(self) -> None:
        contacts: dict[int, set[int]] = {part.geom: set() for part in self.parts}
        for contact in self.data.contact:
            if contact.geom1 in contacts:
                contacts[contact.geom1].add(contact.geom2)
            if contact.geom2 in contacts:
                contacts[contact.geom2].add(contact.geom1)
        for i, part in enumerate(self.parts):
            xyz = self.data.xpos[part.body]
            above_table = xyz[2] > TABLE_Z + part.half_sizes[-1] + 0.045
            grasped = self.finger_geoms.issubset(contacts[part.geom])
            self.picked[i] |= above_table and grasped
            in_area = np.all(np.abs(xyz[:2] - self.goal) < LOOP_GOAL_HALF)
            self.transferred[i] |= self.picked[i] and above_table and in_area
            rotation = self.data.xmat[part.body].reshape(3, 3)
            if part.shape == "hex":
                axis = rotation[:2, 2]
                r, half_height = part.half_sizes
                extents = r * np.sqrt(np.maximum(0, 1 - axis**2)) + half_height * np.abs(axis)
            else:
                extents = np.abs(rotation[:2]) @ part.half_sizes
            fits = np.all(np.abs(xyz[:2] - self.goal) + extents < LOOP_GOAL_HALF)
            history = self.settled[i]
            if self.transferred[i] and fits and contacts[part.geom] == {self.table}:
                history.append((xyz.copy(), self.data.xquat[part.body].copy()))
            else:
                history.clear()

    def stable(self, history) -> bool:
        if len(history) < 5:
            return False
        xyz, quat = history[-1]
        return all(np.linalg.norm(other_xyz - xyz) < 0.0015
                   and abs(float(np.dot(other_quat, quat))) > np.cos(np.deg2rad(2) / 2)
                   for other_xyz, other_quat in history)

    def result(self, seed: int) -> dict[str, object]:
        placed = np.array([self.stable(history) for history in self.settled])
        success = bool(placed.all())
        return {"seed": seed, "picked": int(sum(self.picked)), "moved": int(sum(self.transferred)),
                "placed": int(sum(placed)), "success": success,
                "score": 5 * int(sum(self.picked)) + 15 * int(sum(self.transferred)) + 10 * int(sum(placed))
                + 10 * int(success), "workbench_contact_steps": self.table_contacts}

    def baseline(self):
        """Use seeded object poses for the demonstrator only."""
        command = np.r_[self.home, FEED_OPEN]
        guess = self.home
        for (px, py), (gx, gy) in zip(self.picks, self.slots):
            poses = ((px, py, 0.836), (px, py, TABLE_Z + 0.021),
                     (px, py, 0.839), (gx, gy, 0.839), (gx, gy, TABLE_Z + 0.024))
            solutions = []
            for target in poses:
                guess = self.solve_pose(np.array(target), guess)
                solutions.append(guess)
            pregrasp, grasp, lift, transfer, release = solutions
            plan = ((pregrasp, FEED_OPEN, 12), (grasp, FEED_OPEN, 10), (grasp, CLOSE, 8),
                    (lift, CLOSE, 10), (transfer, CLOSE, 13), (release, CLOSE, 11),
                    (release, FEED_OPEN, 8), (transfer, FEED_OPEN, 12))
            for target, travel, duration in plan:
                final = np.r_[target, travel]
                for frame in range(1, duration + 1):
                    t = frame / duration
                    yield command + (final - command) * (t * t * (3 - 2 * t))
                command = final
            guess = transfer
        yield from (command for _ in range(EPISODE_STEPS - len(self.parts) * 84))


def make_environment(path: Path = LOOP_SCENE) -> LoopFeed:
    model = mujoco.MjModel.from_xml_path(str(path)) if path.exists() else build_scene(path, loop_feed=True)
    return LoopFeed(model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    env = make_environment()
    results = []
    for seed in args.seeds:
        env.reset(seed)
        actions = (np.r_[env.home, FEED_OPEN] for _ in range(EPISODE_STEPS)) if args.idle else env.baseline()
        for action in actions:
            env.step(action)
        result = env.result(seed)
        results.append(result)
        print(json.dumps(result), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
