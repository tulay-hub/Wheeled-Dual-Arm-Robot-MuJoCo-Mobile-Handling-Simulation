"""Run and score a fixed-base H7 small-parts grasp-and-place episode."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from build_scene import DEFAULT_SCENE, GOAL_XY, PART_HALF, PICK_XY, TABLE_Z, build_scene

RIGHT_ARM = tuple(f"R{i}_Joint" for i in range(1, 8))
RIGHT_FINGERS = ("R_gripper_left_joint", "R_gripper_right_joint")
ACTION_NAMES = (*RIGHT_ARM, "right_gripper_travel")
RATE = 10
IMAGE_CAMERAS = {
    "observation.images.head_cam_h": "head",
    "observation.images.wrist_cam_r": "wrist_right",
}
OPEN = 0.035
CLOSE = 0.003
APPROACH_SEED = np.array([0.99081, -0.76489, -2.21544, 1.80021, 2.23710, 0.00707, -0.7999])


@dataclass
class Result:
    seed: int
    picked: bool
    placed: bool
    success: bool
    score: int
    peak_height_m: float
    final_xyz_m: list[float]
    goal_error_m: float
    workbench_contact_steps: int


class PartsPick:
    """Local observation/action interface independent of Kuavo ROS transports."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.arm_ids = [model.actuator(name).id for name in RIGHT_ARM]
        self.finger_ids = [model.actuator(name).id for name in RIGHT_FINGERS]
        self.arm_qpos = [int(model.joint(name).qposadr[0]) for name in RIGHT_ARM]
        self.arm_dofs = [int(model.joint(name).dofadr[0]) for name in RIGHT_ARM]
        self.finger_qpos = [int(model.joint(name).qposadr[0]) for name in RIGHT_FINGERS]
        self.part_qpos = int(model.joint("part_free").qposadr[0])
        self.part_dofs = int(model.joint("part_free").dofadr[0])
        self.tcp = model.site("R_tcp").id
        self.table = model.geom("tabletop").id
        self.part = model.geom("part_geom").id
        self.substeps = round(1 / (RATE * model.opt.timestep))
        self.settle_frames = 7

    def reset(self, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.pick_xy = np.array(PICK_XY) + rng.uniform(-0.012, 0.012, 2)
        yaw = rng.uniform(-0.12, 0.12)
        self.data.qpos[self.part_qpos:self.part_qpos + 7] = [
            *self.pick_xy, TABLE_Z + PART_HALF + 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        ]
        self.reset_controls()
        self.peak_height = float(self.data.body("part").xpos[2])
        self.stable_frames = 0
        return self.observe()

    def reset_controls(self, opening: float = OPEN) -> None:
        self.home = self.solve_pose(np.array([0.20, PICK_XY[1], 0.76]), APPROACH_SEED)
        self.data.qpos[self.arm_qpos] = self.home
        self.data.ctrl[self.arm_ids] = self.home
        self.data.qpos[self.finger_qpos] = opening
        self.data.ctrl[self.finger_ids] = opening
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=self.settle_frames * self.substeps)
        self.table_contacts = 0
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    def observe(self, renderer: mujoco.Renderer | None = None) -> dict[str, np.ndarray]:
        observation = {
            "observation.state": np.r_[self.data.qpos[self.arm_qpos], np.mean(self.data.qpos[self.finger_qpos])]
        }
        if renderer is not None:
            for field, camera in IMAGE_CAMERAS.items():
                renderer.update_scene(self.data, camera=camera)
                observation[field] = renderer.render().copy()
        return observation

    def step(self, action: np.ndarray) -> dict[str, np.ndarray]:
        action = np.asarray(action, dtype=float)
        if action.shape != (8,) or not np.all(np.isfinite(action)):
            raise ValueError("Expected 7 finite joint targets (rad) and one gripper travel target (m).")
        bounds = self.model.actuator_ctrlrange
        arm = np.clip(action[:7], bounds[self.arm_ids, 0], bounds[self.arm_ids, 1])
        grip = np.clip(action[7], *bounds[self.finger_ids[0]])
        self.states.append(self.observe()["observation.state"])
        self.actions.append(np.r_[arm, grip])
        self.data.ctrl[self.arm_ids] = arm
        self.data.ctrl[self.finger_ids] = grip
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            self.update_task_contacts()
            touched_table = any(
                (contact.geom1 == self.table and self.model.geom_contype[contact.geom2] == 1)
                or (contact.geom2 == self.table and self.model.geom_contype[contact.geom1] == 1)
                for contact in self.data.contact
            )
            self.table_contacts += int(touched_table)
        self.update_task_stability()
        return self.observe()

    def update_task_contacts(self) -> None:
        self.peak_height = max(self.peak_height, float(self.data.body("part").xpos[2]))

    def update_task_stability(self) -> None:
        self.stable_frames = self.stable_frames + 1 if self.on_target() else 0

    def on_target(self) -> bool:
        xyz = self.data.body("part").xpos
        velocity = self.data.qvel[self.part_dofs:self.part_dofs + 6]
        part_rotation = self.data.body("part").xmat.reshape(3, 3)
        half_extents = PART_HALF * np.sum(np.abs(part_rotation[:2]), axis=1)
        fits = np.all(np.abs(xyz[:2] - GOAL_XY) + half_extents < [0.051, 0.049])
        if not (fits and abs(xyz[2] - TABLE_Z - PART_HALF) < 0.006):
            return False
        supports = set()
        for contact in self.data.contact:
            if contact.geom1 == self.part:
                supports.add(contact.geom2)
            elif contact.geom2 == self.part:
                supports.add(contact.geom1)
        return bool(supports == {self.table}
                    and np.linalg.norm(velocity[:3]) < 0.03
                    and np.linalg.norm(velocity[3:]) < 0.15)

    def result(self, seed: int) -> Result:
        xyz = self.data.body("part").xpos.copy()
        picked = self.peak_height >= TABLE_Z + PART_HALF + 0.05
        placed = self.stable_frames >= 5
        success = picked and placed
        return Result(
            seed=seed, picked=picked, placed=placed, success=success,
            score=30 * int(picked) + 70 * int(success), peak_height_m=round(self.peak_height, 5),
            final_xyz_m=np.round(xyz, 5).tolist(), goal_error_m=round(float(np.linalg.norm(xyz[:2] - GOAL_XY)), 5),
            workbench_contact_steps=self.table_contacts,
        )

    def solve_pose(self, target: np.ndarray, initial: np.ndarray) -> np.ndarray:
        model = self.model
        ik = mujoco.MjData(model)
        ik.qpos[:] = self.data.qpos
        bounds = model.actuator_ctrlrange[self.arm_ids]
        q = initial.copy()
        jp = np.zeros((3, model.nv))
        jr = np.zeros_like(jp)
        quaternion = np.zeros(4)
        rotation_error = np.zeros(3)
        for _ in range(185):
            ik.qpos[self.arm_qpos] = q
            mujoco.mj_forward(model, ik)
            dp = target - ik.site_xpos[self.tcp]
            mujoco.mju_mat2Quat(quaternion, ik.site_xmat[self.tcp])
            # The requested TCP rotation is identity in world coordinates.
            mujoco.mju_quat2Vel(rotation_error, quaternion, 1.0)
            if np.linalg.norm(dp) < 0.00065 and np.linalg.norm(rotation_error) < 0.004:
                return q
            mujoco.mj_jacSite(model, ik, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.arm_dofs], jr[:, self.arm_dofs] * 0.21])
            err = np.r_[dp, -rotation_error * 0.21]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.003**2 * np.eye(6), err)
            q = np.clip(q + np.clip(step, -0.15, 0.15), bounds[:, 0] + 0.0001, bounds[:, 1] - 0.0001)
        raise RuntimeError(f"TCP target {target.tolist()} is unreachable from the given initial pose: {dp}")

    def baseline(self):
        """Privileged scripted demonstrator using the seeded reset pose."""
        q = self.home.copy()
        opening = OPEN
        pick_x, pick_y = self.pick_xy
        goal_x, goal_y = GOAL_XY
        poses = (
            (pick_x, pick_y, 0.832),
            (pick_x, pick_y, TABLE_Z + 0.022),
            (pick_x, pick_y, 0.845),
            (goal_x, goal_y, 0.845),
            (goal_x, goal_y, TABLE_Z + 0.025),
        )
        solutions = []
        guess = self.home
        for target in poses:
            guess = self.solve_pose(np.asarray(target), guess)
            solutions.append(guess)
        pregrasp, grasp, lift, transfer, release = solutions
        waypoints = (
            (pregrasp, OPEN, 12),
            (grasp, OPEN, 12),
            (grasp, CLOSE, 9),
            (lift, CLOSE, 13),
            (transfer, CLOSE, 14),
            (release, CLOSE, 12),
            (release, OPEN, 10),
            (transfer, OPEN, 12),
            (transfer, OPEN, 12),
        )
        for target_q, gripper, frames in waypoints:
            start = np.r_[q, opening]
            finish = np.r_[target_q, gripper]
            for tick in range(1, frames + 1):
                fraction = tick / frames
                alpha = fraction * fraction * (3 - 2 * fraction)
                yield start + (finish - start) * alpha
            q, opening = target_q, gripper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--policy", choices=("scripted", "idle"), default="scripted")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--snapshot-dir", type=Path)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene)) if args.scene.exists() else build_scene(args.scene)
    env = PartsPick(model)
    scores = []
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    if args.snapshot_dir is not None:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    render_context = mujoco.Renderer(model, 480, 640) if args.snapshot_dir is not None else nullcontext()
    with render_context as renderer:
        for seed in args.seeds:
            env.reset(seed)
            actions = env.baseline() if args.policy == "scripted" else (np.r_[env.home, OPEN] for _ in range(110))
            for action in actions:
                env.step(action)
            result = env.result(seed)
            scores.append(asdict(result))
            print(json.dumps(asdict(result)))
            if args.trace_dir is not None:
                np.savez_compressed(args.trace_dir / f"episode_{seed}.npz", states=np.asarray(env.states, dtype=np.float32),
                                    actions=np.asarray(env.actions, dtype=np.float32), action_names=ACTION_NAMES, fps=RATE)
            if renderer is not None:
                for camera in ("workcell", "head", "wrist_right"):
                    renderer.update_scene(env.data, camera=camera)
                    pixels = renderer.render()
                    filename = args.snapshot_dir / f"{seed}_{camera}.ppm"
                    filename.write_bytes(f"P6\n{pixels.shape[1]} {pixels.shape[0]}\n255\n".encode() + pixels.tobytes())
    summary = {"policy": args.policy, "successes": sum(x["success"] for x in scores),
               "episodes": len(scores), "mean_score": sum(x["score"] for x in scores) / len(scores), "scores": scores}
    print(json.dumps({key: value for key, value in summary.items() if key != "scores"}))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
