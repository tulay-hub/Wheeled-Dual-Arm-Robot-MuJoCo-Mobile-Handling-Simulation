"""Capture synchronized two-camera ACT demonstrations for the H7 feeding scene."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from loop_feed import EPISODE_STEPS, make_environment
from parts_pick import ACTION_NAMES, IMAGE_CAMERAS, RATE

REPO_ID = "h7-local/loop-feed"
TASK = "Pick the three parts from the table and feed them one by one into the green zone."
HEIGHT, WIDTH = 112, 160
IMAGE_KEYS = tuple(IMAGE_CAMERAS)
DEFAULT_DEMOS = Path(__file__).resolve().parent / "outputs" / "loop_demos"


def record(root: Path, episodes: int, start_seed: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    env = make_environment()
    done = 0
    with mujoco.Renderer(env.model, HEIGHT, WIDTH) as renderer:
        for seed in range(start_seed, start_seed + episodes * 3):
            filename = root / f"seed_{seed:06d}.npz"
            if filename.is_file():
                done += 1
            else:
                env.reset(seed)
                try:
                    commands = list(env.baseline())
                except RuntimeError as error:
                    print(f"Skipping demonstration seed {seed}: {error}", flush=True)
                    continue
                frames = np.empty((EPISODE_STEPS, 2, HEIGHT, WIDTH, 3), dtype=np.uint8)
                for tick, action in enumerate(commands):
                    observation = env.observe(renderer)
                    for i, key in enumerate(IMAGE_KEYS):
                        frames[tick, i] = observation[key]
                    env.step(action)
                result = env.result(seed)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if result["success"] and not result["workbench_contact_steps"]:
                    if len(env.actions) != EPISODE_STEPS:
                        raise RuntimeError("Unexpected episode length before committing frame arrays.")
                    pending = filename.with_suffix(".tmp")
                    with pending.open("wb") as f:
                        np.savez(f, images=frames, state=np.asarray(env.states, dtype=np.float32),
                                 action=np.asarray(env.actions, dtype=np.float32), fps=RATE, seed=seed,
                                 names=ACTION_NAMES, image_keys=IMAGE_KEYS)
                    pending.rename(filename)
                    done += 1
            if done == episodes:
                break
    print(f"Recorded {done}/{episodes} complete episodes in {root}", flush=True)
    if done != episodes:
        raise RuntimeError("Not enough complete demonstrations in the specified seed range.")


def export(demos: Path, dataset_root: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = sorted(demos.glob("seed_*.npz"))
    if not files:
        raise ValueError(f"No demonstrations found in {demos}")
    features = {
        key: {"dtype": "video", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]}
        for key in IMAGE_KEYS
    }
    features.update({
        "observation.state": {"dtype": "float32", "shape": (8,), "names": list(ACTION_NAMES)},
        "action": {"dtype": "float32", "shape": (8,), "names": list(ACTION_NAMES)},
    })
    dataset = LeRobotDataset.create(REPO_ID, RATE, features, root=dataset_root,
                                    robot_type="h7_h75_pro_x5", video_backend="pyav",
                                    vcodec="h264", streaming_encoding=True, encoder_threads=2)
    try:
        for filename in files:
            with np.load(filename) as episode:
                images = episode["images"]
                states = episode["state"]
                actions = episode["action"]
                for tick, (state, action) in enumerate(zip(states, actions)):
                    frame = {key: images[tick, i] for i, key in enumerate(IMAGE_KEYS)}
                    dataset.add_frame({**frame, "observation.state": state, "action": action, "task": TASK})
            dataset.save_episode()
            print(f"Exported {filename.stem}", flush=True)
    finally:
        dataset.finalize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, default=DEFAULT_DEMOS)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--export", type=Path, help="Write a local LeRobot v3 dataset from existing captures")
    args = parser.parse_args()
    if args.export:
        export(args.demos, args.export)
    elif args.episodes > 0:
        record(args.demos, args.episodes, args.start_seed)
    else:
        parser.error("--episodes must be positive")


if __name__ == "__main__":
    main()
