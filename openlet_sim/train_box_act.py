"""Capture, train and test the dual-arm box ACT from randomized MuJoCo layouts."""

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import packaging.version
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from box_move import ACTION_NAMES, CAMERAS, HERE, STEPS, STRESS_RANGE, TRAIN_RANGE, make_env
from train_loop_act import RGB_MEAN, RGB_STD

OUTPUTS = HERE / "outputs"
DEMOS = OUTPUTS / "box_demos"
RUN = OUTPUTS / "box_act"
H, W, CHUNK = 112, 160, 18
IMAGE_KEYS = ("observation.images.head_cam_h", "observation.images.wrist_cam_l",
              "observation.images.wrist_cam_r")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def layout(env, seed):
    return {"seed": seed, "source_xyz": env.sources.tolist(), "source_yaw_deg": np.rad2deg(env.yaw).tolist(),
            "target_xyz": env.destinations.tolist()}


def record(args):
    root = args.demos
    root.mkdir(parents=True, exist_ok=True)
    env = make_env()
    accepted, attempts = 0, []
    with mujoco.Renderer(env.model, H, W) as renderer:
        for seed in range(args.start, args.start + args.episodes * 12):
            dest = root / f"{seed:06d}.npz"
            if dest.exists():
                accepted += 1
            else:
                env.reset(seed)
                try:
                    commands = env.plan()
                    for command in commands:
                        env.step(command)
                except RuntimeError as error:
                    attempts.append({"seed": seed, "error": str(error)})
                    continue
                result = env.result()
                attempts.append({**layout(env, seed), **result})
                if not result["success"] or result["table_contacts"]:
                    continue
                env.reset(seed)
                images = np.empty((STEPS, 3, H, W, 3), dtype=np.uint8)
                states = np.empty((STEPS, 16), dtype=np.float32)
                for tick, command in enumerate(commands):
                    images[tick], states[tick] = env.observe(renderer)
                    env.step(command)
                if not env.result()["success"]:
                    raise RuntimeError(f"Demonstration {seed} diverged while capturing frames.")
                temporary = dest.with_suffix(".part")
                with temporary.open("wb") as file:
                    np.savez(file, seed=seed, images=images, state=states, action=commands,
                             sources=env.sources, destinations=env.destinations, yaw=env.yaw)
                temporary.rename(dest)
                accepted += 1
                print(json.dumps({"recorded": accepted, "target": args.episodes, "seed": seed}), flush=True)
            if accepted >= args.episodes:
                break
    write_json(root / "capture_report.json", {"accepted": accepted, "attempts": attempts, "randomization": TRAIN_RANGE})
    if accepted != args.episodes:
        raise RuntimeError(f"Recorded {accepted}/{args.episodes} demonstrations.")


class Normalization:
    def __init__(self, stats, device):
        self.values = {name: torch.as_tensor(v, dtype=torch.float32, device=device) for name, v in stats.items()}
        self.rgb_mean = torch.tensor(RGB_MEAN, device=device).reshape(1, 1, 3, 1, 1)
        self.rgb_std = torch.tensor(RGB_STD, device=device).reshape(1, 1, 3, 1, 1)

    def transform(self, images, states, light=1.):
        rgb = images.permute(0, 1, 4, 2, 3).float().div_(255) * light
        rgb = (rgb - self.rgb_mean) / self.rgb_std
        data = {key: rgb[:, i] for i, key in enumerate(IMAGE_KEYS)}
        data["observation.state"] = (states-self.values["state_mean"])/self.values["state_std"]
        return data

    def targets(self, actions):
        return (actions-self.values["action_mean"])/self.values["action_std"]

    def decode(self, actions):
        return actions*self.values["action_std"] + self.values["action_mean"]


def load_demos(path, episodes, device):
    source = sorted(path.glob("*.npz"))[:episodes]
    if len(source) != episodes:
        raise ValueError(f"Expected {episodes} complete demonstrations, found {len(source)}")
    images = torch.empty((episodes, STEPS, 3, H, W, 3), device=device, dtype=torch.uint8)
    state = torch.empty((episodes, STEPS, 16), device=device)
    action = torch.empty_like(state)
    seeds = []
    for i, file in enumerate(source):
        with np.load(file) as raw:
            seeds.append(int(raw["seed"]))
            for field, tensor in (("images", images), ("state", state), ("action", action)):
                tensor[i].copy_(torch.from_numpy(raw[field]))
    stats = {}
    for name, tensor in (("state", state), ("action", action)):
        stats[name+"_mean"] = tensor.mean(dim=(0, 1)).cpu().numpy()
        stats[name+"_std"] = tensor.std(dim=(0, 1)).clamp(min=1e-4).cpu().numpy()
    return images, state, action, stats, seeds


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    device = "cuda"
    torch.manual_seed(29)
    torch.set_float32_matmul_precision("high")
    images, states, actions, stats, seeds = load_demos(args.demos, args.episodes, device)
    args.output.mkdir(parents=True)
    write_json(args.output / "run.json", {"seeds": seeds, "randomization": TRAIN_RANGE,
                                         "action_names": ACTION_NAMES, "steps": args.steps})
    obs = {key: PolicyFeature(FeatureType.VISUAL, (3, H, W)) for key in IMAGE_KEYS}
    obs["observation.state"] = PolicyFeature(FeatureType.STATE, (16,))
    config = ACTConfig(
        input_features=obs, output_features={"action": PolicyFeature(FeatureType.ACTION, (16,))},
        device=device, chunk_size=CHUNK, n_action_steps=1, temporal_ensemble_coeff=.01,
        dim_model=256, n_heads=8, dim_feedforward=1024, n_encoder_layers=3,
        dropout=.07, use_vae=False, optimizer_lr=.0002, optimizer_lr_backbone=.000045, push_to_hub=False,
    )
    policy = ACTPolicy(config).to(device).train()
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=config.optimizer_lr, weight_decay=.0002)
    normalize = Normalization(stats, device)
    offsets = torch.arange(CHUNK, device=device)
    noise = torch.tensor([.003]*14+[.0002]*2, device=device)
    losses = []
    t0 = monotonic()
    for step in range(1, args.steps+1):
        ep = torch.randint(len(images), (args.batch,), device=device)
        frame = torch.randint(STEPS, (args.batch,), device=device)
        timeline = frame[:, None]+offsets
        state = states[ep, frame]
        state = state+torch.randn_like(state)*noise
        brightness = .92 + .16*torch.rand((args.batch, 1, 1, 1, 1), device=device)
        batch = normalize.transform(images[ep, frame], state, brightness)
        batch["action"] = normalize.targets(actions[ep[:, None], timeline.clamp(max=STEPS-1)])
        batch["action_is_pad"] = timeline >= STEPS
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.)
        opt.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 200 == 0:
            row = dict(step=step, loss=round(float(np.mean(losses)), 6), seconds=round(monotonic()-t0, 1),
                       peak_vram_mib=round(torch.cuda.max_memory_allocated()/2**20))
            print(json.dumps(row), flush=True)
            with (args.output / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(row)+"\n")
            losses.clear()
        if step % args.save_every == 0 or step == args.steps:
            folder = args.output / f"step_{step:06d}"
            policy.save_pretrained(folder)
            np.savez(folder / "normalization.npz", **stats)
            print(f"Saved {folder}", flush=True)


def eval_policy(args):
    device = "cuda"
    policy = ACTPolicy.from_pretrained(args.checkpoint, device=device).to(device).eval()
    with np.load(args.checkpoint / "normalization.npz") as stats:
        normalize = Normalization(dict(stats), device)
    env = make_env()
    results = []
    with mujoco.Renderer(env.model, H, W) as renderer, torch.inference_mode():
        for seed in range(args.start, args.start+args.episodes):
            env.reset(seed, stress=args.stress)
            policy.reset()
            for _ in range(STEPS+40):
                pixels, q = env.observe(renderer)
                images = torch.as_tensor(pixels, device=device)[None]
                state = torch.as_tensor(q, device=device, dtype=torch.float32)[None]
                observation = normalize.transform(images, state)
                command = normalize.decode(policy.select_action(observation))[0]
                env.step(command.cpu().numpy())
                if env.result()["success"]:
                    break
            row = {**layout(env, seed), **env.result()}
            results.append(row)
            print(json.dumps(row), flush=True)
    summary = {"episodes": len(results), "successes": sum(x["success"] for x in results),
               "placed": sum(x["placed"] for x in results), "randomization": STRESS_RANGE if args.stress else TRAIN_RANGE,
               "mean_score": float(np.mean([x["score"] for x in results])), "results": results}
    write_json(args.json, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    collect = commands.add_parser("record")
    collect.add_argument("--demos", type=Path, default=DEMOS)
    collect.add_argument("--episodes", type=int, default=100)
    collect.add_argument("--start", type=int, default=0)
    learner = commands.add_parser("train")
    learner.add_argument("--output", type=Path, default=RUN)
    learner.add_argument("--demos", type=Path, default=DEMOS)
    learner.add_argument("--episodes", type=int, default=100)
    learner.add_argument("--steps", type=int, default=12000)
    learner.add_argument("--save-every", type=int, default=3000)
    learner.add_argument("--batch", type=int, default=28)
    tester = commands.add_parser("eval")
    tester.add_argument("--checkpoint", type=Path, required=True)
    tester.add_argument("--episodes", type=int, default=15)
    tester.add_argument("--start", type=int, default=5000)
    tester.add_argument("--stress", action="store_true")
    tester.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    {"record": record, "train": train, "eval": eval_policy}[args.mode](args)


if __name__ == "__main__":
    main()
