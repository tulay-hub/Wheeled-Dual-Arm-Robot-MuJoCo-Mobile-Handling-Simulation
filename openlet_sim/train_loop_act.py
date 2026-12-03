"""Train LeRobot ACT locally and evaluate it closed-loop on held-out feeding seeds."""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import packaging.version  # Required by LeRobot 0.5.2 checkpoint loading.
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from loop_feed import EPISODE_STEPS, make_environment
from record_loop_feed import DEFAULT_DEMOS, HEIGHT, IMAGE_KEYS, WIDTH

CHUNK = 16
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
EVAL_SEEDS = tuple(range(1000, 1010))
DEFAULT_RUN = Path(__file__).resolve().parent / "outputs" / "loop_act"


class Normalization:
    def __init__(self, stats: dict[str, np.ndarray], device: str):
        self.stats = {name: torch.as_tensor(x, device=device, dtype=torch.float32) for name, x in stats.items()}
        self.rgb_mean = torch.tensor(RGB_MEAN, device=device).view(1, 3, 1, 1)
        self.rgb_std = torch.tensor(RGB_STD, device=device).view(1, 3, 1, 1)

    def encode(self, state: torch.Tensor, images: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = {"observation.state": (state - self.stats["state_mean"]) / self.stats["state_std"]}
        rgb = images.permute(0, 1, 4, 2, 3).float().div_(255)
        for i, key in enumerate(IMAGE_KEYS):
            batch[key] = (rgb[:, i] - self.rgb_mean) / self.rgb_std
        return batch

    def target(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions - self.stats["action_mean"]) / self.stats["action_std"]

    def decode(self, action: torch.Tensor) -> torch.Tensor:
        return action * self.stats["action_std"] + self.stats["action_mean"]


def load_demos(root: Path, episodes: int, device: str):
    files = sorted(root.glob("seed_*.npz"))[:episodes]
    if len(files) != episodes:
        raise ValueError(f"Need {episodes} complete demonstrations, found {len(files)} in {root}")
    images = torch.empty((episodes, EPISODE_STEPS, 2, HEIGHT, WIDTH, 3), dtype=torch.uint8, device=device)
    states = torch.empty((episodes, EPISODE_STEPS, 8), device=device)
    actions = torch.empty_like(states)
    seeds = []
    for i, file in enumerate(files):
        with np.load(file) as sample:
            images[i].copy_(torch.from_numpy(sample["images"]))
            states[i].copy_(torch.from_numpy(sample["state"]))
            actions[i].copy_(torch.from_numpy(sample["action"]))
            seeds.append(int(sample["seed"]))
    if set(seeds) & set(EVAL_SEEDS):
        raise ValueError("Evaluation seeds must be held out of training.")
    stats = {f"{name}_{field}": getattr(values, field)(dim=(0, 1)).cpu().numpy()
             for name, values in (("state", states), ("action", actions)) for field in ("mean", "std")}
    for field in ("state_std", "action_std"):
        stats[field] = np.maximum(stats[field], 1e-4)
    return images, states, actions, stats, seeds


def new_policy(device: str) -> ACTPolicy:
    features = {"observation.state": PolicyFeature(FeatureType.STATE, (8,))}
    features.update({key: PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH)) for key in IMAGE_KEYS})
    return ACTPolicy(ACTConfig(
        input_features=features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))},
        device=device, chunk_size=CHUNK, n_action_steps=1, temporal_ensemble_coeff=0.01,
        dim_model=256, n_heads=8, dim_feedforward=1024, n_encoder_layers=3,
        dropout=0.05, use_vae=False, optimizer_lr=0.0002, optimizer_lr_backbone=0.00003,
    )).to(device)


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    images, states, actions, stats, seeds = load_demos(args.demos, args.episodes, device)
    normalize = Normalization(stats, device)
    if args.output.exists():
        raise FileExistsError(f"Run path already exists: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "run.json").write_text(json.dumps(
        {"train_seeds": seeds, "eval_seeds": EVAL_SEEDS, "batch_size": args.batch_size,
         "steps": args.steps, "model": "LeRobot ACT without VAE", "rgb_size": [HEIGHT, WIDTH]},
        indent=2) + "\n")
    model = new_policy(device)
    optimizer = torch.optim.AdamW(model.get_optim_params(), lr=model.config.optimizer_lr,
                                  weight_decay=model.config.optimizer_weight_decay)
    torch.cuda.reset_peak_memory_stats()
    offsets = torch.arange(CHUNK, device=device)
    state_noise = torch.tensor([0.003] * 7 + [0.00020], device=device)
    started = time.monotonic()
    recent_loss = []
    model.train()
    for step in range(1, args.steps + 1):
        episode_id = torch.randint(len(images), (args.batch_size,), device=device)
        frame_id = torch.randint(EPISODE_STEPS, (args.batch_size,), device=device)
        future = frame_id[:, None] + offsets
        state = states[episode_id, frame_id]
        state = state + torch.randn_like(state) * state_noise
        batch = normalize.encode(state, images[episode_id, frame_id])
        batch["action"] = normalize.target(actions[episode_id[:, None], future.clamp(max=EPISODE_STEPS - 1)])
        batch["action_is_pad"] = future >= EPISODE_STEPS
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        recent_loss.append(float(loss.detach()))
        if step == 1 or step % 50 == 0:
            row = {"step": step, "loss": round(float(np.mean(recent_loss)), 6),
                   "seconds": round(time.monotonic() - started, 1),
                   "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2))}
            print(json.dumps(row), flush=True)
            with (args.output / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            recent_loss.clear()
        if step % args.save_every == 0 or step == args.steps:
            checkpoint = args.output / f"step_{step:06d}"
            model.save_pretrained(checkpoint)
            np.savez(checkpoint / "normalization.npz", **stats)
            print(f"Saved {checkpoint}", flush=True)


def evaluate(args: argparse.Namespace) -> None:
    if not (args.checkpoint / "normalization.npz").exists():
        raise ValueError(f"Checkpoint lacks normalization parameters: {args.checkpoint}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ACTPolicy.from_pretrained(args.checkpoint, device=device).to(device).eval()
    if args.action_steps > 0:
        model.config.temporal_ensemble_coeff = None
        model.config.n_action_steps = min(args.action_steps, model.config.chunk_size)
    with np.load(args.checkpoint / "normalization.npz") as stats:
        normalize = Normalization(dict(stats), device)
    env = make_environment()
    results = []
    with mujoco.Renderer(env.model, HEIGHT, WIDTH) as renderer, torch.inference_mode():
        for seed in args.seeds:
            env.reset(seed)
            model.reset()
            for _ in range(EPISODE_STEPS + args.extra_steps):
                observation = env.observe(renderer)
                state = torch.as_tensor(observation["observation.state"], dtype=torch.float32, device=device)[None]
                rgb = torch.as_tensor(np.stack([observation[key] for key in IMAGE_KEYS]), device=device)[None]
                action = normalize.decode(model.select_action(normalize.encode(state, rgb)))[0]
                env.step(action.cpu().numpy())
                if env.result(seed)["success"]:
                    break
            result = env.result(seed)
            results.append(result)
            print(json.dumps(result), flush=True)
    summary = {"checkpoint": str(args.checkpoint), "action_steps": args.action_steps,
               "successes": sum(x["success"] for x in results), "episodes": len(results),
               "mean_score": float(np.mean([x["score"] for x in results])), "results": results}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    learner = modes.add_parser("train")
    learner.add_argument("--demos", type=Path, default=DEFAULT_DEMOS)
    learner.add_argument("--output", type=Path, default=DEFAULT_RUN)
    learner.add_argument("--episodes", type=int, default=48)
    learner.add_argument("--steps", type=int, default=1800)
    learner.add_argument("--batch-size", type=int, default=24)
    learner.add_argument("--save-every", type=int, default=600)
    learner.add_argument("--seed", type=int, default=23)
    tester = modes.add_parser("eval")
    tester.add_argument("--checkpoint", type=Path, required=True)
    tester.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    tester.add_argument("--action-steps", type=int, default=0, help="Positive values use chunk execution instead of ensemble")
    tester.add_argument("--extra-steps", type=int, default=32)
    tester.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        if min(args.episodes, args.steps, args.batch_size, args.save_every) < 1:
            parser.error("Training sizes must be positive")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
