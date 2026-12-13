"""Train custom PPO or the matched optional Stable-Baselines3 comparator."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from trafficgym.agents.ppo import PPOAgent
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.evaluation.scenarios import TRAINING_SEEDS
from trafficgym.training.environment import environment_from_dict
from trafficgym.training.ppo_config import PPOConfig
from trafficgym.training.ppo_trainer import train_ppo


def progress(values: dict[str, Any]) -> None:
    print(json.dumps(values, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("custom", "sb3"), default="custom")
    parser.add_argument("--steps", type=int, default=20_480)
    parser.add_argument("--output", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-tensorboard", action="store_true")
    for name in ("seed", "rollout-steps", "batch-size", "epochs", "background"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("duration", "road-length", "spawn-rate"):
        parser.add_argument(f"--{name}", type=float)
    args = parser.parse_args()
    options = (
        "seed",
        "rollout_steps",
        "batch_size",
        "epochs",
        "background",
        "duration",
        "road_length",
        "spawn_rate",
    )
    try:
        if args.resume is not None:
            if args.implementation != "custom" or any(
                getattr(args, n) is not None for n in options
            ):
                parser.error(
                    "Custom resume uses saved configuration; choose steps/device/output only"
                )
            agent, metadata = PPOAgent.load(args.resume, args.device)
            config, env_config = agent.config, environment_from_dict(metadata["environment"])
            seeds = tuple(metadata["training_seeds"])
        else:
            config = PPOConfig(
                **{n: getattr(args, n) for n in options[:4] if getattr(args, n) is not None}
            )
            base = RoundaboutEnvConfig(
                background_vehicles=3 if args.background is None else args.background,
                spawn_rate=0.25 if args.spawn_rate is None else args.spawn_rate,
            )
            env_config = replace(
                base,
                roundabout=replace(
                    base.roundabout,
                    road_length=40 if args.road_length is None else args.road_length,
                ),
                simulation=replace(
                    base.simulation, episode_duration=60 if args.duration is None else args.duration
                ),
            )
            seeds = TRAINING_SEEDS
        if args.implementation == "custom":
            summary = train_ppo(
                env_config,
                config,
                args.steps,
                args.output,
                device=args.device,
                resume=args.resume,
                training_seeds=seeds,
                tensorboard=not args.no_tensorboard,
                on_progress=progress,
            )
        else:
            from trafficgym.training.sb3_comparison import train_sb3

            summary = train_sb3(
                env_config,
                config,
                args.steps,
                args.output,
                device=args.device,
                training_seeds=seeds,
                tensorboard=not args.no_tensorboard,
                on_progress=progress,
            )
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Steps={summary['steps']}; output={args.output.resolve()}")


if __name__ == "__main__":
    main()
