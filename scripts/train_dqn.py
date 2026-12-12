"""Train the custom local-observation DQN and save logs plus a learner checkpoint."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from trafficgym.agents.dqn import DQNAgent
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.evaluation.scenarios import TRAINING_SEEDS
from trafficgym.training.config import DQNConfig
from trafficgym.training.trainer import environment_from_dict, train


def progress(values: dict[str, Any]) -> None:
    print(json.dumps(values, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000, help="Additional policy transitions")
    parser.add_argument("--output", type=Path, default=Path("runs/dqn"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-tensorboard", action="store_true")
    for name in (
        "seed",
        "epsilon-decay-steps",
        "learning-starts",
        "batch-size",
        "buffer-capacity",
        "background",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name in ("duration", "road-length", "spawn-rate"):
        parser.add_argument(f"--{name}", type=float)
    args = parser.parse_args()
    overrides = (
        "seed",
        "epsilon_decay_steps",
        "learning_starts",
        "batch_size",
        "buffer_capacity",
        "background",
        "duration",
        "road_length",
        "spawn_rate",
    )
    try:
        if args.resume is not None:
            if any(getattr(args, name) is not None for name in overrides):
                parser.error(
                    "Resume uses saved algorithm/environment settings; "
                    "choose steps/device/output only"
                )
            agent, metadata = DQNAgent.load(args.resume, args.device)
            config = agent.config
            env_config = environment_from_dict(metadata["environment"])
            training_seeds = tuple(metadata["training_seeds"])
        else:
            config = DQNConfig(
                **{
                    name: getattr(args, name)
                    for name in overrides[:5]
                    if getattr(args, name) is not None
                }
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
            training_seeds = TRAINING_SEEDS
        summary = train(
            env_config,
            config,
            args.steps,
            args.output,
            device=args.device,
            resume=args.resume,
            training_seeds=training_seeds,
            tensorboard=not args.no_tensorboard,
            on_progress=progress,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Checkpoint: {(args.output / 'last.pt').resolve()}")
    print(f"Training transitions={summary['steps']}, optimizer updates={summary['updates']}")


if __name__ == "__main__":
    main()
