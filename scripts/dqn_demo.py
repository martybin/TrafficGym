"""Watch a saved greedy DQN; the actor reads local observations only."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from trafficgym.agents.dqn import DQNAgent, DQNPolicy
from trafficgym.evaluation.runner import run_episode
from trafficgym.evaluation.scenarios import make_scenarios
from trafficgym.training.trainer import environment_from_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        agent, metadata = DQNAgent.load(args.checkpoint, args.device)
        scene = make_scenarios((args.seed,), training_seeds=tuple(metadata["training_seeds"]))[0]
        result = run_episode(
            "dqn",
            scene,
            environment_from_dict(metadata["environment"]),
            render=not args.headless,
            policy=DQNPolicy(agent),
        )
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
