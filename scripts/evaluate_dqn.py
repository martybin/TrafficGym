"""Evaluate a frozen greedy DQN against matched random and privileged baselines."""

import argparse
import hashlib
from pathlib import Path

import torch

from trafficgym.agents.dqn import DQNAgent, DQNPolicy
from trafficgym.evaluation.reporting import markdown_report, write_report
from trafficgym.evaluation.runner import evaluate
from trafficgym.training.trainer import environment_from_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument("--policy", choices=("all", "dqn"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("artifacts/dqn-evaluation"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        agent, metadata = DQNAgent.load(args.checkpoint, args.device)
        report = evaluate(
            environment_from_dict(metadata["environment"]),
            seeds=tuple(range(args.seed_start, args.seed_start + args.episodes)),
            training_seeds=tuple(metadata["training_seeds"]),
            policies=("random", "rule-based", "dqn") if args.policy == "all" else ("dqn",),
            policy_factories={"dqn": lambda seed: DQNPolicy(agent)},
            on_episode=lambda e: print(
                f"{e.policy}: seed={e.scenario.seed} {e.outcome}, return={e.episode_return:.3f}",
                flush=True,
            ),
        )
        report.metadata.update(
            {
                "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "dqn_training_steps": str(agent.steps),
                "dqn_updates": str(agent.updates),
                "dqn_evaluation_epsilon": "0",
                "dqn_device": str(agent.device),
            }
        )
        write_report(report, args.output, plot=not args.no_plot)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(previous_threads)
    print(markdown_report(report).split("## Configuration and provenance")[0])
    print(f"Reports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
