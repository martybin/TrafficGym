"""Freeze custom/SB3 PPO and compare matched held-out scenes against baselines."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch

from trafficgym.agents.baselines import BaselinePolicy
from trafficgym.agents.ppo import PPOAgent, PPOPolicy
from trafficgym.evaluation.reporting import markdown_report, write_report
from trafficgym.evaluation.runner import evaluate
from trafficgym.training.environment import environment_from_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--sb3", type=Path, help="Optional comparator model.zip with adjacent training.json"
    )
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ppo-evaluation"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        agent, metadata = PPOAgent.load(args.checkpoint, args.device)
        env_config = environment_from_dict(metadata["environment"])
        policies = ["random", "rule-based", "ppo"]
        factories: dict[str, Callable[[int], BaselinePolicy]] = {
            "ppo": lambda seed: PPOPolicy(agent)
        }
        if args.sb3 is not None:
            from trafficgym.training.sb3_comparison import SB3Policy

            saved = json.loads((args.sb3.parent / "training.json").read_text())
            if (
                saved["environment"] != asdict(env_config)
                or tuple(saved["training_seeds"]) != tuple(metadata["training_seeds"])
                or saved["steps"] != agent.steps
                or saved["ppo"] != json.loads(json.dumps(asdict(agent.config)))
                or saved["observation_signature"] != agent.encoder.signature
            ):
                raise ValueError(
                    "SB3 comparison requires matched configuration, seed pool, "
                    "encoder, and training budget"
                )
            sb3 = SB3Policy(args.sb3, agent.encoder, args.device)
            policies.append("sb3-ppo")
            factories["sb3-ppo"] = lambda seed: sb3
        report = evaluate(
            env_config,
            seeds=tuple(range(args.seed_start, args.seed_start + args.episodes)),
            training_seeds=tuple(metadata["training_seeds"]),
            policies=policies,
            policy_factories=factories,
            on_episode=lambda e: print(
                f"{e.policy}: seed={e.scenario.seed} {e.outcome}, return={e.episode_return:.3f}",
                flush=True,
            ),
        )
        report.metadata.update(
            {
                "ppo_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "ppo_training_steps": str(agent.steps),
                "ppo_optimizer_steps": str(agent.updates),
                "ppo_evaluation": "deterministic argmax",
            }
        )
        if args.sb3 is not None:
            report.metadata["sb3_checkpoint_sha256"] = hashlib.sha256(
                args.sb3.read_bytes()
            ).hexdigest()
        write_report(report, args.output, plot=not args.no_plot)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    finally:
        torch.set_num_threads(threads)
    print(markdown_report(report).split("## Configuration and provenance")[0])


if __name__ == "__main__":
    main()
