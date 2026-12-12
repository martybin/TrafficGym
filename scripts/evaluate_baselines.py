"""Evaluate fixed non-learning policies on matched, held-out roundabout scenes."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

from trafficgym.agents.baselines import POLICY_NAMES, PolicyName
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.evaluation.reporting import markdown_report, write_report
from trafficgym.evaluation.runner import EpisodeResult, evaluate


def progress(item: EpisodeResult) -> None:
    print(
        f"{item.policy}: seed={item.scenario.seed} "
        f"{item.scenario.origin}->{item.scenario.destination} "
        f"{item.outcome}, t={item.duration:.2f}s, return={item.episode_return:.3f}",
        file=sys.stderr,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12, help="Scenarios per policy")
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument("--policy", choices=(*POLICY_NAMES, "all"), default="all")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--road-length", type=float, default=40)
    parser.add_argument("--background", type=int, default=3)
    parser.add_argument("--spawn-rate", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    try:
        config = RoundaboutEnvConfig(
            background_vehicles=args.background, spawn_rate=args.spawn_rate
        )
        config = replace(
            config,
            roundabout=replace(config.roundabout, road_length=args.road_length),
            simulation=replace(config.simulation, episode_duration=args.duration),
        )
        policies = POLICY_NAMES if args.policy == "all" else (cast(PolicyName, args.policy),)
        report = evaluate(
            config,
            seeds=tuple(range(args.seed_start, args.seed_start + args.episodes)),
            policies=policies,
            on_episode=progress,
        )
        write_report(report, args.output, plot=not args.no_plot)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(markdown_report(report).split("## Configuration and provenance")[0])
    print(f"Reports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
