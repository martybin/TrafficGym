"""Watch a fixed random or privileged rule-based policy; no model is trained."""

import argparse
import json
from dataclasses import asdict, replace
from typing import cast

from trafficgym.agents.baselines import POLICY_NAMES, PolicyName
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.evaluation.runner import run_episode
from trafficgym.evaluation.scenarios import make_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICY_NAMES, default="rule-based")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    try:
        config = RoundaboutEnvConfig()
        config = replace(
            config,
            roundabout=replace(config.roundabout, road_length=40),
            simulation=replace(config.simulation, episode_duration=args.duration),
        )
        episode = run_episode(
            cast(PolicyName, args.policy),
            make_scenarios((args.seed,))[0],
            config,
            render=not args.headless,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(asdict(episode), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
