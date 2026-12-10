"""Exercise the single-agent API with a scripted accelerate/maintain sequence."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.single_agent import RoundaboutEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--background", type=int, default=3)
    parser.add_argument("--spawn-rate", type=float, default=0.25)
    parser.add_argument("--road-length", type=float, default=40)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps <= 0 or (args.render and args.output is not None):
        parser.error("steps must be positive; choose --render or --output")
    config = RoundaboutEnvConfig(background_vehicles=args.background, spawn_rate=args.spawn_rate)
    config = replace(config, roundabout=replace(config.roundabout, road_length=args.road_length))
    mode = "human" if args.render else "rgb_array" if args.output is not None else None
    env = RoundaboutEnv(config, render_mode=mode)
    try:
        # A registered instance is covered by the dedicated check_env tests.
        # This is an API demonstration, not training or a benchmark policy.
        env.reset(seed=args.seed, options={"origin": "east", "destination": "north"})
        total = 0.0
        terminated = truncated = False
        info: dict[str, Any] = {}
        for index in range(args.steps):
            action = 1 if index < 7 else 0
            _, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
        if args.output is not None:
            import pygame

            frame = env.render()
            assert frame is not None
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(
                pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), str(args.output)
            )
        print(
            json.dumps(
                {
                    "policy_steps": index + 1,
                    "simulated_time": info["simulated_time"],
                    "return": total,
                    "terminated": terminated,
                    "truncated": truncated,
                    "outcome": info["outcome"],
                },
                sort_keys=True,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
