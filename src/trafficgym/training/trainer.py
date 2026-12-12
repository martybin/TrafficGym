"""Seed-separated DQN collection, optimization, TensorBoard, and learner resume."""

import csv
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from trafficgym.agents.dqn import DQNAgent
from trafficgym.core.clock import SimulationConfig
from trafficgym.core.geometry import Vec2
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.single_agent import RoundaboutEnv
from trafficgym.evaluation.runner import runtime_metadata
from trafficgym.evaluation.scenarios import EVALUATION_SEEDS, TRAINING_SEEDS, make_scenarios
from trafficgym.rewards.roundabout import RewardConfig
from trafficgym.roads.roundabout import RoundaboutConfig
from trafficgym.roads.surface import SurfaceConfig
from trafficgym.training.config import DQNConfig
from trafficgym.training.observations import ObservationEncoder
from trafficgym.vehicles.sensors import LidarConfig, NearbyConfig
from trafficgym.vehicles.vehicle import VehicleConfig


def environment_from_dict(data: dict[str, Any]) -> RoundaboutEnvConfig:
    scene = dict(data["roundabout"])
    scene["center"] = Vec2(**scene["center"])
    return RoundaboutEnvConfig(
        roundabout=RoundaboutConfig(**scene),
        simulation=SimulationConfig(**data["simulation"]),
        vehicle=VehicleConfig(**data["vehicle"]),
        rewards=RewardConfig(**data["rewards"]),
        nearby=NearbyConfig(**data["nearby"]),
        lidar=LidarConfig(**data["lidar"]) if data["lidar"] is not None else None,
        surface=SurfaceConfig(**data["surface"]),
        **{
            name: data[name]
            for name in (
                "background_vehicles",
                "max_vehicles",
                "spawn_rate",
                "render_width",
                "render_height",
            )
        },
    )


def train(
    env_config: RoundaboutEnvConfig,
    config: DQNConfig,
    steps: int,
    output: Path,
    *,
    device: str = "cpu",
    training_seeds: tuple[int, ...] = TRAINING_SEEDS,
    resume: Path | None = None,
    tensorboard: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("Training steps must be a positive integer")
    if not training_seeds:
        raise ValueError("At least one training scenario seed is required")
    make_scenarios(EVALUATION_SEEDS, training_seeds=training_seeds)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Output directory is not empty; choose a fresh directory, including for resume"
        )
    encoder = ObservationEncoder(
        env_config.nearby.count, env_config.lidar.rays if env_config.lidar else 0
    )
    if resume is None:
        agent = DQNAgent(encoder, config, device)
        next_episode = 0
    else:
        agent, metadata = DQNAgent.load(resume, device)
        if (
            agent.config != config
            or agent.encoder != encoder
            or metadata["environment"] != asdict(env_config)
            or tuple(metadata["training_seeds"]) != tuple(training_seeds)
        ):
            raise ValueError(
                "Resume must preserve algorithm, observation, environment, and seed configuration"
            )
        next_episode = int(metadata["next_episode_index"])
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(output / "tensorboard"))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = RoundaboutEnv(env_config)
    episodes: list[dict[str, Any]] = []
    losses: list[float] = []
    start_steps, start_updates = agent.steps, agent.updates
    provenance = runtime_metadata()
    try:

        def reset_episode() -> tuple[Any, int]:
            nonlocal next_episode
            seed = training_seeds[next_episode % len(training_seeds)]
            next_episode += 1
            observation, _ = env.reset(seed=seed)
            return observation, seed

        observation, scenario_seed = reset_episode()
        episode_return = 0.0
        for iteration in range(steps):
            state = encoder.encode(observation)
            epsilon = config.epsilon(agent.steps)
            action = agent.act(state, epsilon)
            next_observation, reward, terminated, truncated, info = env.step(action)
            update = agent.observe(
                state,
                action,
                reward,
                encoder.encode(next_observation),
                terminated,
                truncated,
                info["elapsed_time"],
                1 / env_config.simulation.policy_frequency,
            )
            if update is not None:
                losses.append(update["loss"])
                if writer is not None:
                    for key, value in update.items():
                        writer.add_scalar(f"train/{key}", value, agent.steps)
            if writer is not None and (agent.steps % 100 == 0 or iteration == steps - 1):
                writer.add_scalar("train/epsilon", epsilon, agent.steps)
                writer.add_scalar("train/replay_size", len(agent.replay), agent.steps)
            episode_return += reward
            observation = next_observation
            finished = terminated or truncated
            if finished or iteration == steps - 1:
                record = {
                    "step": agent.steps,
                    "scenario_seed": scenario_seed,
                    "outcome": info["outcome"] if finished else "collector_cutoff",
                    "terminated": terminated,
                    "truncated": truncated,
                    "return": episode_return,
                    "duration": info["simulated_time"],
                }
                episodes.append(record)
                if writer is not None and finished:
                    writer.add_scalar("episode/return", episode_return, agent.steps)
                    writer.add_scalar("episode/success", int(info["is_success"]), agent.steps)
                elif writer is not None:
                    writer.add_scalar("collector/partial_return", episode_return, agent.steps)
                episode_return = 0.0
                if finished and iteration < steps - 1:
                    observation, scenario_seed = reset_episode()
            if on_progress is not None and ((iteration + 1) % 500 == 0 or iteration == steps - 1):
                on_progress(
                    {
                        "steps": agent.steps,
                        "updates": agent.updates,
                        "epsilon": epsilon,
                        "completed_episodes_this_run": sum(
                            e["outcome"] != "collector_cutoff" for e in episodes
                        ),
                        "latest_loss": losses[-1] if losses else None,
                    }
                )
        metadata = {
            "environment": asdict(env_config),
            "training_seeds": list(training_seeds),
            "next_episode_index": next_episode,
            "runtime": provenance,
            "collector_resume": "fresh episode; unfinished collector state is not restored",
        }
        agent.save(output / "last.pt", metadata)
        summary = {
            "schema_version": 1,
            "environment": asdict(env_config),
            "dqn": asdict(config),
            "training_seeds": list(training_seeds),
            "reserved_evaluation_seeds": list(EVALUATION_SEEDS),
            "device": str(agent.device),
            "torch_cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": 1,
            "start_steps": start_steps,
            "steps": agent.steps,
            "steps_this_run": steps,
            "start_updates": start_updates,
            "updates": agent.updates,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "episode_records": episodes,
            "metadata": provenance,
            "checkpoint": "last.pt",
            "resumed": resume is not None,
        }
        (output / "training.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=list(episodes[0]))
            csv_writer.writeheader()
            csv_writer.writerows(episodes)
        return summary
    finally:
        env.close()
        if writer is not None:
            writer.close()
        torch.set_num_threads(previous_threads)
