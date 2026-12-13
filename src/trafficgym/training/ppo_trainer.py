"""Boundary-correct on-policy PPO collection, logs, and fresh-episode resume."""

import csv
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from trafficgym.agents.ppo import PPOAgent
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.observations import Observation
from trafficgym.environments.single_agent import RoundaboutEnv
from trafficgym.evaluation.runner import runtime_metadata
from trafficgym.evaluation.scenarios import EVALUATION_SEEDS, TRAINING_SEEDS, make_scenarios
from trafficgym.training.observations import ObservationEncoder
from trafficgym.training.ppo_config import PPOConfig
from trafficgym.training.rollout import RolloutBuffer, RolloutTransition


def train_ppo(
    env_config: RoundaboutEnvConfig,
    config: PPOConfig,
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
        raise ValueError("Training scenario seeds must be nonempty")
    make_scenarios(EVALUATION_SEEDS, training_seeds=training_seeds)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory, including for resume")
    encoder = ObservationEncoder(
        env_config.nearby.count, env_config.lidar.rays if env_config.lidar else 0
    )
    if resume is None:
        agent, next_episode = PPOAgent(encoder, config, device), 0
    else:
        agent, metadata = PPOAgent.load(resume, device)
        if (
            agent.encoder != encoder
            or agent.config != config
            or metadata["environment"] != asdict(env_config)
            or tuple(metadata["training_seeds"]) != training_seeds
        ):
            raise ValueError("Resume must preserve algorithm, observation, environment, and seeds")
        next_episode = int(metadata["next_episode_index"])
    output.mkdir(parents=True, exist_ok=True)
    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(output / "tensorboard"))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = RoundaboutEnv(env_config)
    rollout = RolloutBuffer(config.rollout_steps, encoder.size)
    episodes: list[dict[str, Any]] = []
    updates: list[dict[str, float]] = []
    start_steps = agent.steps
    provenance = runtime_metadata()
    try:

        def reset_episode() -> tuple[Observation, int]:
            nonlocal next_episode
            seed = training_seeds[next_episode % len(training_seeds)]
            next_episode += 1
            return env.reset(seed=seed)[0], seed

        observation, scenario_seed = reset_episode()
        episode_return = 0.0
        for index in range(steps):
            state = encoder.encode(observation)
            action, log_probability, value = agent.sample(state)
            following, reward, terminated, truncated, info = env.step(action)
            next_value = 0.0 if terminated else agent.value(encoder.encode(following))
            ratio = info["elapsed_time"] * env_config.simulation.policy_frequency
            rollout.add(
                RolloutTransition(
                    state,
                    action,
                    reward,
                    value,
                    next_value,
                    log_probability,
                    terminated,
                    truncated,
                    config.gamma**ratio,
                    config.gae_lambda**ratio,
                )
            )
            agent.steps += 1
            episode_return += reward
            observation = following
            finished = terminated or truncated
            if finished or index == steps - 1:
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
                if writer is not None:
                    writer.add_scalar(
                        "episode/return" if finished else "collector/partial_return",
                        episode_return,
                        agent.steps,
                    )
                    if finished:
                        writer.add_scalar("episode/success", int(info["is_success"]), agent.steps)
                episode_return = 0.0
                if finished and index < steps - 1:
                    observation, scenario_seed = reset_episode()
            if len(rollout) == config.rollout_steps or index == steps - 1:
                metrics = agent.update(rollout.consume())
                updates.append({"step": float(agent.steps), **metrics})
                if writer is not None:
                    for key, item in metrics.items():
                        writer.add_scalar(f"train/{key}", item, agent.steps)
                if on_progress is not None:
                    on_progress(
                        {
                            "steps": agent.steps,
                            "updates": agent.updates,
                            "rollouts": agent.rollouts,
                            **metrics,
                        }
                    )
        metadata = {
            "environment": asdict(env_config),
            "training_seeds": list(training_seeds),
            "next_episode_index": next_episode,
            "runtime": provenance,
            "collector_resume": "fresh episode; rollouts are consumed before checkpoint",
        }
        agent.save(output / "last.pt", metadata)
        summary = {
            "algorithm": "ppo",
            "schema_version": 1,
            "environment": asdict(env_config),
            "ppo": asdict(config),
            "training_seeds": list(training_seeds),
            "reserved_evaluation_seeds": list(EVALUATION_SEEDS),
            "device": str(agent.device),
            "start_steps": start_steps,
            "steps": agent.steps,
            "steps_this_run": steps,
            "updates": agent.updates,
            "rollouts": agent.rollouts,
            "episode_records": episodes,
            "update_records": updates,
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
