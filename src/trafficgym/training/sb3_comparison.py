"""Optional SB3 PPO comparator using the same encoded observations and seed pool."""

import json
import random
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from numpy.typing import NDArray

from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.observations import Observation
from trafficgym.environments.single_agent import RoundaboutEnv
from trafficgym.evaluation.runner import runtime_metadata
from trafficgym.evaluation.scenarios import EVALUATION_SEEDS, TRAINING_SEEDS, make_scenarios
from trafficgym.training.device import select_device
from trafficgym.training.observations import ObservationEncoder
from trafficgym.training.ppo_config import PPOConfig


class SeededEncodedEnv(gym.Env[NDArray[np.float32], np.int64]):
    """Training-only reset schedule, preserving genuine final observations for SB3.

    The external seed initializes this adapter RNG. Scenario seeds deliberately
    follow the explicit reserved pool, independently of SB3's learner seed.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, config: RoundaboutEnvConfig, training_seeds: tuple[int, ...] = TRAINING_SEEDS
    ) -> None:
        super().__init__()
        if not training_seeds:
            raise ValueError("Training seeds must be nonempty")
        make_scenarios(EVALUATION_SEEDS, training_seeds=training_seeds)
        if config.simulation.max_steps % config.simulation.steps_per_action:
            raise ValueError("SB3 comparison requires a horizon aligned with policy intervals")
        self.env = RoundaboutEnv(config)
        self.encoder = ObservationEncoder(
            config.nearby.count, config.lidar.rays if config.lidar else 0
        )
        self.observation_space = spaces.Box(-1, 1, (self.encoder.size,), dtype=np.float32)
        self.action_space = self.env.action_space
        self.training_seeds = training_seeds
        self.next_episode = 0
        self.collected_steps = 0
        self.episode_records: list[dict[str, Any]] = []
        self._return = 0.0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        self._scenario_seed = self.training_seeds[self.next_episode % len(self.training_seeds)]
        self.next_episode += 1
        observation, info = self.env.reset(seed=self._scenario_seed, options=options)
        self._return = 0.0
        return self.encoder.encode(observation), {
            **info,
            "training_scenario_seed": self._scenario_seed,
        }

    def step(
        self, action: np.int64
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.collected_steps += 1
        self._return += reward
        if terminated or truncated:
            self.episode_records.append(
                {
                    "step": self.collected_steps,
                    "scenario_seed": self._scenario_seed,
                    "outcome": info["outcome"],
                    "terminated": terminated,
                    "truncated": truncated,
                    "return": self._return,
                    "duration": info["simulated_time"],
                }
            )
        return self.encoder.encode(observation), reward, terminated, truncated, info

    def close(self) -> None:
        self.env.close()


def train_sb3(
    env_config: RoundaboutEnvConfig,
    config: PPOConfig,
    steps: int,
    output: Path,
    *,
    device: str = "cpu",
    training_seeds: tuple[int, ...] = TRAINING_SEEDS,
    tensorboard: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps <= 0
        or steps % config.rollout_steps
    ):
        raise ValueError("SB3 comparison budget must be positive and divisible by rollout_steps")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    class ProgressCallback(BaseCallback):
        def _on_step(self) -> bool:
            if on_progress is not None and self.num_timesteps % config.rollout_steps == 0:
                on_progress({"implementation": "sb3-ppo", "steps": self.num_timesteps})
            return True

    selected = select_device(device)
    env = SeededEncodedEnv(env_config, training_seeds)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    try:
        with torch.random.fork_rng(devices=[]):
            model = PPO(
                "MlpPolicy",
                env,
                seed=config.seed,
                device=selected,
                verbose=0,
                n_steps=config.rollout_steps,
                batch_size=config.batch_size,
                n_epochs=config.epochs,
                learning_rate=config.learning_rate,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                clip_range=config.clip_range,
                clip_range_vf=None,
                normalize_advantage=True,
                ent_coef=config.entropy_coefficient,
                vf_coef=config.value_coefficient,
                max_grad_norm=config.gradient_clip,
                target_kl=config.target_kl,
                policy_kwargs={
                    "net_arch": {"pi": list(config.hidden_sizes), "vf": list(config.hidden_sizes)},
                    "activation_fn": torch.nn.Tanh,
                    "ortho_init": True,
                    "optimizer_kwargs": {"eps": 1e-5},
                },
                tensorboard_log=str(output / "tensorboard") if tensorboard else None,
            )
            model.learn(total_timesteps=steps, callback=ProgressCallback())
            if model.num_timesteps != steps:
                raise RuntimeError("SB3 executed a different training budget")
            model.save(output / "model.zip")
        summary = {
            "algorithm": "sb3-ppo",
            "sb3_version": version("stable-baselines3"),
            "environment": asdict(env_config),
            "ppo": asdict(config),
            "steps": steps,
            "training_seeds": list(training_seeds),
            "episode_records": env.episode_records,
            "device": str(selected),
            "metadata": runtime_metadata(),
            "checkpoint": "model.zip",
            "observation_encoder": asdict(env.encoder),
            "observation_signature": env.encoder.signature,
            "budget_partial_return": env._return,
            "comparison": "matched hyperparameters and scenarios; "
            "independent initialization and sampling",
        }
        (output / "training.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        env.close()
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_num_threads(threads)


class SB3Policy:
    def __init__(self, checkpoint: Path, encoder: ObservationEncoder, device: str = "cpu") -> None:
        from stable_baselines3 import PPO

        self.model = PPO.load(checkpoint, device=select_device(device))
        self.encoder = encoder

    def act(self, observation: Observation, env: RoundaboutEnv) -> int:
        action, _ = self.model.predict(self.encoder.encode(observation), deterministic=True)
        return int(np.asarray(action).item())
