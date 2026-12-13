"""Real optional SB3 comparison without seed leakage or terminal-state mixing."""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3", reason="Install compare extra for SB3 checks")
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.training.observations import ObservationEncoder  # noqa: E402
from trafficgym.training.ppo_config import PPOConfig  # noqa: E402
from trafficgym.training.sb3_comparison import SB3Policy, SeededEncodedEnv, train_sb3  # noqa: E402


def test_sb3_autoreset_keeps_true_final_observation_and_cycles_training_seeds() -> None:
    config = RoundaboutEnvConfig(
        simulation=SimulationConfig(episode_duration=0.2),
        background_vehicles=0,
        spawn_rate=0,
        lidar=None,
    )
    wrapped = SeededEncodedEnv(config)
    vector = DummyVecEnv([lambda: wrapped])
    vector.seed(42)
    observation = vector.reset()
    assert wrapped._scenario_seed == 0
    following, _, done, info = vector.step(np.array([1]))
    assert isinstance(observation, np.ndarray) and isinstance(following, np.ndarray)
    assert done[0] and info[0]["TimeLimit.truncated"]
    assert following[0, 0] == 0
    assert info[0]["terminal_observation"][0] == pytest.approx(0.6 / 15)
    assert wrapped._scenario_seed == 1 and observation.shape == following.shape
    vector.close()
    with pytest.raises(ValueError, match="aligned"):
        SeededEncodedEnv(replace(config, simulation=SimulationConfig(episode_duration=0.1)))


def test_real_sb3_smoke_save_reload_and_budget_guards(tmp_path: Path) -> None:
    config = RoundaboutEnvConfig(
        simulation=SimulationConfig(episode_duration=0.2),
        background_vehicles=0,
        spawn_rate=0,
        lidar=None,
    )
    ppo = PPOConfig(hidden_sizes=(8,), rollout_steps=4, batch_size=2, epochs=1)
    python_state = random.getstate()
    result = train_sb3(config, ppo, 8, tmp_path / "run", tensorboard=False)
    assert result["steps"] == 8 and len(result["episode_records"]) == 8
    assert random.getstate() == python_state
    policy = SB3Policy(tmp_path / "run/model.zip", ObservationEncoder(8, 0))
    env = SeededEncodedEnv(config)
    observation, _ = env.env.reset(seed=10000)
    assert policy.act(observation, env.env) in range(4)
    env.close()
    with pytest.raises(ValueError, match="divisible"):
        train_sb3(config, ppo, 7, tmp_path / "bad", tensorboard=False)
