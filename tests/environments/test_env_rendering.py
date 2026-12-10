"""Gym rendering/standard wrappers, without changing simulation or observation RNGs."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium", reason="Install env extra for environment checks")
pygame = pytest.importorskip("pygame", reason="Install render extra for environment render checks")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.environments import ENV_ID  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.environments.single_agent import RoundaboutEnv  # noqa: E402
from trafficgym.vehicles.sensors import LidarConfig  # noqa: E402


def test_rgb_array_isolated_copy_and_render_does_not_consume_sensor_rng() -> None:
    config = RoundaboutEnvConfig(lidar=LidarConfig(noise_std=0.2))
    first, second = RoundaboutEnv(config, render_mode="rgb_array"), RoundaboutEnv(config)
    first.reset(seed=19)
    second.reset(seed=19)
    assert not pygame.display.get_init()
    frame = first.render()
    assert frame is not None
    assert frame.shape == (900, 1000, 3) and frame.dtype == np.uint8
    frame[:] = 0
    fresh = first.render()
    assert fresh is not None and np.any(fresh)
    assert first.traffic.clock.steps == 0
    a, b = first.step(1), second.step(1)
    assert a[1:] == b[1:]
    assert all(np.array_equal(a[0][key], b[0][key]) for key in a[0])
    first.close()
    second.close()
    first.close()


def test_registered_checker_including_human_dummy_and_rgb_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    config = RoundaboutEnvConfig(
        simulation=SimulationConfig(physics_frequency=30, policy_frequency=30)
    )
    env = gym.make(ENV_ID, config=config)
    check_env(env.unwrapped)
    env.close()


def test_flatten_wrapper_and_vectorized_independent_environments() -> None:
    config = RoundaboutEnvConfig(simulation=SimulationConfig(episode_duration=0.1))
    flat = gym.wrappers.FlattenObservation(gym.make(ENV_ID, config=config))
    observation, _ = flat.reset(seed=2)
    assert observation.shape == (148,)
    assert flat.observation_space.contains(observation)
    flat.close()
    vector = gym.vector.SyncVectorEnv([lambda: gym.make(ENV_ID, config=config)] * 2)
    observations, _ = vector.reset(seed=5)
    assert observations["ego"].shape == (2, 28)
    _, _, terminated, truncated, _ = vector.step(np.array([1, 0], dtype=np.int64))
    assert not terminated.any() and truncated.all()
    vector.close()
