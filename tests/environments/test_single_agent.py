"""Gymnasium contract, seeded state transitions, terminal semantics, and spaces."""

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium", reason="Install env extra for Gymnasium tests")
from gymnasium.error import ResetNeeded  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.core.collision import OrientedBox, StaticObstacle  # noqa: E402
from trafficgym.core.geometry import Vec2  # noqa: E402
from trafficgym.environments import ENV_ID  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.environments.single_agent import RoundaboutEnv  # noqa: E402
from trafficgym.roads.roundabout import ARMS, RoundaboutConfig, build_roundabout  # noqa: E402
from trafficgym.vehicles.sensors import LidarConfig  # noqa: E402


def empty_config(**kwargs: Any) -> RoundaboutEnvConfig:
    return RoundaboutEnvConfig(background_vehicles=0, spawn_rate=0, **kwargs)


def test_official_checker_registered_environment() -> None:
    env = gym.make(ENV_ID)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_spaces_masks_copies_and_synchronous_background() -> None:
    env = RoundaboutEnv()
    first, info = env.reset(seed=42)
    assert env.traffic.stats.active == 4
    assert first["ego"].shape == (28,)
    assert first["neighbors"].shape == (8, 6)
    assert first["neighbor_mask"].dtype == np.bool_
    assert first["lidar_mask"].dtype == np.bool_
    assert env.observation_space.contains(first)
    original = {key: value.copy() for key, value in first.items()}
    background = {
        key: value for key, value in env.traffic.vehicles.items() if key != env.ego.vehicle_id
    }
    next_obs, reward, terminated, truncated, info = env.step(1)
    assert (
        isinstance(reward, float) and isinstance(terminated, bool) and isinstance(truncated, bool)
    )
    assert reward == pytest.approx(sum(info["reward_components"].values()))
    assert info["physics_steps"] == 6 and info["elapsed_time"] == pytest.approx(0.2)
    assert env.ego.state.velocity == pytest.approx(0.6)
    assert all(
        env.traffic.vehicles[key].state != vehicle.state for key, vehicle in background.items()
    )
    assert all(np.array_equal(first[key], value) for key, value in original.items())
    for array in next_obs.values():
        assert np.isfinite(array).all()
    first["ego"][0] = 100
    assert env.ego.state.velocity == pytest.approx(0.6)
    env.close()


@pytest.mark.parametrize(
    "action,initial_speed,expected", [(0, 3, 3), (1, 3, 3.6), (2, 3, 2.4), (3, 3, 1.8)]
)
def test_discrete_acceleration_is_held_for_six_physics_ticks(
    action: int, initial_speed: float, expected: float
) -> None:
    env = RoundaboutEnv(empty_config())
    env.reset(
        seed=2, options={"origin": "east", "destination": "north", "initial_speed": initial_speed}
    )
    env.step(action)
    assert env.ego.state.velocity == pytest.approx(expected)
    assert env.traffic.clock.steps == 6
    env.close()


def test_seeded_replay_and_reset_without_seed_continues_rng() -> None:
    env = RoundaboutEnv(replace(RoundaboutEnvConfig(), lidar=LidarConfig(noise_std=0.1)))
    first, first_info = env.reset(seed=123)
    trajectory = [env.step(action) for action in (1, 0, 2, 1)]
    again, again_info = env.reset(seed=123)
    assert first_info == again_info
    assert all(np.array_equal(first[key], again[key]) for key in first)
    replay = [env.step(action) for action in (1, 0, 2, 1)]
    for a, b in zip(trajectory, replay, strict=True):
        assert a[1:] == b[1:]
        assert all(np.array_equal(a[0][key], b[0][key]) for key in a[0])
    _, new_info = env.reset()
    assert new_info["scenario_seed"] != first_info["scenario_seed"]
    env.close()


def test_overspeed_cost_uses_actual_speed_and_elapsed_time() -> None:
    env = RoundaboutEnv(empty_config())
    limit = env.scene.config.speed_limit
    env.reset(seed=3, options={"origin": "east", "destination": "north", "initial_speed": limit})
    _, _, terminated, truncated, info = env.step(1)
    dt = env.config.simulation.dt
    expected = (
        -sum(
            (limit + env.config.vehicle.max_acceleration * tick * dt) / limit - 1
            for tick in range(1, info["physics_steps"] + 1)
        )
        * dt
    )
    assert not terminated and not truncated
    assert info["reward_components"]["overspeed"] == pytest.approx(expected)
    assert info["reward_components"]["destination"] == 0
    env.close()


def test_timeout_partial_action_bootstrap_state_and_reset_needed() -> None:
    env = RoundaboutEnv(empty_config(simulation=SimulationConfig(episode_duration=0.1)))
    with pytest.raises(ResetNeeded):
        env.step(1)
    env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(1)
    assert not terminated and truncated
    assert info["outcome"] == "timeout" and not info["is_success"]
    assert info["physics_steps"] == 3
    assert env.ego.state.velocity == pytest.approx(0.3)
    assert obs["ego"][0] == pytest.approx(0.3 / env.config.vehicle.max_speed)
    assert info["reward_components"]["destination"] == 0
    assert math.isfinite(reward)
    with pytest.raises(ResetNeeded):
        env.step(1)
    env.close()


@pytest.mark.parametrize("origin,destination", [(a, b) for a in ARMS for b in ARMS if a != b])
def test_success_routes_terminal_observation_and_once_only_bonus(
    origin: str, destination: str
) -> None:
    env = RoundaboutEnv(
        empty_config(
            roundabout=RoundaboutConfig(road_length=10),
            simulation=SimulationConfig(episode_duration=60),
            lidar=None,
        )
    )
    env.reset(seed=7, options={"origin": origin, "destination": destination})
    total_credit = 0.0
    for _ in range(300):
        obs, reward, terminated, truncated, info = env.step(1 if env.ego.state.velocity < 4 else 0)
        total_credit += info["reward_components"]["progress"]
        if terminated or truncated:
            break
    assert terminated and not truncated, info
    assert info["is_success"] and info["outcome"] == "success"
    assert info["reward_components"]["destination"] == 100
    assert env.ego.vehicle_id not in env.traffic.vehicles
    assert env.ego.vehicle_id in env.traffic.last_completed_vehicles
    assert env.observation_space.contains(obs)
    assert total_credit <= 1 + 1e-10
    assert info["current_lane"] == f"{destination}.outgoing"
    with pytest.raises(ResetNeeded):
        env.step(0)
    env.close()


def test_collision_terminates_early_and_wins_over_time_limit() -> None:
    scene = build_roundabout()
    lane = scene.network.lanes["east.incoming"]
    point = lane.position(0.9)
    # Ego points west. The obstacle's right edge is 5 cm ahead of its front bumper.
    obstacle = StaticObstacle("block", OrientedBox(Vec2(point.x - 3.6 - 0.05 - 0.5, point.y), 1, 1))
    env = RoundaboutEnv(
        empty_config(simulation=SimulationConfig(episode_duration=1 / 30)), obstacles=(obstacle,)
    )
    env.reset(seed=5, options={"origin": "east", "destination": "north", "initial_speed": 6})
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert info["outcome"] == "collision"
    assert info["collision"] and info["physics_steps"] == 1
    assert info["reward_components"]["collision"] == -100
    assert info["reward_components"]["destination"] == 0
    assert reward < -99
    assert env.observation_space.contains(obs)
    env.close()


def test_whole_body_offroad_is_terminal() -> None:
    env = RoundaboutEnv(
        empty_config(roundabout=RoundaboutConfig(road_length=10, lane_width=1.9), lidar=None)
    )
    env.reset(seed=5, options={"origin": "east", "destination": "north", "initial_speed": 4})
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(0)
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info["outcome"] == "offroad" and info["offroad"]
    assert info["reward_components"]["offroad"] == -50
    env.close()


@pytest.mark.parametrize("action", [-1, 4, 0.5, True, np.array([1])])
def test_invalid_action_does_not_advance_simulation(action: Any) -> None:
    env = RoundaboutEnv(empty_config())
    env.reset(seed=1)
    before = env.ego
    with pytest.raises(ValueError):
        env.step(action)
    assert env.ego == before and env.traffic.clock.steps == 0
    env.close()


@pytest.mark.parametrize(
    "options",
    [
        {"origin": "bad"},
        {"origin": "east", "destination": "east"},
        {"initial_speed": math.nan},
        {"spawn_longitudinal": -1},
        {"unknown": 0},
    ],
)
def test_invalid_reset_options(options: dict[str, Any]) -> None:
    env = RoundaboutEnv(empty_config())
    with pytest.raises(ValueError):
        env.reset(seed=1, options=options)
    env.close()


def test_headless_environment_never_imports_pygame_or_learning_frameworks(tmp_path: Path) -> None:
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    script = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'pygame','torch','pettingzoo'}:
            raise ImportError(fullname)
        return None
sys.meta_path.insert(0,Block())
from trafficgym.environments.single_agent import RoundaboutEnv
env=RoundaboutEnv()
env.reset(seed=42)
env.step(1)
assert env.render() is None
env.close()
"""
    subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
