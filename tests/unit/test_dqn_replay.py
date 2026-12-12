"""Replay ownership, ring eviction, deterministic samples, and numerical validation."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from trafficgym.training.config import DQNConfig
from trafficgym.training.replay import ReplayBuffer


def test_ring_buffer_owns_data_and_replays_rng_state() -> None:
    replay = ReplayBuffer(3, 2, 10)
    for index in range(5):
        state = np.full(2, index, dtype=np.float32)
        replay.add(state, index % 4, index, state + 1, False, index == 4, 0.99)
        state[:] = -999
    assert len(replay) == 3
    data = replay.state_dict()
    restored = ReplayBuffer(3, 2, 999)
    restored.load_state_dict(data)
    first, second = replay.sample(3), restored.sample(3)
    assert set(first.rewards) == {2, 3, 4}
    for name in first.__dataclass_fields__:
        assert np.array_equal(getattr(first, name), getattr(second, name))
    first.states[:] = -999
    assert (replay.states >= 0).all()
    assert data["position"] == 2


def test_terminal_and_timeout_flags_are_stored_independently() -> None:
    replay = ReplayBuffer(2, 1, 0)
    state = np.zeros(1, dtype=np.float32)
    replay.add(state, 1, 1, state + 0.5, True, False, 0.99)
    replay.add(state, 1, 1, state + 1, False, True, math.sqrt(0.99))
    batch = replay.sample(2)
    assert batch.terminated.sum() == batch.truncated.sum() == 1
    assert batch.next_states[batch.truncated][0, 0] == 1
    assert batch.discounts[batch.truncated][0] == pytest.approx(math.sqrt(0.99))


def test_replay_rejects_bad_values_without_adding_a_transition() -> None:
    replay = ReplayBuffer(3, 1, 0)
    state = np.zeros(1, dtype=np.float32)
    for reward in (math.nan, math.inf, 1e100):
        with pytest.raises(ValueError):
            replay.add(state, 0, reward, state, False, False, 0.99)
    with pytest.raises(ValueError):
        replay.add(state, True, 0, state, False, False, 0.99)
    with pytest.raises(ValueError):
        replay.sample(1)
    assert len(replay) == 0
    replay.add(state, 0, 0, state, False, False, 0.99)
    data = replay.state_dict()
    data["discounts"][0] = 2
    with pytest.raises(ValueError):
        ReplayBuffer(3, 1, 0).load_state_dict(data)


def test_epsilon_schedule_clamps_at_both_ends() -> None:
    config = DQNConfig(epsilon_decay_steps=100)
    assert config.epsilon(0) == 1 and config.epsilon(-1) == 1
    assert config.epsilon(50) == pytest.approx(0.525)
    assert config.epsilon(1000) == pytest.approx(0.05)


@pytest.mark.parametrize(
    "changes",
    [
        {"gamma": 0},
        {"learning_rate": math.nan},
        {"batch_size": 50001},
        {"epsilon_end": 2},
        {"train_frequency": 0},
        {"hidden_sizes": (0,)},
    ],
)
def test_invalid_dqn_config(changes: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError)):
        replace(DQNConfig(), **changes)
