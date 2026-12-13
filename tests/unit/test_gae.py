"""Independent numeric evidence for two different GAE boundary masks."""

from typing import Any, cast

import numpy as np
import pytest

from trafficgym.training.rollout import RolloutBuffer, RolloutTransition, generalized_advantages


def test_timeout_bootstraps_final_value_without_next_episode_advantage_leakage() -> None:
    advantages, returns = generalized_advantages(
        np.array([1, 100], np.float32),
        np.array([2, 0], np.float32),
        np.array([10, 999], np.float32),
        np.array([False, True]),
        np.array([True, False]),
        np.array([0.9, 0.9], np.float32),
        np.array([0.8, 0.8], np.float32),
    )
    assert advantages.tolist() == pytest.approx([8, 100])
    assert returns.tolist() == pytest.approx([10, 100])


def test_terminal_and_rollout_cutoff_have_different_bootstrap_rules() -> None:
    advantages, _ = generalized_advantages(
        np.array([1, 2], np.float32),
        np.array([3, 4], np.float32),
        np.array([4, 5], np.float32),
        np.array([False, False]),
        np.array([False, False]),
        np.array([0.9, 0.9], np.float32),
        np.array([0.8, 0.8], np.float32),
    )
    assert advantages[1] == pytest.approx(2.5)
    assert advantages[0] == pytest.approx(1.6 + 0.9 * 0.8 * 2.5)
    terminal, _ = generalized_advantages(
        np.array([1], np.float32),
        np.array([3], np.float32),
        np.array([999], np.float32),
        np.array([True]),
        np.array([False]),
        np.array([0.99], np.float32),
        np.array([0.95], np.float32),
    )
    assert terminal[0] == -2


def test_duration_discount_and_trace_decay_use_actual_fractional_interval() -> None:
    a, _ = generalized_advantages(
        np.array([1], np.float32),
        np.array([0], np.float32),
        np.array([10], np.float32),
        np.array([False]),
        np.array([True]),
        np.array([0.99**0.5], np.float32),
        np.array([0.95**0.5], np.float32),
    )
    assert a[0] == pytest.approx(1 + 10 * 0.99**0.5)


def test_on_policy_buffer_owns_states_consumes_and_rejects_stale_overflow() -> None:
    rollout = RolloutBuffer(1, 2)
    state = np.array([1, 2], np.float32)
    item = RolloutTransition(state, 1, 1, 0, 1, -1, False, False, 0.9, 0.8)
    rollout.add(item)
    state[:] = 99
    with pytest.raises(ValueError):
        rollout.add(item)
    batch = rollout.consume()
    assert batch.states[0].tolist() == [1, 2] and len(rollout) == 0
    with pytest.raises(ValueError):
        rollout.consume()


def test_gae_rejects_nonfinite_or_wrong_flag_shapes() -> None:
    f = np.zeros(1, np.float32)
    with pytest.raises(ValueError):
        generalized_advantages(f + np.nan, f, f, np.array([False]), np.array([False]), f, f)
    with pytest.raises(ValueError):
        generalized_advantages(f, f, f, cast(Any, f), np.array([False]), f, f)
