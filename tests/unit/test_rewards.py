"""Reward units, bounded progress credit, event costs, and waiting exemptions."""

import math

import pytest

from trafficgym.rewards.roundabout import (
    RewardConfig,
    RewardTransition,
    legitimate_stop,
    progress_credit,
    reward_components,
)


def test_progress_credit_does_not_pay_for_cycles_or_repeated_regions() -> None:
    maximum, total = 0.0, 0.0
    credits = []
    for station in (10, 5, 10, 20, 0, 20, 100, 150, 90, 100):
        maximum, credit = progress_credit(station, maximum, 100)
        total += credit
        credits.append(credit)
    assert total == pytest.approx(1)
    assert credits == pytest.approx([0.1, 0, 0, 0.1, 0, 0, 0.8, 0, 0, 0])


def test_stationary_policy_loses_time_reward_but_necessary_wait_does_not() -> None:
    config = RewardConfig()
    ordinary = reward_components(RewardTransition(dt=1), config)
    yielding = reward_components(RewardTransition(dt=1, legitimate_wait=True), config)
    assert sum(ordinary.values()) == -0.05
    assert sum(yielding.values()) == 0
    assert not legitimate_stop(
        0, yield_required=True, line_gap=30, leader_gap=None, leader_speed=None, minimum_gap=2
    )
    assert legitimate_stop(
        0, yield_required=True, line_gap=2, leader_gap=None, leader_speed=None, minimum_gap=2
    )
    assert legitimate_stop(
        0, yield_required=False, line_gap=30, leader_gap=2, leader_speed=0, minimum_gap=2
    )
    assert not legitimate_stop(
        3, yield_required=True, line_gap=2, leader_gap=None, leader_speed=None, minimum_gap=2
    )


def test_time_scaled_costs_do_not_depend_on_physics_frequency() -> None:
    config = RewardConfig()
    values = []
    for frequency in (30, 60):
        values.append(
            sum(
                sum(
                    reward_components(
                        RewardTransition(
                            dt=1 / frequency, unsafe_fraction=0.5, overspeed_fraction=0.2
                        ),
                        config,
                    ).values()
                )
                for _ in range(frequency)
            )
        )
    assert values[0] == pytest.approx(values[1])
    assert values[0] == pytest.approx(-1.25)


def test_failure_costs_cannot_be_offset_by_one_route_of_progress() -> None:
    config = RewardConfig()
    for failure in ("collision", "offroad"):
        parts = reward_components(
            RewardTransition(dt=0.2, progress_increment=1, **{failure: True}), config
        )
        assert sum(parts.values()) < 0
    events = reward_components(
        RewardTransition(dt=0.2, success=True, yield_violation=True, acceleration_change=9), config
    )
    assert events["destination"] == 100
    assert events["yield_violation"] == -5
    assert events["jerk"] == -0.02


def test_invalid_reward_values_are_rejected() -> None:
    with pytest.raises(ValueError):
        RewardConfig(collision_penalty=-1)
    with pytest.raises(ValueError):
        RewardConfig(time_penalty=math.nan)
    with pytest.raises(ValueError):
        reward_components(RewardTransition(dt=0), RewardConfig())
    with pytest.raises(ValueError):
        reward_components(RewardTransition(dt=1, progress_increment=math.nan), RewardConfig())
