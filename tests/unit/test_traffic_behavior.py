"""IDM limiting cases, bumper spacing, and seeded random driving."""

import math
import random
from collections.abc import Callable

import pytest

from trafficgym.traffic.behavior import DriverConfig, Leader, RandomDriver, RuleBasedDriver
from trafficgym.vehicles.dynamics import bicycle_step
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle


def test_idm_free_acceleration_equilibrium_and_obstacle_braking() -> None:
    driver = RuleBasedDriver()
    assert driver.acceleration(Vehicle("car"), 6) == 3
    cruising = Vehicle("car", state=VehicleState(velocity=6))
    assert driver.acceleration(cruising, 6) == 0
    assert driver.acceleration(cruising, 6, Leader(5, 0)) == -6
    assert driver.acceleration(cruising, 6, Leader(-1, 0)) == -6
    stopped = Vehicle("car")
    assert driver.acceleration(stopped, 6, Leader(2, 0)) == 0
    assert driver.acceleration(cruising, 6, Leader(20, 2)) < driver.acceleration(
        cruising, 6, Leader(20, 6)
    )


def test_idm_stops_behind_stationary_body_without_negative_gap() -> None:
    driver = RuleBasedDriver()
    vehicle = Vehicle("car", state=VehicleState(velocity=6))
    obstacle_rear = 35.0
    gaps = []
    for _ in range(600):
        gap = (
            obstacle_rear - vehicle.state.x - (vehicle.config.length - vehicle.config.rear_overhang)
        )
        gaps.append(gap)
        acceleration = driver.acceleration(vehicle, 6, Leader(gap, 0))
        vehicle = Vehicle(
            "car",
            state=bicycle_step(vehicle.state, VehicleControl(acceleration), vehicle.config, 1 / 30),
        )
    assert min(gaps) > 1.99
    assert vehicle.state.velocity < 0.01


def test_random_driver_is_seeded_and_returns_physical_requests() -> None:
    driver, vehicle = RandomDriver(), Vehicle("random")
    first, second = random.Random(42), random.Random(42)
    actions = [driver.sample_acceleration(vehicle, first) for _ in range(30)]
    assert actions == [driver.sample_acceleration(vehicle, second) for _ in range(30)]
    assert set(actions) == {-2, 0, 3}


@pytest.mark.parametrize(
    "factory",
    [
        lambda: DriverConfig(desired_speed=0),
        lambda: DriverConfig(time_headway=math.nan),
        lambda: DriverConfig(comfortable_braking=-1),
        lambda: DriverConfig(yield_time_gap=0),
        lambda: Leader(math.inf, 0),
        lambda: Leader(2, -1),
    ],
)
def test_invalid_behavior_parameters(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()
