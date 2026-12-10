"""Analytic motion and convergence checks for the rear-axle bicycle model."""

import math
from collections.abc import Callable

import pytest

from trafficgym.vehicles.dynamics import bicycle_step
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig


@pytest.mark.parametrize("heading", [0.0, math.pi / 2, -math.pi / 3])
def test_constant_velocity_matches_analytic_straight_line(heading: float) -> None:
    state = VehicleState(x=2, y=-3, heading=heading, velocity=6)
    config = VehicleConfig()
    for _ in range(300):
        state = bicycle_step(state, VehicleControl(), config, 1 / 30)
    assert state.x == pytest.approx(2 + 60 * math.cos(heading), abs=1e-10)
    assert state.y == pytest.approx(-3 + 60 * math.sin(heading), abs=1e-10)
    assert state.heading == pytest.approx(heading)
    assert state.velocity == 6


def _accelerated_position(dt: float) -> tuple[float, float]:
    state = VehicleState()
    for _ in range(round(2 / dt)):
        state = bicycle_step(state, VehicleControl(acceleration=2), VehicleConfig(), dt)
    return state.x, state.velocity


def test_acceleration_converges_to_analytic_solution_at_first_order() -> None:
    # x(t)=a*t^2/2=4 m, v(t)=a*t=4 m/s at t=2 seconds.
    coarse, speed = _accelerated_position(1 / 30)
    fine, fine_speed = _accelerated_position(1 / 60)
    assert speed == pytest.approx(4)
    assert fine_speed == pytest.approx(4)
    assert abs(coarse - 4) < 0.07
    assert abs(coarse - 4) / abs(fine - 4) == pytest.approx(2, rel=1e-8)


def test_braking_stops_without_reverse_and_converges_to_stopping_distance() -> None:
    def stopping_position(dt: float) -> float:
        state = VehicleState(velocity=6)
        positions = [state.x]
        for _ in range(round(3 / dt)):
            state = bicycle_step(state, VehicleControl(acceleration=-3), VehicleConfig(), dt)
            assert 0 <= state.velocity <= 6
            positions.append(state.x)
        assert state.velocity == 0
        assert state.acceleration == 0
        assert positions == sorted(positions)
        assert positions[-1] == positions[-2]
        return state.x

    # Continuous stopping distance is v0^2/(2*b)=6 m.
    coarse, fine = stopping_position(1 / 30), stopping_position(1 / 60)
    assert abs(coarse - 6) < 0.11
    assert abs(coarse - 6) / abs(fine - 6) == pytest.approx(2, rel=1e-8)


@pytest.mark.parametrize("direction", [-1, 1])
def test_constant_steering_converges_to_analytic_circle(direction: int) -> None:
    config = VehicleConfig()
    radius, speed, duration = 20.0, 6.0, 10.0
    steering = direction * math.atan(config.wheelbase / radius)
    angle = direction * speed * duration / radius
    expected_x = direction * radius * math.sin(angle)
    expected_y = direction * radius * (1 - math.cos(angle))
    errors = []
    for dt in (1 / 30, 1 / 60):
        state = VehicleState(velocity=speed)
        for _ in range(round(duration / dt)):
            state = bicycle_step(state, VehicleControl(steering_angle=steering), config, dt)
        errors.append(math.hypot(state.x - expected_x, state.y - expected_y))
        assert state.heading == pytest.approx(angle, abs=1e-10)
    assert errors[0] < 0.21
    assert errors[0] / errors[1] == pytest.approx(2, rel=1e-4)


def test_control_clipping_speed_saturation_and_stationary_steering() -> None:
    config = VehicleConfig()
    state = VehicleState(velocity=14.9)
    updated = bicycle_step(state, VehicleControl(100, 100), config, 0.1)
    assert updated.velocity == 15
    assert updated.acceleration == pytest.approx(1)
    assert updated.steering_angle == config.max_steering_angle
    saturated = bicycle_step(updated, VehicleControl(100, -100), config, 0.1)
    assert saturated.velocity == 15
    assert saturated.acceleration == 0
    stopped = bicycle_step(VehicleState(), VehicleControl(-100, 0.5), config, 1 / 30)
    assert (stopped.x, stopped.y, stopped.heading, stopped.velocity) == (0, 0, 0, 0)
    assert stopped.acceleration == 0
    assert state == VehicleState(velocity=14.9)


def test_heading_is_normalized_after_crossing_branch_cut() -> None:
    state = VehicleState(heading=math.pi - 0.001, velocity=10)
    updated = bicycle_step(state, VehicleControl(steering_angle=0.5), VehicleConfig(), 1 / 30)
    assert -math.pi <= updated.heading < 0


@pytest.mark.parametrize("dt", [0.0, -0.1, math.nan, math.inf])
def test_invalid_timesteps_are_rejected(dt: float) -> None:
    with pytest.raises(ValueError):
        bicycle_step(VehicleState(), VehicleControl(), VehicleConfig(), dt)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: VehicleState(x=math.nan),
        lambda: VehicleState(velocity=-1),
        lambda: VehicleState(heading=math.inf),
        lambda: VehicleControl(math.nan),
        lambda: VehicleControl(steering_angle=math.inf),
        lambda: VehicleConfig(length=0),
        lambda: VehicleConfig(wheelbase=5),
        lambda: VehicleConfig(rear_overhang=-1),
        lambda: VehicleConfig(max_steering_angle=math.pi / 2),
        lambda: VehicleConfig(max_speed=math.inf),
        lambda: VehicleConfig(max_braking=0),
        lambda: Vehicle(vehicle_id=""),
        lambda: Vehicle(vehicle_id="bad", state=VehicleState(velocity=16)),
        lambda: Vehicle(vehicle_id="bad", state=VehicleState(acceleration=4)),
        lambda: Vehicle(vehicle_id="bad", state=VehicleState(steering_angle=1)),
    ],
)
def test_invalid_states_controls_and_configurations(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()


def test_body_geometry_is_consistent_with_rear_axle_reference() -> None:
    vehicle = Vehicle(vehicle_id="ego", state=VehicleState(x=-2, y=3, heading=math.pi / 2))
    points = vehicle.body_corners()
    assert max(p.x for p in points) - min(p.x for p in points) == pytest.approx(
        vehicle.config.width
    )
    assert max(p.y for p in points) - min(p.y for p in points) == pytest.approx(
        vehicle.config.length
    )
    assert min(p.y for p in points) == pytest.approx(3 - vehicle.config.rear_overhang)
    assert max(p.y for p in points) == pytest.approx(
        3 + vehicle.config.length - vehicle.config.rear_overhang
    )
