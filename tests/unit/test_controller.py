"""Pure Pursuit geometry and tracking-path contracts, without a graphics backend."""

import math

import pytest

from trafficgym.core.geometry import Vec2
from trafficgym.roads.lane import CircularLane, StraightLane
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.vehicles.controller import LanePath, PurePursuitController, manual_control
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import VehicleConfig


@pytest.mark.parametrize("direction", [-1, 1])
def test_pure_pursuit_circle_steering_matches_known_curvature(direction: int) -> None:
    lane = CircularLane(
        lane_id="circle", center=Vec2(0, 0), radius=20, start_angle=0, sweep=direction * math.tau
    )
    controller = PurePursuitController(LanePath((lane,), closed=True))
    config = VehicleConfig()
    state = VehicleState(x=20, heading=direction * math.pi / 2, velocity=6)
    assert controller.steering(state, config) == pytest.approx(
        direction * math.atan(config.wheelbase / 20)
    )


@pytest.mark.parametrize("offset", [-2.0, 2.0])
def test_controller_steers_toward_straight_centerline(offset: float) -> None:
    lane = StraightLane(lane_id="straight", start_point=Vec2(0, 0), end_point=Vec2(100, 0))
    controller = PurePursuitController(LanePath((lane,)))
    steering = controller.steering(VehicleState(x=10, y=offset), VehicleConfig())
    assert steering * offset < 0
    assert abs(steering) <= VehicleConfig().max_steering_angle
    assert controller.steering(VehicleState(x=100), VehicleConfig()) == 0


def test_explicit_path_samples_across_connection_and_clamps_endpoints() -> None:
    first = StraightLane(lane_id="first", start_point=Vec2(0, 0), end_point=Vec2(10, 0))
    second = StraightLane(lane_id="second", start_point=Vec2(10, 0), end_point=Vec2(20, 0))
    path = LanePath((first, second))
    assert path.position(-3) == Vec2(0, 0)
    assert path.position(12) == Vec2(12, 0)
    assert path.position(200) == Vec2(20, 0)
    projection = path.project(Vec2(12, 1))
    assert projection.lane_index == 1
    assert projection.distance_along == pytest.approx(12)
    assert projection.lateral == pytest.approx(1)
    with pytest.raises(ValueError):
        LanePath(())
    with pytest.raises(ValueError):
        LanePath((second, first))
    with pytest.raises(ValueError):
        LanePath((first, second), closed=True)


def test_forbidden_network_connections_are_rejected() -> None:
    scene = build_roundabout()
    with pytest.raises(ValueError):
        LanePath.from_network(scene.network, ("east.incoming", "west.outgoing"))


def test_manual_inputs_have_deterministic_conflict_resolution() -> None:
    config = VehicleConfig()
    neutral = manual_control(config)
    assert neutral.acceleration == neutral.steering_angle == 0
    assert manual_control(config, accelerate=True).acceleration == config.max_acceleration
    assert manual_control(config, accelerate=True, brake=True).acceleration == -config.max_braking
    assert manual_control(config, left=True).steering_angle == config.max_steering_angle
    assert manual_control(config, right=True).steering_angle == -config.max_steering_angle
    assert manual_control(config, right=True, left=True).steering_angle == 0


def test_cruise_target_and_steering_limits() -> None:
    lane = StraightLane(lane_id="straight", start_point=Vec2(0, 0), end_point=Vec2(100, 0))
    controller = PurePursuitController(LanePath((lane,)))
    config = VehicleConfig(max_steering_angle=0.05)
    action = controller.control(VehicleState(x=10, y=2), config)
    assert action.acceleration == config.max_acceleration
    assert action.steering_angle == -config.max_steering_angle
    assert (
        controller.control(VehicleState(velocity=10), config, target_speed=0).acceleration
        == -config.max_braking
    )
    for speed in (-1, 16, math.nan):
        with pytest.raises(ValueError):
            controller.control(VehicleState(), config, target_speed=speed)
