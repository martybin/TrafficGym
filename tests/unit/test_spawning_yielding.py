"""Conservative body placement and analytic circulation-gap decisions."""

import math
from dataclasses import replace

import pytest

from trafficgym.core.geometry import unit_vector
from trafficgym.roads.roundabout import ARMS, build_roundabout
from trafficgym.roads.routing import roundabout_route
from trafficgym.traffic.behavior import DriverConfig
from trafficgym.traffic.spawning import enclosing_circle, make_spawn_vehicle, spawn_is_clear
from trafficgym.traffic.yielding import merge_is_blocked
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig


def test_spawn_circle_contains_body_and_rejects_touching_or_overlapping_circles() -> None:
    vehicle = Vehicle("ego", state=VehicleState(x=1, y=2, heading=0.7))
    center, radius = enclosing_circle(vehicle)
    assert all(
        point.distance_to(center) == pytest.approx(radius) for point in vehicle.body_corners()
    )
    other = replace(
        vehicle, vehicle_id="other", state=replace(vehicle.state, x=vehicle.state.x + 2 * radius)
    )
    assert not spawn_is_clear(vehicle, [vehicle])
    assert not spawn_is_clear(vehicle, [other])
    far = replace(other, state=replace(other.state, x=other.state.x + 3))
    assert spawn_is_clear(vehicle, [far], clearance=2)


@pytest.mark.parametrize("origin", ARMS)
def test_entire_spawn_body_fits_in_incoming_segment(origin: str) -> None:
    scene = build_roundabout()
    destination = next(arm for arm in ARMS if arm != origin)
    route = roundabout_route(scene, origin, destination)
    config = VehicleConfig()
    vehicle = make_spawn_vehicle(scene, route, "ego", config)
    lane = scene.network.lanes[route.lane_ids[0]]
    for corner in vehicle.body_corners():
        local = lane.project(corner)
        assert 0 <= local.longitudinal <= lane.length
        assert abs(local.lateral) <= lane.width / 2
    for station in (-1, lane.length, math.nan):
        with pytest.raises(ValueError):
            make_spawn_vehicle(scene, route, "bad", config, longitudinal=station)
    with pytest.raises(ValueError):
        make_spawn_vehicle(scene, route, "wide", VehicleConfig(width=10))


@pytest.mark.parametrize("origin", ARMS)
def test_yield_detects_approaching_and_clearing_ring_traffic_across_angle_wrap(origin: str) -> None:
    scene = build_roundabout()
    merge = scene.network.lanes[scene.approaches[origin].entry].end
    relative = merge - scene.config.center
    angle = math.atan2(relative.y, relative.x)

    def circulating(offset: float) -> Vehicle:
        phi = angle + offset
        point = scene.config.center + unit_vector(phi) * scene.config.circulating_radius
        return Vehicle(
            "ring",
            state=VehicleState(x=point.x, y=point.y, heading=phi + math.pi / 2, velocity=6),
            current_lane=f"ring.{origin}.circulate",
        )

    assert merge_is_blocked(scene, origin, [circulating(-0.3)], DriverConfig())
    assert merge_is_blocked(scene, origin, [circulating(0.05)], DriverConfig())
    assert not merge_is_blocked(scene, origin, [circulating(-math.pi)], DriverConfig())
    incoming = replace(circulating(-0.3), current_lane=scene.approaches[origin].incoming)
    assert not merge_is_blocked(scene, origin, [incoming], DriverConfig())
