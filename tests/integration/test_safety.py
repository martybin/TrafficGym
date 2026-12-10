"""Continuous obstacle hits, pause response, and unchanged legacy dynamics."""

import math
from dataclasses import replace

import pytest

from trafficgym.core.collision import OrientedBox, StaticObstacle
from trafficgym.core.geometry import Vec2
from trafficgym.core.safety import SafetyConfig, SafetyMonitor
from trafficgym.core.simulation import VehicleSimulation
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.roads.surface import RoadSurface
from trafficgym.traffic.traffic_manager import TrafficConfig, TrafficManager
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle


@pytest.fixture(scope="module")
def road() -> RoadSurface:
    return RoadSurface(build_roundabout())


def test_swept_obstacle_hit_between_clear_endpoint_poses(road: RoadSurface) -> None:
    monitor = SafetyMonitor(
        road, obstacles=(StaticObstacle("block", OrientedBox(Vec2(50, 1.75), 1, 1)),)
    )
    before = Vehicle("ego", state=VehicleState(x=60, y=1.75, heading=math.pi))
    after = replace(before, state=replace(before.state, x=40))
    report = monitor.inspect({"ego": before}, {"ego": after}, time=1)
    assert len(report.contacts) == 1
    assert report.contacts[0].kind == "obstacle"
    assert not report.contacts[0].conservative
    assert 0 < report.contacts[0].time_fraction < 1
    assert report.offroad == ()


def test_contact_history_counts_entries_not_persistent_frames(road: RoadSurface) -> None:
    monitor = SafetyMonitor(road)
    first = Vehicle("a", state=VehicleState(x=60, y=1.75, heading=math.pi))
    second = replace(first, vehicle_id="b")
    snapshot = {"a": first, "b": second}
    for tick in range(3):
        monitor.inspect(snapshot, snapshot, time=tick)
    assert len(monitor.events) == 1
    assert monitor.latest.affected_ids == frozenset({"a", "b"})
    separated = {"a": first, "b": replace(second, state=replace(second.state, x=80))}
    monitor.inspect(separated, separated, time=4)
    monitor.inspect(snapshot, snapshot, time=5)
    assert len(monitor.events) == 2
    monitor.reset()
    assert monitor.events == ()
    assert not monitor.latest.affected_ids


def test_pause_response_stops_catchup_and_reset_clears_diagnostics(road: RoadSurface) -> None:
    monitor = SafetyMonitor(
        road,
        SafetyConfig(response="pause"),
        obstacles=(StaticObstacle("block", OrientedBox(Vec2(54, 1.75), 1, 1)),),
    )
    vehicle = Vehicle("ego", state=VehicleState(x=60, y=1.75, heading=math.pi, velocity=10))
    simulation = VehicleSimulation(vehicle, monitor=monitor)
    performed = simulation.advance(1, VehicleControl())
    assert 0 < performed < 30
    assert performed == simulation.clock.steps
    assert simulation.clock.paused
    assert any(event.kind == "obstacle" for event in monitor.events)
    assert simulation.advance(10, VehicleControl()) == 0
    simulation.reset()
    assert simulation.monitor is monitor
    assert monitor.events == ()
    assert simulation.vehicle == vehicle
    assert simulation.clock.steps == 0


def test_offroad_detection_uses_whole_body_sweep(road: RoadSurface) -> None:
    monitor = SafetyMonitor(road)
    first = Vehicle("ego", state=VehicleState(x=60, y=1.75))
    outside = replace(first, state=replace(first.state, y=6))
    report = monitor.inspect({"ego": first}, {"ego": outside}, time=1)
    assert report.offroad == ("ego",)
    assert monitor.events[-1].kind == "offroad"


def test_monitoring_without_response_preserves_seeded_traffic(road: RoadSurface) -> None:
    config = TrafficConfig(seed=31)
    plain = TrafficManager(road.scene, config)
    monitored = TrafficManager(road.scene, config, monitor=SafetyMonitor(road))
    for _ in range(120):
        plain.step()
        monitored.step()
    assert plain.participants == monitored.participants
    assert plain.stats == monitored.stats
    monitor = monitored.monitor
    assert monitor is not None
    monitored.reset()
    assert monitored.monitor is monitor
    assert monitor.events == ()


def test_spawn_rejects_static_obstacle_and_offroad_bodies(road: RoadSurface) -> None:
    lane = road.scene.network.lanes["east.incoming"]
    point = lane.position(0.9)
    candidate = Vehicle("spawn", state=VehicleState(x=point.x, y=point.y, heading=math.pi))
    monitor = SafetyMonitor(
        road, obstacles=(StaticObstacle("blocked-spawn", OrientedBox.from_vehicle(candidate)),)
    )
    manager = TrafficManager(
        road.scene, TrafficConfig(initial_vehicles=0, spawn_rate=0), monitor=monitor
    )
    assert manager.spawn("east", "north") is None
    assert manager.stats.blocked_spawns == 1
    assert manager.spawn("north", "west") is not None
    outside = replace(candidate, state=replace(candidate.state, y=100))
    assert not monitor.spawn_is_clear(outside)


def test_obstacle_ids_and_snapshot_identity_are_validated(road: RoadSurface) -> None:
    obstacle = StaticObstacle("block", OrientedBox(Vec2(60, 1.75), 1, 1))
    with pytest.raises(ValueError):
        SafetyMonitor(road, obstacles=(obstacle, obstacle))
    monitor = SafetyMonitor(road)
    with pytest.raises(ValueError):
        monitor.inspect({}, {"wrong": Vehicle("ego")}, time=0)
