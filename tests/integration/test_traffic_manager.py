"""Seeded population management, synchronous updates, and completed route trips."""

import math
import random
from collections.abc import Callable
from dataclasses import replace

import pytest

from trafficgym.core.clock import SimulationConfig
from trafficgym.core.geometry import unit_vector
from trafficgym.roads.roundabout import ARMS, RoundaboutConfig, build_roundabout
from trafficgym.traffic.traffic_manager import TrafficConfig, TrafficManager
from trafficgym.vehicles.dynamics import bicycle_step
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle


def empty_manager() -> TrafficManager:
    return TrafficManager(build_roundabout(), TrafficConfig(initial_vehicles=0, spawn_rate=0))


def test_capacity_overlap_removal_and_identity_accounting() -> None:
    manager = empty_manager()
    first = manager.spawn("east", "north")
    assert first is not None
    assert manager.spawn("east", "west") is None
    assert manager.stats.blocked_spawns == 1
    manager.remove(first)
    second = manager.spawn("east", "west")
    assert second is not None and second != first
    assert (
        manager.stats.spawned
        == manager.stats.active + manager.stats.completed + manager.stats.removed
    )
    with pytest.raises(KeyError):
        manager.remove("missing")
    with pytest.raises(TypeError):
        manager.vehicles["bad"] = Vehicle("bad")  # type: ignore[index]
    limited = TrafficManager(
        build_roundabout(), TrafficConfig(max_vehicles=1, initial_vehicles=0, spawn_rate=0)
    )
    assert limited.spawn("east", "west") is not None
    assert limited.spawn("north", "west") is None


def test_shared_lane_leader_gap_uses_front_and_rear_overhangs() -> None:
    manager = empty_manager()
    follower = manager.spawn("east", "north", longitudinal=10, velocity=3)
    leader = manager.spawn("east", "west", longitudinal=30, velocity=3)
    assert follower and leader
    snapshot = manager.participants
    observed = manager.leading_vehicle(snapshot[follower], snapshot)
    assert observed is not None
    assert observed.gap == pytest.approx(20 - 3.6 - 0.9)
    assert observed.velocity == 3
    assert manager.leading_vehicle(snapshot[leader], snapshot) is None


def test_all_decisions_use_the_pre_step_snapshot() -> None:
    manager = empty_manager()
    manager.spawn("east", "north", longitudinal=10, velocity=3)
    manager.spawn("east", "west", longitudinal=30, velocity=3)
    snapshot = dict(manager.participants)
    reversed_snapshot = dict(reversed(tuple(snapshot.items())))
    controls = {key: manager.control_for(value, snapshot) for key, value in snapshot.items()}
    assert controls == {
        key: manager.control_for(value, reversed_snapshot)
        for key, value in reversed_snapshot.items()
    }
    expected = {
        key: bicycle_step(
            value.vehicle.state, controls[key], value.vehicle.config, manager.clock.config.dt
        )
        for key, value in snapshot.items()
    }
    manager.step()
    assert {key: vehicle.state for key, vehicle in manager.vehicles.items()} == expected


def test_rule_driver_brakes_for_ring_priority_until_committed() -> None:
    manager = empty_manager()
    key = manager.spawn("east", "north")
    assert key
    ego = manager.participants[key]
    entry = ego.path.lanes[1]
    station = 2.0
    point = entry.position(station)
    vehicle = replace(
        ego.vehicle,
        state=VehicleState(x=point.x, y=point.y, heading=entry.heading(station), velocity=3),
        current_lane=entry.lane_id,
    )
    ego = replace(ego, vehicle=vehicle, progress=ego.path.lanes[0].length + station)
    merge = entry.end - manager.scene.config.center
    phi = math.atan2(merge.y, merge.x) - 0.3
    ring_position = (
        manager.scene.config.center + unit_vector(phi) * manager.scene.config.circulating_radius
    )
    ring = Vehicle(
        "ring",
        state=VehicleState(
            x=ring_position.x,
            y=ring_position.y,
            heading=phi + math.pi / 2,
            velocity=6,
        ),
        current_lane="ring.east.approach",
    )
    other = replace(ego, vehicle=ring)
    snapshot = {key: ego, "ring": other}
    assert manager.yielding(ego, snapshot)
    assert manager.control_for(ego, snapshot).acceleration < 0
    assert manager.control_for(ego, {key: ego}).acceleration > 0
    assert not manager.yielding(replace(ego, committed=True), snapshot)


def test_yield_controller_stops_before_line_and_resumes_after_gap_opens() -> None:
    manager = empty_manager()
    key = manager.spawn("east", "north")
    assert key is not None
    ego = manager.participants[key]
    entry = ego.path.lanes[1]
    start = entry.position(0)
    ego = replace(
        ego,
        progress=ego.path.lanes[0].length,
        vehicle=replace(
            ego.vehicle,
            current_lane=entry.lane_id,
            state=VehicleState(x=start.x, y=start.y, heading=entry.heading(0), velocity=3),
        ),
    )
    merge = entry.end - manager.scene.config.center
    angle = math.atan2(merge.y, merge.x) - 0.1
    position = (
        manager.scene.config.center + unit_vector(angle) * manager.scene.config.circulating_radius
    )
    obstacle = replace(
        ego,
        vehicle=Vehicle(
            "circulating",
            state=VehicleState(x=position.x, y=position.y, heading=angle + math.pi / 2),
            current_lane="ring.east.approach",
        ),
    )
    for _ in range(600):
        action = manager.control_for(ego, {key: ego, "circulating": obstacle})
        state = bicycle_step(ego.vehicle.state, action, ego.vehicle.config, manager.clock.config.dt)
        projection = ego.path.project(state.position)
        ego = replace(
            ego, vehicle=replace(ego.vehicle, state=state), progress=projection.distance_along
        )
    front = ego.vehicle.config.length - ego.vehicle.config.rear_overhang
    gap = ego.merge_station - manager.scene.config.lane_width - ego.progress - front
    assert 1.99 <= gap <= 2.1
    assert ego.vehicle.state.velocity < 0.01
    for _ in range(240):
        action = manager.control_for(ego, {key: ego})
        state = bicycle_step(ego.vehicle.state, action, ego.vehicle.config, manager.clock.config.dt)
        ego = replace(
            ego,
            vehicle=replace(ego.vehicle, state=state),
            progress=ego.path.project(state.position).distance_along,
        )
    assert ego.progress > ego.merge_station + 5


def test_leader_is_seen_across_connected_lane_boundary() -> None:
    manager = empty_manager()
    key = manager.spawn("east", "north", longitudinal=76)
    assert key
    ego = manager.participants[key]
    entry = ego.path.lanes[1]
    point = entry.position(3)
    other = replace(
        ego,
        vehicle=Vehicle(
            "ahead",
            state=VehicleState(x=point.x, y=point.y, heading=entry.heading(3)),
            current_lane=entry.lane_id,
        ),
    )
    leader = manager.leading_vehicle(ego, {key: ego, "ahead": other})
    assert leader is not None
    assert leader.gap == pytest.approx(80 + 3 - 76 - 3.6 - 0.9)


def test_multiple_vehicles_enter_and_complete_different_trips() -> None:
    manager = TrafficManager(
        build_roundabout(RoundaboutConfig(road_length=30)),
        TrafficConfig(spawn_rate=0),
        SimulationConfig(episode_duration=60),
    )
    assert manager.stats.active == 4
    for _ in range(manager.clock.config.max_steps):
        manager.step()
        if manager.stats.active == 0:
            break
    assert manager.stats.completed == 4
    assert manager.stats.active == manager.stats.removed == 0
    assert {trip.origin for trip in manager.completed_trips} == set(ARMS)


@pytest.mark.parametrize("origin,destination", [(a, b) for a in ARMS for b in ARMS if a != b])
def test_each_route_is_driven_to_the_correct_destination(origin: str, destination: str) -> None:
    scene = build_roundabout(RoundaboutConfig(road_length=30))
    manager = TrafficManager(
        scene,
        TrafficConfig(initial_vehicles=0, spawn_rate=0),
        SimulationConfig(episode_duration=45),
    )
    key = manager.spawn(origin, destination)
    assert key
    for _ in range(manager.clock.config.max_steps):
        previous = manager.vehicles.get(key)
        manager.step()
        current = manager.vehicles.get(key)
        if previous is not None and current is not None:
            assert (
                previous.state.position.distance_to(current.state.position)
                <= current.config.max_speed * manager.clock.config.dt + 1e-10
            )
        if manager.completed_trips:
            break
    assert manager.stats.completed == 1
    assert manager.stats.active == 0
    record = manager.completed_trips[0]
    assert (record.origin, record.destination) == (origin, destination)
    assert record.vehicle_id == key
    assert record.travel_time > 0
    assert 0 <= record.waiting_time <= record.travel_time
    assert record.distance_travelled > 60


def test_seeded_replay_batching_and_rng_isolation() -> None:
    before = random.getstate()
    scene = build_roundabout()
    config = TrafficConfig(seed=13, random_driver_fraction=0.5, spawn_rate=0.5)
    first, second = TrafficManager(scene, config), TrafficManager(scene, config)
    for _ in range(60):
        first.advance(0.1)
    for _ in range(360):
        second.advance(1 / 60)
    assert first.clock.steps == second.clock.steps == 180
    assert first.participants == second.participants
    assert first.stats == second.stats
    remembered = dict(first.participants)
    first.reset()
    for _ in range(180):
        first.step()
    assert first.participants == remembered
    assert random.getstate() == before
    different = TrafficManager(scene, replace(config, seed=14))
    assert tuple(p.route for p in different.participants.values()) != tuple(
        p.route for p in TrafficManager(scene, config).participants.values()
    )


def test_pause_single_step_and_arrival_rate() -> None:
    manager = TrafficManager(build_roundabout(), TrafficConfig(initial_vehicles=0, spawn_rate=1))
    manager.clock.pause()
    assert manager.advance(10) == 0
    manager.step()
    assert manager.clock.steps == 0
    manager.step(force=True)
    assert manager.clock.paused and manager.clock.steps == 1
    manager.clock.resume()
    manager.advance(29 / 30)
    assert manager.clock.steps == 30
    assert manager.stats.spawned == 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TrafficConfig(max_vehicles=0),
        lambda: TrafficConfig(initial_vehicles=5),
        lambda: TrafficConfig(seed=True),
        lambda: TrafficConfig(random_driver_fraction=1.1),
        lambda: TrafficConfig(spawn_rate=-1),
        lambda: TrafficConfig(spawn_clearance=-1),
        lambda: TrafficManager(build_roundabout(), TrafficConfig(spawn_rate=31)),
    ],
)
def test_invalid_traffic_configuration(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()


def test_control_override_keeps_other_drivers_synchronous_and_validates_ids() -> None:
    manager = empty_manager()
    first = manager.spawn("east", "north")
    second = manager.spawn("north", "west")
    assert first is not None and second is not None
    with pytest.raises(KeyError):
        manager.step({"missing": VehicleControl()})
    assert manager.clock.steps == 0
    assert manager.stats.spawned == 2
    manager.step({first: VehicleControl(-6, 0)})
    assert manager.vehicles[first].state.velocity == 0
    assert manager.vehicles[second].state.velocity > 0
    assert manager.last_completed_vehicles == {}
