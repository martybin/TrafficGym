"""Tracking across existing geometry and feedback invariance under display batching."""

from trafficgym.core.simulation import VehicleSimulation
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.scenarios.roundabout import create_vehicle_demo
from trafficgym.vehicles.controller import LanePath, PurePursuitController
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import Vehicle


def test_following_ring_for_full_horizon_is_stable_and_visits_every_lane() -> None:
    simulation, controller = create_vehicle_demo(build_roundabout())
    visited = set()
    maximum_error = 0.0
    for _ in range(simulation.clock.config.max_steps):
        vehicle = simulation.vehicle
        simulation.step(controller.control(vehicle.state, vehicle.config))
        maximum_error = max(
            maximum_error, controller.path.project(simulation.vehicle.state.position).distance
        )
        visited.add(simulation.vehicle.current_lane)
    assert simulation.clock.time == 120
    assert simulation.clock.finished
    assert visited == set(controller.path.lane_ids)
    assert maximum_error < 0.25
    assert 5.99 < simulation.vehicle.state.velocity <= 6.0


def test_explicit_entry_ring_exit_path_is_followed_without_pose_snapping() -> None:
    scene = build_roundabout()
    ids = (
        "east.incoming",
        "east.entry",
        "ring.east.circulate",
        "north.exit",
        "north.outgoing",
    )
    path = LanePath.from_network(scene.network, ids)
    first = path.lanes[0]
    vehicle = Vehicle(
        "ego",
        state=VehicleState(x=first.start.x, y=first.start.y, heading=first.heading(0)),
        assigned_route=ids,
    )
    simulation = VehicleSimulation(vehicle, path=path)
    controller = PurePursuitController(path)
    maximum_error = 0.0
    visited = set()
    for _ in range(900):
        previous = simulation.vehicle.state
        simulation.step(controller.control(previous, vehicle.config))
        current = simulation.vehicle.state
        assert (
            previous.position.distance_to(current.position)
            <= vehicle.config.max_speed * simulation.clock.config.dt + 1e-10
        )
        maximum_error = max(maximum_error, path.project(current.position).distance)
        visited.add(simulation.vehicle.current_lane)
    assert set(ids) <= visited
    assert maximum_error < 0.75


def test_pure_pursuit_feedback_is_identical_at_10_and_60_render_hz() -> None:
    scene = build_roundabout()
    first, first_controller = create_vehicle_demo(scene)
    second, second_controller = create_vehicle_demo(scene)
    for _ in range(100):
        first.advance(0.1, lambda vehicle: first_controller.control(vehicle.state, vehicle.config))
    for _ in range(600):
        second.advance(
            1 / 60, lambda vehicle: second_controller.control(vehicle.state, vehicle.config)
        )
    assert first.clock.steps == second.clock.steps == 300
    assert first.vehicle == second.vehicle
