"""Conservative spawn validation using body-centered enclosing circles."""

import math
from collections.abc import Iterable

from trafficgym.core.geometry import Vec2, finite, unit_vector
from trafficgym.roads.roundabout import Roundabout
from trafficgym.roads.routing import Route
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig


def enclosing_circle(vehicle: Vehicle) -> tuple[Vec2, float]:
    """Circle centered on the body midpoint, not on the rear axle."""
    config = vehicle.config
    center = vehicle.state.position + unit_vector(vehicle.state.heading) * (
        config.length / 2 - config.rear_overhang
    )
    return center, math.hypot(config.length, config.width) / 2


def spawn_is_clear(
    candidate: Vehicle, vehicles: Iterable[Vehicle], *, clearance: float = 2.0
) -> bool:
    """Sufficient non-overlap condition; may reject nonintersecting nearby bodies."""
    finite(clearance, "clearance")
    if clearance < 0:
        raise ValueError("clearance must be nonnegative")
    center, radius = enclosing_circle(candidate)
    for other in vehicles:
        other_center, other_radius = enclosing_circle(other)
        if center.distance_to(other_center) <= radius + other_radius + clearance:
            return False
    return True


def make_spawn_vehicle(
    scene: Roundabout,
    route: Route,
    vehicle_id: str,
    config: VehicleConfig,
    *,
    longitudinal: float | None = None,
    velocity: float = 0.0,
) -> Vehicle:
    """Place the complete body inside the route's incoming straight segment."""
    if (
        route.origin not in scene.approaches
        or not route.lane_ids
        or route.lane_ids[0] != scene.approaches[route.origin].incoming
    ):
        raise ValueError("Spawn route must start at its origin's incoming lane")
    lane = scene.network.lanes[route.lane_ids[0]]
    station = config.rear_overhang if longitudinal is None else longitudinal
    finite(station, "longitudinal")
    if config.width > lane.width or not config.rear_overhang <= station <= (
        lane.length - config.length + config.rear_overhang
    ):
        raise ValueError("The complete spawned vehicle must fit inside the incoming lane")
    config.validate_state(VehicleState(velocity=velocity))
    if velocity > lane.speed_limit:
        raise ValueError("Spawn velocity exceeds the incoming speed limit")
    point = lane.position(station)
    return Vehicle(
        vehicle_id,
        state=VehicleState(x=point.x, y=point.y, heading=lane.heading(station), velocity=velocity),
        config=config,
        current_lane=lane.lane_id,
        assigned_route=route.lane_ids,
    )
