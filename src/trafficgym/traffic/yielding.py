"""Roundabout entry gap acceptance using analytic circulating-lane arc distances."""

import math
from collections.abc import Iterable

from trafficgym.roads.roundabout import Roundabout
from trafficgym.traffic.behavior import DriverConfig
from trafficgym.vehicles.vehicle import Vehicle


def merge_is_blocked(
    scene: Roundabout, origin: str, vehicles: Iterable[Vehicle], config: DriverConfig
) -> bool:
    """Yield to circulating rear axles approaching or still clearing the merge.

    This is a constant-speed gap heuristic, not collision detection or a guarantee
    under arbitrary acceleration. Incoming vehicles do not have ring priority.
    """
    merge = scene.network.lanes[scene.approaches[origin].entry].end - scene.config.center
    merge_angle = math.atan2(merge.y, merge.x)
    radius = scene.config.circulating_radius
    for vehicle in vehicles:
        if vehicle.current_lane is None or not vehicle.current_lane.startswith("ring."):
            continue
        relative = vehicle.state.position - scene.config.center
        angle = math.atan2(relative.y, relative.x)
        approaching = radius * ((merge_angle - angle) % math.tau)
        clearing = radius * ((angle - merge_angle) % math.tau)
        front = vehicle.config.length - vehicle.config.rear_overhang
        if (
            approaching
            <= front + config.yield_distance + vehicle.state.velocity * config.yield_time_gap
        ):
            return True
        if clearing <= vehicle.config.rear_overhang + config.yield_distance:
            return True
    return False
