"""Stable normalized local observations, with explicit boolean neighbor/ray masks."""

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from trafficgym.core.geometry import normalize_angle
from trafficgym.roads.roundabout import ARMS, Roundabout
from trafficgym.roads.routing import Route
from trafficgym.vehicles.controller import LanePath
from trafficgym.vehicles.sensors import LidarScan, NearbyConfig, nearby_observation
from trafficgym.vehicles.vehicle import Vehicle

type Observation = dict[str, NDArray[np.float32] | NDArray[np.bool_]]

EGO_FEATURES = (
    "velocity",
    "acceleration",
    "heading_sin",
    "heading_cos",
    "steering",
    "speed_limit",
    "route_progress",
    "credited_progress",
    "distance_to_entry",
    "distance_to_next_lane",
    "distance_to_destination",
    "lateral_error",
    "heading_error_sin",
    "heading_error_cos",
    "inside_roundabout",
    "yield_line_distance",
    "leader_gap",
    "leader_mask",
    "follower_gap",
    "follower_mask",
    *(f"origin_{arm}" for arm in ARMS),
    *(f"destination_{arm}" for arm in ARMS),
)


def route_gaps(
    ego: Vehicle, path: LanePath, vehicles: Mapping[str, Vehicle], radius: float
) -> tuple[float | None, float | None]:
    """Approximate body gaps on shared route lanes within rear-axle sensor range."""
    progress = path.project(ego.state.position).distance_along
    starts: dict[str, float] = {}
    offset = 0.0
    for lane in path.lanes:
        starts[lane.lane_id] = offset
        offset += lane.length
    ahead, behind = [], []
    lanes = {lane.lane_id: lane for lane in path.lanes}
    for key, other in vehicles.items():
        name = other.current_lane
        if (
            key == ego.vehicle_id
            or name not in starts
            or other.state.position.distance_to(ego.state.position) > radius
        ):
            continue
        assert name is not None
        station = starts[name] + lanes[name].project(other.state.position).longitudinal
        delta = station - progress
        if delta >= 0:
            ahead.append(
                delta - (ego.config.length - ego.config.rear_overhang) - other.config.rear_overhang
            )
        else:
            behind.append(
                -delta
                - ego.config.rear_overhang
                - (other.config.length - other.config.rear_overhang)
            )
    return (min(ahead) if ahead else None, min(behind) if behind else None)


def build_observation(
    ego: Vehicle,
    path: LanePath,
    route: Route,
    scene: Roundabout,
    vehicles: Mapping[str, Vehicle],
    nearby: NearbyConfig,
    *,
    credited_progress: float,
    scan: LidarScan | None,
) -> Observation:
    projection = path.project(ego.state.position)
    lane = path.lanes[projection.lane_index]
    next_station = sum(item.length for item in path.lanes[: projection.lane_index + 1])
    heading_error = normalize_angle(
        lane.heading(lane.project(ego.state.position).longitudinal) - ego.state.heading
    )
    leader, follower = route_gaps(ego, path, vehicles, nearby.max_range)
    acceleration_scale = (
        ego.config.max_acceleration if ego.state.acceleration >= 0 else ego.config.max_braking
    )
    values = np.asarray(
        (
            ego.state.velocity / ego.config.max_speed,
            ego.state.acceleration / acceleration_scale,
            math.sin(ego.state.heading),
            math.cos(ego.state.heading),
            ego.state.steering_angle / ego.config.max_steering_angle,
            lane.speed_limit / ego.config.max_speed,
            projection.distance_along / path.length,
            credited_progress / path.length,
            max(0, path.lanes[0].length - projection.distance_along) / path.length,
            max(0, next_station - projection.distance_along) / path.length,
            max(0, path.length - projection.distance_along) / path.length,
            projection.lateral / (lane.width / 2),
            math.sin(heading_error),
            math.cos(heading_error),
            float(lane.lane_id.startswith("ring.")),
            max(
                0.0,
                path.lanes[0].length
                + path.lanes[1].length
                - scene.config.lane_width
                - projection.distance_along
                - (ego.config.length - ego.config.rear_overhang),
            )
            / path.length,
            1 if leader is None else leader / nearby.max_range,
            float(leader is not None),
            1 if follower is None else follower / nearby.max_range,
            float(follower is not None),
            *(float(route.origin == arm) for arm in ARMS),
            *(float(route.destination == arm) for arm in ARMS),
        ),
        dtype=np.float32,
    )
    np.clip(values, -1, 1, out=values)
    neighbors = nearby_observation(ego, vehicles.values(), nearby)
    return {
        "ego": values,
        "neighbors": neighbors.features.copy(),
        "neighbor_mask": neighbors.mask.copy(),
        "lidar": scan.normalized_ranges.copy()
        if scan is not None
        else np.zeros(0, dtype=np.float32),
        "lidar_mask": scan.hit_mask.copy() if scan is not None else np.zeros(0, dtype=np.bool_),
    }
