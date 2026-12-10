"""Deterministic tracking of an explicitly supplied lane sequence, never learned."""

import math
from bisect import bisect_right
from dataclasses import dataclass

from trafficgym.core.geometry import Vec2, finite, normalize_angle, positive, unit_vector
from trafficgym.roads.lane import Lane
from trafficgym.roads.network import RoadNetwork
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import VehicleConfig


def manual_control(
    config: VehicleConfig,
    *,
    accelerate: bool = False,
    brake: bool = False,
    left: bool = False,
    right: bool = False,
) -> VehicleControl:
    """Map held buttons to physical inputs; braking wins, opposing steering cancels."""
    acceleration = -config.max_braking if brake else config.max_acceleration if accelerate else 0.0
    steering = config.max_steering_angle * (int(left) - int(right))
    return VehicleControl(acceleration, steering)


@dataclass(frozen=True, slots=True)
class PathProjection:
    """Nearest point on a supplied path; lateral is positive left of travel."""

    lane_index: int
    distance_along: float
    lateral: float
    distance: float


@dataclass(frozen=True, slots=True)
class LanePath:
    """Explicit connected lanes for tracking, not an origin-destination planner."""

    lanes: tuple[Lane, ...]
    closed: bool = False

    def __post_init__(self) -> None:
        if not self.lanes:
            raise ValueError("A tracking path must contain at least one lane")
        pairs = list(zip(self.lanes, self.lanes[1:], strict=False))
        if self.closed:
            pairs.append((self.lanes[-1], self.lanes[0]))
        for first, second in pairs:
            heading_error = abs(normalize_angle(first.heading(first.length) - second.heading(0)))
            if first.end.distance_to(second.start) > 1e-7 or heading_error > 1e-7:
                raise ValueError("Tracking path lanes must have continuous positions and headings")

    @classmethod
    def from_network(
        cls, network: RoadNetwork, lane_ids: tuple[str, ...], *, closed: bool = False
    ) -> "LanePath":
        """Validate the caller's sequence against allowed directed graph edges."""
        pairs = list(zip(lane_ids, lane_ids[1:], strict=False))
        if closed and lane_ids:
            pairs.append((lane_ids[-1], lane_ids[0]))
        for first, second in pairs:
            if second not in network.successors(first):
                raise ValueError(f"Tracking path uses a forbidden connection: {first} -> {second}")
        return cls(tuple(network.lanes[name] for name in lane_ids), closed)

    @property
    def lane_ids(self) -> tuple[str, ...]:
        return tuple(lane.lane_id for lane in self.lanes)

    @property
    def length(self) -> float:
        return sum(lane.length for lane in self.lanes)

    def position(self, distance: float, *, extend_end: bool = False) -> Vec2:
        """Sample by cumulative arc length; wrap closed paths and clamp open paths."""
        finite(distance, "distance")
        if extend_end and not self.closed and distance > self.length:
            last = self.lanes[-1]
            return last.end + unit_vector(last.heading(last.length)) * (distance - self.length)
        station = distance % self.length if self.closed else min(self.length, max(0.0, distance))
        ends: list[float] = []
        total = 0.0
        for lane in self.lanes:
            total += lane.length
            ends.append(total)
        index = min(bisect_right(ends, station), len(self.lanes) - 1)
        start = ends[index - 1] if index else 0.0
        local = min(self.lanes[index].length, max(0.0, station - start))
        return self.lanes[index].position(local)

    def project(self, point: Vec2) -> PathProjection:
        """Nearest centerline on this path; earlier lane wins exact distance ties."""
        offset = 0.0
        candidates: list[PathProjection] = []
        for index, lane in enumerate(self.lanes):
            projection = lane.project(point)
            candidates.append(
                PathProjection(
                    index, offset + projection.longitudinal, projection.lateral, projection.distance
                )
            )
            offset += lane.length
        return min(candidates, key=lambda projection: projection.distance)


@dataclass(frozen=True, slots=True)
class PurePursuitController:
    """Analytic steering to a target ahead on the supplied path, using the rear axle."""

    path: LanePath
    lookahead_distance: float = 3.0
    lookahead_time: float = 0.4
    speed_gain: float = 1.5
    extend_open_end: bool = False

    def __post_init__(self) -> None:
        positive(self.lookahead_distance, "lookahead_distance")
        positive(self.speed_gain, "speed_gain")
        finite(self.lookahead_time, "lookahead_time")
        if self.lookahead_time < 0:
            raise ValueError("lookahead_time must be nonnegative")

    def steering(self, state: VehicleState, config: VehicleConfig) -> float:
        projection = self.path.project(state.position)
        lookahead = self.lookahead_distance + self.lookahead_time * state.velocity
        target = self.path.position(
            projection.distance_along + lookahead, extend_end=self.extend_open_end
        )
        relative = target - state.position
        squared_distance = relative.dot(relative)
        if squared_distance < 1e-12:
            return 0.0
        left = unit_vector(state.heading + math.pi / 2)
        lateral = relative.dot(left)
        requested = math.atan2(2 * config.wheelbase * lateral, squared_distance)
        return min(config.max_steering_angle, max(-config.max_steering_angle, requested))

    def control(
        self, state: VehicleState, config: VehicleConfig, *, target_speed: float = 6.0
    ) -> VehicleControl:
        """Pure Pursuit plus a simple proportional cruise demo, not a traffic policy.

        Target speed must respect vehicle limits. Open-path completion, yielding,
        speed planning, and collision avoidance remain the caller's responsibility.
        """
        finite(target_speed, "target_speed")
        if not 0 <= target_speed <= config.max_speed:
            raise ValueError("target_speed must be within [0, max_speed]")
        acceleration = min(
            config.max_acceleration,
            max(-config.max_braking, self.speed_gain * (target_speed - state.velocity)),
        )
        return VehicleControl(acceleration, self.steering(state, config))
