"""Arc-length-parametrized lanes with signed left-positive lateral coordinates."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from trafficgym.core.geometry import Vec2, finite, normalize_angle, positive, unit_vector


@dataclass(frozen=True, slots=True)
class LaneProjection:
    """Nearest centerline point: clamped arc length, signed lateral, and distance."""

    longitudinal: float
    lateral: float
    distance: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Lane(ABC):
    """Immutable geometry; graph relationships belong to RoadNetwork."""

    lane_id: str
    width: float = 3.5
    speed_limit: float = 8.33

    def __post_init__(self) -> None:
        if not self.lane_id.strip():
            raise ValueError("lane_id must not be empty")
        positive(self.width, "width")
        positive(self.speed_limit, "speed_limit")

    @property
    @abstractmethod
    def length(self) -> float:
        """Centerline length in meters."""

    @abstractmethod
    def position(self, longitudinal: float, lateral: float = 0.0) -> Vec2:
        """World position at arc length s in [0, length] and left-positive offset."""

    @abstractmethod
    def heading(self, longitudinal: float) -> float:
        """Tangent heading in [-pi, pi)."""

    @abstractmethod
    def project(self, point: Vec2) -> LaneProjection:
        """Project onto the finite centerline, choosing the start on ties."""

    @property
    def start(self) -> Vec2:
        return self.position(0.0)

    @property
    def end(self) -> Vec2:
        return self.position(self.length)

    def _coordinate(self, longitudinal: float) -> float:
        finite(longitudinal, "longitudinal")
        if longitudinal < 0 or longitudinal > self.length:
            raise ValueError("longitudinal must be within [0, lane.length]")
        return longitudinal

    def _projection(self, point: Vec2, longitudinal: float) -> LaneProjection:
        offset = point - self.position(longitudinal)
        left = unit_vector(self.heading(longitudinal) + math.pi / 2)
        return LaneProjection(longitudinal, offset.dot(left), offset.norm)


@dataclass(frozen=True, slots=True, kw_only=True)
class StraightLane(Lane):
    """Directed finite straight segment; endpoints define the travel direction."""

    start_point: Vec2
    end_point: Vec2

    def __post_init__(self) -> None:
        Lane.__post_init__(self)
        positive(self.length, "length")

    @property
    def length(self) -> float:
        return self.start_point.distance_to(self.end_point)

    def heading(self, longitudinal: float) -> float:
        self._coordinate(longitudinal)
        delta = self.end_point - self.start_point
        return normalize_angle(math.atan2(delta.y, delta.x))

    def position(self, longitudinal: float, lateral: float = 0.0) -> Vec2:
        self._coordinate(longitudinal)
        finite(lateral, "lateral")
        tangent = (self.end_point - self.start_point).normalized()
        left = Vec2(-tangent.y, tangent.x)
        return self.start_point + tangent * longitudinal + left * lateral

    def project(self, point: Vec2) -> LaneProjection:
        tangent = (self.end_point - self.start_point).normalized()
        longitudinal = min(self.length, max(0.0, (point - self.start_point).dot(tangent)))
        return self._projection(point, longitudinal)


@dataclass(frozen=True, slots=True, kw_only=True)
class CircularLane(Lane):
    """Finite circular arc; positive sweep is counterclockwise, negative clockwise."""

    center: Vec2
    radius: float
    start_angle: float
    sweep: float

    def __post_init__(self) -> None:
        Lane.__post_init__(self)
        positive(self.radius, "radius")
        finite(self.start_angle, "start_angle")
        finite(self.sweep, "sweep")
        if not 0 < abs(self.sweep) <= math.tau:
            raise ValueError("sweep magnitude must be within (0, 2*pi]")
        if self.radius <= self.width / 2:
            raise ValueError("radius must exceed half the lane width")
        positive(self.length, "length")

    @property
    def length(self) -> float:
        return self.radius * abs(self.sweep)

    @property
    def direction(self) -> int:
        return 1 if self.sweep > 0 else -1

    def _angle(self, longitudinal: float) -> float:
        return self.start_angle + self.direction * self._coordinate(longitudinal) / self.radius

    def heading(self, longitudinal: float) -> float:
        return normalize_angle(self._angle(longitudinal) + self.direction * math.pi / 2)

    def position(self, longitudinal: float, lateral: float = 0.0) -> Vec2:
        angle = self._angle(longitudinal)
        finite(lateral, "lateral")
        return self.center + unit_vector(angle) * (self.radius - self.direction * lateral)

    def project(self, point: Vec2) -> LaneProjection:
        offset = point - self.center
        if offset.norm == 0:
            longitudinal = 0.0
        else:
            angle = math.atan2(offset.y, offset.x)
            progress = (self.direction * (angle - self.start_angle)) % math.tau
            if progress <= abs(self.sweep):
                longitudinal = min(self.length, progress * self.radius)
            else:
                longitudinal = (
                    0.0
                    if point.distance_to(self.start) <= point.distance_to(self.end)
                    else self.length
                )
        return self._projection(point, longitudinal)
