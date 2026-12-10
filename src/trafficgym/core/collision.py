"""OBB SAT, ray slabs, and continuous linear sweeps with conservative rotation."""

import math
from collections.abc import Iterator
from dataclasses import dataclass

from trafficgym.core.geometry import Vec2, finite, normalize_angle, positive, unit_vector
from trafficgym.vehicles.vehicle import Vehicle


@dataclass(frozen=True, slots=True)
class OrientedBox:
    """Body-centered rectangle; vehicle rear-axle offsets are handled by from_vehicle."""

    center: Vec2
    length: float
    width: float
    heading: float = 0.0

    def __post_init__(self) -> None:
        positive(self.length, "length")
        positive(self.width, "width")
        finite(self.heading, "heading")

    @classmethod
    def from_vehicle(cls, vehicle: Vehicle) -> "OrientedBox":
        config = vehicle.config
        center = vehicle.state.position + unit_vector(vehicle.state.heading) * (
            config.length / 2 - config.rear_overhang
        )
        return cls(center, config.length, config.width, vehicle.state.heading)

    @property
    def axes(self) -> tuple[Vec2, Vec2]:
        forward = unit_vector(self.heading)
        return forward, Vec2(-forward.y, forward.x)

    @property
    def radius(self) -> float:
        return math.hypot(self.length, self.width) / 2

    @property
    def corners(self) -> tuple[Vec2, ...]:
        forward, left = self.axes
        return tuple(
            self.center + forward * x + left * y
            for x, y in (
                (self.length / 2, self.width / 2),
                (self.length / 2, -self.width / 2),
                (-self.length / 2, -self.width / 2),
                (-self.length / 2, self.width / 2),
            )
        )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        corners = self.corners
        return (
            min(p.x for p in corners),
            min(p.y for p in corners),
            max(p.x for p in corners),
            max(p.y for p in corners),
        )

    def projected_radius(self, axis: Vec2) -> float:
        forward, left = self.axes
        return self.length / 2 * abs(forward.dot(axis)) + self.width / 2 * abs(left.dot(axis))


def broad_phase_overlap(first: OrientedBox, second: OrientedBox, tolerance: float = 1e-9) -> bool:
    """Enclosing circles followed by world-axis bounds; touching remains a candidate."""
    if first.center.distance_to(second.center) > first.radius + second.radius + tolerance:
        return False
    a, b = first.bounds, second.bounds
    return not (
        a[2] < b[0] - tolerance
        or b[2] < a[0] - tolerance
        or a[3] < b[1] - tolerance
        or b[3] < a[1] - tolerance
    )


def boxes_overlap(first: OrientedBox, second: OrientedBox, tolerance: float = 1e-9) -> bool:
    """SAT on both rectangles' axes; edge and corner contact count as collision."""
    finite(tolerance, "tolerance")
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    if not broad_phase_overlap(first, second, tolerance):
        return False
    delta = second.center - first.center
    return all(
        abs(delta.dot(axis))
        <= first.projected_radius(axis) + second.projected_radius(axis) + tolerance
        for axis in (*first.axes, *second.axes)
    )


@dataclass(frozen=True, slots=True)
class SweepHit:
    time_fraction: float
    conservative: bool


def _linear_sweep(
    a0: OrientedBox, a1: OrientedBox, b0: OrientedBox, b1: OrientedBox
) -> float | None:
    enter, leave = 0.0, 1.0
    start = b0.center - a0.center
    velocity = (b1.center - b0.center) - (a1.center - a0.center)
    for axis in (*a0.axes, *b0.axes):
        distance, rate = start.dot(axis), velocity.dot(axis)
        radius = a0.projected_radius(axis) + b0.projected_radius(axis) + 1e-9
        if abs(rate) < 1e-14:
            if abs(distance) > radius:
                return None
            continue
        lower, upper = sorted(((-radius - distance) / rate, (radius - distance) / rate))
        enter, leave = max(enter, lower), min(leave, upper)
        if enter > leave:
            return None
    return enter


def rotation_slices(
    first: OrientedBox, last: OrientedBox, *, max_rotation: float = 0.05, count: int | None = None
) -> Iterator[tuple[OrientedBox, OrientedBox]]:
    """Enclose each interpolated rotation by inflated fixed-orientation moving boxes.

    Center interpolates linearly; heading follows the shortest wrapped rotation.
    Each corner deviates at most 2*r*sin(abs(segment_rotation)/4) from its
    midpoint orientation. Inflation along both local axes encloses that disk.
    """
    positive(max_rotation, "max_rotation")
    if (first.length, first.width) != (last.length, last.width):
        raise ValueError("Sweeps require constant body dimensions")
    angle = normalize_angle(last.heading - first.heading)
    pieces = count if count is not None else max(1, math.ceil(abs(angle) / max_rotation))
    if pieces < 1:
        raise ValueError("count must be positive")
    margin = 2 * first.radius * math.sin(abs(angle) / pieces / 4)
    for index in range(pieces):
        midpoint = first.heading + angle * (index + 0.5) / pieces

        def box(fraction: float, heading: float = midpoint) -> OrientedBox:
            return OrientedBox(
                first.center + (last.center - first.center) * fraction,
                first.length + 2 * margin,
                first.width + 2 * margin,
                heading,
            )

        yield box(index / pieces), box((index + 1) / pieces)


def swept_boxes_overlap(
    first_start: OrientedBox,
    first_end: OrientedBox,
    second_start: OrientedBox,
    second_end: OrientedBox,
    *,
    max_rotation: float = 0.05,
) -> SweepHit | None:
    """Exact translational SAT; rotating contacts are conservative candidates."""
    positive(max_rotation, "max_rotation")
    angle = max(
        abs(normalize_angle(first_end.heading - first_start.heading)),
        abs(normalize_angle(second_end.heading - second_start.heading)),
    )
    count = max(1, math.ceil(angle / max_rotation))
    first = rotation_slices(first_start, first_end, max_rotation=max_rotation, count=count)
    second = rotation_slices(second_start, second_end, max_rotation=max_rotation, count=count)
    for index, ((a0, a1), (b0, b1)) in enumerate(zip(first, second, strict=True)):
        fraction = _linear_sweep(a0, a1, b0, b1)
        if fraction is not None:
            return SweepHit((index + fraction) / count, angle > 1e-12)
    return None


def ray_box_distance(
    origin: Vec2, direction: Vec2, box: OrientedBox, max_range: float
) -> float | None:
    """Slab intersection returns metric range, including zero when inside the box."""
    positive(max_range, "max_range")
    direction = direction.normalized()
    local = origin - box.center
    enter, leave = 0.0, max_range
    for axis, half in zip(box.axes, (box.length / 2, box.width / 2), strict=True):
        distance, rate = local.dot(axis), direction.dot(axis)
        if abs(rate) < 1e-14:
            if abs(distance) > half:
                return None
            continue
        lower, upper = sorted(((-half - distance) / rate, (half - distance) / rate))
        enter, leave = max(enter, lower), min(leave, upper)
        if enter > leave:
            return None
    return enter


@dataclass(frozen=True, slots=True)
class StaticObstacle:
    obstacle_id: str
    box: OrientedBox

    def __post_init__(self) -> None:
        if not self.obstacle_id.strip():
            raise ValueError("obstacle_id must be nonempty")
