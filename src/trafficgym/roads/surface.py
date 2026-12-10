"""Drivable lane union with bounded circular tessellation error and open portals."""

import math
from dataclasses import dataclass

from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from trafficgym.core.collision import OrientedBox, rotation_slices
from trafficgym.core.geometry import Vec2, finite, positive, unit_vector
from trafficgym.roads.lane import CircularLane, Lane, StraightLane
from trafficgym.roads.roundabout import Roundabout


@dataclass(frozen=True, slots=True)
class SurfaceConfig:
    boundary_error: float = 0.002
    boundary_tolerance: float = 0.005
    portal_extension: float = 100.0

    def __post_init__(self) -> None:
        positive(self.boundary_error, "boundary_error")
        positive(self.portal_extension, "portal_extension")
        finite(self.boundary_tolerance, "boundary_tolerance")
        if self.boundary_tolerance < 0:
            raise ValueError("boundary_tolerance must be nonnegative")


def _lane_polygon(lane: Lane, error: float) -> Polygon:
    count = 1
    if isinstance(lane, CircularLane):
        outer_radius = lane.radius + lane.width / 2
        ratio = min(1.0, error / outer_radius)
        angle = 2 * math.asin(math.sqrt(ratio * (2 - ratio)))
        count = max(1, math.ceil(abs(lane.sweep) / min(angle, math.pi / 4)))
    stations = [lane.length * i / count for i in range(count + 1)]
    points = [
        lane.position(s, lateral)
        for lateral, samples in (
            (lane.width / 2, stations),
            (-lane.width / 2, list(reversed(stations))),
        )
        for s in samples
    ]
    return Polygon([(p.x, p.y) for p in points])


def box_polygon(box: OrientedBox) -> Polygon:
    return Polygon([(p.x, p.y) for p in box.corners])


class RoadSurface:
    """Union of lane strips; no false curb across a connected merge or shared divider."""

    def __init__(self, scene: Roundabout, config: SurfaceConfig | None = None) -> None:
        self.scene = scene
        self.config = config or SurfaceConfig()
        lanes = list(scene.network.lanes.values())
        # Extend only access-road portals, preserving all other physical edges.
        for approach in scene.approaches.values():
            for name, incoming in ((approach.incoming, True), (approach.outgoing, False)):
                lane = scene.network.lanes[name]
                tangent = unit_vector(lane.heading(0))
                start = (
                    lane.start - tangent * self.config.portal_extension if incoming else lane.end
                )
                end = lane.start if incoming else lane.end + tangent * self.config.portal_extension
                lanes.append(
                    StraightLane(
                        lane_id=f"{name}.portal",
                        start_point=start,
                        end_point=end,
                        width=lane.width,
                        speed_limit=lane.speed_limit,
                    )
                )
        surface = unary_union([_lane_polygon(lane, self.config.boundary_error) for lane in lanes])
        if not isinstance(surface, (Polygon, MultiPolygon)) or not surface.is_valid:
            raise ValueError("Lane union must be a valid polygonal road surface")
        self.geometry = surface
        self._coverage = surface.buffer(self.config.boundary_tolerance)

    def contains_point(self, point: Vec2) -> bool:
        return bool(self._coverage.covers(Point(point.x, point.y)))

    def covers_box(self, box: OrientedBox) -> bool:
        """Whole-area containment catches edge cuts and holes enclosed by the body."""
        return bool(self._coverage.covers(box_polygon(box)))

    def covers_sweep(
        self, first: OrientedBox, last: OrientedBox, *, max_rotation: float = 0.05
    ) -> bool:
        """Exact convex translation footprint; conservative inflation for rotation."""
        for start, end in rotation_slices(first, last, max_rotation=max_rotation):
            hull = MultiPoint([(p.x, p.y) for p in (*start.corners, *end.corners)]).convex_hull
            if not self._coverage.covers(hull):
                return False
        return True

    def ray_distance(self, origin: Vec2, direction: Vec2, max_range: float) -> float | None:
        positive(max_range, "max_range")
        direction = direction.normalized()
        end = origin + direction * max_range
        hit = self.geometry.boundary.intersection(
            LineString([(origin.x, origin.y), (end.x, end.y)])
        )
        if hit.is_empty:
            return None
        return min(max_range, float(Point(origin.x, origin.y).distance(hit)))

    @property
    def outlines(self) -> tuple[tuple[Vec2, ...], ...]:
        polygons = (
            (self.geometry,) if isinstance(self.geometry, Polygon) else tuple(self.geometry.geoms)
        )
        return tuple(
            tuple(Vec2(x, y) for x, y in ring.coords)
            for polygon in polygons
            for ring in (polygon.exterior, *polygon.interiors)
        )
