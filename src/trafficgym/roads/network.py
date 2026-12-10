"""Directed lane graph that admits only position- and heading-continuous links."""

from collections.abc import Mapping
from types import MappingProxyType

from trafficgym.core.geometry import normalize_angle, positive
from trafficgym.roads.lane import Lane


class RoadNetwork:
    """Own lanes and their predecessor/successor relationships without rendering."""

    def __init__(self) -> None:
        self._lanes: dict[str, Lane] = {}
        self._successors: dict[str, set[str]] = {}
        self._predecessors: dict[str, set[str]] = {}

    @property
    def lanes(self) -> Mapping[str, Lane]:
        """Read-only view; each lane's geometry is immutable."""
        return MappingProxyType(self._lanes)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        """Deterministically ordered directed edges."""
        return tuple(sorted((a, b) for a, targets in self._successors.items() for b in targets))

    def add_lane(self, lane: Lane) -> None:
        if lane.lane_id in self._lanes:
            raise ValueError(f"Duplicate lane ID: {lane.lane_id}")
        self._lanes[lane.lane_id] = lane
        self._successors[lane.lane_id] = set()
        self._predecessors[lane.lane_id] = set()

    def successors(self, lane_id: str) -> tuple[str, ...]:
        return tuple(sorted(self._successors[lane_id]))

    def predecessors(self, lane_id: str) -> tuple[str, ...]:
        return tuple(sorted(self._predecessors[lane_id]))

    def _check_link(
        self, source: str, target: str, position_tolerance: float, heading_tolerance: float
    ) -> None:
        positive(position_tolerance, "position_tolerance")
        positive(heading_tolerance, "heading_tolerance")
        first, second = self._lanes[source], self._lanes[target]
        if first.end.distance_to(second.start) > position_tolerance:
            raise ValueError(f"Disconnected lane positions: {source} -> {target}")
        error = abs(normalize_angle(first.heading(first.length) - second.heading(0.0)))
        if error > heading_tolerance:
            raise ValueError(f"Discontinuous lane headings: {source} -> {target}")

    def connect(
        self,
        source: str,
        target: str,
        *,
        position_tolerance: float = 1e-7,
        heading_tolerance: float = 1e-7,
    ) -> None:
        """Validate before mutation; repeated connections are idempotent."""
        self._check_link(source, target, position_tolerance, heading_tolerance)
        self._successors[source].add(target)
        self._predecessors[target].add(source)

    def validate(self) -> None:
        """Recheck all edges against the default geometric tolerances."""
        for source, target in self.edges:
            self._check_link(source, target, 1e-7, 1e-7)
