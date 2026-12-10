"""Deterministic shortest routes over the existing directed lane graph."""

import heapq
from dataclasses import dataclass

from trafficgym.roads.network import RoadNetwork
from trafficgym.roads.roundabout import ARMS, Roundabout


def shortest_path(network: RoadNetwork, source: str, target: str) -> tuple[str, ...]:
    """Dijkstra search minimizing total lane length, including both endpoints."""
    if source not in network.lanes or target not in network.lanes:
        raise KeyError("Source and target must be known lane IDs")
    pending: list[tuple[float, tuple[str, ...]]] = [(network.lanes[source].length, (source,))]
    best = {source: network.lanes[source].length}
    while pending:
        cost, path = heapq.heappop(pending)
        current = path[-1]
        if cost > best[current]:
            continue
        if current == target:
            return path
        for successor in network.successors(current):
            candidate = cost + network.lanes[successor].length
            if candidate < best.get(successor, float("inf")):
                best[successor] = candidate
                heapq.heappush(pending, (candidate, (*path, successor)))
    raise ValueError(f"No directed route from {source} to {target}")


@dataclass(frozen=True, slots=True)
class Route:
    """A predefined origin/destination lane sequence; no strategic replanning."""

    origin: str
    destination: str
    lane_ids: tuple[str, ...]


def roundabout_route(scene: Roundabout, origin: str, destination: str) -> Route:
    """Generate one of the twelve distinct-arm origin/destination routes."""
    if origin not in ARMS or destination not in ARMS or origin == destination:
        raise ValueError("Origin and destination must be different cardinal arms")
    lane_ids = shortest_path(
        scene.network, scene.approaches[origin].incoming, scene.approaches[destination].outgoing
    )
    return Route(origin, destination, lane_ids)
