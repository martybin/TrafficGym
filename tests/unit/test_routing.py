"""Length-weighted graph search and all valid roundabout destinations."""

import math

import pytest

from trafficgym.core.geometry import Vec2
from trafficgym.roads.lane import CircularLane, StraightLane
from trafficgym.roads.network import RoadNetwork
from trafficgym.roads.roundabout import ARMS, build_roundabout
from trafficgym.roads.routing import roundabout_route, shortest_path


@pytest.mark.parametrize("origin,destination", [(a, b) for a in ARMS for b in ARMS if a != b])
def test_generated_routes_have_correct_exits_and_valid_directed_edges(
    origin: str, destination: str
) -> None:
    scene = build_roundabout()
    route = roundabout_route(scene, origin, destination)
    assert route.lane_ids[0] == scene.approaches[origin].incoming
    assert route.lane_ids[-1] == scene.approaches[destination].outgoing
    assert len(set(route.lane_ids)) == len(route.lane_ids)
    assert sum(name.endswith(".exit") for name in route.lane_ids) == 1
    for first, second in zip(route.lane_ids, route.lane_ids[1:], strict=False):
        assert second in scene.network.successors(first)


def test_weighted_search_prefers_shorter_length_not_lexical_order() -> None:
    network = RoadNetwork()
    for name, center, radius in (
        ("source", Vec2(0, 0), 10),
        ("a-long", Vec2(-10, 0), 20),
        ("z-short", Vec2(0, 0), 10),
    ):
        network.add_lane(
            CircularLane(lane_id=name, center=center, radius=radius, start_angle=0, sweep=math.tau)
        )
    network.add_lane(
        StraightLane(lane_id="target", start_point=Vec2(10, 0), end_point=Vec2(10, 10))
    )
    for middle in ("a-long", "z-short"):
        network.connect("source", middle)
        network.connect(middle, "target")
    assert shortest_path(network, "source", "target") == ("source", "z-short", "target")
    assert shortest_path(network, "source", "source") == ("source",)
    with pytest.raises(ValueError):
        shortest_path(network, "target", "source")
    with pytest.raises(KeyError):
        shortest_path(network, "missing", "target")


@pytest.mark.parametrize(
    "origin,destination", [("east", "east"), ("bad", "north"), ("south", "bad")]
)
def test_invalid_origin_destination_combinations(origin: str, destination: str) -> None:
    with pytest.raises(ValueError):
        roundabout_route(build_roundabout(), origin, destination)
