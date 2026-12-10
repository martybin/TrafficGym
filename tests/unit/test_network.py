"""Connection checks must reject teleportation and abrupt heading changes."""

import pytest

from trafficgym.core.geometry import Vec2
from trafficgym.roads.lane import StraightLane
from trafficgym.roads.network import RoadNetwork


def test_connected_graph_and_idempotent_edges() -> None:
    network = RoadNetwork()
    first = StraightLane(lane_id="first", start_point=Vec2(0, 0), end_point=Vec2(10, 0))
    second = StraightLane(lane_id="second", start_point=Vec2(10, 0), end_point=Vec2(20, 0))
    for lane in (first, second):
        network.add_lane(lane)
    network.connect("first", "second")
    network.connect("first", "second")
    assert network.edges == (("first", "second"),)
    assert network.successors("first") == ("second",)
    assert network.predecessors("second") == ("first",)
    assert network.predecessors("first") == ()
    network.validate()
    with pytest.raises(ValueError, match="Duplicate"):
        network.add_lane(first)
    with pytest.raises(TypeError):
        network.lanes["other"] = first  # type: ignore[index]


@pytest.mark.parametrize(
    "start,end",
    [
        (Vec2(11, 0), Vec2(20, 0)),
        (Vec2(10, 0), Vec2(10, 10)),
        (Vec2(10, 0), Vec2(0, 0)),
    ],
)
def test_invalid_connections_do_not_mutate_graph(start: Vec2, end: Vec2) -> None:
    network = RoadNetwork()
    network.add_lane(StraightLane(lane_id="a", start_point=Vec2(0, 0), end_point=Vec2(10, 0)))
    network.add_lane(StraightLane(lane_id="b", start_point=start, end_point=end))
    with pytest.raises(ValueError):
        network.connect("a", "b")
    assert network.edges == ()
    assert network.successors("a") == ()
    assert network.predecessors("b") == ()
    with pytest.raises(KeyError):
        network.connect("a", "missing")
