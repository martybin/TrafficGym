"""Geometric continuity, traffic handedness, and reachability of the built map."""

import math
from collections.abc import Callable

import pytest

from trafficgym.core.geometry import Vec2, normalize_angle
from trafficgym.roads.roundabout import ARMS, RoundaboutConfig, build_roundabout


@pytest.mark.parametrize(
    "config",
    [
        RoundaboutConfig(),
        RoundaboutConfig(
            center=Vec2(137, -52), inner_radius=25, lane_width=4, connection_radius=10
        ),
        RoundaboutConfig(inner_radius=12, lane_width=3, connection_radius=6, road_length=30),
    ],
)
def test_all_lane_connections_preserve_position_heading_and_boundaries(
    config: RoundaboutConfig,
) -> None:
    scene = build_roundabout(config)
    assert len(scene.network.lanes) == 24
    assert len(scene.network.edges) == 24
    for source, target in scene.network.edges:
        first, second = scene.network.lanes[source], scene.network.lanes[target]
        assert first.end.distance_to(second.start) < 1e-10
        assert abs(normalize_angle(first.heading(first.length) - second.heading(0))) < 1e-10
        for lateral in (-config.lane_width / 2, config.lane_width / 2):
            assert (
                first.position(first.length, lateral).distance_to(second.position(0, lateral))
                < 1e-10
            )
        assert source in scene.network.predecessors(target)
        assert target in scene.network.successors(source)


def test_ring_closes_counterclockwise_with_correct_total_length() -> None:
    scene = build_roundabout()
    ring = [lane for name, lane in scene.network.lanes.items() if name.startswith("ring.")]
    assert sum(lane.length for lane in ring) == pytest.approx(
        math.tau * scene.config.circulating_radius
    )
    for lane in ring:
        for fraction in (0.0, 0.3, 0.8, 1.0):
            point = lane.position(fraction * lane.length) - scene.config.center
            assert point.norm == pytest.approx(scene.config.circulating_radius)
            radial_angle = math.atan2(point.y, point.x)
            assert (
                abs(
                    normalize_angle(
                        lane.heading(fraction * lane.length) - radial_angle - math.pi / 2
                    )
                )
                < 1e-10
            )


@pytest.mark.parametrize("arm", ARMS)
def test_access_roads_obey_right_hand_traffic(arm: str) -> None:
    scene = build_roundabout()
    angle = ARMS.index(arm) * math.pi / 2
    approach = scene.approaches[arm]
    incoming, outgoing = (
        scene.network.lanes[name] for name in (approach.incoming, approach.outgoing)
    )
    assert abs(normalize_angle(incoming.heading(0) - angle - math.pi)) < 1e-10
    assert abs(normalize_angle(outgoing.heading(0) - angle)) < 1e-10
    local_in = (incoming.start - scene.config.center).rotated(-angle)
    local_out = (outgoing.end - scene.config.center).rotated(-angle)
    assert local_in.y == pytest.approx(scene.config.lane_width / 2)
    assert local_out.y == pytest.approx(-scene.config.lane_width / 2)
    assert scene.network.predecessors(approach.incoming) == ()
    assert scene.network.successors(approach.outgoing) == ()


@pytest.mark.parametrize("origin,destination", [(a, b) for a in ARMS for b in ARMS if a != b])
def test_all_twelve_origin_destination_pairs_are_reachable(origin: str, destination: str) -> None:
    scene = build_roundabout()
    # Reachability verifies topology only; vehicle route generation belongs to Phase 3.
    pending = [scene.approaches[origin].incoming]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current not in visited:
            visited.add(current)
            pending.extend(scene.network.successors(current))
    assert scene.approaches[destination].outgoing in visited


def test_translation_changes_positions_but_not_topology_or_headings() -> None:
    offset = Vec2(43, -79)
    original = build_roundabout()
    shifted = build_roundabout(RoundaboutConfig(center=offset))
    assert original.network.edges == shifted.network.edges
    for name, first in original.network.lanes.items():
        second = shifted.network.lanes[name]
        for fraction in (0.0, 0.5, 1.0):
            station = fraction * first.length
            assert (first.position(station) + offset).distance_to(second.position(station)) < 1e-10
            assert first.heading(station) == pytest.approx(second.heading(station))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RoundaboutConfig(inner_radius=0.0),
        lambda: RoundaboutConfig(lane_width=-1.0),
        lambda: RoundaboutConfig(road_length=math.inf),
        lambda: RoundaboutConfig(connection_radius=1.0),
        lambda: RoundaboutConfig(connection_radius=100.0),
        lambda: RoundaboutConfig(speed_limit=math.nan),
    ],
)
def test_invalid_roundabout_configurations_are_rejected(
    factory: Callable[[], RoundaboutConfig],
) -> None:
    with pytest.raises(ValueError):
        factory()
