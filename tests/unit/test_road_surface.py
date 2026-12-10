"""Whole-area road coverage, holes, merge unions, portal openings, and real rays."""

import math

import pytest

from trafficgym.core.collision import OrientedBox
from trafficgym.core.geometry import Vec2, unit_vector
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.roads.surface import RoadSurface


@pytest.fixture(scope="module")
def road() -> RoadSurface:
    return RoadSurface(build_roundabout())


def test_point_and_whole_body_coverage(road: RoadSurface) -> None:
    assert not road.contains_point(Vec2(0, 0))
    radius = road.scene.config.circulating_radius
    assert road.contains_point(Vec2(radius, 0))
    assert road.covers_box(OrientedBox(Vec2(radius, 0), 4, 1, math.pi / 2))
    # All corners lie on the ring, but the body covers the central hole.
    giant = OrientedBox(Vec2(0, 0), 28, 28)
    assert all(road.contains_point(point) for point in giant.corners)
    assert not road.covers_box(giant)
    lane = road.scene.network.lanes["east.incoming"]
    assert not road.contains_point(lane.position(30, -2))


def test_sweep_crossing_island_is_offroad_even_when_endpoints_fit(road: RoadSurface) -> None:
    radius = road.scene.config.circulating_radius
    first = OrientedBox(Vec2(-radius, 0), 4, 1, math.pi / 2)
    last = OrientedBox(Vec2(radius, 0), 4, 1, math.pi / 2)
    assert road.covers_box(first) and road.covers_box(last)
    assert not road.covers_sweep(first, last)


def test_liDAR_sees_island_and_not_shared_lane_divider(road: RoadSurface) -> None:
    radius = road.scene.config.circulating_radius
    radial = unit_vector(math.pi / 4)
    assert road.ray_distance(radial * radius, radial * -1, 50) == pytest.approx(1.75, abs=0.003)
    lane = road.scene.network.lanes["east.incoming"]
    point = lane.position(30)
    assert road.ray_distance(point, Vec2(0, -1), 50) == pytest.approx(5.25, abs=1e-8)


def test_open_access_portals_have_no_false_curb_or_offroad_event(road: RoadSurface) -> None:
    lane = road.scene.network.lanes["east.outgoing"]
    point = lane.end + Vec2(2, 0)
    assert road.covers_box(OrientedBox(point, 4, 1.8))
    assert road.ray_distance(point, Vec2(1, 0), 50) is None
    entry = road.scene.network.lanes["east.entry"]
    point = entry.position(entry.length - 0.1)
    distance = road.ray_distance(point, unit_vector(entry.heading(entry.length)), 20)
    assert distance is None or distance > 1
