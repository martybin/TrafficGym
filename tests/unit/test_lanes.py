"""Analytic lengths, finite projections, lateral signs, and tangent headings."""

import math

import pytest

from trafficgym.core.geometry import Vec2, normalize_angle, unit_vector
from trafficgym.roads.lane import CircularLane, Lane, StraightLane


def test_straight_lane_known_geometry() -> None:
    lane = StraightLane(lane_id="diagonal", start_point=Vec2(1, 2), end_point=Vec2(4, 6))
    assert lane.length == 5.0
    point = lane.position(2.5, 1.0)
    assert (point.x, point.y) == pytest.approx((1.7, 4.6))
    projected = lane.project(point)
    assert projected.longitudinal == pytest.approx(2.5)
    assert projected.lateral == pytest.approx(1.0)
    assert projected.distance == pytest.approx(1.0)
    assert lane.heading(0) == pytest.approx(math.atan2(4, 3))


@pytest.mark.parametrize("direction", [-1, 1])
def test_quarter_circle_known_geometry(direction: int) -> None:
    lane = CircularLane(
        lane_id="quarter",
        center=Vec2(2, 3),
        radius=10,
        start_angle=0,
        sweep=direction * math.pi / 2,
    )
    assert lane.length == pytest.approx(5 * math.pi)
    assert lane.start == Vec2(12, 3)
    assert lane.end.distance_to(Vec2(2, 3 + direction * 10)) < 1e-12
    assert lane.heading(0) == pytest.approx(direction * math.pi / 2)
    assert lane.position(0, 1).distance_to(Vec2(12 - direction, 3)) < 1e-12


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("fraction", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("lateral", [-1.0, 0.0, 1.0])
def test_circular_projection_across_angle_branch_cut(
    direction: int, fraction: float, lateral: float
) -> None:
    lane = CircularLane(
        lane_id="branch", center=Vec2(-5, 7), radius=12, start_angle=2.8, sweep=direction * 2.4
    )
    station = lane.length * fraction
    projection = lane.project(lane.position(station, lateral))
    assert projection.longitudinal == pytest.approx(station, abs=1e-10)
    assert projection.lateral == pytest.approx(lateral, abs=1e-10)
    assert projection.distance == pytest.approx(abs(lateral), abs=1e-10)


@pytest.mark.parametrize("clockwise", [False, True])
def test_full_circle_projection(clockwise: bool) -> None:
    lane = CircularLane(
        lane_id="full",
        center=Vec2(0, 0),
        radius=10,
        start_angle=2.8,
        sweep=-math.tau if clockwise else math.tau,
    )
    for fraction in (0.01, 0.25, 0.5, 0.75, 0.99):
        station = fraction * lane.length
        assert lane.project(lane.position(station)).longitudinal == pytest.approx(station)
    assert lane.project(lane.center).longitudinal == 0.0


def test_finite_segment_projection_clamps_to_nearest_endpoint() -> None:
    straight = StraightLane(lane_id="line", start_point=Vec2(0, 0), end_point=Vec2(10, 0))
    assert straight.project(Vec2(-2, 3)).longitudinal == 0.0
    projection = straight.project(Vec2(14, 3))
    assert projection.longitudinal == 10.0
    assert projection.lateral == pytest.approx(3.0)
    assert projection.distance == 5.0
    arc = CircularLane(
        lane_id="arc", center=Vec2(0, 0), radius=10, start_angle=0, sweep=math.pi / 2
    )
    assert arc.project(Vec2(10, -1)).longitudinal == 0.0
    assert arc.project(Vec2(-1, 10)).longitudinal == arc.length


@pytest.mark.parametrize(
    "lane",
    [
        StraightLane(lane_id="s", start_point=Vec2(1, 2), end_point=Vec2(-8, 4)),
        CircularLane(lane_id="ccw", center=Vec2(2, 1), radius=20, start_angle=0.4, sweep=1.5),
        CircularLane(lane_id="cw", center=Vec2(2, 1), radius=20, start_angle=0.4, sweep=-1.5),
    ],
)
def test_heading_matches_numerical_tangent(lane: Lane) -> None:
    station = 0.4 * lane.length
    difference = lane.position(station + 1e-4) - lane.position(station - 1e-4)
    measured = math.atan2(difference.y, difference.x)
    assert abs(normalize_angle(measured - lane.heading(station))) < 1e-8
    assert difference.normalized().dot(unit_vector(lane.heading(station))) == pytest.approx(1.0)


@pytest.mark.parametrize("value", [-1.0, math.inf, math.nan])
def test_invalid_lane_parameters(value: float) -> None:
    with pytest.raises(ValueError):
        StraightLane(lane_id="s", start_point=Vec2(0, 0), end_point=Vec2(1, 0), width=value)
    with pytest.raises(ValueError):
        CircularLane(lane_id="c", center=Vec2(0, 0), radius=value, start_angle=0, sweep=1)


def test_degenerate_lanes_and_out_of_range_coordinates_are_rejected() -> None:
    with pytest.raises(ValueError):
        StraightLane(lane_id="s", start_point=Vec2(1, 1), end_point=Vec2(1, 1))
    for sweep in (0, math.tau + 0.1, math.nan):
        with pytest.raises(ValueError):
            CircularLane(lane_id="c", center=Vec2(0, 0), radius=10, start_angle=0, sweep=sweep)
    with pytest.raises(ValueError):
        CircularLane(lane_id="c", center=Vec2(0, 0), radius=1, start_angle=0, sweep=1)
    lane = StraightLane(lane_id="s", start_point=Vec2(0, 0), end_point=Vec2(10, 0))
    for station in (-0.1, 10.1, math.inf, math.nan):
        with pytest.raises(ValueError):
            lane.position(station)
        with pytest.raises(ValueError):
            lane.heading(station)
