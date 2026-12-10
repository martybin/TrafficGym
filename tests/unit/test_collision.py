"""Independent geometry/oracle checks, contact conventions, and between-tick hits."""

import math
import random
from dataclasses import replace

import pytest
from shapely.geometry import Polygon

from trafficgym.core.collision import (
    OrientedBox,
    boxes_overlap,
    broad_phase_overlap,
    ray_box_distance,
    rotation_slices,
    swept_boxes_overlap,
)
from trafficgym.core.geometry import Vec2
from trafficgym.vehicles.vehicle import Vehicle


@pytest.mark.parametrize(
    "center,expected",
    [
        (Vec2(0, 0), True),
        (Vec2(4, 0), True),
        (Vec2(4, 2), True),
        (Vec2(4.01, 0), False),
        (Vec2(0, 2.01), False),
    ],
)
def test_sat_touching_overlap_and_separation(center: Vec2, expected: bool) -> None:
    first = OrientedBox(Vec2(0, 0), 4, 2)
    second = replace(first, center=center)
    assert boxes_overlap(first, second) == expected
    assert boxes_overlap(second, first) == expected


def test_sat_matches_independent_polygon_oracle_for_rotated_rectangles() -> None:
    rng = random.Random(17)
    for _ in range(150):
        boxes = [
            OrientedBox(
                Vec2(rng.uniform(-5, 5), rng.uniform(-5, 5)),
                rng.uniform(1, 6),
                rng.uniform(0.5, 3),
                rng.uniform(-math.pi, math.pi),
            )
            for _ in range(2)
        ]
        polygons = [Polygon([(p.x, p.y) for p in box.corners]) for box in boxes]
        expected = polygons[0].intersects(polygons[1])
        assert boxes_overlap(boxes[0], boxes[1]) == expected
        if expected:
            assert broad_phase_overlap(boxes[0], boxes[1])


def test_vehicle_box_respects_body_center_offset() -> None:
    vehicle = Vehicle("ego")
    box = OrientedBox.from_vehicle(vehicle)
    assert box.center == Vec2(1.35, 0)
    assert all(any(a.distance_to(b) < 1e-12 for b in box.corners) for a in vehicle.body_corners())


def test_continuous_translation_catches_fast_swapping_vehicles() -> None:
    first = OrientedBox(Vec2(-10, 0), 2, 2)
    second = replace(first, center=Vec2(10, 0))
    assert not boxes_overlap(first, second)
    hit = swept_boxes_overlap(first, second, second, first)
    assert hit is not None
    assert hit.time_fraction == pytest.approx(0.45, abs=1e-8)
    assert not hit.conservative
    parallel = replace(first, center=Vec2(-10, 3))
    assert (
        swept_boxes_overlap(first, second, parallel, replace(parallel, center=Vec2(10, 3))) is None
    )


def test_rotational_sweep_catches_contact_away_from_both_endpoints() -> None:
    first = OrientedBox(Vec2(0, 0), 8, 0.2, -math.pi / 4)
    last = replace(first, heading=math.pi / 4)
    obstacle = OrientedBox(Vec2(3, 0), 0.2, 0.2)
    assert not boxes_overlap(first, obstacle)
    assert not boxes_overlap(last, obstacle)
    hit = swept_boxes_overlap(first, last, obstacle, obstacle)
    assert hit is not None and hit.conservative
    assert 0 < hit.time_fraction < 1
    pieces = list(rotation_slices(first, last, max_rotation=0.1))
    for index, (start, _end) in enumerate(pieces):
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            angle = first.heading + (last.heading - first.heading) * (index + fraction) / len(
                pieces
            )
            actual = replace(first, heading=angle)
            for corner in actual.corners:
                local = corner - start.center
                assert abs(local.dot(start.axes[0])) <= start.length / 2 + 1e-12
                assert abs(local.dot(start.axes[1])) <= start.width / 2 + 1e-12


def test_ray_slabs_return_metric_distances_and_inside_zero() -> None:
    box = OrientedBox(Vec2(10, 0), 4, 2)
    assert ray_box_distance(Vec2(0, 0), Vec2(2, 0), box, 20) == 8
    assert ray_box_distance(Vec2(10, 0), Vec2(1, 0), box, 20) == 0
    assert ray_box_distance(Vec2(0, 2), Vec2(1, 0), box, 20) is None
    assert ray_box_distance(Vec2(0, 1), Vec2(1, 0), box, 8) == 8
    assert ray_box_distance(Vec2(0, 0), Vec2(-1, 0), box, 20) is None
    rotated = OrientedBox(Vec2(10, 10), 4, 2, math.pi / 4)
    assert ray_box_distance(Vec2(0, 0), Vec2(1, 1), rotated, 30) == pytest.approx(
        math.sqrt(200) - 2
    )


def test_invalid_collision_geometry_is_rejected() -> None:
    with pytest.raises(ValueError):
        OrientedBox(Vec2(0, 0), 0, 1)
    box = OrientedBox(Vec2(0, 0), 4, 2)
    with pytest.raises(ValueError):
        ray_box_distance(Vec2(0, 0), Vec2(0, 0), box, 10)
    with pytest.raises(ValueError):
        swept_boxes_overlap(box, replace(box, length=5), box, box)
