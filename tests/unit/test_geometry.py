"""Independent numerical identities for world vectors and angle conventions."""

import math

import pytest

from trafficgym.core.geometry import Vec2, normalize_angle, unit_vector


@pytest.mark.parametrize("angle", [-20.3, -math.tau, -math.pi, 0.0, math.pi, math.tau, 13.2])
def test_angle_wrap_preserves_direction(angle: float) -> None:
    wrapped = normalize_angle(angle)
    assert -math.pi <= wrapped < math.pi
    assert math.cos(wrapped) == pytest.approx(math.cos(angle))
    assert math.sin(wrapped) == pytest.approx(math.sin(angle))
    assert normalize_angle(wrapped) == pytest.approx(wrapped)


def test_vectors_obey_euclidean_geometry() -> None:
    vector = Vec2(3.0, 4.0)
    assert vector.norm == 5.0
    assert vector.normalized().norm == pytest.approx(1.0)
    assert vector.dot(Vec2(-4.0, 3.0)) == 0.0
    assert vector.distance_to(Vec2(6.0, 8.0)) == 5.0
    rotated = vector.rotated(math.pi / 2)
    assert (rotated.x, rotated.y) == pytest.approx((-4.0, 3.0))
    restored = rotated.rotated(-math.pi / 2)
    assert restored.distance_to(vector) < 1e-12
    assert unit_vector(math.pi / 2).distance_to(Vec2(0, 1)) < 1e-12


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_nonfinite_geometry_is_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        Vec2(value, 0.0)
    with pytest.raises(ValueError):
        normalize_angle(value)
    with pytest.raises(ValueError):
        unit_vector(value)


def test_zero_vector_has_no_unit_direction() -> None:
    with pytest.raises(ValueError, match="positive"):
        Vec2(0.0, 0.0).normalized()


def test_small_nonzero_vector_can_be_normalized() -> None:
    assert Vec2(1e-310, 0.0).normalized() == Vec2(1.0, 0.0)
