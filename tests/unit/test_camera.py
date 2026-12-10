"""Camera inversion, SI scaling, screen orientation, and viewport fitting."""

import math

import pytest

from trafficgym.core.geometry import Vec2
from trafficgym.rendering.camera import Camera


def test_camera_world_and_screen_axis_conventions() -> None:
    camera = Camera(width=800, height=600, center=Vec2(10, 20), pixels_per_meter=2)
    assert camera.world_to_screen(Vec2(10, 20)) == (400, 300)
    assert camera.world_to_screen(Vec2(11, 20)) == (402, 300)
    assert camera.world_to_screen(Vec2(10, 21)) == (400, 298)


@pytest.mark.parametrize("point", [Vec2(0, 0), Vec2(-10.2, 87.6), Vec2(1e4, -1e4)])
@pytest.mark.parametrize("scale", [0.25, 4.0, 30.0])
def test_camera_transform_is_invertible(point: Vec2, scale: float) -> None:
    camera = Camera(center=Vec2(50, -20), pixels_per_meter=scale)
    screen = camera.world_to_screen(point)
    assert camera.screen_to_world(*screen).distance_to(point) < 1e-10


def test_fit_includes_bounds_with_pixel_padding() -> None:
    lower, upper = Vec2(-10, -5), Vec2(30, 15)
    camera = Camera.fit(lower, upper, width=800, height=600, padding=50)
    assert camera.center == Vec2(10, 5)
    assert camera.pixels_per_meter == 17.5
    for point in (lower, upper, Vec2(lower.x, upper.y), Vec2(upper.x, lower.y)):
        x, y = camera.world_to_screen(point)
        assert 50 <= x <= 750
        assert 50 <= y <= 550


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf])
def test_invalid_camera_scale_is_rejected(scale: float) -> None:
    with pytest.raises(ValueError):
        Camera(pixels_per_meter=scale)


@pytest.mark.parametrize("width", [0, -10, True])
def test_invalid_camera_dimensions_are_rejected(width: int) -> None:
    with pytest.raises(ValueError):
        Camera(width=width)


def test_invalid_camera_bounds_and_padding_are_rejected() -> None:
    with pytest.raises(ValueError):
        Camera.fit(Vec2(0, 0), Vec2(0, 10))
    with pytest.raises(ValueError):
        Camera.fit(Vec2(0, 0), Vec2(10, 10), width=100, padding=60)
    with pytest.raises(ValueError):
        Camera.fit(Vec2(0, 0), Vec2(10, 10), padding=math.nan)


def test_zero_padding_is_valid() -> None:
    camera = Camera.fit(Vec2(0, 0), Vec2(10, 10), width=100, height=100, padding=0)
    assert camera.world_to_screen(Vec2(0, 0)) == (0, 100)
    assert camera.world_to_screen(Vec2(10, 10)) == (100, 0)
