"""Offscreen rendering, scene immutability, and real CLI screenshot output."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from trafficgym.core.geometry import Vec2
from trafficgym.rendering.camera import Camera
from trafficgym.roads.roundabout import build_roundabout

pygame = pytest.importorskip("pygame", reason="Install the render extra to test Pygame rendering")
# The renderer must be imported only after confirming the optional dependency.
from trafficgym.rendering.renderer import ASPHALT, ISLAND, RoadRenderer  # noqa: E402


def test_offscreen_render_uses_geometry_without_mutating_scene(tmp_path: Path) -> None:
    scene = build_roundabout()
    before = (dict(scene.network.lanes), scene.network.edges, scene.config)
    camera = Camera.fit(*scene.bounds)
    renderer = RoadRenderer()
    surface = pygame.Surface((camera.width, camera.height))
    renderer.draw(surface, scene, camera)
    assert before == (dict(scene.network.lanes), scene.network.edges, scene.config)
    center = tuple(round(v) for v in camera.world_to_screen(scene.config.center))
    assert tuple(surface.get_at(center))[:3] == ISLAND
    for arm in scene.approaches.values():
        lane = scene.network.lanes[arm.incoming]
        point = tuple(round(v) for v in camera.world_to_screen(lane.position(lane.length * 0.25)))
        assert tuple(surface.get_at(point))[:3] == ASPHALT
    ring_point = scene.config.center + Vec2(scene.config.circulating_radius, 0)
    pixel = tuple(round(v) for v in camera.world_to_screen(ring_point))
    assert tuple(surface.get_at(pixel))[:3] == ASPHALT
    destination = tmp_path / "roundabout.png"
    pygame.image.save(surface, str(destination))
    assert pygame.image.load(str(destination)).get_size() == (camera.width, camera.height)
    renderer.draw(surface, scene, camera, show_centerlines=True)
    assert before == (dict(scene.network.lanes), scene.network.edges, scene.config)


def test_renderer_rejects_mismatched_surface_dimensions() -> None:
    scene = build_roundabout()
    with pytest.raises(ValueError, match="dimensions"):
        RoadRenderer().draw(pygame.Surface((100, 100)), scene, Camera())
    with pytest.raises(ValueError):
        RoadRenderer(sample_spacing=0)


def test_cli_headless_screenshot_without_display(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "scene.png"
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    result = subprocess.run(
        [
            str(
                Path(sys.executable).parent
                / ("trafficgym.exe" if os.name == "nt" else "trafficgym")
            ),
            "demo",
            "--headless",
            "--output",
            str(output),
            "--frames",
            "2",
            "--width",
            "800",
            "--height",
            "700",
            "--center",
            "70",
            "-40",
            "--centerlines",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "24 lanes" in result.stdout
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pygame.image.load(str(output)).get_size() == (800, 700)


def test_cli_interactive_path_with_dummy_display(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment["SDL_VIDEODRIVER"] = "dummy"
    output = tmp_path / "window.png"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from trafficgym.cli import main; raise SystemExit(main())",
            "demo",
            "--frames",
            "2",
            "--output",
            str(output),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.exists()
