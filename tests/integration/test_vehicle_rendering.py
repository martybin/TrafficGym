"""Vehicle rasterization and the real driving CLI with bounded headless execution."""

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from trafficgym.cli import main
from trafficgym.core.clock import SimulationConfig
from trafficgym.core.geometry import Vec2
from trafficgym.core.simulation import VehicleSimulation
from trafficgym.rendering.camera import Camera
from trafficgym.roads.roundabout import Roundabout
from trafficgym.scenarios.roundabout import create_vehicle_demo
from trafficgym.vehicles.controller import PurePursuitController
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig

pygame = pytest.importorskip("pygame", reason="Install render extra for graphical vehicle tests")
from trafficgym.rendering.vehicle import BODY_COLOR, VehicleRenderer  # noqa: E402


def test_vehicle_pixels_follow_body_geometry_without_mutation() -> None:
    vehicle = Vehicle("ego")
    camera = Camera(width=400, height=300, pixels_per_meter=20)
    surface = pygame.Surface((400, 300))
    before = vehicle.body_corners()
    VehicleRenderer().draw(surface, vehicle, camera)
    # The body extends forward of the rear axle, not symmetrically around it.
    body = tuple(round(v) for v in camera.world_to_screen(Vec2(1, 0)))
    behind = tuple(round(v) for v in camera.world_to_screen(Vec2(-2, 0)))
    assert tuple(surface.get_at(body))[:3] == BODY_COLOR
    assert tuple(surface.get_at(behind))[:3] == (0, 0, 0)
    assert vehicle.body_corners() == before
    with pytest.raises(ValueError):
        VehicleRenderer().draw(pygame.Surface((100, 100)), vehicle, camera)


def test_headless_physics_result_is_independent_of_draw_count(tmp_path: Path) -> None:
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    summaries = []
    for frames, fps in ((1, 20), (3, 100)):
        output = tmp_path / f"vehicle-{frames}.png"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from trafficgym.cli import main; raise SystemExit(main())",
                "demo",
                "--headless",
                "--vehicle",
                "follow",
                "--steps",
                "300",
                "--frames",
                str(frames),
                "--fps",
                str(fps),
                "--output",
                str(output),
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        summaries.append(
            next(line for line in result.stdout.splitlines() if line.startswith("Physics steps:"))
        )
        assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert summaries[0] == summaries[1]
    assert "Physics steps: 300; time: 10.000000 s" in summaries[0]
    assert (tmp_path / "vehicle-1.png").read_bytes() == (tmp_path / "vehicle-3.png").read_bytes()


def test_interactive_manual_controls_pause_step_and_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Exercise the actual CLI event/input wiring with an SDL dummy window.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    observed: list[VehicleSimulation] = []
    from trafficgym import cli

    def create(
        scene: Roundabout,
        *,
        simulation_config: SimulationConfig | None = None,
        vehicle_config: VehicleConfig | None = None,
    ) -> tuple[VehicleSimulation, PurePursuitController]:
        # A wrapper records the real simulation while preserving real construction.
        result = create_vehicle_demo(
            scene, simulation_config=simulation_config, vehicle_config=vehicle_config
        )
        observed.append(result[0])
        return result

    monkeypatch.setattr(cli, "create_vehicle_demo", create)
    events = iter(
        [
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n)],
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: next(events, []))
    keys: dict[int, bool] = defaultdict(bool, {pygame.K_UP: True, pygame.K_LEFT: True})
    monkeypatch.setattr(pygame.key, "get_pressed", lambda: keys)
    assert (
        main(
            [
                "demo",
                "--vehicle",
                "manual",
                "--frames",
                "5",
                "--output",
                str(tmp_path / "manual.png"),
            ]
        )
        == 0
    )
    simulation = observed[0]
    assert simulation.clock.paused
    assert simulation.clock.steps == 1
    assert simulation.vehicle.state.velocity > 0
    assert simulation.vehicle.state.steering_angle > 0
    assert (tmp_path / "manual.png").exists()
