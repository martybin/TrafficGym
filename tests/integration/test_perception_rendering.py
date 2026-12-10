"""Perception CLI previews use the same headless physics and read-only geometry."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from trafficgym.core.safety import SafetyMonitor
from trafficgym.rendering.camera import Camera
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.roads.surface import RoadSurface
from trafficgym.traffic.traffic_manager import TrafficManager
from trafficgym.vehicles.sensors import LidarConfig, LidarSensor

pygame = pytest.importorskip("pygame", reason="Install render extra for perception overlays")
from trafficgym.rendering.overlays import PerceptionOverlay  # noqa: E402


def test_overlay_does_not_change_physics_snapshots_or_event_history() -> None:
    scene = build_roundabout()
    monitor = SafetyMonitor(RoadSurface(scene))
    manager = TrafficManager(scene, monitor=monitor)
    manager.step()
    before = dict(manager.participants), manager.clock.steps, manager.stats, monitor.events
    camera = Camera.fit(*scene.bounds)
    surface = pygame.Surface((camera.width, camera.height))
    overlay = PerceptionOverlay(monitor, LidarSensor(LidarConfig(noise_std=0.1)))
    overlay.draw(surface, camera, manager.vehicles)
    assert before == (
        dict(manager.participants),
        manager.clock.steps,
        manager.stats,
        monitor.events,
    )
    assert "Safety entries:" in overlay.summary()


@pytest.mark.parametrize("mode", [["--traffic"], ["--vehicle", "follow"]])
def test_headless_perception_cli_has_reproducible_render_only_frames(
    mode: list[str], tmp_path: Path
) -> None:
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    summaries = []
    pngs = []
    for frames in (1, 3):
        output = tmp_path / f"perception-{frames}.png"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from trafficgym.cli import main; raise SystemExit(main())",
                "demo",
                *mode,
                "--sensors",
                "--headless",
                "--steps",
                "60",
                "--frames",
                str(frames),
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
            tuple(
                line
                for line in result.stdout.splitlines()
                if line.startswith(("Physics steps:", "Safety entries:"))
            )
        )
        pngs.append(output.read_bytes())
    assert summaries[0] == summaries[1]
    assert pngs[0] == pngs[1]
    assert pngs[0].startswith(b"\x89PNG\r\n\x1a\n")
