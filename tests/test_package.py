"""Verify the installed package foundation and dependency-free headless import."""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import trafficgym


def test_package_import() -> None:
    """The installed package exposes its public version."""
    assert trafficgym.__version__ == "0.0.1"


def test_distribution_version_matches_package() -> None:
    """Installed distribution metadata agrees with the public package version."""
    assert version("trafficgym") == trafficgym.__version__


def test_headless_import_without_optional_frameworks(tmp_path: Path) -> None:
    """Import outside the checkout without a display or optional frameworks."""
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    script = """
import importlib.abc
import sys

blocked = {'numpy', 'pygame', 'torch', 'gymnasium', 'pettingzoo'}

class RejectOptionalFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise ImportError(f'Optional framework imported: {fullname}')
        return None

sys.meta_path.insert(0, RejectOptionalFrameworks())
import trafficgym
from trafficgym.rendering.camera import Camera
from trafficgym.roads.roundabout import build_roundabout
scene = build_roundabout()
assert len(scene.network.lanes) == 24
Camera.fit(*scene.bounds)
from trafficgym.scenarios.roundabout import create_vehicle_demo
simulation, controller = create_vehicle_demo(scene)
vehicle = simulation.vehicle
simulation.step(controller.control(vehicle.state, vehicle.config))
assert simulation.clock.steps == 1
from trafficgym.traffic.traffic_manager import TrafficManager
traffic = TrafficManager(scene)
traffic.step()
assert traffic.stats.active == 4
print(trafficgym.__version__)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == trafficgym.__version__
    assert result.stderr == ""
