"""Traffic CLI rendering is optional and cannot change the simulated trajectory."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from trafficgym.cli import main

pygame = pytest.importorskip("pygame", reason="Install render extra for traffic rendering tests")


def test_headless_traffic_draw_count_does_not_change_physics(tmp_path: Path) -> None:
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    results = []
    images = []
    for frames, fps in ((1, 10), (3, 60)):
        output = tmp_path / f"traffic-{frames}.png"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from trafficgym.cli import main; raise SystemExit(main())",
                "demo",
                "--traffic",
                "--headless",
                "--steps",
                "180",
                "--seed",
                "13",
                "--random-driver-fraction",
                "0.5",
                "--spawn-rate",
                "0.5",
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
        results.append(
            next(line for line in result.stdout.splitlines() if line.startswith("Physics steps:"))
        )
        images.append(output.read_bytes())
    assert results[0] == results[1]
    assert "Physics steps: 180; time: 6.000000 s" in results[0]
    assert images[0] == images[1]
    assert images[0].startswith(b"\x89PNG\r\n\x1a\n")


def test_interactive_traffic_pause_and_single_step_with_dummy_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    events = iter(
        [
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n)],
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: next(events, []))
    output = tmp_path / "interactive.png"
    assert main(["demo", "--traffic", "--frames", "2", "--output", str(output)]) == 0
    assert "Physics steps: 1;" in capsys.readouterr().out
    assert output.exists()
