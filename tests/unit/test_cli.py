"""Invalid CLI inputs fail before initializing the graphics backend."""

import pytest

from trafficgym.cli import main


@pytest.mark.parametrize(
    "arguments",
    [
        ["--frames", "0"],
        ["--road-length", "nan"],
        ["--inner-radius", "-1"],
        ["--connection-radius", "1000"],
        ["--width", "100"],
        ["--output", "scene.jpg"],
    ],
)
def test_invalid_demo_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["demo", "--headless", *arguments])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--target-speed", "nan"],
        ["--target-speed", "20"],
        ["--steps", "-1"],
        ["--physics-frequency", "32"],
        ["--duration", "0"],
        ["--duration", "nan"],
    ],
)
def test_invalid_vehicle_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["demo", "--vehicle", "follow", "--headless", *arguments])
    assert error.value.code == 2


def test_steps_require_a_headless_vehicle() -> None:
    with pytest.raises(SystemExit):
        main(["demo", "--headless", "--steps", "2"])
    with pytest.raises(SystemExit):
        main(["demo", "--vehicle", "follow", "--steps", "2"])


@pytest.mark.parametrize(
    "arguments",
    [
        ["--spawn-rate", "-1"],
        ["--spawn-rate", "nan"],
        ["--spawn-rate", "31"],
        ["--random-driver-fraction", "2"],
        ["--vehicle", "manual"],
    ],
)
def test_invalid_traffic_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["demo", "--traffic", "--headless", *arguments])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--lidar-rays", "0"],
        ["--lidar-range", "nan"],
        ["--lidar-fov", "0"],
        ["--lidar-fov", "361"],
        ["--lidar-noise", "-1"],
    ],
)
def test_invalid_perception_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["demo", "--traffic", "--sensors", "--headless", *arguments])
    assert error.value.code == 2


def test_sensor_overlay_requires_a_vehicle() -> None:
    with pytest.raises(SystemExit):
        main(["demo", "--sensors", "--headless"])
