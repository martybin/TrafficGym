"""Time invariance, pause/single-step semantics, horizons, and reproducible reset."""

import math
from collections.abc import Callable

import pytest

from trafficgym.core.clock import SimulationClock, SimulationConfig
from trafficgym.core.simulation import VehicleSimulation
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle


def test_default_frequency_ratio_and_integer_simulation_time() -> None:
    config = SimulationConfig()
    assert config.dt == 1 / 30
    assert config.steps_per_action == 6
    clock = SimulationClock(config)
    for _ in range(config.max_steps):
        assert clock.tick()
    assert clock.time == 120.0
    assert clock.steps == 3600
    assert clock.finished
    assert not clock.tick(force=True)


def test_pause_resume_single_step_and_reset() -> None:
    simulation = VehicleSimulation(Vehicle("ego", state=VehicleState(velocity=3)))
    initial = simulation.vehicle
    simulation.clock.pause()
    assert simulation.advance(10, VehicleControl()) == 0
    assert simulation.step(VehicleControl()) == initial.state
    simulation.step(VehicleControl(), force=True)
    assert simulation.clock.paused
    assert simulation.clock.steps == 1
    assert simulation.vehicle.state.x == pytest.approx(0.1)
    assert simulation.advance(100, VehicleControl()) == 0
    simulation.clock.resume()
    assert simulation.advance(1 / 30, VehicleControl()) == 1
    assert simulation.vehicle.state.x == pytest.approx(0.2)
    simulation.reset()
    assert simulation.vehicle == initial
    assert simulation.clock.steps == 0
    assert not simulation.clock.paused


@pytest.mark.parametrize("frame_times", [[1 / 60] * 600, [1 / 30] * 300, [0.1] * 100, [10.0]])
def test_constant_input_is_independent_of_render_frequency(frame_times: list[float]) -> None:
    vehicle = Vehicle("ego")
    control = VehicleControl(acceleration=1, steering_angle=0.1)
    expected = VehicleSimulation(vehicle)
    actual = VehicleSimulation(vehicle)
    for _ in range(300):
        expected.step(control)
    for elapsed in frame_times:
        actual.advance(elapsed, control)
    assert actual.clock.steps == expected.clock.steps == 300
    assert actual.vehicle == expected.vehicle


def test_feedback_runs_on_every_physics_tick() -> None:
    simulation = VehicleSimulation(Vehicle("ego"))
    observed = []

    def controls(vehicle: Vehicle) -> VehicleControl:
        observed.append(vehicle.state.velocity)
        return VehicleControl(acceleration=1)

    assert simulation.advance(0.2, controls) == 6
    assert observed == pytest.approx([index / 30 for index in range(6)])


def test_decimal_horizon_does_not_add_a_spurious_tick() -> None:
    # 0.14*50 evaluates slightly above 7 in binary floating-point arithmetic.
    config = SimulationConfig(physics_frequency=50, episode_duration=0.14)
    assert config.max_steps == 7


def test_large_finite_elapsed_time_stops_at_horizon_without_overflow() -> None:
    simulation = VehicleSimulation(Vehicle("ego"), SimulationConfig(episode_duration=0.1))
    assert simulation.advance(1e308, VehicleControl()) == 3
    assert simulation.clock.finished


def test_fractional_time_is_retained_and_horizon_is_respected() -> None:
    simulation = VehicleSimulation(Vehicle("ego"), SimulationConfig(episode_duration=0.01))
    assert simulation.advance(1 / 120, VehicleControl()) == 0
    assert simulation.advance(1 / 120, VehicleControl()) == 0
    assert simulation.advance(1 / 60, VehicleControl()) == 1
    assert simulation.clock.finished
    assert simulation.clock.time == 1 / 30
    assert simulation.advance(100, VehicleControl()) == 0
    assert simulation.clock.steps == 1


def test_reset_replays_exact_same_state_sequence() -> None:
    simulation = VehicleSimulation(Vehicle("ego"))
    controls = [VehicleControl(2, 0.1)] * 30 + [VehicleControl(-3, -0.2)] * 30
    first = [simulation.step(control) for control in controls]
    simulation.reset()
    assert [simulation.step(control) for control in controls] == first


@pytest.mark.parametrize("elapsed", [-1.0, math.inf, math.nan])
def test_invalid_elapsed_time_is_rejected(elapsed: float) -> None:
    simulation = VehicleSimulation(Vehicle("ego"))
    with pytest.raises(ValueError):
        simulation.advance(elapsed, VehicleControl())
    assert simulation.clock.steps == 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SimulationConfig(physics_frequency=0),
        lambda: SimulationConfig(physics_frequency=True),
        lambda: SimulationConfig(policy_frequency=0),
        lambda: SimulationConfig(policy_frequency=7),
        lambda: SimulationConfig(policy_frequency=60),
        lambda: SimulationConfig(episode_duration=math.inf),
        lambda: SimulationConfig(episode_duration=0),
    ],
)
def test_invalid_simulation_configuration(factory: Callable[[], SimulationConfig]) -> None:
    with pytest.raises(ValueError):
        factory()
