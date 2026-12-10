"""A minimal single-vehicle fixed-step runner; no traffic or rendering dependency."""

import math
from collections.abc import Callable
from dataclasses import replace

from trafficgym.core.clock import SimulationClock, SimulationConfig
from trafficgym.core.geometry import finite
from trafficgym.vehicles.controller import LanePath
from trafficgym.vehicles.dynamics import bicycle_step
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import Vehicle

type ControlSource = VehicleControl | Callable[[Vehicle], VehicleControl]


class VehicleSimulation:
    """Integrate immutable snapshots at fixed dt, with pause/resume and reset."""

    def __init__(
        self,
        vehicle: Vehicle,
        config: SimulationConfig | None = None,
        *,
        path: LanePath | None = None,
    ) -> None:
        self._initial = vehicle
        self._vehicle = vehicle
        self.clock = SimulationClock(config)
        self.path = path
        self._accumulator = 0.0

    @property
    def vehicle(self) -> Vehicle:
        return self._vehicle

    def reset(self) -> None:
        """Restore the original snapshot, unpause, and discard pending wall time."""
        self._vehicle = self._initial
        self.clock = SimulationClock(self.clock.config)
        self._accumulator = 0.0

    def step(self, control: VehicleControl, *, force: bool = False) -> VehicleState:
        """Apply one physical control for one fixed step, or leave paused state intact."""
        if self.clock.finished or (self.clock.paused and not force):
            return self.vehicle.state
        state = bicycle_step(self.vehicle.state, control, self.vehicle.config, self.clock.config.dt)
        lane = self.vehicle.current_lane
        if self.path is not None:
            lane = self.path.lanes[self.path.project(state.position).lane_index].lane_id
        updated = replace(self.vehicle, state=state, current_lane=lane)
        self.clock.tick(force=force)
        self._vehicle = updated
        return state

    def advance(self, elapsed: float, control: ControlSource) -> int:
        """Consume wall time using whole fixed ticks, retaining fractional remainder.

        A callable control is evaluated on every physics tick, so deterministic
        feedback does not depend on the display refresh rate. Paused wall time is
        discarded. No catch-up time is dropped while running, up to the horizon.
        """
        finite(elapsed, "elapsed")
        if elapsed < 0:
            raise ValueError("elapsed must be nonnegative")
        if self.clock.paused or self.clock.finished:
            self._accumulator = 0.0
            return 0
        total = self._accumulator + elapsed
        remaining = self.clock.config.max_steps - self.clock.steps
        count = (
            remaining
            if total >= remaining * self.clock.config.dt
            else min(math.floor((total + 1e-12) / self.clock.config.dt), remaining)
        )
        for _ in range(count):
            action = control(self.vehicle) if callable(control) else control
            self.step(action)
        self._accumulator = (
            0.0 if self.clock.finished else max(0.0, total - count * self.clock.config.dt)
        )
        return count
