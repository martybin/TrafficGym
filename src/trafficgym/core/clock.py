"""Fixed-step simulation time, independent of rendering and wall-clock timers."""

import math
from dataclasses import dataclass

from trafficgym.core.geometry import positive


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Physics/policy frequencies in Hz and a finite simulated-time horizon."""

    physics_frequency: int = 30
    policy_frequency: int = 5
    episode_duration: float = 120.0

    def __post_init__(self) -> None:
        for name in ("physics_frequency", "policy_frequency"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.physics_frequency % self.policy_frequency:
            raise ValueError("physics_frequency must be an integer multiple of policy_frequency")
        positive(self.episode_duration, "episode_duration")
        positive(self.episode_duration * self.physics_frequency, "horizon step count")

    @property
    def dt(self) -> float:
        return 1.0 / self.physics_frequency

    @property
    def steps_per_action(self) -> int:
        """Frequency-ratio contract for future policy adapters."""
        return self.physics_frequency // self.policy_frequency

    @property
    def max_steps(self) -> int:
        """Round up, tolerating one multiplication ULP at an integer boundary."""
        scaled = self.episode_duration * self.physics_frequency
        return max(1, math.ceil(math.nextafter(scaled, -math.inf)))


class SimulationClock:
    """Integer tick count avoids accumulated floating-point simulation-time drift."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self._steps = 0
        self._paused = False

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def time(self) -> float:
        return self._steps * self.config.dt

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def finished(self) -> bool:
        return self._steps >= self.config.max_steps

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def tick(self, *, force: bool = False) -> bool:
        """Advance one tick; force allows a single tick while remaining paused."""
        if self.finished or (self.paused and not force):
            return False
        self._steps += 1
        return True
