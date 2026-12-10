"""Longitudinal driver models; steering remains a deterministic tracking controller."""

import math
import random
from dataclasses import dataclass

from trafficgym.core.geometry import finite, positive
from trafficgym.vehicles.vehicle import Vehicle


@dataclass(frozen=True, slots=True)
class DriverConfig:
    """IDM/gap-acceptance settings in SI units, not measured human parameters."""

    desired_speed: float = 6.0
    minimum_gap: float = 2.0
    time_headway: float = 1.5
    comfortable_braking: float = 2.0
    acceleration_exponent: float = 4.0
    yield_time_gap: float = 3.0
    yield_distance: float = 6.0
    random_action_period: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "desired_speed",
            "minimum_gap",
            "time_headway",
            "comfortable_braking",
            "acceleration_exponent",
            "yield_time_gap",
            "yield_distance",
            "random_action_period",
        ):
            positive(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class Leader:
    """Net bumper gap and forward speed of a real or stationary virtual leader."""

    gap: float
    velocity: float

    def __post_init__(self) -> None:
        finite(self.gap, "gap")
        finite(self.velocity, "velocity")
        if self.velocity < 0:
            raise ValueError("Leader velocity must be nonnegative")


@dataclass(frozen=True, slots=True)
class RuleBasedDriver:
    """Intelligent Driver Model with physical acceleration/braking saturation."""

    config: DriverConfig = DriverConfig()

    def acceleration(
        self, vehicle: Vehicle, target_speed: float, leader: Leader | None = None
    ) -> float:
        positive(target_speed, "target_speed")
        speed = vehicle.state.velocity
        maximum = vehicle.config.max_acceleration
        interaction = 0.0
        if leader is not None:
            if leader.gap <= 0:
                return -vehicle.config.max_braking
            desired_gap = self.config.minimum_gap + max(
                0.0,
                speed * self.config.time_headway
                + speed
                * (speed - leader.velocity)
                / (2 * math.sqrt(maximum * self.config.comfortable_braking)),
            )
            interaction = (desired_gap / max(leader.gap, 1e-6)) ** 2
        requested = maximum * (
            1 - math.pow(speed / target_speed, self.config.acceleration_exponent) - interaction
        )
        return min(maximum, max(-vehicle.config.max_braking, requested))


@dataclass(frozen=True, slots=True)
class RandomDriver:
    """Random longitudinal requests; intentionally ignores following and yielding."""

    config: DriverConfig = DriverConfig()

    def sample_acceleration(self, vehicle: Vehicle, rng: random.Random) -> float:
        return rng.choice(
            (
                -min(vehicle.config.max_braking, self.config.comfortable_braking),
                0.0,
                vehicle.config.max_acceleration,
            )
        )
