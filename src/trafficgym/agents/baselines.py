"""Discrete baseline policies; the rule-based comparator uses privileged state."""

import random
from typing import TYPE_CHECKING, Literal, Protocol

from trafficgym.core.geometry import finite
from trafficgym.vehicles.vehicle import VehicleConfig

if TYPE_CHECKING:
    from trafficgym.environments.observations import Observation
    from trafficgym.environments.single_agent import RoundaboutEnv

type PolicyName = Literal["random", "rule-based"]
POLICY_NAMES: tuple[PolicyName, ...] = ("random", "rule-based")


class BaselinePolicy(Protocol):
    def act(self, observation: "Observation", env: "RoundaboutEnv") -> int: ...


class RandomPolicy:
    """Uniform independent Discrete(4) actions from a policy-local RNG."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def act(self, observation: "Observation", env: "RoundaboutEnv") -> int:
        return self._rng.randrange(4)


def quantize_acceleration(acceleration: float, config: VehicleConfig) -> int:
    """Nearest physical action, breaking ties toward the smaller acceleration."""
    finite(acceleration, "acceleration")
    choices = (0.0, config.max_acceleration, -config.max_braking / 2, -config.max_braking)
    return min(range(4), key=lambda index: (abs(choices[index] - acceleration), choices[index]))


class RuleBasedPolicy:
    """IDM/yield oracle sampled at policy frequency and quantized to Discrete(4).

    This comparator sees the entire pre-action traffic snapshot. It does not
    represent a sensor-only actor or the unquantized per-tick background driver.
    """

    def act(self, observation: "Observation", env: "RoundaboutEnv") -> int:
        traffic = env.traffic
        participant = traffic.participants[env.ego.vehicle_id]
        requested = traffic.control_for(participant, traffic.participants).acceleration
        return quantize_acceleration(requested, env.ego.config)


def make_policy(name: PolicyName, seed: int) -> BaselinePolicy:
    if name == "random":
        return RandomPolicy(seed)
    if name == "rule-based":
        return RuleBasedPolicy()
    raise ValueError(f"Unknown baseline policy: {name}")
