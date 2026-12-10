"""Explicit, time-scaled single-agent driving reward components."""

from dataclasses import dataclass

from trafficgym.core.geometry import finite, positive


def progress_credit(current: float, credited: float, length: float) -> tuple[float, float]:
    """Pay only for new route progress, capped to a single route's total credit."""
    positive(length, "length")
    finite(current, "current")
    finite(credited, "credited")
    if not 0 <= credited <= length:
        raise ValueError("credited progress must be inside the route")
    maximum = max(credited, min(length, max(0.0, current)))
    return maximum, (maximum - credited) / length


def legitimate_stop(
    speed: float,
    *,
    yield_required: bool,
    line_gap: float,
    leader_gap: float | None,
    leader_speed: float | None,
    minimum_gap: float,
    speed_threshold: float = 0.1,
) -> bool:
    """Exempt only stopped cars close to a blocked yield line or stationary queue."""
    near_yield = yield_required and 0 <= line_gap <= minimum_gap + 1
    queued = (
        leader_gap is not None
        and leader_speed is not None
        and leader_speed < speed_threshold
        and 0 <= leader_gap <= minimum_gap + 1
    )
    return speed < speed_threshold and (near_yield or queued)


@dataclass(frozen=True, slots=True)
class RewardConfig:
    progress_weight: float = 1.0
    destination_reward: float = 100.0
    collision_penalty: float = 100.0
    offroad_penalty: float = 50.0
    unsafe_distance_weight: float = 2.0
    time_penalty: float = 0.05
    jerk_penalty: float = 0.02
    yield_violation_penalty: float = 5.0
    overspeed_weight: float = 1.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            finite(value, name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True, slots=True)
class RewardTransition:
    dt: float
    progress_increment: float = 0.0
    acceleration_change: float = 0.0
    acceleration_scale: float = 9.0
    unsafe_fraction: float = 0.0
    overspeed_fraction: float = 0.0
    legitimate_wait: bool = False
    success: bool = False
    collision: bool = False
    offroad: bool = False
    yield_violation: bool = False


def reward_components(transition: RewardTransition, config: RewardConfig) -> dict[str, float]:
    """The caller supplies new high-water progress and one-shot event flags.

    Jerk cost is normalized integrated absolute jerk, |delta_acceleration|/scale.
    Legitimate stopped yielding/queuing exempts only the time cost, not unsafe gaps.
    """
    positive(transition.dt, "dt")
    positive(transition.acceleration_scale, "acceleration_scale")
    finite(transition.acceleration_change, "acceleration_change")
    if any(
        not 0 <= value <= 1
        for value in (
            transition.progress_increment,
            transition.unsafe_fraction,
            transition.overspeed_fraction,
        )
    ):
        raise ValueError("Progress and unsafe fractions must lie in [0,1]")
    return {
        "progress": config.progress_weight * transition.progress_increment,
        "destination": config.destination_reward * float(transition.success),
        "collision": -config.collision_penalty * float(transition.collision),
        "offroad": -config.offroad_penalty * float(transition.offroad),
        "unsafe_distance": -config.unsafe_distance_weight
        * transition.unsafe_fraction
        * transition.dt,
        "overspeed": -config.overspeed_weight * transition.overspeed_fraction * transition.dt,
        "time": -config.time_penalty * transition.dt * float(not transition.legitimate_wait),
        "jerk": -config.jerk_penalty
        * abs(transition.acceleration_change)
        / transition.acceleration_scale,
        "yield_violation": -config.yield_violation_penalty * float(transition.yield_violation),
    }
