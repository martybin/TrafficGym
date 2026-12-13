"""On-policy rollout records and boundary-safe, duration-aware GAE."""

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray


def generalized_advantages(
    rewards: NDArray[np.float32],
    values: NDArray[np.float32],
    next_values: NDArray[np.float32],
    terminated: NDArray[np.bool_],
    truncated: NDArray[np.bool_],
    discounts: NDArray[np.float32],
    trace_decays: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    arrays = (rewards, values, next_values, terminated, truncated, discounts, trace_decays)
    if (
        rewards.ndim != 1
        or not len(rewards)
        or any(a.shape != rewards.shape or not np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError("GAE inputs must be nonempty finite vectors of equal shape")
    if terminated.dtype != np.bool_ or truncated.dtype != np.bool_:
        raise ValueError("GAE terminal flags must be boolean")
    if any(np.any(a < 0) or np.any(a > 1) for a in (discounts, trace_decays)):
        raise ValueError("GAE discounts/trace decays must lie in [0,1]")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    following = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        delta = (
            float(rewards[index])
            + float(discounts[index]) * (not terminated[index]) * float(next_values[index])
            - float(values[index])
        )
        continuing = not (terminated[index] or truncated[index])
        following = (
            delta + float(discounts[index]) * float(trace_decays[index]) * continuing * following
        )
        if not math.isfinite(following) or abs(following) > float(np.finfo(np.float32).max):
            raise FloatingPointError("GAE overflowed")
        advantages[index] = following
    total = advantages.astype(np.float64) + values
    if not np.isfinite(total).all() or np.any(np.abs(total) > float(np.finfo(np.float32).max)):
        raise FloatingPointError("GAE return overflowed")
    returns = total.astype(np.float32)
    if not np.isfinite(advantages).all() or not np.isfinite(returns).all():
        raise FloatingPointError("GAE overflowed")
    return advantages, returns.astype(np.float32)


@dataclass(frozen=True, slots=True)
class RolloutTransition:
    state: NDArray[np.float32]
    action: int
    reward: float
    value: float
    next_value: float
    log_probability: float
    terminated: bool
    truncated: bool
    discount: float
    trace_decay: float


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    states: NDArray[np.float32]
    actions: NDArray[np.int64]
    log_probabilities: NDArray[np.float32]
    values: NDArray[np.float32]
    advantages: NDArray[np.float32]
    returns: NDArray[np.float32]


class RolloutBuffer:
    def __init__(self, capacity: int, observation_size: int) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0
            for v in (capacity, observation_size)
        ):
            raise ValueError("Rollout dimensions must be positive integers")
        self.capacity, self.observation_size = capacity, observation_size
        self._items: list[RolloutTransition] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, item: RolloutTransition) -> None:
        if len(self) >= self.capacity:
            raise ValueError("Consume the current on-policy rollout before collecting more")
        if (
            item.state.shape != (self.observation_size,)
            or item.state.dtype != np.float32
            or not np.isfinite(item.state).all()
        ):
            raise ValueError("Invalid rollout observation")
        if (
            isinstance(item.action, bool)
            or not isinstance(item.action, int)
            or not 0 <= item.action < 4
        ):
            raise ValueError("Invalid rollout action")
        numeric = (
            item.reward,
            item.value,
            item.next_value,
            item.log_probability,
            item.discount,
            item.trace_decay,
        )
        if not all(np.isfinite(v) and abs(v) <= float(np.finfo(np.float32).max) for v in numeric):
            raise ValueError("Rollout scalars must be finite and float32-representable")
        if not 0 <= item.discount <= 1 or not 0 <= item.trace_decay <= 1:
            raise ValueError("Invalid rollout discount/trace decay")
        if not isinstance(item.terminated, bool) or not isinstance(item.truncated, bool):
            raise ValueError("Rollout flags must be boolean")
        self._items.append(replace(item, state=item.state.copy()))

    def consume(self) -> RolloutBatch:
        if not self._items:
            raise ValueError("Cannot train on an empty rollout")
        items = self._items
        values = np.asarray([t.value for t in items], np.float32)
        advantages, returns = generalized_advantages(
            np.asarray([t.reward for t in items], np.float32),
            values,
            np.asarray([t.next_value for t in items], np.float32),
            np.asarray([t.terminated for t in items], np.bool_),
            np.asarray([t.truncated for t in items], np.bool_),
            np.asarray([t.discount for t in items], np.float32),
            np.asarray([t.trace_decay for t in items], np.float32),
        )
        batch = RolloutBatch(
            np.stack([t.state for t in items]),
            np.asarray([t.action for t in items], np.int64),
            np.asarray([t.log_probability for t in items], np.float32),
            values,
            advantages,
            returns,
        )
        self._items = []
        return batch
