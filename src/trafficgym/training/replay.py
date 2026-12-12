"""Seeded fixed-capacity replay with final observations and separate done flags."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    states: NDArray[np.float32]
    actions: NDArray[np.int64]
    rewards: NDArray[np.float32]
    next_states: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    discounts: NDArray[np.float32]


class ReplayBuffer:
    def __init__(self, capacity: int, observation_size: int, seed: int) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0
            for v in (capacity, observation_size)
        ):
            raise ValueError("Replay capacity and observation size must be positive integers")
        self.capacity = capacity
        self.observation_size = observation_size
        self._size = self._position = 0
        self._rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, observation_size), dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        self.discounts = np.zeros(capacity, dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        next_state: NDArray[np.float32],
        terminated: bool,
        truncated: bool,
        discount: float,
    ) -> None:
        for value in (state, next_state):
            if (
                value.shape != (self.observation_size,)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError("Replay observations must be finite vectors of the declared size")
        if (
            isinstance(action, bool)
            or not isinstance(action, (int, np.integer))
            or not 0 <= action < 4
        ):
            raise ValueError("Replay action must be an integer in [0,3]")
        if (
            not np.isfinite(reward)
            or abs(reward) > float(np.finfo(np.float32).max)
            or not np.isfinite(discount)
            or not 0 <= discount <= 1
        ):
            raise ValueError("Replay reward/discount must be finite, discount within [0,1]")
        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise ValueError("Replay terminal flags must be booleans")
        index = self._position
        self.states[index], self.next_states[index] = state, next_state
        self.actions[index], self.rewards[index] = action, reward
        self.terminated[index], self.truncated[index], self.discounts[index] = (
            terminated,
            truncated,
            discount,
        )
        self._position = (index + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)

    def sample(self, size: int) -> ReplayBatch:
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= self._size:
            raise ValueError("Sample size must fit the current replay population")
        indexes = self._rng.choice(self._size, size=size, replace=False)
        return ReplayBatch(
            *(getattr(self, name)[indexes].copy() for name in ReplayBatch.__dataclass_fields__)
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "observation_size": self.observation_size,
            "size": self._size,
            "position": self._position,
            "rng": self._rng.bit_generator.state,
            **{
                name: getattr(self, name)[: self._size].copy()
                for name in ReplayBatch.__dataclass_fields__
            },
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        size, position = data["size"], data["position"]
        if (
            data["capacity"] != self.capacity
            or data["observation_size"] != self.observation_size
            or not isinstance(size, int)
            or isinstance(size, bool)
            or not 0 <= size <= self.capacity
            or not isinstance(position, int)
            or isinstance(position, bool)
            or not 0 <= position < self.capacity
            or (size < self.capacity and position != size)
        ):
            raise ValueError("Invalid replay checkpoint dimensions/cursor")
        for name in ReplayBatch.__dataclass_fields__:
            target, source = getattr(self, name), data[name]
            if (
                not isinstance(source, np.ndarray)
                or source.shape != target[:size].shape
                or source.dtype != target.dtype
                or not np.isfinite(source).all()
            ):
                raise ValueError(f"Invalid replay checkpoint array: {name}")
        if (
            np.any(data["actions"] < 0)
            or np.any(data["actions"] >= 4)
            or np.any(data["discounts"] < 0)
            or np.any(data["discounts"] > 1)
        ):
            raise ValueError("Invalid replay checkpoint action/discount")
        rng = np.random.default_rng()
        rng.bit_generator.state = data["rng"]
        for name in ReplayBatch.__dataclass_fields__:
            getattr(self, name)[:size] = data[name]
        self._size, self._position, self._rng = size, position, rng
