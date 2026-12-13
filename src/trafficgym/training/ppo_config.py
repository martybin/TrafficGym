"""Validated single-agent PPO defaults shared with the comparison script."""

from dataclasses import dataclass

from trafficgym.core.geometry import finite, positive


@dataclass(frozen=True, slots=True)
class PPOConfig:
    seed: int = 42
    hidden_sizes: tuple[int, ...] = (64, 64)
    rollout_steps: int = 256
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    gradient_clip: float = 0.5
    target_kl: float | None = 0.03

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("rollout_steps", "batch_size", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.batch_size < 2 or self.rollout_steps < 2 or self.batch_size > self.rollout_steps:
            raise ValueError("Require 2 <= batch_size <= rollout_steps")
        if not self.hidden_sizes or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in self.hidden_sizes
        ):
            raise ValueError("hidden_sizes must contain positive integers")
        for name in ("learning_rate", "clip_range", "gradient_clip"):
            positive(getattr(self, name), name)
        if self.clip_range >= 1:
            raise ValueError("clip_range must be below one")
        for name in ("gamma", "gae_lambda"):
            value = getattr(self, name)
            finite(value, name)
            if not 0 <= value <= 1 or (name == "gamma" and value == 0):
                raise ValueError(f"Invalid {name}")
        for name in ("value_coefficient", "entropy_coefficient"):
            finite(getattr(self, name), name)
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.target_kl is not None:
            positive(self.target_kl, "target_kl")
