"""Validated DQN learning defaults, independent of the simulator and PyTorch."""

from dataclasses import dataclass

from trafficgym.core.geometry import finite, positive


@dataclass(frozen=True, slots=True)
class DQNConfig:
    seed: int = 42
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 0.001
    gamma: float = 0.99
    buffer_capacity: int = 50_000
    batch_size: int = 64
    learning_starts: int = 512
    train_frequency: int = 4
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000
    gradient_clip: float = 10.0

    def __post_init__(self) -> None:
        for name in ("seed", "learning_starts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "buffer_capacity",
            "batch_size",
            "train_frequency",
            "target_update_interval",
            "epsilon_decay_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not self.hidden_sizes or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in self.hidden_sizes
        ):
            raise ValueError("hidden_sizes must contain positive integers")
        if self.batch_size > self.buffer_capacity:
            raise ValueError("batch_size cannot exceed buffer capacity")
        positive(self.learning_rate, "learning_rate")
        positive(self.gradient_clip, "gradient_clip")
        finite(self.gamma, "gamma")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must lie in (0,1]")
        for name in ("epsilon_start", "epsilon_end"):
            value = getattr(self, name)
            finite(value, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0,1]")
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end cannot exceed epsilon_start")

    def epsilon(self, steps: int) -> float:
        fraction = min(1.0, max(0.0, steps / self.epsilon_decay_steps))
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)
