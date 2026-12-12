"""Custom PyTorch DQN, target network, replay updates, and portable checkpoints."""

import copy
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from trafficgym.environments.observations import Observation
from trafficgym.environments.single_agent import ACTION_NAMES, RoundaboutEnv
from trafficgym.training.config import DQNConfig
from trafficgym.training.observations import ObservationEncoder
from trafficgym.training.replay import ReplayBatch, ReplayBuffer


def select_device(requested: str) -> torch.device:
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda, or auto")
    if requested == "cpu":
        return torch.device("cpu")
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation")
        torch.ones(1, device="cuda").add(1).item()
        return torch.device("cuda")
    except RuntimeError:
        if requested == "cuda":
            raise
        return torch.device("cpu")


class QNetwork(nn.Module):
    def __init__(self, observation_size: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = observation_size
        for size in hidden_sizes:
            layers.extend((nn.Linear(previous, size), nn.ReLU()))
            previous = size
        layers.append(nn.Linear(previous, 4))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations: Tensor) -> Tensor:
        return cast(Tensor, self.layers(observations))


def bellman_targets(
    rewards: Tensor, discounts: Tensor, terminated: Tensor, next_values: Tensor
) -> Tensor:
    """Timeouts bootstrap; callers pass actual final states and elapsed-time discounts."""
    return rewards + discounts * (~terminated).to(rewards.dtype) * next_values


class DQNAgent:
    def __init__(
        self, encoder: ObservationEncoder, config: DQNConfig | None = None, device: str = "cpu"
    ) -> None:
        self.config = config or DQNConfig()
        self.encoder = encoder
        self.device = select_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.config.seed)
            self.online = QNetwork(encoder.size, self.config.hidden_sizes).to(self.device)
        self.target = copy.deepcopy(self.online).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate)
        self.replay = ReplayBuffer(self.config.buffer_capacity, encoder.size, self.config.seed + 1)
        self._rng = random.Random(self.config.seed)
        self.steps = self.updates = 0

    def act(self, state: NDArray[np.float32], epsilon: float = 0.0) -> int:
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0,1]")
        if (
            state.shape != (self.encoder.size,)
            or state.dtype != np.float32
            or not np.isfinite(state).all()
        ):
            raise ValueError("Invalid encoded observation")
        if epsilon > 0 and self._rng.random() < epsilon:
            return self._rng.randrange(4)
        with torch.no_grad():
            values = self.online(torch.from_numpy(state).to(self.device).unsqueeze(0))
            return int(values.argmax(dim=1).item())

    def observe(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        next_state: NDArray[np.float32],
        terminated: bool,
        truncated: bool,
        elapsed_time: float,
        policy_interval: float,
    ) -> dict[str, float] | None:
        if (
            not np.isfinite(elapsed_time)
            or not np.isfinite(policy_interval)
            or elapsed_time <= 0
            or policy_interval <= 0
        ):
            raise ValueError("Transition durations must be finite and positive")
        self.replay.add(
            state,
            action,
            reward,
            next_state,
            terminated,
            truncated,
            self.config.gamma ** (elapsed_time / policy_interval),
        )
        self.steps += 1
        if (
            self.steps >= self.config.learning_starts
            and len(self.replay) >= self.config.batch_size
            and self.steps % self.config.train_frequency == 0
        ):
            return self.update(self.replay.sample(self.config.batch_size))
        return None

    def update(self, batch: ReplayBatch) -> dict[str, float]:
        states = torch.from_numpy(batch.states).to(self.device)
        actions = torch.from_numpy(batch.actions).to(self.device)
        with torch.no_grad():
            next_values = (
                self.target(torch.from_numpy(batch.next_states).to(self.device)).max(dim=1).values
            )
            targets = bellman_targets(
                torch.from_numpy(batch.rewards).to(self.device),
                torch.from_numpy(batch.discounts).to(self.device),
                torch.from_numpy(batch.terminated).to(self.device),
                next_values,
            )
        predictions = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("DQN loss became nonfinite")
        self.optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        norm = nn.utils.clip_grad_norm_(
            self.online.parameters(), self.config.gradient_clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {
            "loss": float(loss.item()),
            "absolute_td_error": float((targets - predictions.detach()).abs().mean().item()),
            "gradient_norm_before_clip": float(norm.item()),
        }

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        replay = {
            name: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for name, value in self.replay.state_dict().items()
        }
        payload = {
            "format_version": 1,
            "config": asdict(self.config),
            "encoder": asdict(self.encoder),
            "observation_signature": self.encoder.signature,
            "action_names": ACTION_NAMES,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "replay": replay,
            "policy_rng": self._rng.getstate(),
            "steps": self.steps,
            "updates": self.updates,
            "metadata": metadata,
        }
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = handle.name
                torch.save(payload, handle)
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> tuple["DQNAgent", dict[str, Any]]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != 1:
            raise ValueError("Unsupported DQN checkpoint format")
        encoder = ObservationEncoder(**payload["encoder"])
        if encoder.signature != payload["observation_signature"]:
            raise ValueError("Checkpoint observation schema does not match this implementation")
        if tuple(payload.get("action_names", ())) != ACTION_NAMES:
            raise ValueError("Checkpoint action schema does not match this implementation")
        agent = cls(encoder, DQNConfig(**payload["config"]), device)
        agent.online.load_state_dict(payload["online"], strict=True)
        agent.target.load_state_dict(payload["target"], strict=True)
        if any(
            not torch.isfinite(p).all()
            for p in (*agent.online.parameters(), *agent.target.parameters())
        ):
            raise ValueError("Checkpoint contains nonfinite model weights")
        agent.optimizer.load_state_dict(payload["optimizer"])
        replay = {
            name: value.numpy() if isinstance(value, Tensor) else value
            for name, value in payload["replay"].items()
        }
        agent.replay.load_state_dict(replay)
        agent._rng.setstate(payload["policy_rng"])
        agent.steps, agent.updates = payload["steps"], payload["updates"]
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in (agent.steps, agent.updates)
        ):
            raise ValueError("Invalid checkpoint counters")
        return agent, cast(dict[str, Any], payload["metadata"])


class DQNPolicy:
    """Greedy local actor; the environment argument is never read for decisions."""

    def __init__(self, agent: DQNAgent) -> None:
        self.agent = agent

    def act(self, observation: Observation, env: RoundaboutEnv) -> int:
        return self.agent.act(self.agent.encoder.encode(observation))
