"""Custom categorical PPO actor/critic, clipped updates, and learner checkpoints."""

import math
import os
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
from trafficgym.training.device import select_device
from trafficgym.training.observations import ObservationEncoder
from trafficgym.training.ppo_config import PPOConfig
from trafficgym.training.rollout import RolloutBatch


def _head(inputs: int, hidden: tuple[int, ...], outputs: int, output_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = inputs
    for width in hidden:
        layer = nn.Linear(previous, width)
        nn.init.orthogonal_(layer.weight, math.sqrt(2))
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        previous = width
    final = nn.Linear(previous, outputs)
    nn.init.orthogonal_(final.weight, output_gain)
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


class ActorCritic(nn.Module):
    def __init__(self, inputs: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.actor = _head(inputs, hidden, 4, 0.01)
        self.critic = _head(inputs, hidden, 1, 1.0)

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        return cast(Tensor, self.actor(states)), cast(Tensor, self.critic(states)).squeeze(-1)


def clipped_policy_loss(
    new_log: Tensor, old_log: Tensor, advantages: Tensor, clip: float
) -> Tensor:
    ratios = (new_log - old_log.detach()).exp()
    return -torch.minimum(ratios * advantages, ratios.clamp(1 - clip, 1 + clip) * advantages).mean()


def categorical_terms(logits: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
    log_probabilities = torch.log_softmax(logits, dim=-1)
    selected = log_probabilities.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probabilities.exp() * log_probabilities).sum(dim=-1)
    return selected, entropy


class PPOAgent:
    def __init__(
        self, encoder: ObservationEncoder, config: PPOConfig | None = None, device: str = "cpu"
    ) -> None:
        self.encoder, self.config = encoder, config or PPOConfig()
        self.device = select_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.config.seed)
            self.network = ActorCritic(encoder.size, self.config.hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self._action_rng = torch.Generator(device="cpu").manual_seed(self.config.seed + 1)
        self._shuffle_rng = np.random.default_rng(self.config.seed + 2)
        self.steps = self.updates = self.rollouts = 0

    def _state(self, state: NDArray[np.float32]) -> Tensor:
        if (
            state.shape != (self.encoder.size,)
            or state.dtype != np.float32
            or not np.isfinite(state).all()
        ):
            raise ValueError("Invalid PPO observation vector")
        return torch.from_numpy(state).to(self.device).unsqueeze(0)

    def sample(self, state: NDArray[np.float32]) -> tuple[int, float, float]:
        with torch.no_grad():
            logits, values = self.network(self._state(state))
            action = int(
                torch.multinomial(
                    torch.softmax(logits, dim=-1).cpu(), 1, generator=self._action_rng
                ).item()
            )
            log_probability, _ = categorical_terms(
                logits, torch.tensor([action], device=self.device)
            )
            return action, float(log_probability.item()), float(values.item())

    def greedy(self, state: NDArray[np.float32]) -> int:
        with torch.no_grad():
            logits, _ = self.network(self._state(state))
            return int(logits.argmax(dim=-1).item())

    def value(self, state: NDArray[np.float32]) -> float:
        with torch.no_grad():
            _, values = self.network(self._state(state))
            return float(values.item())

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        count = len(batch.actions)
        if not count:
            raise ValueError("PPO needs a nonempty rollout")
        totals: dict[str, float] = {}
        measured = gradient_count = 0
        stop = False
        start_updates = self.updates
        epochs_started = 0
        for _ in range(self.config.epochs):
            epochs_started += 1
            order = self._shuffle_rng.permutation(count)
            for offset in range(0, count, self.config.batch_size):
                indexes = order[offset : offset + self.config.batch_size]
                states = torch.from_numpy(batch.states[indexes]).to(self.device)
                actions = torch.from_numpy(batch.actions[indexes]).to(self.device)
                old_log = torch.from_numpy(batch.log_probabilities[indexes]).to(self.device)
                advantages = torch.from_numpy(batch.advantages[indexes]).to(self.device)
                returns = torch.from_numpy(batch.returns[indexes]).to(self.device)
                if len(indexes) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                logits, values = self.network(states)
                new_log, entropies = categorical_terms(logits, actions)
                log_ratio = new_log - old_log
                actor_loss = clipped_policy_loss(
                    new_log, old_log, advantages, self.config.clip_range
                )
                value_loss = nn.functional.mse_loss(values, returns)
                entropy = entropies.mean()
                loss = (
                    actor_loss
                    + self.config.value_coefficient * value_loss
                    - self.config.entropy_coefficient * entropy
                )
                with torch.no_grad():
                    kl = ((log_ratio.exp() - 1) - log_ratio).mean()
                    clip_fraction = (
                        ((log_ratio.exp() - 1).abs() > self.config.clip_range).float().mean()
                    )
                metrics = {
                    "loss": float(loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy.item()),
                    "approximate_kl": float(kl.item()),
                    "clip_fraction": float(clip_fraction.item()),
                }
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError("PPO objective became nonfinite")
                measured += 1
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + value
                if (
                    self.config.target_kl is not None
                    and metrics["approximate_kl"] > 1.5 * self.config.target_kl
                ):
                    stop = True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward(loss)
                norm = nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.config.gradient_clip, error_if_nonfinite=True
                )
                totals["gradient_norm_before_clip"] = totals.get(
                    "gradient_norm_before_clip", 0.0
                ) + float(norm.item())
                gradient_count += 1
                self.optimizer.step()
                self.updates += 1
            if stop:
                break
        self.rollouts += 1
        result = {
            key: value / (gradient_count if key == "gradient_norm_before_clip" else measured)
            for key, value in totals.items()
        }
        result.update(
            optimizer_steps=float(self.updates - start_updates),
            early_stop=float(stop),
            epochs_started=float(epochs_started),
        )
        return result

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        payload = {
            "format_version": 1,
            "algorithm": "ppo",
            "config": asdict(self.config),
            "encoder": asdict(self.encoder),
            "observation_signature": self.encoder.signature,
            "action_names": ACTION_NAMES,
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "action_rng": self._action_rng.get_state(),
            "shuffle_rng": self._shuffle_rng.bit_generator.state,
            "steps": self.steps,
            "updates": self.updates,
            "rollouts": self.rollouts,
            "metadata": metadata,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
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
    def load(cls, path: Path, device: str = "cpu") -> tuple["PPOAgent", dict[str, Any]]:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != 1
            or payload.get("algorithm") != "ppo"
        ):
            raise ValueError("Unsupported PPO checkpoint format")
        encoder = ObservationEncoder(**payload["encoder"])
        if (
            encoder.signature != payload["observation_signature"]
            or tuple(payload["action_names"]) != ACTION_NAMES
        ):
            raise ValueError("PPO checkpoint observation/action schema mismatch")
        agent = cls(encoder, PPOConfig(**payload["config"]), device)
        agent.network.load_state_dict(payload["network"], strict=True)
        if any(not torch.isfinite(p).all() for p in agent.network.parameters()):
            raise ValueError("PPO checkpoint has nonfinite weights")
        agent.optimizer.load_state_dict(payload["optimizer"])
        agent._action_rng.set_state(payload["action_rng"])
        agent._shuffle_rng.bit_generator.state = payload["shuffle_rng"]
        agent.steps, agent.updates, agent.rollouts = (
            payload["steps"],
            payload["updates"],
            payload["rollouts"],
        )
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in (agent.steps, agent.updates, agent.rollouts)
        ):
            raise ValueError("Invalid PPO checkpoint counters")
        return agent, cast(dict[str, Any], payload["metadata"])


class PPOPolicy:
    def __init__(self, agent: PPOAgent) -> None:
        self.agent = agent

    def act(self, observation: Observation, env: RoundaboutEnv) -> int:
        return self.agent.greedy(self.agent.encoder.encode(observation))
