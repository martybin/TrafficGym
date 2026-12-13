"""PPO numerics, local RNGs, checkpoints, real rollouts, and saved-policy scripts."""

import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Install train extra for PPO tests")
pytest.importorskip("gymnasium")

from trafficgym.agents.ppo import PPOAgent, PPOPolicy, categorical_terms, clipped_policy_loss  # noqa: E402
from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.evaluation.runner import evaluate  # noqa: E402
from trafficgym.training.observations import ObservationEncoder  # noqa: E402
from trafficgym.training.ppo_config import PPOConfig  # noqa: E402
from trafficgym.training.ppo_trainer import train_ppo  # noqa: E402
from trafficgym.training.rollout import RolloutBatch  # noqa: E402


def tiny_config(**kwargs: Any) -> PPOConfig:
    return PPOConfig(hidden_sizes=(8,), rollout_steps=4, batch_size=2, epochs=2, **kwargs)


def short_environment() -> RoundaboutEnvConfig:
    return RoundaboutEnvConfig(
        simulation=SimulationConfig(episode_duration=0.1),
        background_vehicles=0,
        spawn_rate=0,
        lidar=None,
    )


def make_batch(agent: PPOAgent) -> RolloutBatch:
    states = np.zeros((4, agent.encoder.size), np.float32)
    sampled = [agent.sample(state) for state in states]
    return RolloutBatch(
        states,
        np.array([s[0] for s in sampled], np.int64),
        np.array([s[1] for s in sampled], np.float32),
        np.array([s[2] for s in sampled], np.float32),
        np.array([1, -1, 2, -2], np.float32),
        np.array([1, 2, 3, 4], np.float32),
    )


def test_clipped_surrogate_bounds_both_positive_and_negative_advantages() -> None:
    new = torch.log(torch.tensor([2.0, 0.5])).requires_grad_()
    loss = clipped_policy_loss(new, torch.zeros(2), torch.tensor([1.0, -1.0]), 0.2)
    assert loss.item() == pytest.approx(-0.2)
    torch.autograd.backward(loss)
    assert torch.equal(new.grad, torch.zeros(2))


def test_categorical_log_probability_entropy_and_gradients_match_distribution() -> None:
    logits = torch.tensor([[0.2, 1.0, -0.5, 0.1]], requires_grad=True)
    actions = torch.tensor([2])
    logp, entropy = categorical_terms(logits, actions)
    reference = torch.distributions.Categorical(logits=logits)
    assert torch.allclose(logp, reference.log_prob(actions))
    assert torch.allclose(entropy, reference.entropy())
    torch.autograd.backward(-logp.mean())
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_sampling_owns_rng_and_network_initialization_restores_global_cpu_rng() -> None:
    state = torch.get_rng_state().clone()
    a = PPOAgent(ObservationEncoder(0, 0), tiny_config())
    b = PPOAgent(ObservationEncoder(0, 0), tiny_config())
    assert torch.equal(state, torch.get_rng_state())
    observation = np.zeros(a.encoder.size, np.float32)
    assert [a.sample(observation) for _ in range(20)] == [b.sample(observation) for _ in range(20)]
    before = a._action_rng.get_state().clone()
    a.greedy(observation)
    assert torch.equal(before, a._action_rng.get_state())


def test_actor_and_critic_update_gradients_are_clipped() -> None:
    agent = PPOAgent(ObservationEncoder(0, 0), tiny_config(gradient_clip=0.01))
    initial = {k: v.clone() for k, v in agent.network.state_dict().items()}
    metrics = agent.update(make_batch(agent))
    assert metrics["optimizer_steps"] == 4
    assert metrics["entropy"] > 0 and np.isfinite(metrics["loss"])
    assert any(
        not torch.equal(v, agent.network.state_dict()[k])
        for k, v in initial.items()
        if k.startswith("actor")
    )
    assert any(
        not torch.equal(v, agent.network.state_dict()[k])
        for k, v in initial.items()
        if k.startswith("critic")
    )
    norm = (
        sum(p.grad.square().sum().item() for p in agent.network.parameters() if p.grad is not None)
        ** 0.5
    )
    assert norm <= 0.010001


def test_kl_guard_stops_before_unsafe_update() -> None:
    agent = PPOAgent(ObservationEncoder(0, 0), tiny_config(target_kl=1e-6))
    batch = make_batch(agent)
    batch.log_probabilities[:] -= 5
    metrics = agent.update(batch)
    assert metrics["early_stop"] == 1 and metrics["optimizer_steps"] == 0
    assert "gradient_norm_before_clip" not in metrics


def test_checkpoint_restores_sampling_optimizer_and_shuffle_rng(tmp_path: Path) -> None:
    agent = PPOAgent(ObservationEncoder(0, 0), tiny_config())
    batch = make_batch(agent)
    agent.update(batch)
    path = tmp_path / "model.pt"
    agent.save(path, {"example": 1})
    restored, metadata = PPOAgent.load(path)
    assert metadata == {"example": 1}
    assert agent.sample(batch.states[0]) == restored.sample(batch.states[0])
    assert agent.update(batch) == restored.update(batch)
    assert all(
        torch.equal(v, restored.network.state_dict()[k])
        for k, v in agent.network.state_dict().items()
    )
    payload = torch.load(path, weights_only=True)
    payload["observation_signature"] = "invalid"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="schema"):
        PPOAgent.load(path)


def test_training_reproducibility_tensorboard_and_fresh_episode_resume(tmp_path: Path) -> None:
    config = tiny_config()
    first = train_ppo(short_environment(), config, 8, tmp_path / "a")
    second = train_ppo(short_environment(), config, 8, tmp_path / "b", tensorboard=False)
    assert first == second
    assert first["steps"] == 8 and first["updates"] == 8 and first["rollouts"] == 2
    assert all(e["truncated"] and not e["terminated"] for e in first["episode_records"])
    accumulator = importlib.import_module(
        "tensorboard.backend.event_processing.event_accumulator"
    ).EventAccumulator
    events = accumulator(str(tmp_path / "a/tensorboard"))
    events.Reload()
    assert len(events.Scalars("train/entropy")) == 2
    continued = train_ppo(
        short_environment(),
        config,
        1,
        tmp_path / "c",
        resume=tmp_path / "a/last.pt",
        tensorboard=False,
    )
    assert continued["steps"] == 9 and continued["rollouts"] == 3
    assert continued["updates"] == 10
    with pytest.raises(ValueError, match="disjoint"):
        train_ppo(
            short_environment(),
            config,
            1,
            tmp_path / "leak",
            training_seeds=(10000,),
            tensorboard=False,
        )


def test_budget_cutoff_is_not_an_episode_end_and_evaluation_is_frozen(tmp_path: Path) -> None:
    config = tiny_config()
    longer = replace(short_environment(), simulation=SimulationConfig(episode_duration=10))
    result = train_ppo(longer, config, 1, tmp_path / "run", tensorboard=False)
    assert result["episode_records"][0]["outcome"] == "collector_cutoff"
    agent, _ = PPOAgent.load(tmp_path / "run/last.pt")
    rng = agent._action_rng.get_state().clone()
    report = evaluate(
        short_environment(),
        seeds=(10000,),
        policies=("random", "rule-based", "ppo"),
        policy_factories={"ppo": lambda seed: PPOPolicy(agent)},
    )
    assert len(report.episodes) == 3 and report.paired_rule_minus_random_return is not None
    assert set(report.paired_return_differences) == {"ppo_minus_random", "ppo_minus_rule-based"}
    assert torch.equal(rng, agent._action_rng.get_state())


def test_train_evaluate_viewer_cli(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        env.pop(key, None)
    run = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "train_ppo.py"),
            "--steps",
            "4",
            "--duration",
            "0.1",
            "--rollout-steps",
            "4",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--output",
            str(run),
            "--no-tensorboard",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    path = str(run / "last.pt")
    subprocess.run(
        [
            sys.executable,
            str(scripts / "evaluate_ppo.py"),
            "--checkpoint",
            path,
            "--episodes",
            "1",
            "--no-plot",
            "--output",
            str(tmp_path / "eval"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(json.loads((tmp_path / "eval/results.json").read_text())["episodes"]) == 3
    demo = subprocess.run(
        [sys.executable, str(scripts / "ppo_demo.py"), "--checkpoint", path, "--headless"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(demo.stdout)["policy"] == "ppo"
