"""DQN equations, parameter updates, checkpoint continuation, collection, and CLI."""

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

torch = pytest.importorskip("torch", reason="Install train extra for DQN checks")
pytest.importorskip("gymnasium", reason="Install env/train extra for DQN checks")

from trafficgym.agents.dqn import DQNAgent, DQNPolicy, bellman_targets, select_device  # noqa: E402
from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.environments.single_agent import RoundaboutEnv  # noqa: E402
from trafficgym.evaluation.runner import evaluate  # noqa: E402
from trafficgym.training.config import DQNConfig  # noqa: E402
from trafficgym.training.observations import ObservationEncoder  # noqa: E402
from trafficgym.training.replay import ReplayBatch  # noqa: E402
from trafficgym.training.trainer import environment_from_dict, train  # noqa: E402


def tiny_config(**kwargs: Any) -> DQNConfig:
    return DQNConfig(
        hidden_sizes=(8,),
        buffer_capacity=16,
        batch_size=2,
        learning_starts=2,
        train_frequency=1,
        target_update_interval=2,
        **kwargs,
    )


def short_environment() -> RoundaboutEnvConfig:
    return RoundaboutEnvConfig(
        simulation=SimulationConfig(episode_duration=0.1),
        background_vehicles=0,
        spawn_rate=0,
        lidar=None,
    )


def test_encoder_order_masks_shape_and_copy_contract() -> None:
    env = RoundaboutEnv()
    observation, _ = env.reset(seed=0)
    encoder = ObservationEncoder()
    vector = encoder.encode(observation)
    assert vector.shape == (148,) and vector.dtype == np.float32
    assert np.array_equal(vector[:28], observation["ego"])
    assert np.array_equal(vector[76:84], observation["neighbor_mask"].astype(np.float32))
    vector[:] = 99
    assert np.max(observation["ego"]) <= 1
    with pytest.raises(ValueError):
        ObservationEncoder(rays=16).encode(observation)
    env.close()


def test_bellman_targets_bootstrap_timeout_but_not_task_terminal() -> None:
    target = bellman_targets(
        torch.tensor([1.0, 1.0, 1.0]),
        torch.tensor([0.99, 0.99, 0.99**0.5]),
        torch.tensor([True, False, False]),
        torch.tensor([10.0, 10.0, 10.0]),
    )
    assert target.tolist() == pytest.approx([1, 10.9, 1 + 10 * 0.99**0.5])


def test_updates_change_online_weights_sync_target_and_clip_gradients() -> None:
    agent = DQNAgent(ObservationEncoder(0, 0), tiny_config(gradient_clip=0.01))
    shape = (2, agent.encoder.size)
    batch = ReplayBatch(
        np.zeros(shape, np.float32),
        np.zeros(2, np.int64),
        np.full(2, 100, np.float32),
        np.zeros(shape, np.float32),
        np.ones(2, np.bool_),
        np.zeros(2, np.bool_),
        np.full(2, 0.99, np.float32),
    )
    initial_target = {key: value.clone() for key, value in agent.target.state_dict().items()}
    first = agent.update(batch)
    assert first["gradient_norm_before_clip"] > 0.01
    norm = (
        sum(p.grad.square().sum().item() for p in agent.online.parameters() if p.grad is not None)
        ** 0.5
    )
    assert norm <= 0.010001
    assert all(
        torch.equal(value, agent.target.state_dict()[key]) for key, value in initial_target.items()
    )
    second = agent.update(batch)
    assert second["loss"] < first["loss"]
    assert any(
        not torch.equal(value, agent.online.state_dict()[key])
        for key, value in initial_target.items()
    )
    assert all(
        torch.equal(value, agent.target.state_dict()[key])
        for key, value in agent.online.state_dict().items()
    )
    assert all(p.grad is None and not p.requires_grad for p in agent.target.parameters())


def test_agent_initialization_restores_cpu_rng_and_exploration_replays() -> None:
    rng = torch.get_rng_state().clone()
    first = DQNAgent(ObservationEncoder(0, 0), tiny_config())
    second = DQNAgent(ObservationEncoder(0, 0), tiny_config())
    assert torch.equal(rng, torch.get_rng_state())
    state = np.zeros(first.encoder.size, np.float32)
    actions = [first.act(state, 1) for _ in range(40)]
    assert actions == [second.act(state, 1) for _ in range(40)] and set(actions) == {0, 1, 2, 3}
    assert first.steps == 0 and len(first.replay) == 0


def test_checkpoint_preserves_optimizer_target_replay_rng_and_next_update(tmp_path: Path) -> None:
    agent = DQNAgent(ObservationEncoder(0, 0), tiny_config())
    state = np.zeros(agent.encoder.size, np.float32)
    for _ in range(4):
        agent.observe(state, 1, 1, state, False, True, 0.1, 0.2)
    path = tmp_path / "agent.pt"
    agent.save(path, {"example": "metadata"})
    loaded, metadata = DQNAgent.load(path)
    assert metadata == {"example": "metadata"}
    assert loaded.steps == agent.steps and loaded.updates == agent.updates
    assert [loaded.act(state, 0.5) for _ in range(10)] == [agent.act(state, 0.5) for _ in range(10)]
    a = agent.update(agent.replay.sample(2))
    b = loaded.update(loaded.replay.sample(2))
    assert a == b
    assert all(
        torch.equal(value, loaded.online.state_dict()[key])
        for key, value in agent.online.state_dict().items()
    )


def test_checkpoint_rejects_version_and_schema_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "agent.pt"
    DQNAgent(ObservationEncoder(0, 0), tiny_config()).save(path, {})
    payload = torch.load(path, weights_only=True)
    payload["observation_signature"] = "wrong"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="schema"):
        DQNAgent.load(path)
    payload["format_version"] = 999
    torch.save(payload, path)
    with pytest.raises(ValueError, match="format"):
        DQNAgent.load(path)


def test_training_logs_tensorboard_bootstraps_timeout_and_resumes(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard", reason="Install train extra for event checks")
    config, env_config = tiny_config(), short_environment()
    first = train(env_config, config, 4, tmp_path / "first")
    assert first["updates"] == 3 and first["steps"] == 4
    assert all(e["truncated"] and not e["terminated"] for e in first["episode_records"])
    agent, metadata = DQNAgent.load(tmp_path / "first/last.pt")
    assert agent.replay.truncated[:4].all() and not agent.replay.terminated[:4].any()
    assert np.allclose(agent.replay.discounts[:4], config.gamma**0.5)
    assert environment_from_dict(metadata["environment"]) == env_config
    accumulator = importlib.import_module(
        "tensorboard.backend.event_processing.event_accumulator"
    ).EventAccumulator
    events = accumulator(str(tmp_path / "first/tensorboard"))
    events.Reload()
    assert len(events.Scalars("train/loss")) == 3
    resumed = train(
        env_config,
        config,
        2,
        tmp_path / "resumed",
        resume=tmp_path / "first/last.pt",
        tensorboard=False,
    )
    assert resumed["start_steps"] == 4 and resumed["steps"] == 6 and resumed["updates"] == 5
    with pytest.raises(ValueError, match="not empty"):
        train(env_config, config, 2, tmp_path / "first", tensorboard=False)
    with pytest.raises(ValueError, match="disjoint"):
        train(
            env_config, config, 2, tmp_path / "leaked", training_seeds=(10000,), tensorboard=False
        )


def test_collector_cutoff_is_not_forged_as_environment_truncation(tmp_path: Path) -> None:
    env_config = replace(short_environment(), simulation=SimulationConfig(episode_duration=10))
    result = train(env_config, tiny_config(), 1, tmp_path / "cutoff", tensorboard=False)
    episode = result["episode_records"][0]
    assert (
        episode["outcome"] == "collector_cutoff"
        and not episode["truncated"]
        and not episode["terminated"]
    )


def test_seeded_cpu_training_reproduces_parameters_and_records(tmp_path: Path) -> None:
    config = tiny_config()
    first = train(short_environment(), config, 8, tmp_path / "a", tensorboard=False)
    second = train(short_environment(), config, 8, tmp_path / "b", tensorboard=False)
    assert first == second
    a, _ = DQNAgent.load(tmp_path / "a/last.pt")
    b, _ = DQNAgent.load(tmp_path / "b/last.pt")
    assert all(
        torch.equal(value, b.online.state_dict()[key])
        for key, value in a.online.state_dict().items()
    )


def test_dqn_comparison_uses_same_scenarios_and_preserves_baseline_pairing() -> None:
    agent = DQNAgent(ObservationEncoder(8, 0), tiny_config())
    before = agent._rng.getstate()
    report = evaluate(
        short_environment(),
        seeds=(10000,),
        policies=("random", "rule-based", "dqn"),
        policy_factories={"dqn": lambda seed: DQNPolicy(agent)},
    )
    assert len(report.episodes) == 3
    assert len({e.traffic_seed for e in report.episodes}) == 1
    assert report.paired_rule_minus_random_return is not None
    assert set(report.paired_return_differences) == {"dqn_minus_random", "dqn_minus_rule-based"}
    assert agent.steps == 0 and before == agent._rng.getstate()


def test_cpu_device_and_invalid_device() -> None:
    assert str(select_device("cpu")) == "cpu"
    with pytest.raises(ValueError):
        select_device("unknown")


def test_auto_falls_back_when_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert str(select_device("auto")) == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device("cuda")


def test_train_evaluate_and_headless_viewer_scripts(tmp_path: Path) -> None:
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    output = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "train_dqn.py"),
            "--steps",
            "4",
            "--duration",
            "0.1",
            "--learning-starts",
            "2",
            "--batch-size",
            "2",
            "--buffer-capacity",
            "16",
            "--output",
            str(output),
            "--no-tensorboard",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    checkpoint = str(output / "last.pt")
    subprocess.run(
        [
            sys.executable,
            str(scripts / "evaluate_dqn.py"),
            "--checkpoint",
            checkpoint,
            "--episodes",
            "1",
            "--no-plot",
            "--output",
            str(tmp_path / "evaluation"),
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((tmp_path / "evaluation/results.json").read_text())
    assert len(report["episodes"]) == 3 and report["metadata"]["dqn_evaluation_epsilon"] == "0"
    demo = subprocess.run(
        [sys.executable, str(scripts / "dqn_demo.py"), "--checkpoint", checkpoint, "--headless"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(demo.stdout)["policy"] == "dqn"
