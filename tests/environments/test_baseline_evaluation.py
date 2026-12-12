"""Matched scenarios, exact tick metrics, baseline actions, outcomes, and exports."""

import csv
import json
import os
import random
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gymnasium", reason="Install env extra for baseline evaluation")

from trafficgym.agents.baselines import (  # noqa: E402
    RandomPolicy,
    RuleBasedPolicy,
    quantize_acceleration,
)
from trafficgym.core.clock import SimulationConfig  # noqa: E402
from trafficgym.core.collision import OrientedBox, StaticObstacle  # noqa: E402
from trafficgym.core.geometry import Vec2  # noqa: E402
from trafficgym.environments.config import RoundaboutEnvConfig  # noqa: E402
from trafficgym.environments.metrics import MotionMetrics  # noqa: E402
from trafficgym.environments.single_agent import RoundaboutEnv  # noqa: E402
from trafficgym.evaluation.reporting import markdown_report, write_report  # noqa: E402
from trafficgym.evaluation.runner import evaluate, run_episode, summarize  # noqa: E402
from trafficgym.evaluation.scenarios import make_scenarios  # noqa: E402
from trafficgym.roads.roundabout import RoundaboutConfig, build_roundabout  # noqa: E402
from trafficgym.traffic.behavior import Leader  # noqa: E402
from trafficgym.vehicles.state import VehicleState  # noqa: E402
from trafficgym.vehicles.vehicle import VehicleConfig  # noqa: E402


def short_config() -> RoundaboutEnvConfig:
    return RoundaboutEnvConfig(
        simulation=SimulationConfig(episode_duration=0.1),
        background_vehicles=0,
        spawn_rate=0,
        lidar=None,
    )


def test_random_policy_replays_without_global_or_environment_rng_mutation() -> None:
    env = RoundaboutEnv(short_config())
    observation, _ = env.reset(seed=10_000)
    first, second = RandomPolicy(24), RandomPolicy(24)
    global_state = random.getstate()
    before = env.ego
    a = [first.act(observation, env) for _ in range(40)]
    assert a == [second.act(observation, env) for _ in range(40)]
    assert set(a) == {0, 1, 2, 3}
    assert global_state == random.getstate()
    assert env.ego == before and env.traffic.clock.steps == 0
    env.close()


@pytest.mark.parametrize(
    "requested,expected", [(3, 1), (0, 0), (-3, 2), (-6, 3), (1.5, 0), (-1.5, 2)]
)
def test_rule_acceleration_quantization_and_conservative_ties(
    requested: float, expected: int
) -> None:
    assert quantize_acceleration(requested, VehicleConfig()) == expected


def test_privileged_rule_baseline_brakes_for_a_stationary_leader() -> None:
    env = RoundaboutEnv(short_config())
    observation, _ = env.reset(
        seed=10_000, options={"origin": "east", "destination": "north", "initial_speed": 6}
    )
    assert env.traffic.spawn("east", "north", longitudinal=8) is not None
    before = dict(env.traffic.participants)
    assert RuleBasedPolicy().act(observation, env) == 3
    assert dict(env.traffic.participants) == before
    assert env.traffic.clock.steps == 0
    env.close()


def test_tick_integrals_catch_waiting_and_acceleration_between_policy_boundaries() -> None:
    metrics = MotionMetrics()
    previous = VehicleState()
    current = VehicleState(x=1, velocity=4, acceleration=2, steering_angle=0.1)
    metrics.observe(
        previous,
        current,
        0.25,
        waiting_threshold=0.1,
        speed_limit=3,
        desired_gap=4,
        leader=Leader(2, 2),
    )
    stopped = replace(current, velocity=0, acceleration=-4)
    metrics.observe(
        current, stopped, 0.25, waiting_threshold=0.1, speed_limit=3, desired_gap=4, leader=None
    )
    assert metrics.distance == 1
    assert metrics.waiting_time == 0.25 and metrics.unsafe_time == 0.25
    assert metrics.overspeed_time == 0.25
    assert metrics.absolute_acceleration == 1.5
    assert metrics.absolute_jerk == 8 and metrics.steering_variation == 0.1
    assert metrics.minimum_ttc == 1
    aggregate = MotionMetrics()
    aggregate.add(metrics)
    assert aggregate == metrics


def test_telemetry_matches_actual_partial_action_ticks() -> None:
    env = RoundaboutEnv(short_config())
    _, info = env.reset(seed=10_000)
    assert all(value == 0 or value is None for value in info["motion_metrics"].values())
    _, _, terminated, truncated, info = env.step(1)
    assert not terminated and truncated and info["physics_steps"] == 3
    metrics = info["motion_metrics"]
    assert metrics["distance"] == pytest.approx((0.1 + 0.2 + 0.3) / 30)
    assert metrics["absolute_acceleration"] == pytest.approx(0.3)
    assert metrics["absolute_jerk"] == pytest.approx(3)
    assert metrics["minimum_ttc"] is None
    metrics["distance"] = 999
    assert env.ego.state.velocity == pytest.approx(0.3)
    env.close()


def test_suite_pairs_scenes_replays_and_is_independent_of_policy_iteration_order() -> None:
    config = short_config()
    first = evaluate(config, seeds=(10_000, 10_001))
    replay = evaluate(config, seeds=(10_000, 10_001))
    reversed_policies = evaluate(config, seeds=(10_000, 10_001), policies=("rule-based", "random"))
    assert first == replay
    by_key = {(e.policy, e.scenario.seed): e for e in reversed_policies.episodes}
    assert all(item == by_key[(item.policy, item.scenario.seed)] for item in first.episodes)
    for scenario in first.scenarios:
        pair = [item for item in first.episodes if item.scenario == scenario]
        assert len(pair) == 2 and pair[0].traffic_seed == pair[1].traffic_seed
    assert first.paired_rule_minus_random_return is not None
    assert first.paired_rule_minus_random_return.count == 2
    assert all(item.truncated and not item.terminated for item in first.episodes)


def test_denominators_include_failures_and_successful_times_do_not_include_failures() -> None:
    template = run_episode("random", make_scenarios((10_000,))[0], short_config())
    outcomes = [
        replace(template, outcome="success", duration=20, terminated=True, truncated=False),
        replace(
            template,
            outcome="collision",
            collision=True,
            duration=1,
            terminated=True,
            truncated=False,
        ),
        replace(
            template, outcome="offroad", offroad=True, duration=1, terminated=True, truncated=False
        ),
        replace(template, outcome="timeout", duration=10),
    ]
    summary = summarize("random", outcomes)
    assert (
        summary.success.rate
        == summary.collision.rate
        == summary.offroad.rate
        == summary.timeout.rate
        == 0.25
    )
    assert summary.successful_travel_time.count == 1 and summary.successful_travel_time.mean == 20
    assert summary.episode_duration.count == 4 and summary.episode_duration.mean == 8
    empty_success = summarize("random", [template])
    assert empty_success.successful_travel_time.mean is None


def test_episode_contact_counts_distinguish_sweep_flags_and_endpoint_overlap() -> None:
    scene = build_roundabout()
    point = scene.network.lanes["east.incoming"].position(0.9)
    obstacle = StaticObstacle("block", OrientedBox(Vec2(point.x - 3.6 - 0.05 - 0.5, point.y), 1, 1))
    config = replace(short_config(), simulation=SimulationConfig(episode_duration=1))
    result = run_episode("rule-based", make_scenarios((10_000,))[0], config, obstacles=(obstacle,))
    assert result.collision and result.outcome == "collision"
    assert result.terminated and not result.truncated
    assert result.physics_steps < 6
    assert result.ego_contact_count == result.endpoint_overlap_count == 1
    assert result.conservative_contact_count == 0


def test_rule_based_success_keeps_full_terminal_tick_measurements() -> None:
    config = replace(
        short_config(),
        roundabout=RoundaboutConfig(road_length=10),
        simulation=SimulationConfig(episode_duration=60),
    )
    result = run_episode("rule-based", make_scenarios((10_000,))[0], config)
    assert result.outcome == "success" and result.terminated and not result.truncated
    assert result.route_completion == 1 and result.duration < 60
    assert result.motion.distance > 20
    assert result.episode_return == pytest.approx(sum(result.reward_components.values()))


def test_json_csv_markdown_exports_have_no_nan_and_preserve_every_episode(tmp_path: Path) -> None:
    report = evaluate(short_config(), seeds=(10_000, 10_001))
    write_report(report, tmp_path, plot=False)
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["schema_version"] == 1 and len(data["episodes"]) == 4
    assert all(item["motion"]["minimum_ttc"] is None for item in data["episodes"])
    assert data["summaries"][0]["successful_travel_time"]["mean"] is None
    with (tmp_path / "episodes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and "scenario.policy_seed" in rows[0]
    assert "motion.waiting_time" in rows[0] and "reward_components.destination" in rows[0]
    text = (tmp_path / "summary.md").read_text()
    assert text == markdown_report(report) and "n/a (0)" in text and "privileged" in text


def test_optional_agg_png_without_a_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib", reason="Install eval extra for PNG charts")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    report = evaluate(short_config(), seeds=(10_000,))
    write_report(report, tmp_path)
    png = (tmp_path / "comparison.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (1600, 736)


def test_evaluation_cli_and_seed_leakage_error(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/evaluate_baselines.py"
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"):
        environment.pop(key, None)
    base = [sys.executable, str(script), "--episodes", "1", "--duration", "0.1", "--no-plot"]
    success = subprocess.run(
        [*base, "--output", str(tmp_path / "report")],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Reports:" in success.stdout and "timeout" in success.stderr
    invalid = subprocess.run(
        [*base, "--seed-start", "0"], env=environment, capture_output=True, text=True, check=False
    )
    assert invalid.returncode == 2 and "disjoint" in invalid.stderr


@pytest.mark.parametrize("policies", [(), ("random", "random"), ("unknown",)])
def test_invalid_policy_suites_are_rejected(policies: Any) -> None:
    with pytest.raises(ValueError):
        evaluate(short_config(), policies=policies)
