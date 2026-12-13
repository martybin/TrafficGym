"""Evaluate every policy on the same initial scenes and exogenous RNG seeds."""

import hashlib
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import cast

from trafficgym import __version__
from trafficgym.agents.baselines import POLICY_NAMES, BaselinePolicy, PolicyName, make_policy
from trafficgym.core.collision import OrientedBox, StaticObstacle, boxes_overlap
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.metrics import MotionMetrics
from trafficgym.environments.observations import EGO_FEATURES
from trafficgym.environments.single_agent import RoundaboutEnv
from trafficgym.evaluation.scenarios import (
    EVALUATION_SEEDS,
    TRAINING_SEEDS,
    EvaluationScenario,
    make_scenarios,
)
from trafficgym.evaluation.statistics import (
    MeanEstimate,
    RateEstimate,
    mean_estimate,
    rate_estimate,
)


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    policy: str
    scenario: EvaluationScenario
    traffic_seed: int
    outcome: str
    terminated: bool
    truncated: bool
    collision: bool
    offroad: bool
    yield_violation: bool
    episode_return: float
    duration: float
    policy_steps: int
    physics_steps: int
    action_counts: tuple[int, ...]
    route_completion: float
    motion: MotionMetrics
    reward_components: dict[str, float]
    ego_contact_count: int
    conservative_contact_count: int
    endpoint_overlap_count: int


@dataclass(frozen=True, slots=True)
class PolicySummary:
    policy: str
    success: RateEstimate
    collision: RateEstimate
    offroad: RateEstimate
    timeout: RateEstimate
    episode_return: MeanEstimate
    episode_duration: MeanEstimate
    successful_travel_time: MeanEstimate
    waiting_time: MeanEstimate
    route_completion: MeanEstimate
    mean_speed: float
    mean_absolute_acceleration: float
    mean_absolute_jerk: float
    unsafe_time_fraction: float
    overspeed_time_fraction: float
    minimum_ttc: float | None
    yield_violation_episodes: int
    conservative_contacts: int
    endpoint_overlaps: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    schema_version: int
    config: RoundaboutEnvConfig
    reserved_training_seeds: tuple[int, ...]
    scenarios: tuple[EvaluationScenario, ...]
    metadata: dict[str, str]
    episodes: tuple[EpisodeResult, ...]
    summaries: tuple[PolicySummary, ...]
    paired_rule_minus_random_return: MeanEstimate | None
    paired_return_differences: dict[str, MeanEstimate] = field(default_factory=dict)


def run_episode(
    policy_name: str,
    scenario: EvaluationScenario,
    config: RoundaboutEnvConfig,
    *,
    render: bool = False,
    obstacles: tuple[StaticObstacle, ...] = (),
    policy: BaselinePolicy | None = None,
) -> EpisodeResult:
    if policy is None:
        policy = make_policy(cast(PolicyName, policy_name), scenario.policy_seed)
    env = RoundaboutEnv(config, render_mode="human" if render else None, obstacles=obstacles)
    try:
        observation, initial_info = env.reset(
            seed=scenario.seed,
            options={"origin": scenario.origin, "destination": scenario.destination},
        )
        motion = MotionMetrics()
        components: dict[str, float] = {}
        action_counts = [0] * 4
        physics_steps = 0
        total_return = 0.0
        while True:
            action = policy.act(observation, env)
            action_counts[action] += 1
            observation, reward, terminated, truncated, info = env.step(action)
            motion.add(MotionMetrics(**info["motion_metrics"]))
            physics_steps += info["physics_steps"]
            total_return += reward
            for key, value in info["reward_components"].items():
                components[key] = components.get(key, 0.0) + value
            if terminated or truncated:
                break
        monitor = env.traffic.monitor
        assert monitor is not None
        contacts = tuple(
            contact
            for contact in monitor.latest.contacts
            if contact.first_id == env.ego.vehicle_id
            or (contact.kind == "vehicle" and contact.second_id == env.ego.vehicle_id)
        )
        others = dict(env.traffic.last_completed_vehicles) | dict(env.traffic.vehicles)
        obstacle_boxes = {item.obstacle_id: item.box for item in obstacles}
        endpoint_overlaps = 0
        ego_box = OrientedBox.from_vehicle(env.ego)
        for contact in contacts:
            if contact.kind == "vehicle":
                other_id = (
                    contact.second_id
                    if contact.first_id == env.ego.vehicle_id
                    else contact.first_id
                )
                other = others.get(other_id)
                box = OrientedBox.from_vehicle(other) if other is not None else None
            else:
                box = obstacle_boxes[contact.second_id]
            endpoint_overlaps += box is not None and boxes_overlap(ego_box, box)
        return EpisodeResult(
            policy_name,
            scenario,
            initial_info["scenario_seed"],
            str(info["outcome"]),
            terminated,
            truncated,
            info["collision"],
            info["offroad"],
            info["yield_violation"],
            total_return,
            info["simulated_time"],
            sum(action_counts),
            physics_steps,
            tuple(action_counts),
            float(observation["ego"][EGO_FEATURES.index("route_progress")]),
            motion,
            components,
            len(contacts),
            sum(c.conservative for c in contacts),
            endpoint_overlaps,
        )
    finally:
        env.close()


def summarize(policy: str, episodes: Sequence[EpisodeResult]) -> PolicySummary:
    episodes = tuple(episodes)
    if not episodes or any(item.policy != policy for item in episodes):
        raise ValueError("A summary needs nonempty episodes from one policy")
    duration = sum(item.duration for item in episodes)
    if duration <= 0:
        raise ValueError("Episode exposure must be positive")
    total = len(episodes)
    ttcs = [item.motion.minimum_ttc for item in episodes if item.motion.minimum_ttc is not None]
    return PolicySummary(
        policy,
        rate_estimate(sum(item.outcome == "success" for item in episodes), total),
        rate_estimate(sum(item.collision for item in episodes), total),
        rate_estimate(sum(item.offroad for item in episodes), total),
        rate_estimate(sum(item.truncated for item in episodes), total),
        mean_estimate([item.episode_return for item in episodes]),
        mean_estimate([item.duration for item in episodes]),
        mean_estimate([item.duration for item in episodes if item.outcome == "success"]),
        mean_estimate([item.motion.waiting_time for item in episodes]),
        mean_estimate([item.route_completion for item in episodes]),
        sum(item.motion.distance for item in episodes) / duration,
        sum(item.motion.absolute_acceleration for item in episodes) / duration,
        sum(item.motion.absolute_jerk for item in episodes) / duration,
        sum(item.motion.unsafe_time for item in episodes) / duration,
        sum(item.motion.overspeed_time for item in episodes) / duration,
        min(ttcs) if ttcs else None,
        sum(item.yield_violation for item in episodes),
        sum(item.conservative_contact_count for item in episodes),
        sum(item.endpoint_overlap_count for item in episodes),
    )


def runtime_metadata() -> dict[str, str]:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for source in sorted(root.rglob("*.py")):
        digest.update(source.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(source.read_bytes())
    metadata = {
        "python": platform.python_version(),
        "trafficgym": __version__,
        "package_sources_sha256": digest.hexdigest(),
    }
    for name in (
        "gymnasium",
        "numpy",
        "shapely",
        "matplotlib",
        "torch",
        "tensorboard",
        "stable-baselines3",
    ):
        try:
            metadata[name] = version(name)
        except PackageNotFoundError:
            metadata[name] = "not-installed"
    return metadata


def evaluate(
    config: RoundaboutEnvConfig | None = None,
    *,
    seeds: Sequence[int] = EVALUATION_SEEDS,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
    policies: Sequence[str] = POLICY_NAMES,
    on_episode: Callable[[EpisodeResult], None] | None = None,
    policy_factories: Mapping[str, Callable[[int], BaselinePolicy]] | None = None,
) -> EvaluationReport:
    scenarios = make_scenarios(seeds, training_seeds=training_seeds)
    policies = tuple(policies)
    factories = dict(policy_factories or {})
    if (
        not policies
        or len(set(policies)) != len(policies)
        or any(p not in (*POLICY_NAMES, *factories) for p in policies)
    ):
        raise ValueError("Choose unique known baseline policies")
    config = config or RoundaboutEnvConfig()
    results = []
    for policy in policies:
        for scenario in scenarios:
            custom = factories[policy](scenario.policy_seed) if policy in factories else None
            episode = run_episode(policy, scenario, config, policy=custom)
            results.append(episode)
            if on_episode is not None:
                on_episode(episode)
    summaries = tuple(
        summarize(p, [item for item in results if item.policy == p]) for p in policies
    )
    paired = None
    if set(POLICY_NAMES).issubset(policies):
        by_key = {(item.policy, item.scenario.seed): item for item in results}
        paired = mean_estimate(
            [
                by_key[("rule-based", scenario.seed)].episode_return
                - by_key[("random", scenario.seed)].episode_return
                for scenario in scenarios
            ]
        )
    differences: dict[str, MeanEstimate] = {}
    by_key = {(item.policy, item.scenario.seed): item for item in results}
    for learned in ("dqn", "ppo", "sb3-ppo"):
        if learned not in policies:
            continue
        for baseline in POLICY_NAMES:
            if baseline in policies:
                differences[f"{learned}_minus_{baseline}"] = mean_estimate(
                    [
                        by_key[(learned, scene.seed)].episode_return
                        - by_key[(baseline, scene.seed)].episode_return
                        for scene in scenarios
                    ]
                )
    if "ppo" in policies and "sb3-ppo" in policies:
        differences["ppo_minus_sb3-ppo"] = mean_estimate(
            [
                by_key[("ppo", s.seed)].episode_return - by_key[("sb3-ppo", s.seed)].episode_return
                for s in scenarios
            ]
        )
    return EvaluationReport(
        1,
        config,
        tuple(training_seeds),
        scenarios,
        runtime_metadata(),
        tuple(results),
        summaries,
        paired,
        differences,
    )
