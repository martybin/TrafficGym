"""Single-agent longitudinal-control Gymnasium adapter over the custom simulator."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from numpy.typing import NDArray

from trafficgym.core.collision import StaticObstacle
from trafficgym.core.safety import SafetyMonitor
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.environments.metrics import MotionMetrics
from trafficgym.environments.observations import EGO_FEATURES, Observation, build_observation
from trafficgym.rewards.roundabout import (
    RewardTransition,
    legitimate_stop,
    progress_credit,
    reward_components,
)
from trafficgym.roads.roundabout import ARMS, build_roundabout
from trafficgym.roads.surface import RoadSurface
from trafficgym.traffic.traffic_manager import TrafficConfig, TrafficManager
from trafficgym.vehicles.controller import PurePursuitController
from trafficgym.vehicles.sensors import LidarScan, LidarSensor
from trafficgym.vehicles.state import VehicleControl
from trafficgym.vehicles.vehicle import Vehicle

if TYPE_CHECKING:
    from trafficgym.rendering.environment import EnvironmentRenderer

ACTION_NAMES = ("maintain", "accelerate", "brake", "strong_brake")


class RoundaboutEnv(gym.Env[Observation, np.int64]):
    """One controlled car; steering and all background decisions are deterministic.

    Safety outcomes terminate the task conservatively using Phase 4 sweeps.
    The configurable simulation horizon is an external truncation, not a goal.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 5}

    def __init__(
        self,
        config: RoundaboutEnvConfig | None = None,
        render_mode: str | None = None,
        *,
        obstacles: tuple[StaticObstacle, ...] = (),
    ) -> None:
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, human, or rgb_array")
        self.config = config or RoundaboutEnvConfig()
        self.render_mode = render_mode
        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": self.config.simulation.policy_frequency,
        }
        self.scene = build_roundabout(self.config.roundabout)
        surface_config = self.config.surface
        if self.config.lidar is not None:
            surface_config = replace(
                surface_config,
                portal_extension=max(
                    surface_config.portal_extension, 2 * self.config.lidar.max_range
                ),
            )
        self.surface = RoadSurface(self.scene, surface_config)
        self.obstacles = obstacles
        self.action_space = spaces.Discrete(4)
        neighbors = self.config.nearby.count
        rays = self.config.lidar.rays if self.config.lidar is not None else 0
        # Gymnasium 1.4 Dict's annotation describes subspaces rather than samples.
        self.observation_space = cast(
            spaces.Space[Observation],
            spaces.Dict(
                {
                    "ego": spaces.Box(-1, 1, shape=(len(EGO_FEATURES),), dtype=np.float32),
                    "neighbors": spaces.Box(-1, 1, shape=(neighbors, 6), dtype=np.float32),
                    "neighbor_mask": spaces.Box(0, 1, shape=(neighbors,), dtype=np.bool_),
                    "lidar": spaces.Box(0, 1, shape=(rays,), dtype=np.float32),
                    "lidar_mask": spaces.Box(0, 1, shape=(rays,), dtype=np.bool_),
                }
            ),
        )
        self._manager: TrafficManager | None = None
        self._renderer: EnvironmentRenderer | None = None
        self._done = True
        self._has_reset = False
        self._last_scan: LidarScan | None = None
        self._lidar: LidarSensor | None = None
        self._last_components: dict[str, float] = {}
        self._episode_reward = 0.0
        self._outcome: str | None = None

    @property
    def traffic(self) -> TrafficManager:
        if self._manager is None or not self._has_reset:
            raise ResetNeeded("Call reset() before using the environment")
        return self._manager

    @property
    def ego(self) -> Vehicle:
        if not self._has_reset:
            raise ResetNeeded("Call reset() before accessing ego")
        return self._ego

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        self._has_reset = False
        options = dict(options or {})
        if options.keys() - {"origin", "destination", "initial_speed", "spawn_longitudinal"}:
            raise ValueError("Unknown reset options")
        origin = options.get("origin")
        if origin is None:
            origin = str(self.np_random.choice(ARMS))
        if origin not in ARMS:
            raise ValueError("origin must be a cardinal arm")
        destination = options.get("destination")
        if destination is None:
            destination = str(self.np_random.choice(tuple(arm for arm in ARMS if arm != origin)))
        if destination not in ARMS or destination == origin:
            raise ValueError("destination must be a different cardinal arm")
        self._scenario_seed = int(self.np_random.integers(0, 2**32))
        sensor_seed = int(self.np_random.integers(0, 2**32))
        self.action_space.seed(self._scenario_seed)
        monitor = SafetyMonitor(self.surface, obstacles=self.obstacles)
        manager = TrafficManager(
            self.scene,
            TrafficConfig(
                seed=self._scenario_seed,
                initial_vehicles=0,
                max_vehicles=self.config.max_vehicles,
                spawn_rate=self.config.spawn_rate,
            ),
            self.config.simulation,
            vehicle_config=self.config.vehicle,
            monitor=monitor,
        )
        ego_id = manager.spawn(
            origin,
            destination,
            velocity=options.get("initial_speed", 0.0),
            longitudinal=options.get("spawn_longitudinal"),
        )
        if ego_id is None:
            raise ValueError("Ego spawn is obstructed")
        for arm in tuple(arm for arm in ARMS if arm != origin)[: self.config.background_vehicles]:
            target = str(self.np_random.choice(tuple(value for value in ARMS if value != arm)))
            if manager.spawn(arm, target) is None:
                raise ValueError("Configured background spawn is obstructed")
        self._manager = manager
        self._ego_id = ego_id
        self._participant = manager.participants[ego_id]
        self._ego = self._participant.vehicle
        self._controller = PurePursuitController(self._participant.path, extend_open_end=True)
        self._credited_progress = self._participant.progress
        self._yield_violation_seen = False
        self._lidar = (
            LidarSensor(replace(self.config.lidar, seed=sensor_seed))
            if self.config.lidar is not None
            else None
        )
        self._last_scan = None
        self._done = False
        self._has_reset = True
        self._outcome = None
        self._episode_reward = 0.0
        self._last_components = {
            name: 0.0
            for name in reward_components(
                RewardTransition(dt=self.config.simulation.dt), self.config.rewards
            )
        }
        self._last_motion = MotionMetrics()
        observation = self._observation()
        info = self._info(0, False, False)
        if self.render_mode == "human":
            self.render()
        return observation, info

    def _observation(self) -> Observation:
        manager = self.traffic
        monitor = manager.monitor
        assert monitor is not None
        self._last_scan = (
            self._lidar.scan(
                self.ego, manager.vehicles.values(), self.surface, obstacles=monitor.obstacles
            )
            if self._lidar is not None
            else None
        )
        return build_observation(
            self.ego,
            self._participant.path,
            self._participant.route,
            self.scene,
            manager.vehicles,
            self.config.nearby,
            credited_progress=self._credited_progress,
            scan=self._last_scan,
        )

    def step(self, action: int | np.int64) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if not self._has_reset or self._done:
            raise ResetNeeded("Call reset() before step() or after the episode ends")
        if (
            isinstance(action, (bool, np.bool_))
            or not isinstance(action, (int, np.integer))
            or not self.action_space.contains(action)
        ):
            raise ValueError("action must be an integer in [0,3]")
        manager = self.traffic
        if manager.clock.paused:
            raise RuntimeError("The environment clock must not be externally paused")
        monitor = manager.monitor
        assert monitor is not None
        accelerations = (
            0.0,
            self.config.vehicle.max_acceleration,
            -self.config.vehicle.max_braking / 2,
            -self.config.vehicle.max_braking,
        )
        acceleration = accelerations[int(action)]
        components = {key: 0.0 for key in self._last_components}
        motion = MotionMetrics()
        performed = 0
        collision = offroad = False
        for _ in range(self.config.simulation.steps_per_action):
            before = manager.participants[self._ego_id]
            previous = before.vehicle
            snapshot = manager.participants
            yielding = manager.yielding(before, snapshot)
            leader = manager.leading_vehicle(before, snapshot)
            front = previous.config.length - previous.config.rear_overhang
            line = before.merge_station - self.scene.config.lane_width
            line_gap = line - before.progress - front
            legitimate = legitimate_stop(
                previous.state.velocity,
                yield_required=yielding,
                line_gap=line_gap,
                leader_gap=leader.gap if leader is not None else None,
                leader_speed=leader.velocity if leader is not None else None,
                minimum_gap=manager.driver_config.minimum_gap,
                speed_threshold=manager.config.waiting_speed_threshold,
            )
            steering = self._controller.steering(previous.state, previous.config)
            manager.step({self._ego_id: VehicleControl(acceleration, steering)})
            performed += 1
            self._ego = (
                manager.vehicles.get(self._ego_id) or manager.last_completed_vehicles[self._ego_id]
            )
            progress = before.path.project(self.ego.state.position).distance_along
            self._participant = manager.participants.get(self._ego_id) or replace(
                before, vehicle=self.ego, progress=progress
            )
            collision = any(
                contact.first_id == self._ego_id
                or (contact.kind == "vehicle" and contact.second_id == self._ego_id)
                for contact in monitor.latest.contacts
            )
            offroad = self._ego_id in monitor.latest.offroad
            success = self._ego_id in manager.last_completed_vehicles and not (collision or offroad)
            violation = (
                not self._yield_violation_seen
                and yielding
                and before.progress + front <= line < progress + front
            )
            self._yield_violation_seen |= violation
            self._credited_progress, increment = progress_credit(
                progress, self._credited_progress, before.path.length
            )
            post = dict(manager.participants)
            post[self._ego_id] = self._participant
            next_leader = manager.leading_vehicle(self._participant, post)
            desired_gap = (
                manager.driver_config.minimum_gap
                + self.ego.state.velocity * manager.driver_config.time_headway
            )
            unsafe = (
                max(0.0, min(1.0, 1 - next_leader.gap / desired_gap))
                if next_leader is not None
                else 0.0
            )
            motion.observe(
                previous.state,
                self.ego.state,
                self.config.simulation.dt,
                waiting_threshold=manager.config.waiting_speed_threshold,
                speed_limit=self.scene.config.speed_limit,
                desired_gap=desired_gap,
                leader=next_leader,
            )
            parts = reward_components(
                RewardTransition(
                    dt=self.config.simulation.dt,
                    progress_increment=increment,
                    acceleration_change=self.ego.state.acceleration - previous.state.acceleration,
                    acceleration_scale=previous.config.max_acceleration
                    + previous.config.max_braking,
                    unsafe_fraction=unsafe,
                    overspeed_fraction=max(
                        0.0, min(1.0, self.ego.state.velocity / self.scene.config.speed_limit - 1)
                    ),
                    legitimate_wait=legitimate,
                    success=success,
                    collision=collision,
                    offroad=offroad,
                    yield_violation=violation,
                ),
                self.config.rewards,
            )
            for key, value in parts.items():
                components[key] += value
            if collision or offroad or success:
                self._outcome = "collision" if collision else "offroad" if offroad else "success"
                break
            if manager.clock.finished:
                break
        terminated = self._outcome is not None
        truncated = manager.clock.finished and not terminated
        if truncated:
            self._outcome = "timeout"
        self._done = terminated or truncated
        self._last_components = components
        self._last_motion = motion
        reward = float(sum(components.values()))
        self._episode_reward += reward
        observation = self._observation()
        info = self._info(performed, collision, offroad)
        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, truncated, info

    def _info(self, steps: int, collision: bool, offroad: bool) -> dict[str, Any]:
        monitor = self.traffic.monitor
        assert monitor is not None
        return {
            "ego_id": self._ego_id,
            "origin": self._participant.route.origin,
            "destination": self._participant.route.destination,
            "current_lane": self.ego.current_lane,
            "scenario_seed": self._scenario_seed,
            "simulated_time": self.traffic.clock.time,
            "physics_steps": steps,
            "elapsed_time": steps * self.config.simulation.dt,
            "outcome": self._outcome,
            "is_success": self._outcome == "success",
            "collision": collision,
            "offroad": offroad,
            "yield_violation": self._yield_violation_seen,
            "reward_components": dict(self._last_components),
            "motion_metrics": self._last_motion.as_dict(),
            "episode_reward": self._episode_reward,
            "traffic_stats": asdict(self.traffic.stats),
            "contacts": tuple(asdict(contact) for contact in monitor.latest.contacts),
        }

    def render(self) -> NDArray[np.uint8] | None:
        if self.render_mode is None:
            return None
        if not self._has_reset:
            raise ResetNeeded("Call reset() before rendering")
        if self._renderer is None:
            try:
                from trafficgym.rendering.environment import EnvironmentRenderer
            except ModuleNotFoundError as error:
                if error.name != "pygame":
                    raise
                raise gym.error.DependencyNotInstalled(
                    "Rendering requires the trafficgym[render] extra"
                ) from error

            self._renderer = EnvironmentRenderer(
                self.scene,
                self.config.render_width,
                self.config.render_height,
                self.config.simulation.policy_frequency,
            )
        return self._renderer.render(
            self.traffic, self.ego, self._last_scan, self.render_mode, self._episode_reward
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._has_reset = False
        self._done = True
