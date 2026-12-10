"""Seeded, synchronous multi-vehicle traffic over the custom geometry and dynamics."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from trafficgym.core.clock import SimulationClock, SimulationConfig
from trafficgym.core.geometry import finite, unit_vector
from trafficgym.roads.roundabout import ARMS, Roundabout
from trafficgym.roads.routing import Route, roundabout_route
from trafficgym.traffic.behavior import DriverConfig, Leader, RandomDriver, RuleBasedDriver
from trafficgym.traffic.spawning import make_spawn_vehicle, spawn_is_clear
from trafficgym.traffic.yielding import merge_is_blocked
from trafficgym.vehicles.controller import LanePath, PurePursuitController
from trafficgym.vehicles.dynamics import bicycle_step
from trafficgym.vehicles.state import VehicleControl
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig

if TYPE_CHECKING:
    from trafficgym.core.safety import SafetyMonitor

type DriverKind = Literal["rule-based", "random"]


@dataclass(frozen=True, slots=True)
class TrafficConfig:
    """Controlled arrival rate in vehicles/s; initial vehicles use distinct arms."""

    seed: int = 42
    max_vehicles: int = 16
    initial_vehicles: int = 4
    spawn_rate: float = 0.25
    spawn_clearance: float = 2.0
    random_driver_fraction: float = 0.0
    waiting_speed_threshold: float = 0.1

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        for name in ("max_vehicles", "initial_vehicles"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.max_vehicles == 0 or self.initial_vehicles > min(4, self.max_vehicles):
            raise ValueError(
                "max_vehicles must be positive; initial_vehicles cannot exceed four or capacity"
            )
        for name in ("spawn_rate", "spawn_clearance", "waiting_speed_threshold"):
            value = getattr(self, name)
            finite(value, name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        finite(self.random_driver_fraction, "random_driver_fraction")
        if not 0 <= self.random_driver_fraction <= 1:
            raise ValueError("random_driver_fraction must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class Participant:
    """Immutable per-trip state used for a common beginning-of-tick snapshot."""

    vehicle: Vehicle
    route: Route
    path: LanePath
    driver: DriverKind
    progress: float
    spawn_step: int
    committed: bool = False
    waiting_time: float = 0.0
    distance_travelled: float = 0.0

    @property
    def merge_station(self) -> float:
        return self.path.lanes[0].length + self.path.lanes[1].length


@dataclass(frozen=True, slots=True)
class TripRecord:
    vehicle_id: str
    origin: str
    destination: str
    driver: DriverKind
    travel_time: float
    waiting_time: float
    distance_travelled: float


@dataclass(frozen=True, slots=True)
class TrafficStats:
    spawned: int
    blocked_spawns: int
    completed: int
    removed: int
    active: int


class TrafficManager:
    """One fixed clock, pre-update driver decisions, seeded sources, and trip removal."""

    def __init__(
        self,
        scene: Roundabout,
        config: TrafficConfig | None = None,
        simulation_config: SimulationConfig | None = None,
        *,
        vehicle_config: VehicleConfig | None = None,
        driver_config: DriverConfig | None = None,
        monitor: SafetyMonitor | None = None,
    ) -> None:
        self.scene = scene
        self.config = config or TrafficConfig()
        self.clock = SimulationClock(simulation_config)
        if self.config.spawn_rate > self.clock.config.physics_frequency:
            raise ValueError("spawn_rate cannot exceed one arrival per physics tick")
        self.vehicle_config = vehicle_config or VehicleConfig()
        self.driver_config = driver_config or DriverConfig()
        self.monitor = monitor
        self._route_rng = random.Random(self.config.seed)
        self._kind_rng = random.Random(f"driver-kinds:{self.config.seed}")
        self._participants: dict[str, Participant] = {}
        self._controllers: dict[str, PurePursuitController] = {}
        self._random_rngs: dict[str, random.Random] = {}
        self._random_actions: dict[str, float] = {}
        self._trips: list[TripRecord] = []
        self._last_completed: dict[str, Vehicle] = {}
        self._spawned = 0
        self._blocked = 0
        self._removed = 0
        self._accumulator = 0.0
        self._rule_driver = RuleBasedDriver(self.driver_config)
        self._random_driver = RandomDriver(self.driver_config)
        for arm in ARMS[: self.config.initial_vehicles]:
            self.spawn(arm, self._destination(arm))

    def _destination(self, origin: str) -> str:
        return self._route_rng.choice(tuple(arm for arm in ARMS if arm != origin))

    @property
    def participants(self) -> Mapping[str, Participant]:
        return MappingProxyType(self._participants)

    @property
    def vehicles(self) -> Mapping[str, Vehicle]:
        return MappingProxyType(
            {key: value.vehicle for key, value in sorted(self._participants.items())}
        )

    @property
    def completed_trips(self) -> tuple[TripRecord, ...]:
        return tuple(self._trips)

    @property
    def last_completed_vehicles(self) -> Mapping[str, Vehicle]:
        """Final snapshots for trips completed in the most recent physics tick."""
        return MappingProxyType(self._last_completed)

    @property
    def stats(self) -> TrafficStats:
        return TrafficStats(
            self._spawned, self._blocked, len(self._trips), self._removed, len(self._participants)
        )

    def spawn(
        self,
        origin: str,
        destination: str,
        *,
        driver: DriverKind | None = None,
        longitudinal: float | None = None,
        velocity: float = 0.0,
        vehicle_config: VehicleConfig | None = None,
    ) -> str | None:
        """Request a validated spawn; blocked space/capacity returns None without queuing."""
        route = roundabout_route(self.scene, origin, destination)
        if driver is not None and driver not in ("rule-based", "random"):
            raise ValueError("Unknown driver kind")
        vehicle_id = f"vehicle-{self._spawned:06d}"
        vehicle = make_spawn_vehicle(
            self.scene,
            route,
            vehicle_id,
            vehicle_config or self.vehicle_config,
            longitudinal=longitudinal,
            velocity=velocity,
        )
        if (
            len(self._participants) >= self.config.max_vehicles
            or not spawn_is_clear(
                vehicle, self.vehicles.values(), clearance=self.config.spawn_clearance
            )
            or (self.monitor is not None and not self.monitor.spawn_is_clear(vehicle))
        ):
            self._blocked += 1
            return None
        kind: DriverKind = driver or (
            "random"
            if self._kind_rng.random() < self.config.random_driver_fraction
            else "rule-based"
        )
        path = LanePath.from_network(self.scene.network, route.lane_ids)
        self._participants[vehicle_id] = Participant(
            vehicle,
            route,
            path,
            kind,
            path.project(vehicle.state.position).distance_along,
            self.clock.steps,
        )
        self._controllers[vehicle_id] = PurePursuitController(path, extend_open_end=True)
        self._random_rngs[vehicle_id] = random.Random(
            f"longitudinal:{self.config.seed}:{vehicle_id}"
        )
        self._random_actions[vehicle_id] = self._random_driver.sample_acceleration(
            vehicle, self._random_rngs[vehicle_id]
        )
        self._spawned += 1
        return vehicle_id

    def remove(self, vehicle_id: str) -> Vehicle:
        """Explicit removal is counted separately from a completed destination trip."""
        participant = self._pop(vehicle_id)
        self._removed += 1
        return participant.vehicle

    def _pop(self, vehicle_id: str) -> Participant:
        participant = self._participants.pop(vehicle_id)
        self._controllers.pop(vehicle_id)
        self._random_rngs.pop(vehicle_id)
        self._random_actions.pop(vehicle_id)
        return participant

    def reset(self) -> None:
        """Recreate initial population and all RNG streams for deterministic replay."""
        if self.monitor is not None:
            self.monitor.reset()
        TrafficManager.__init__(
            self,
            self.scene,
            self.config,
            self.clock.config,
            vehicle_config=self.vehicle_config,
            driver_config=self.driver_config,
            monitor=self.monitor,
        )

    def leading_vehicle(
        self, ego: Participant, snapshot: Mapping[str, Participant]
    ) -> Leader | None:
        """Nearest forward rear axle on a shared lane, converted to net body gap."""
        candidates: list[Leader] = []
        starts: dict[str, float] = {}
        offset = 0.0
        for lane in ego.path.lanes:
            starts[lane.lane_id] = offset
            offset += lane.length
        front = ego.vehicle.config.length - ego.vehicle.config.rear_overhang
        for other in snapshot.values():
            lane_id = other.vehicle.current_lane
            if other.vehicle.vehicle_id == ego.vehicle.vehicle_id or lane_id not in starts:
                continue
            assert lane_id is not None
            local = (
                self.scene.network.lanes[lane_id].project(other.vehicle.state.position).longitudinal
            )
            delta = starts[lane_id] + local - ego.progress
            if delta >= 0:
                candidates.append(
                    Leader(
                        delta - front - other.vehicle.config.rear_overhang,
                        other.vehicle.state.velocity,
                    )
                )
        return min(candidates, key=lambda value: value.gap) if candidates else None

    def yielding(self, ego: Participant, snapshot: Mapping[str, Participant]) -> bool:
        if ego.committed or ego.progress >= ego.merge_station:
            return False
        others = (other.vehicle for key, other in snapshot.items() if key != ego.vehicle.vehicle_id)
        return merge_is_blocked(self.scene, ego.route.origin, others, self.driver_config)

    def control_for(self, ego: Participant, snapshot: Mapping[str, Participant]) -> VehicleControl:
        """Compute from the same pre-step snapshot for every vehicle."""
        vehicle = ego.vehicle
        target = min(
            self.driver_config.desired_speed,
            vehicle.config.max_speed,
            self.scene.config.speed_limit,
        )
        if ego.driver == "random":
            acceleration = self._random_actions[vehicle.vehicle_id]
            acceleration = min(
                acceleration,
                max(
                    -vehicle.config.max_braking,
                    (target - vehicle.state.velocity) / self.clock.config.dt,
                ),
            )
        else:
            leader = self.leading_vehicle(ego, snapshot)
            if self.yielding(ego, snapshot):
                front = vehicle.config.length - vehicle.config.rear_overhang
                stop = Leader(
                    ego.merge_station - self.scene.config.lane_width - ego.progress - front, 0.0
                )
                if leader is None or stop.gap < leader.gap:
                    leader = stop
            acceleration = self._rule_driver.acceleration(vehicle, target, leader)
        steering = self._controllers[vehicle.vehicle_id].steering(vehicle.state, vehicle.config)
        return VehicleControl(acceleration, steering)

    def step(
        self, controls: Mapping[str, VehicleControl] | None = None, *, force: bool = False
    ) -> Mapping[str, Vehicle]:
        """Decide, integrate, commit together, remove completed trips, then spawn."""
        overrides = dict(controls or {})
        if overrides.keys() - self._participants.keys():
            raise KeyError("Control overrides must name active vehicles")
        if any(not isinstance(control, VehicleControl) for control in overrides.values()):
            raise TypeError("Overrides must be physical VehicleControl values")
        if self.clock.finished or (self.clock.paused and not force):
            return self.vehicles
        self._last_completed = {}
        period = max(
            1, round(self.driver_config.random_action_period * self.clock.config.physics_frequency)
        )
        for key, participant in sorted(self._participants.items()):
            age = self.clock.steps - participant.spawn_step
            if participant.driver == "random" and age > 0 and age % period == 0:
                self._random_actions[key] = self._random_driver.sample_acceleration(
                    participant.vehicle, self._random_rngs[key]
                )
        snapshot = dict(self._participants)
        actions = {
            key: overrides[key] if key in overrides else self.control_for(participant, snapshot)
            for key, participant in sorted(snapshot.items())
        }
        updated: dict[str, Participant] = {}
        dt = self.clock.config.dt
        for key, participant in sorted(snapshot.items()):
            previous = participant.vehicle
            state = bicycle_step(previous.state, actions[key], previous.config, dt)
            projection = participant.path.project(state.position)
            lane = participant.path.lanes[projection.lane_index].lane_id
            front = previous.config.length - previous.config.rear_overhang
            committed = (
                participant.committed
                or projection.distance_along + front
                >= participant.merge_station - self.scene.config.lane_width
            )
            updated[key] = replace(
                participant,
                vehicle=replace(previous, state=state, current_lane=lane),
                progress=projection.distance_along,
                committed=committed,
                waiting_time=participant.waiting_time
                + (dt if state.velocity < self.config.waiting_speed_threshold else 0),
                distance_travelled=participant.distance_travelled
                + previous.state.position.distance_to(state.position),
            )
        self._participants = updated
        self.clock.tick(force=force)
        if self.monitor is not None:
            report = self.monitor.inspect(
                {key: value.vehicle for key, value in snapshot.items()},
                self.vehicles,
                time=self.clock.time,
            )
            if self.monitor.config.response == "pause" and report.affected_ids:
                self.clock.pause()
        for key, participant in tuple(updated.items()):
            last = participant.path.lanes[-1]
            tangent = unit_vector(last.heading(last.length))
            body_clearance = min(
                (corner - last.end).dot(tangent) for corner in participant.vehicle.body_corners()
            )
            if participant.vehicle.current_lane == last.lane_id and body_clearance >= 0:
                self._last_completed[key] = participant.vehicle
                self._trips.append(
                    TripRecord(
                        key,
                        participant.route.origin,
                        participant.route.destination,
                        participant.driver,
                        (self.clock.steps - participant.spawn_step) * dt,
                        participant.waiting_time,
                        participant.distance_travelled,
                    )
                )
                self._pop(key)
        before = math.floor(
            (self.clock.steps - 1) * self.config.spawn_rate / self.clock.config.physics_frequency
            + 1e-12
        )
        after = math.floor(
            self.clock.steps * self.config.spawn_rate / self.clock.config.physics_frequency + 1e-12
        )
        if after > before:
            origin = self._route_rng.choice(ARMS)
            self.spawn(origin, self._destination(origin))
        return self.vehicles

    def advance(self, elapsed: float) -> int:
        """Consume elapsed wall time as whole fixed ticks; pause discards pending time."""
        finite(elapsed, "elapsed")
        if elapsed < 0:
            raise ValueError("elapsed must be nonnegative")
        if self.clock.paused or self.clock.finished:
            self._accumulator = 0.0
            return 0
        total = self._accumulator + elapsed
        remaining = self.clock.config.max_steps - self.clock.steps
        count = (
            remaining
            if total >= remaining * self.clock.config.dt
            else min(math.floor((total + 1e-12) / self.clock.config.dt), remaining)
        )
        start_step = self.clock.steps
        for _ in range(count):
            self.step()
            if self.clock.paused:
                break
        performed = self.clock.steps - start_step
        self._accumulator = (
            0.0
            if self.clock.finished or self.clock.paused
            else max(0.0, total - performed * self.clock.config.dt)
        )
        return performed
