"""Read-only normalized neighbor observations and actual geometric LiDAR returns."""

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from trafficgym.core.collision import OrientedBox, StaticObstacle, ray_box_distance
from trafficgym.core.geometry import Vec2, finite, normalize_angle, positive, unit_vector
from trafficgym.roads.surface import RoadSurface
from trafficgym.vehicles.vehicle import Vehicle

NEIGHBOR_FEATURES = (
    "relative_x",
    "relative_y",
    "relative_vx",
    "relative_vy",
    "heading_sin",
    "heading_cos",
)


def world_to_vehicle(vector: Vec2, ego: Vehicle) -> Vec2:
    """Rotate a world displacement/relative velocity to forward-x, left-y coordinates."""
    return vector.rotated(-ego.state.heading)


@dataclass(frozen=True, slots=True)
class NearbyConfig:
    count: int = 8
    max_range: float = 50.0
    velocity_scale: float = 30.0

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("count must be a nonnegative integer")
        positive(self.max_range, "max_range")
        positive(self.velocity_scale, "velocity_scale")


@dataclass(frozen=True, slots=True)
class NearbyObservation:
    features: NDArray[np.float32]
    mask: NDArray[np.bool_]
    vehicle_ids: tuple[str | None, ...]


def nearby_observation(
    ego: Vehicle, vehicles: Iterable[Vehicle], config: NearbyConfig | None = None
) -> NearbyObservation:
    config = config or NearbyConfig()
    candidates = []
    seen: set[str] = set()
    for vehicle in vehicles:
        if vehicle.vehicle_id in seen:
            raise ValueError("Vehicle IDs must be unique")
        seen.add(vehicle.vehicle_id)
        distance = ego.state.position.distance_to(vehicle.state.position)
        if vehicle.vehicle_id != ego.vehicle_id and distance <= config.max_range:
            candidates.append((distance, vehicle.vehicle_id, vehicle))
    candidates.sort(key=lambda item: (item[0], item[1]))
    features = np.zeros((config.count, len(NEIGHBOR_FEATURES)), dtype=np.float32)
    mask = np.zeros(config.count, dtype=np.bool_)
    ids: list[str | None] = [None] * config.count
    ego_velocity = unit_vector(ego.state.heading) * ego.state.velocity
    for index, (_, key, vehicle) in enumerate(candidates[: config.count]):
        relative = world_to_vehicle(vehicle.state.position - ego.state.position, ego)
        velocity = world_to_vehicle(
            unit_vector(vehicle.state.heading) * vehicle.state.velocity - ego_velocity, ego
        )
        heading = normalize_angle(vehicle.state.heading - ego.state.heading)
        features[index] = (
            relative.x / config.max_range,
            relative.y / config.max_range,
            velocity.x / config.velocity_scale,
            velocity.y / config.velocity_scale,
            math.sin(heading),
            math.cos(heading),
        )
        ids[index], mask[index] = key, True
    np.clip(features, -1, 1, out=features)
    features.setflags(write=False)
    mask.setflags(write=False)
    return NearbyObservation(features, mask, tuple(ids))


@dataclass(frozen=True, slots=True)
class LidarConfig:
    rays: int = 32
    max_range: float = 50.0
    field_of_view: float = math.tau
    noise_std: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.rays, bool) or not isinstance(self.rays, int) or self.rays <= 0:
            raise ValueError("rays must be a positive integer")
        positive(self.max_range, "max_range")
        positive(self.field_of_view, "field_of_view")
        if self.field_of_view > math.tau:
            raise ValueError("field_of_view must not exceed 2*pi")
        finite(self.noise_std, "noise_std")
        if self.noise_std < 0:
            raise ValueError("noise_std must be nonnegative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")


type HitKind = Literal["none", "vehicle", "obstacle", "road"]


@dataclass(frozen=True, slots=True)
class LidarScan:
    angles: NDArray[np.float64]
    ranges: NDArray[np.float32]
    true_ranges: NDArray[np.float64]
    hit_mask: NDArray[np.bool_]
    hit_kinds: tuple[HitKind, ...]
    hit_ids: tuple[str | None, ...]
    max_range: float

    @property
    def normalized_ranges(self) -> NDArray[np.float32]:
        values = np.asarray(self.ranges / self.max_range, dtype=np.float32)
        values.setflags(write=False)
        return values


class LidarSensor:
    def __init__(self, config: LidarConfig | None = None) -> None:
        self.config = config or LidarConfig()
        self._rng = random.Random(self.config.seed)

    def reset(self) -> None:
        self._rng.seed(self.config.seed)

    def scan(
        self,
        ego: Vehicle,
        vehicles: Iterable[Vehicle],
        surface: RoadSurface,
        *,
        obstacles: tuple[StaticObstacle, ...] = (),
    ) -> LidarScan:
        if self.config.rays == 1:
            angles = np.array([0.0], dtype=np.float64)
        else:
            angles = np.linspace(
                -self.config.field_of_view / 2,
                self.config.field_of_view / 2,
                self.config.rays,
                endpoint=self.config.field_of_view < math.tau,
                dtype=np.float64,
            )
        others = sorted(
            (v for v in vehicles if v.vehicle_id != ego.vehicle_id), key=lambda v: v.vehicle_id
        )
        if len({v.vehicle_id for v in others}) != len(others):
            raise ValueError("Vehicle IDs must be unique")
        boxes = [(v.vehicle_id, OrientedBox.from_vehicle(v)) for v in others]
        true_ranges = np.full(self.config.rays, self.config.max_range, dtype=np.float64)
        mask = np.zeros(self.config.rays, dtype=np.bool_)
        kinds: list[HitKind] = ["none"] * self.config.rays
        ids: list[str | None] = [None] * self.config.rays
        for index, angle in enumerate(angles):
            direction = unit_vector(ego.state.heading + float(angle))
            hits: list[tuple[float, HitKind, str]] = []
            road_hit = surface.ray_distance(ego.state.position, direction, self.config.max_range)
            if road_hit is not None:
                hits.append((road_hit, "road", ""))
            for key, box in boxes:
                hit = ray_box_distance(ego.state.position, direction, box, self.config.max_range)
                if hit is not None:
                    hits.append((hit, "vehicle", key))
            for obstacle in obstacles:
                hit = ray_box_distance(
                    ego.state.position, direction, obstacle.box, self.config.max_range
                )
                if hit is not None:
                    hits.append((hit, "obstacle", obstacle.obstacle_id))
            if hits:
                distance, kind, key = min(hits)
                true_ranges[index], mask[index], kinds[index], ids[index] = (
                    distance,
                    True,
                    kind,
                    key or None,
                )
        measured = np.array(true_ranges, dtype=np.float64)
        if self.config.noise_std:
            measured += np.array([self._rng.gauss(0, self.config.noise_std) for _ in angles])
        ranges = np.asarray(np.clip(measured, 0, self.config.max_range), dtype=np.float32)
        for array in (angles, ranges, true_ranges, mask):
            array.setflags(write=False)
        return LidarScan(
            angles, ranges, true_ranges, mask, tuple(kinds), tuple(ids), self.config.max_range
        )
