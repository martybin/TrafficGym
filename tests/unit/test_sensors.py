"""Ego-frame normalization, explicit masks, and geometric LiDAR measurements."""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from trafficgym.core.collision import OrientedBox, StaticObstacle
from trafficgym.core.geometry import Vec2
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.roads.surface import RoadSurface
from trafficgym.vehicles.sensors import LidarConfig, LidarSensor, NearbyConfig, nearby_observation
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import Vehicle


@pytest.fixture(scope="module")
def road() -> RoadSurface:
    return RoadSurface(build_roundabout())


def test_neighbor_features_have_correct_ego_frame_and_missing_masks() -> None:
    ego = Vehicle("ego", state=VehicleState(x=1, y=2, heading=math.pi / 2, velocity=6))
    other = Vehicle("other", state=VehicleState(x=-1, y=12, heading=math.pi / 2, velocity=4))
    observation = nearby_observation(
        ego, [ego, other], NearbyConfig(count=3, max_range=20, velocity_scale=10)
    )
    assert observation.features.dtype == np.float32
    assert observation.features.shape == (3, 6)
    assert observation.features[0] == pytest.approx([0.5, 0.1, -0.2, 0, 0, 1], abs=1e-6)
    assert observation.mask.tolist() == [True, False, False]
    assert observation.vehicle_ids == ("other", None, None)
    assert np.all(observation.features[1:] == 0)
    with pytest.raises(ValueError):
        observation.features[0, 0] = 3


def test_neighbor_order_ties_and_rotation_translation_invariance() -> None:
    ego = Vehicle("ego")
    first = Vehicle("a", state=VehicleState(x=3, y=4, velocity=3))
    second = Vehicle("b", state=VehicleState(x=-3, y=-4))
    config = NearbyConfig(count=2)
    original = nearby_observation(ego, [second, first], config)
    assert original.vehicle_ids == ("a", "b")

    def transform(vehicle: Vehicle) -> Vehicle:
        point = vehicle.state.position.rotated(0.7) + Vec2(50, -20)
        return replace(
            vehicle,
            state=replace(vehicle.state, x=point.x, y=point.y, heading=vehicle.state.heading + 0.7),
        )

    rotated = nearby_observation(transform(ego), [transform(first), transform(second)], config)
    # Distances differ only by roundoff after transforms; compare each ID's row.
    for key in ("a", "b"):
        assert rotated.features[rotated.vehicle_ids.index(key)] == pytest.approx(
            original.features[original.vehicle_ids.index(key)], abs=1e-6
        )
    assert np.all(np.abs(rotated.features) <= 1)


def test_lidar_ignores_ego_and_measures_vehicle_bumper_and_static_obstacle(
    road: RoadSurface,
) -> None:
    lane = road.scene.network.lanes["east.incoming"]
    point = lane.position(20)
    ego = Vehicle("ego", state=VehicleState(x=point.x, y=point.y, heading=math.pi))
    other = Vehicle("other", state=VehicleState(x=point.x - 10, y=point.y, heading=math.pi))
    sensor = LidarSensor(LidarConfig(rays=1, max_range=20))
    scan = sensor.scan(ego, [ego, other], road)
    assert scan.true_ranges[0] == pytest.approx(9.1)
    assert scan.hit_ids == ("other",)
    assert scan.hit_kinds == ("vehicle",)
    obstacle = StaticObstacle("box", OrientedBox(Vec2(point.x - 5, point.y), 2, 1))
    blocked = sensor.scan(ego, [other], road, obstacles=(obstacle,))
    assert blocked.true_ranges[0] == 4
    assert blocked.hit_kinds == ("obstacle",)
    empty = sensor.scan(ego, [ego], road)
    assert empty.true_ranges[0] == 20
    assert not empty.hit_mask[0]
    assert empty.hit_kinds == ("none",)
    assert empty.normalized_ranges[0] == 1


def test_lidar_angular_layout_and_seeded_noise_do_not_change_ground_truth(
    road: RoadSurface,
) -> None:
    point = road.scene.network.lanes["east.incoming"].position(20)
    ego = Vehicle("ego", state=VehicleState(x=point.x, y=point.y, heading=math.pi))
    config = LidarConfig(rays=8, noise_std=0.2, seed=19)
    sensor = LidarSensor(config)
    first = sensor.scan(ego, [], road)
    assert first.angles[0] == -math.pi
    assert first.angles[-1] < math.pi
    assert np.all(np.isfinite(first.ranges))
    assert np.all((0 <= first.ranges) & (first.ranges <= config.max_range))
    sensor.reset()
    assert np.array_equal(sensor.scan(ego, [], road).ranges, first.ranges)
    noiseless = LidarSensor(replace(config, noise_std=0)).scan(ego, [], road)
    assert np.array_equal(first.true_ranges, noiseless.true_ranges)
    assert np.array_equal(first.hit_mask, noiseless.hit_mask)
    partial = LidarSensor(LidarConfig(rays=3, field_of_view=math.pi)).scan(ego, [], road)
    assert partial.angles == pytest.approx([-math.pi / 2, 0, math.pi / 2])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LidarConfig(rays=0),
        lambda: LidarConfig(rays=True),
        lambda: LidarConfig(max_range=0),
        lambda: LidarConfig(field_of_view=0),
        lambda: LidarConfig(field_of_view=7),
        lambda: LidarConfig(noise_std=-1),
        lambda: LidarConfig(noise_std=math.nan),
        lambda: NearbyConfig(count=-1),
        lambda: NearbyConfig(velocity_scale=0),
    ],
)
def test_invalid_sensor_configurations(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()


def test_lidar_range_endpoint_hit_has_explicit_hit_mask(road: RoadSurface) -> None:
    point = road.scene.network.lanes["east.incoming"].position(20)
    ego = Vehicle("ego", state=VehicleState(x=point.x, y=point.y, heading=math.pi))
    obstacle = StaticObstacle("endpoint", OrientedBox(Vec2(point.x - 21, point.y), 2, 1))
    scan = LidarSensor(LidarConfig(rays=1, max_range=20)).scan(ego, [], road, obstacles=(obstacle,))
    assert scan.true_ranges[0] == pytest.approx(20)
    assert scan.hit_mask[0]
    assert scan.hit_kinds == ("obstacle",)
