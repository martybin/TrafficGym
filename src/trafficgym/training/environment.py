"""Restore immutable environment configuration shared by learner checkpoints."""

from typing import Any

from trafficgym.core.clock import SimulationConfig
from trafficgym.core.geometry import Vec2
from trafficgym.environments.config import RoundaboutEnvConfig
from trafficgym.rewards.roundabout import RewardConfig
from trafficgym.roads.roundabout import RoundaboutConfig
from trafficgym.roads.surface import SurfaceConfig
from trafficgym.vehicles.sensors import LidarConfig, NearbyConfig
from trafficgym.vehicles.vehicle import VehicleConfig


def environment_from_dict(data: dict[str, Any]) -> RoundaboutEnvConfig:
    scene = dict(data["roundabout"])
    scene["center"] = Vec2(**scene["center"])
    return RoundaboutEnvConfig(
        roundabout=RoundaboutConfig(**scene),
        simulation=SimulationConfig(**data["simulation"]),
        vehicle=VehicleConfig(**data["vehicle"]),
        rewards=RewardConfig(**data["rewards"]),
        nearby=NearbyConfig(**data["nearby"]),
        lidar=LidarConfig(**data["lidar"]) if data["lidar"] is not None else None,
        surface=SurfaceConfig(**data["surface"]),
        **{
            name: data[name]
            for name in (
                "background_vehicles",
                "max_vehicles",
                "spawn_rate",
                "render_width",
                "render_height",
            )
        },
    )
