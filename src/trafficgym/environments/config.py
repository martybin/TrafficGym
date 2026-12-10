"""Validated immutable single-agent task configuration."""

from dataclasses import dataclass, field

from trafficgym.core.clock import SimulationConfig
from trafficgym.rewards.roundabout import RewardConfig
from trafficgym.roads.roundabout import RoundaboutConfig
from trafficgym.roads.surface import SurfaceConfig
from trafficgym.traffic.traffic_manager import TrafficConfig
from trafficgym.vehicles.sensors import LidarConfig, NearbyConfig
from trafficgym.vehicles.vehicle import VehicleConfig


@dataclass(frozen=True, slots=True)
class RoundaboutEnvConfig:
    roundabout: RoundaboutConfig = field(default_factory=RoundaboutConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    nearby: NearbyConfig = field(default_factory=NearbyConfig)
    lidar: LidarConfig | None = field(default_factory=LidarConfig)
    surface: SurfaceConfig = field(default_factory=SurfaceConfig)
    background_vehicles: int = 3
    max_vehicles: int = 16
    spawn_rate: float = 0.25
    render_width: int = 1000
    render_height: int = 900

    def __post_init__(self) -> None:
        if (
            isinstance(self.background_vehicles, bool)
            or not isinstance(self.background_vehicles, int)
            or not 0 <= self.background_vehicles <= 3
        ):
            raise ValueError("background_vehicles must be an integer within [0,3]")
        TrafficConfig(
            initial_vehicles=0, max_vehicles=self.max_vehicles, spawn_rate=self.spawn_rate
        )
        if self.max_vehicles <= self.background_vehicles:
            raise ValueError("Capacity must include ego and initial background vehicles")
        if self.spawn_rate > self.simulation.physics_frequency:
            raise ValueError("spawn_rate cannot exceed physics_frequency")
        for value in (self.render_width, self.render_height):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 120:
                raise ValueError("Render dimensions must be integer pixels greater than 120")
