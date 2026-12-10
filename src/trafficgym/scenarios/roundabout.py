"""One vehicle on an explicit circulating path; no traffic spawning or route planner."""

from trafficgym.core.clock import SimulationConfig
from trafficgym.core.simulation import VehicleSimulation
from trafficgym.roads.roundabout import ARMS, Roundabout
from trafficgym.vehicles.controller import LanePath, PurePursuitController
from trafficgym.vehicles.state import VehicleState
from trafficgym.vehicles.vehicle import Vehicle, VehicleConfig


def create_vehicle_demo(
    scene: Roundabout,
    *,
    simulation_config: SimulationConfig | None = None,
    vehicle_config: VehicleConfig | None = None,
) -> tuple[VehicleSimulation, PurePursuitController]:
    """Place a stationary rear axle on a fixed closed path around the existing ring."""
    lane_ids = tuple(f"ring.{arm}.{part}" for arm in ARMS for part in ("approach", "circulate"))
    path = LanePath.from_network(scene.network, lane_ids, closed=True)
    first = path.lanes[0]
    vehicle = Vehicle(
        vehicle_id="ego",
        config=vehicle_config or VehicleConfig(),
        state=VehicleState(x=first.start.x, y=first.start.y, heading=first.heading(0)),
        current_lane=first.lane_id,
        assigned_route=lane_ids,
    )
    return VehicleSimulation(vehicle, simulation_config, path=path), PurePursuitController(path)
