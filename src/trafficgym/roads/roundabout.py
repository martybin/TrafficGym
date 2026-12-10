"""Analytic four-way, right-hand-traffic, counterclockwise single-lane roundabout."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from trafficgym.core.geometry import Vec2, positive
from trafficgym.roads.lane import CircularLane, StraightLane
from trafficgym.roads.network import RoadNetwork

ARMS = ("east", "north", "west", "south")


@dataclass(frozen=True, slots=True)
class RoundaboutConfig:
    """Lengths in meters; road_length measures each straight access segment."""

    center: Vec2 = Vec2(0.0, 0.0)
    inner_radius: float = 18.0
    lane_width: float = 3.5
    connection_radius: float = 12.0
    road_length: float = 80.0
    speed_limit: float = 8.33

    def __post_init__(self) -> None:
        for name in (
            "inner_radius",
            "lane_width",
            "connection_radius",
            "road_length",
            "speed_limit",
        ):
            positive(getattr(self, name), name)
        if self.connection_radius <= self.lane_width / 2:
            raise ValueError("connection_radius must exceed half lane_width")
        positive(self.circulating_radius + self.connection_radius, "outer connection radius")
        # Reserve a positive circulating arc between adjacent approach connections.
        if self.entry_angle >= math.pi / 4:
            raise ValueError(
                "Connection arcs overlap adjacent approaches; reduce connection_radius"
            )
        positive(self.road_offset, "road_offset")

    @property
    def circulating_radius(self) -> float:
        return self.inner_radius + self.lane_width / 2

    @property
    def entry_angle(self) -> float:
        ratio = (self.lane_width / 2 + self.connection_radius) / (
            self.circulating_radius + self.connection_radius
        )
        return math.asin(ratio)

    @property
    def road_offset(self) -> float:
        total_radius = self.circulating_radius + self.connection_radius
        ratio = (self.lane_width / 2 + self.connection_radius) / total_radius
        # Equivalent to sqrt(total_radius**2 - lateral_offset**2), avoiding
        # unnecessary overflow when finite radii are large.
        return total_radius * math.sqrt((1 - ratio) * (1 + ratio))


@dataclass(frozen=True, slots=True)
class Approach:
    """Stable lane IDs for a cardinal approach; routing is a later phase."""

    incoming: str
    entry: str
    exit: str
    outgoing: str


@dataclass(frozen=True, slots=True)
class Roundabout:
    """Configured geometry and topology; no vehicles or simulation state."""

    config: RoundaboutConfig
    network: RoadNetwork
    approaches: Mapping[str, Approach]

    @property
    def bounds(self) -> tuple[Vec2, Vec2]:
        """Conservative square bounds including the complete lane surfaces."""
        extent = self.config.road_offset + self.config.road_length + self.config.lane_width
        delta = Vec2(extent, extent)
        return self.config.center - delta, self.config.center + delta


def build_roundabout(config: RoundaboutConfig | None = None) -> Roundabout:
    """Construct 24 directed lanes with tangent circular entry/exit fillets."""
    config = config or RoundaboutConfig()
    network = RoadNetwork()
    approaches: dict[str, Approach] = {}
    alpha = config.entry_angle
    half_width = config.lane_width / 2
    radius = config.connection_radius
    offset = config.road_offset

    def world(x: float, y: float, angle: float) -> Vec2:
        return config.center + Vec2(x, y).rotated(angle)

    for index, arm in enumerate(ARMS):
        angle = index * math.pi / 2
        for suffix, ring_start_angle, sweep in (
            ("approach", angle - alpha, 2 * alpha),
            ("circulate", angle + alpha, math.pi / 2 - 2 * alpha),
        ):
            network.add_lane(
                CircularLane(
                    lane_id=f"ring.{arm}.{suffix}",
                    center=config.center,
                    radius=config.circulating_radius,
                    start_angle=ring_start_angle,
                    sweep=sweep,
                    width=config.lane_width,
                    speed_limit=config.speed_limit,
                )
            )
        approach = Approach(
            *(f"{arm}.{kind}" for kind in ("incoming", "entry", "exit", "outgoing"))
        )
        approaches[arm] = approach
        for lane_id, start, end in (
            (
                approach.incoming,
                world(offset + config.road_length, half_width, angle),
                world(offset, half_width, angle),
            ),
            (
                approach.outgoing,
                world(offset, -half_width, angle),
                world(offset + config.road_length, -half_width, angle),
            ),
        ):
            network.add_lane(
                StraightLane(
                    lane_id=lane_id,
                    start_point=start,
                    end_point=end,
                    width=config.lane_width,
                    speed_limit=config.speed_limit,
                )
            )
        for lane_id, center_y, start_angle in (
            (approach.entry, half_width + radius, angle - math.pi / 2),
            (approach.exit, -half_width - radius, angle + math.pi - alpha),
        ):
            network.add_lane(
                CircularLane(
                    lane_id=lane_id,
                    center=world(offset, center_y, angle),
                    radius=radius,
                    start_angle=start_angle,
                    sweep=alpha - math.pi / 2,
                    width=config.lane_width,
                    speed_limit=config.speed_limit,
                )
            )

    for index, arm in enumerate(ARMS):
        following = ARMS[(index + 1) % len(ARMS)]
        approach = approaches[arm]
        network.connect(f"ring.{arm}.approach", f"ring.{arm}.circulate")
        network.connect(f"ring.{arm}.circulate", f"ring.{following}.approach")
        network.connect(f"ring.{arm}.circulate", approaches[following].exit)
        network.connect(approach.incoming, approach.entry)
        network.connect(approach.entry, f"ring.{arm}.circulate")
        network.connect(approach.exit, approach.outgoing)
    network.validate()
    return Roundabout(config, network, MappingProxyType(approaches))
