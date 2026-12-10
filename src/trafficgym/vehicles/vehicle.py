"""Physical vehicle limits and rear-axle-referenced body geometry."""

import math
from dataclasses import dataclass, field

from trafficgym.core.geometry import Vec2, finite, positive, unit_vector
from trafficgym.vehicles.state import VehicleState


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    """Vehicle dimensions and physical limits, all expressed in SI units."""

    length: float = 4.5
    width: float = 1.8
    wheelbase: float = 2.7
    rear_overhang: float = 0.9
    max_speed: float = 15.0
    max_acceleration: float = 3.0
    max_braking: float = 6.0
    max_steering_angle: float = 0.5

    def __post_init__(self) -> None:
        for name in (
            "length",
            "width",
            "wheelbase",
            "max_speed",
            "max_acceleration",
            "max_braking",
            "max_steering_angle",
        ):
            positive(getattr(self, name), name)
        finite(self.rear_overhang, "rear_overhang")
        if self.rear_overhang < 0 or self.wheelbase + self.rear_overhang >= self.length:
            raise ValueError("Body must contain the wheelbase and a nonnegative rear overhang")
        if self.max_steering_angle >= math.pi / 2:
            raise ValueError("max_steering_angle must be smaller than pi/2")

    def validate_state(self, state: VehicleState) -> None:
        """Reject initial states that violate this vehicle's physical limits."""
        if state.velocity > self.max_speed:
            raise ValueError("Initial velocity exceeds max_speed")
        if not -self.max_braking <= state.acceleration <= self.max_acceleration:
            raise ValueError("State acceleration exceeds physical limits")
        if abs(state.steering_angle) > self.max_steering_angle:
            raise ValueError("State steering_angle exceeds physical limits")


@dataclass(frozen=True, slots=True)
class Vehicle:
    """A snapshot of one vehicle; route metadata does not generate or select routes."""

    vehicle_id: str
    state: VehicleState = field(default_factory=VehicleState)
    config: VehicleConfig = field(default_factory=VehicleConfig)
    vehicle_type: str = "car"
    current_lane: str | None = None
    assigned_route: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.vehicle_id.strip() or not self.vehicle_type.strip():
            raise ValueError("vehicle_id and vehicle_type must be nonempty")
        self.config.validate_state(self.state)

    def body_corners(self) -> tuple[Vec2, Vec2, Vec2, Vec2]:
        """Oriented body corners; rear axle is rear_overhang meters ahead of bumper."""
        tangent = unit_vector(self.state.heading)
        left = Vec2(-tangent.y, tangent.x)
        rear = -self.config.rear_overhang
        front = self.config.length - self.config.rear_overhang
        half_width = self.config.width / 2
        origin = self.state.position
        return (
            origin + tangent * front + left * half_width,
            origin + tangent * front - left * half_width,
            origin + tangent * rear - left * half_width,
            origin + tangent * rear + left * half_width,
        )
