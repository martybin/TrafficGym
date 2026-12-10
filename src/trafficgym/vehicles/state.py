"""Immutable SI vehicle states and physical control requests."""

from dataclasses import dataclass

from trafficgym.core.geometry import Vec2, finite


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Position is the rear-axle center; positive speed is forward, angles radians."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    velocity: float = 0.0
    acceleration: float = 0.0
    steering_angle: float = 0.0

    def __post_init__(self) -> None:
        for name in ("x", "y", "heading", "velocity", "acceleration", "steering_angle"):
            finite(getattr(self, name), name)
        if self.velocity < 0:
            raise ValueError("velocity must be nonnegative; reverse driving is not supported")

    @property
    def position(self) -> Vec2:
        return Vec2(self.x, self.y)


@dataclass(frozen=True, slots=True)
class VehicleControl:
    """Requested acceleration (m/s^2) and steering angle (rad), limited by dynamics."""

    acceleration: float = 0.0
    steering_angle: float = 0.0

    def __post_init__(self) -> None:
        finite(self.acceleration, "acceleration")
        finite(self.steering_angle, "steering_angle")
