"""Pure rear-axle kinematic bicycle integration, independent of graphics and roads."""

import math

from trafficgym.core.geometry import normalize_angle, positive
from trafficgym.vehicles.state import VehicleControl, VehicleState
from trafficgym.vehicles.vehicle import VehicleConfig


def bicycle_step(
    state: VehicleState, control: VehicleControl, config: VehicleConfig, dt: float
) -> VehicleState:
    """Velocity-first semi-implicit Euler; pose uses old heading and new speed.

    Controls are clipped to physical limits. Stored acceleration is the realized
    mean (v_new-v_old)/dt, including zero-speed and maximum-speed saturation.
    Steering is an instantaneous bounded input; tire slip and actuator rates are
    outside this model. A fixed positive dt is supplied by the simulation clock.
    """
    positive(dt, "dt")
    config.validate_state(state)
    acceleration = min(config.max_acceleration, max(-config.max_braking, control.acceleration))
    steering = min(
        config.max_steering_angle, max(-config.max_steering_angle, control.steering_angle)
    )
    velocity = min(config.max_speed, max(0.0, state.velocity + acceleration * dt))
    # Keep roundoff in the realized acceleration from violating its own limits.
    realized = min(
        config.max_acceleration, max(-config.max_braking, (velocity - state.velocity) / dt)
    )
    return VehicleState(
        x=state.x + velocity * math.cos(state.heading) * dt,
        y=state.y + velocity * math.sin(state.heading) * dt,
        heading=normalize_angle(
            state.heading + velocity / config.wheelbase * math.tan(steering) * dt
        ),
        velocity=velocity,
        acceleration=realized,
        steering_angle=steering,
    )
