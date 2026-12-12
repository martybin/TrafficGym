"""Per-physics-tick telemetry; read-only measurements do not affect decisions."""

from dataclasses import asdict, dataclass

from trafficgym.core.geometry import positive
from trafficgym.traffic.behavior import Leader
from trafficgym.vehicles.state import VehicleState


@dataclass(slots=True)
class MotionMetrics:
    distance: float = 0.0
    waiting_time: float = 0.0
    unsafe_time: float = 0.0
    overspeed_time: float = 0.0
    absolute_acceleration: float = 0.0
    absolute_jerk: float = 0.0
    steering_variation: float = 0.0
    minimum_ttc: float | None = None

    def observe(
        self,
        previous: VehicleState,
        current: VehicleState,
        dt: float,
        *,
        waiting_threshold: float,
        speed_limit: float,
        desired_gap: float,
        leader: Leader | None,
    ) -> None:
        """Right-endpoint integrals, matching the velocity-first fixed-step solver.

        TTC is a constant-speed longitudinal route approximation, not crossing TTC.
        None means no finite closing-leader estimate has been observed.
        """
        positive(dt, "dt")
        self.distance += previous.position.distance_to(current.position)
        self.waiting_time += dt * (current.velocity < waiting_threshold)
        self.unsafe_time += dt * (leader is not None and leader.gap < desired_gap)
        self.overspeed_time += dt * (current.velocity > speed_limit + 1e-9)
        self.absolute_acceleration += abs(current.acceleration) * dt
        self.absolute_jerk += abs(current.acceleration - previous.acceleration)
        self.steering_variation += abs(current.steering_angle - previous.steering_angle)
        if leader is not None:
            closing = current.velocity - leader.velocity
            ttc = 0.0 if leader.gap <= 0 else leader.gap / closing if closing > 0 else None
            if ttc is not None:
                self.minimum_ttc = ttc if self.minimum_ttc is None else min(self.minimum_ttc, ttc)

    def add(self, other: "MotionMetrics") -> None:
        for name in (
            "distance",
            "waiting_time",
            "unsafe_time",
            "overspeed_time",
            "absolute_acceleration",
            "absolute_jerk",
            "steering_variation",
        ):
            setattr(self, name, float(getattr(self, name)) + float(getattr(other, name)))
        if other.minimum_ttc is not None:
            self.minimum_ttc = (
                other.minimum_ttc
                if self.minimum_ttc is None
                else min(self.minimum_ttc, other.minimum_ttc)
            )

    def as_dict(self) -> dict[str, float | None]:
        return asdict(self)
