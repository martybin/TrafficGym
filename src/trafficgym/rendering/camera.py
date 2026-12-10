"""Invertible world-to-screen transform with meters separate from pixels."""

from dataclasses import dataclass

from trafficgym.core.geometry import Vec2, finite, positive


@dataclass(frozen=True, slots=True)
class Camera:
    """Screen origin is top-left; scale is pixels per world meter."""

    width: int = 1000
    height: int = 900
    center: Vec2 = Vec2(0.0, 0.0)
    pixels_per_meter: float = 4.0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.width, int)
            or not isinstance(self.height, int)
            or isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or self.width <= 0
            or self.height <= 0
        ):
            raise ValueError("Camera dimensions must be positive integers")
        positive(self.pixels_per_meter, "pixels_per_meter")

    def world_to_screen(self, point: Vec2) -> tuple[float, float]:
        relative = point - self.center
        return (
            self.width / 2 + relative.x * self.pixels_per_meter,
            self.height / 2 - relative.y * self.pixels_per_meter,
        )

    def screen_to_world(self, x: float, y: float) -> Vec2:
        return self.center + Vec2(
            (x - self.width / 2) / self.pixels_per_meter,
            (self.height / 2 - y) / self.pixels_per_meter,
        )

    @classmethod
    def fit(
        cls,
        lower: Vec2,
        upper: Vec2,
        *,
        width: int = 1000,
        height: int = 900,
        padding: float = 60.0,
    ) -> "Camera":
        """Fit finite world bounds inside the viewport with padding in pixels."""
        positive(upper.x - lower.x, "bounds width")
        positive(upper.y - lower.y, "bounds height")
        finite(padding, "padding")
        if padding < 0:
            raise ValueError("padding must be nonnegative")
        positive(width - 2 * padding, "available viewport width")
        positive(height - 2 * padding, "available viewport height")
        scale = min(
            (width - 2 * padding) / (upper.x - lower.x),
            (height - 2 * padding) / (upper.y - lower.y),
        )
        return cls(width, height, (lower + upper) * 0.5, scale)
