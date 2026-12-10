"""Finite SI world coordinates: x right, y up, counterclockwise radians."""

import math
from dataclasses import dataclass


def finite(value: float, name: str) -> None:
    """Reject non-finite scalar inputs before they enter geometry calculations."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def positive(value: float, name: str) -> None:
    """Require a finite, strictly positive physical quantity."""
    finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def normalize_angle(angle: float) -> float:
    """Wrap a finite angle to [-pi, pi); equivalent headings share a value."""
    finite(angle, "angle")
    return (angle + math.pi) % math.tau - math.pi


@dataclass(frozen=True, slots=True)
class Vec2:
    """Immutable two-dimensional vector, expressed in world units."""

    x: float
    y: float

    def __post_init__(self) -> None:
        finite(self.x, "x")
        finite(self.y, "y")

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vec2":
        return Vec2(self.x * scalar, self.y * scalar)

    def dot(self, other: "Vec2") -> float:
        """Return the Euclidean scalar product."""
        return self.x * other.x + self.y * other.y

    @property
    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def distance_to(self, other: "Vec2") -> float:
        return (self - other).norm

    def normalized(self) -> "Vec2":
        """Return a unit vector; zero vectors have no defined direction."""
        norm = self.norm
        positive(norm, "vector norm")
        return Vec2(self.x / norm, self.y / norm)

    def rotated(self, angle: float) -> "Vec2":
        """Rotate counterclockwise about the origin."""
        finite(angle, "angle")
        cosine, sine = math.cos(angle), math.sin(angle)
        return Vec2(cosine * self.x - sine * self.y, sine * self.x + cosine * self.y)


def unit_vector(heading: float) -> Vec2:
    """Return the unit vector associated with a world heading."""
    finite(heading, "heading")
    return Vec2(math.cos(heading), math.sin(heading))
