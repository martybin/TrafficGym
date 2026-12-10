"""Optional diagnostic collision/off-road monitoring, without rendering or RL."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from trafficgym.core.collision import (
    OrientedBox,
    StaticObstacle,
    boxes_overlap,
    swept_boxes_overlap,
)
from trafficgym.core.geometry import finite, positive
from trafficgym.roads.surface import RoadSurface
from trafficgym.vehicles.vehicle import Vehicle


@dataclass(frozen=True, slots=True)
class SafetyConfig:
    response: Literal["report", "pause"] = "report"
    max_rotation_step: float = 0.05

    def __post_init__(self) -> None:
        if self.response not in ("report", "pause"):
            raise ValueError("response must be report or pause")
        positive(self.max_rotation_step, "max_rotation_step")


@dataclass(frozen=True, slots=True)
class Contact:
    kind: Literal["vehicle", "obstacle"]
    first_id: str
    second_id: str
    time_fraction: float
    conservative: bool


@dataclass(frozen=True, slots=True)
class SafetyEvent:
    time: float
    kind: Literal["vehicle", "obstacle", "offroad"]
    first_id: str
    second_id: str | None
    conservative: bool


@dataclass(frozen=True, slots=True)
class SafetyReport:
    contacts: tuple[Contact, ...] = ()
    offroad: tuple[str, ...] = ()

    @property
    def affected_ids(self) -> frozenset[str]:
        return frozenset(
            (
                *self.offroad,
                *(c.first_id for c in self.contacts),
                *(c.second_id for c in self.contacts if c.kind == "vehicle"),
            )
        )


class SafetyMonitor:
    """Reports contact entries once, retaining the current frame's complete diagnostics.

    Translation sweeps are exact for the linearly interpolated body centers.
    Rotation and swept road footprints are conservative bounded enclosures.
    """

    def __init__(
        self,
        surface: RoadSurface,
        config: SafetyConfig | None = None,
        *,
        obstacles: tuple[StaticObstacle, ...] = (),
    ) -> None:
        if len({item.obstacle_id for item in obstacles}) != len(obstacles):
            raise ValueError("Obstacle IDs must be unique")
        self.surface = surface
        self.config = config or SafetyConfig()
        self.obstacles = tuple(sorted(obstacles, key=lambda item: item.obstacle_id))
        self._events: list[SafetyEvent] = []
        self._active: set[tuple[str, str, str | None]] = set()
        self.latest = SafetyReport()

    @property
    def events(self) -> tuple[SafetyEvent, ...]:
        return tuple(self._events)

    def reset(self) -> None:
        self._events.clear()
        self._active.clear()
        self.latest = SafetyReport()

    def spawn_is_clear(self, vehicle: Vehicle) -> bool:
        box = OrientedBox.from_vehicle(vehicle)
        return self.surface.covers_box(box) and not any(
            boxes_overlap(box, obstacle.box) for obstacle in self.obstacles
        )

    def inspect(
        self, before: Mapping[str, Vehicle], after: Mapping[str, Vehicle], *, time: float
    ) -> SafetyReport:
        finite(time, "time")
        if time < 0:
            raise ValueError("time must be nonnegative")
        for key, vehicle in (*before.items(), *after.items()):
            if key != vehicle.vehicle_id:
                raise ValueError("Vehicle mapping keys must match IDs")
        boxes = {
            key: (
                OrientedBox.from_vehicle(before.get(key, vehicle)),
                OrientedBox.from_vehicle(vehicle),
            )
            for key, vehicle in sorted(after.items())
        }
        contacts: list[Contact] = []
        for first, second in combinations(boxes, 2):
            hit = swept_boxes_overlap(
                *boxes[first], *boxes[second], max_rotation=self.config.max_rotation_step
            )
            if hit is not None:
                contacts.append(
                    Contact("vehicle", first, second, hit.time_fraction, hit.conservative)
                )
        offroad: list[str] = []
        for key, (start, end) in boxes.items():
            for obstacle in self.obstacles:
                hit = swept_boxes_overlap(
                    start,
                    end,
                    obstacle.box,
                    obstacle.box,
                    max_rotation=self.config.max_rotation_step,
                )
                if hit is not None:
                    contacts.append(
                        Contact(
                            "obstacle",
                            key,
                            obstacle.obstacle_id,
                            hit.time_fraction,
                            hit.conservative,
                        )
                    )
            if not self.surface.covers_sweep(
                start, end, max_rotation=self.config.max_rotation_step
            ):
                offroad.append(key)
        current: set[tuple[str, str, str | None]] = set()
        for contact in contacts:
            signature: tuple[str, str, str | None] = (
                contact.kind,
                contact.first_id,
                contact.second_id,
            )
            current.add(signature)
            if signature not in self._active:
                self._events.append(
                    SafetyEvent(
                        time,
                        contact.kind,
                        contact.first_id,
                        contact.second_id,
                        contact.conservative,
                    )
                )
        for key in offroad:
            signature = ("offroad", key, None)
            current.add(signature)
            if signature not in self._active:
                self._events.append(SafetyEvent(time, "offroad", key, None, True))
        self._active = current
        self.latest = SafetyReport(tuple(contacts), tuple(offroad))
        return self.latest
