"""Pygame road visualization; analytic geometry is never derived from pixels."""

import math

import pygame

from trafficgym.core.geometry import Vec2, positive, unit_vector
from trafficgym.rendering.camera import Camera
from trafficgym.roads.lane import Lane
from trafficgym.roads.roundabout import Roundabout

GRASS = (43, 76, 57)
ISLAND = (56, 95, 66)
ASPHALT = (57, 63, 70)
BOUNDARY = (222, 225, 220)
DIVIDER = (230, 190, 86)
DEBUG = (97, 209, 218)


class RoadRenderer:
    """Draw static lane surfaces, road edges, direction arrows, and yield lines."""

    def __init__(self, *, sample_spacing: float = 0.4) -> None:
        positive(sample_spacing, "sample_spacing")
        self.sample_spacing = sample_spacing

    def _polygon(self, lane: Lane, camera: Camera) -> list[tuple[float, float]]:
        count = max(1, math.ceil(lane.length / self.sample_spacing))
        stations = [lane.length * index / count for index in range(count + 1)]
        return [
            camera.world_to_screen(lane.position(s, lateral))
            for lateral, samples in (
                (lane.width / 2, stations),
                (-lane.width / 2, list(reversed(stations))),
            )
            for s in samples
        ]

    def _dashes(
        self,
        surface: pygame.Surface,
        lane: Lane,
        camera: Camera,
        *,
        lateral: float,
        color: tuple[int, int, int],
        dash_length: float = 2.0,
    ) -> None:
        station = 0.0
        while station < lane.length:
            end = min(lane.length, station + dash_length)
            count = max(1, math.ceil((end - station) / self.sample_spacing))
            points = [
                camera.world_to_screen(
                    lane.position(station + (end - station) * i / count, lateral)
                )
                for i in range(count + 1)
            ]
            pygame.draw.lines(surface, color, False, points, 1)
            station += 2 * dash_length

    def _arrow(self, surface: pygame.Surface, lane: Lane, camera: Camera) -> None:
        station = lane.length / 2
        tangent = unit_vector(lane.heading(station))
        left = Vec2(-tangent.y, tangent.x)
        tip = lane.position(station) + tangent * 1.5
        tail = tip - tangent * 3.0
        pygame.draw.line(
            surface, BOUNDARY, camera.world_to_screen(tail), camera.world_to_screen(tip), 2
        )
        pygame.draw.lines(
            surface,
            BOUNDARY,
            False,
            [
                camera.world_to_screen(tip - tangent * 1.0 + left * 0.7),
                camera.world_to_screen(tip),
                camera.world_to_screen(tip - tangent * 1.0 - left * 0.7),
            ],
            2,
        )

    def draw(
        self,
        surface: pygame.Surface,
        scene: Roundabout,
        camera: Camera,
        *,
        show_centerlines: bool = False,
        title: str = "TrafficGym | Phase 1: road geometry",
        caption: str = "Right-hand traffic | counterclockwise | no vehicles",
    ) -> None:
        """Replace surface pixels without changing scene, graph, or camera."""
        if surface.get_size() != (camera.width, camera.height):
            raise ValueError("Surface dimensions must match camera dimensions")
        surface.fill(GRASS)
        polygons = [self._polygon(lane, camera) for lane in scene.network.lanes.values()]
        # Draw all outlines first, then all pavement. Overlaps erase internal
        # seams at merges instead of drawing false barriers across connected lanes.
        for polygon in polygons:
            pygame.draw.polygon(surface, BOUNDARY, polygon)
            pygame.draw.lines(surface, BOUNDARY, True, polygon, 4)
        for polygon in polygons:
            pygame.draw.polygon(surface, ASPHALT, polygon)

        island_radius = max(1, round(scene.config.inner_radius * camera.pixels_per_meter) - 2)
        pygame.draw.circle(
            surface, ISLAND, camera.world_to_screen(scene.config.center), island_radius
        )
        for approach in scene.approaches.values():
            incoming = scene.network.lanes[approach.incoming]
            self._dashes(
                surface,
                incoming,
                camera,
                lateral=incoming.width / 2,
                color=DIVIDER,
                dash_length=3.0,
            )
            for lane_id in (approach.incoming, approach.outgoing):
                self._arrow(surface, scene.network.lanes[lane_id], camera)
            entry = scene.network.lanes[approach.entry]
            station = max(0.0, entry.length - entry.width)
            for index in range(3):
                lateral = -entry.width / 2 + index * entry.width / 3
                pygame.draw.line(
                    surface,
                    BOUNDARY,
                    camera.world_to_screen(entry.position(station, lateral)),
                    camera.world_to_screen(entry.position(station, lateral + entry.width / 5)),
                    2,
                )
        for lane_id, lane in scene.network.lanes.items():
            if lane_id.startswith("ring.") and lane_id.endswith(".circulate"):
                self._arrow(surface, lane, camera)
            if show_centerlines:
                self._dashes(surface, lane, camera, lateral=0.0, color=DEBUG, dash_length=1.0)

        # Only the font subsystem is needed, including on an offscreen Surface.
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, 24)
        surface.blit(font.render(title, True, BOUNDARY), (20, 16))
        surface.blit(font.render(caption, True, BOUNDARY), (20, camera.height - 30))
