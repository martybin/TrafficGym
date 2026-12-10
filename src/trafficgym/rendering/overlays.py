"""Read-only visualization of actual perception results and safety reports."""

from collections.abc import Mapping

import pygame

from trafficgym.core.geometry import unit_vector
from trafficgym.core.safety import SafetyMonitor
from trafficgym.rendering.camera import Camera
from trafficgym.vehicles.sensors import LidarSensor, nearby_observation
from trafficgym.vehicles.vehicle import Vehicle


class PerceptionOverlay:
    """Highlight the lexically first active vehicle; scans never drive the simulation."""

    def __init__(self, monitor: SafetyMonitor, lidar: LidarSensor | None = None) -> None:
        self.monitor = monitor
        self.lidar = lidar

    def reset(self) -> None:
        if self.lidar is not None:
            self.lidar.reset()

    def draw(
        self, surface: pygame.Surface, camera: Camera, vehicles: Mapping[str, Vehicle]
    ) -> None:
        if surface.get_size() != (camera.width, camera.height):
            raise ValueError("Surface dimensions must match camera dimensions")
        for obstacle in self.monitor.obstacles:
            pygame.draw.polygon(
                surface, (180, 100, 65), [camera.world_to_screen(p) for p in obstacle.box.corners]
            )
        affected = self.monitor.latest.affected_ids
        for key, vehicle in vehicles.items():
            if key in affected:
                color = (245, 90, 160) if key in self.monitor.latest.offroad else (255, 125, 75)
                pygame.draw.lines(
                    surface,
                    color,
                    True,
                    [camera.world_to_screen(p) for p in vehicle.body_corners()],
                    3,
                )
        text = (
            f"Safety entries={len(self.monitor.events)} | "
            f"offroad now={len(self.monitor.latest.offroad)}"
        )
        if vehicles and self.lidar is not None:
            ego = vehicles[min(vehicles)]
            nearby = nearby_observation(ego, vehicles.values())
            for neighbor_id, present in zip(nearby.vehicle_ids, nearby.mask, strict=True):
                if present and neighbor_id is not None:
                    pygame.draw.lines(
                        surface,
                        (80, 205, 225),
                        True,
                        [camera.world_to_screen(p) for p in vehicles[neighbor_id].body_corners()],
                        1,
                    )
            scan = self.lidar.scan(
                ego, vehicles.values(), self.monitor.surface, obstacles=self.monitor.obstacles
            )
            origin = camera.world_to_screen(ego.state.position)
            for angle, distance, measured, hit in zip(
                scan.angles, scan.true_ranges, scan.ranges, scan.hit_mask, strict=True
            ):
                point = ego.state.position + unit_vector(ego.state.heading + float(angle)) * float(
                    distance
                )
                endpoint = camera.world_to_screen(point)
                color = (115, 205, 150) if hit else (100, 125, 120)
                pygame.draw.line(surface, color, origin, endpoint, 1)
                if hit:
                    pygame.draw.circle(surface, (235, 210, 110), endpoint, 2)
                if self.lidar.config.noise_std:
                    measured_point = ego.state.position + unit_vector(
                        ego.state.heading + float(angle)
                    ) * float(measured)
                    pygame.draw.circle(
                        surface, (245, 145, 80), camera.world_to_screen(measured_point), 2
                    )
            text += (
                f" | {ego.vehicle_id}: LiDAR {self.lidar.config.rays}, "
                f"neighbors {int(nearby.mask.sum())}"
            )
        if not pygame.font.get_init():
            pygame.font.init()
        surface.blit(pygame.font.Font(None, 20).render(text, True, (235, 235, 220)), (20, 64))

    def summary(self) -> str:
        events = self.monitor.events
        return (
            f"Safety entries: {len(events)}; vehicle: {sum(e.kind == 'vehicle' for e in events)}; "
            f"obstacle: {sum(e.kind == 'obstacle' for e in events)}; "
            f"offroad: {sum(e.kind == 'offroad' for e in events)}"
        )
