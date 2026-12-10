"""Pygame body/wheel drawing using the same rear-axle reference as dynamics."""

import pygame

from trafficgym.core.geometry import Vec2, unit_vector
from trafficgym.rendering.camera import Camera
from trafficgym.vehicles.vehicle import Vehicle

BODY_COLOR = (66, 161, 225)


class VehicleRenderer:
    """Read immutable snapshots; wheel graphics do not model tire forces."""

    def draw(
        self,
        surface: pygame.Surface,
        vehicle: Vehicle,
        camera: Camera,
        *,
        color: tuple[int, int, int] = BODY_COLOR,
    ) -> None:
        if surface.get_size() != (camera.width, camera.height):
            raise ValueError("Surface dimensions must match camera dimensions")
        corners = [camera.world_to_screen(point) for point in vehicle.body_corners()]
        pygame.draw.polygon(surface, color, corners)
        pygame.draw.lines(surface, (215, 235, 246), True, corners, 1)
        tangent = unit_vector(vehicle.state.heading)
        left = Vec2(-tangent.y, tangent.x)
        for longitudinal in (0.0, vehicle.config.wheelbase):
            angle = vehicle.state.heading + (vehicle.state.steering_angle if longitudinal else 0.0)
            forward = unit_vector(angle)
            normal = Vec2(-forward.y, forward.x)
            for lateral in (-vehicle.config.width / 2, vehicle.config.width / 2):
                center = vehicle.state.position + tangent * longitudinal + left * lateral
                wheel = [
                    camera.world_to_screen(center + forward * x + normal * y)
                    for x, y in ((0.35, 0.13), (0.35, -0.13), (-0.35, -0.13), (-0.35, 0.13))
                ]
                pygame.draw.polygon(surface, (20, 25, 30), wheel)
        glass = [
            camera.world_to_screen(vehicle.state.position + tangent * x + left * y)
            for x, y in (
                (vehicle.config.wheelbase - 0.3, vehicle.config.width * 0.35),
                (vehicle.config.wheelbase + 0.2, vehicle.config.width * 0.35),
                (vehicle.config.wheelbase + 0.2, -vehicle.config.width * 0.35),
                (vehicle.config.wheelbase - 0.3, -vehicle.config.width * 0.35),
            )
        ]
        pygame.draw.polygon(surface, (26, 57, 78), glass)
        pygame.draw.circle(
            surface, (255, 205, 85), camera.world_to_screen(vehicle.state.position), 2
        )
