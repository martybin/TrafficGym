"""Optional Gymnasium rendering; offscreen mode never initializes a display."""

import numpy as np
import pygame
from numpy.typing import NDArray

from trafficgym.core.geometry import unit_vector
from trafficgym.rendering.camera import Camera
from trafficgym.rendering.renderer import BOUNDARY, RoadRenderer
from trafficgym.rendering.vehicle import VehicleRenderer
from trafficgym.roads.roundabout import Roundabout
from trafficgym.traffic.traffic_manager import TrafficManager
from trafficgym.vehicles.sensors import LidarScan
from trafficgym.vehicles.vehicle import Vehicle


class EnvironmentRenderer:
    def __init__(self, scene: Roundabout, width: int, height: int, fps: int) -> None:
        self.camera = Camera.fit(*scene.bounds, width=width, height=height)
        self.surface = pygame.Surface((width, height))
        self.roads = RoadRenderer()
        self.vehicles = VehicleRenderer()
        self.fps = fps
        self._clock = pygame.time.Clock()
        self._window: pygame.Surface | None = None
        self._window_closed = False

    def render(
        self,
        manager: TrafficManager,
        ego: Vehicle,
        scan: LidarScan | None,
        mode: str,
        episode_reward: float,
    ) -> NDArray[np.uint8] | None:
        self.roads.draw(
            self.surface,
            manager.scene,
            self.camera,
            title="TrafficGym | Phase 5: single-agent environment",
            caption="Orange: controlled car | blue: background | steering is deterministic",
        )
        for key, vehicle in manager.vehicles.items():
            if key != ego.vehicle_id:
                self.vehicles.draw(self.surface, vehicle, self.camera)
        self.vehicles.draw(self.surface, ego, self.camera, color=(235, 155, 65))
        if scan is not None:
            origin = self.camera.world_to_screen(ego.state.position)
            for angle, distance, hit in zip(
                scan.angles, scan.true_ranges, scan.hit_mask, strict=True
            ):
                point = ego.state.position + unit_vector(ego.state.heading + float(angle)) * float(
                    distance
                )
                pygame.draw.line(
                    self.surface,
                    (115, 205, 150) if hit else (100, 125, 120),
                    origin,
                    self.camera.world_to_screen(point),
                    1,
                )
        text = (
            f"t={manager.clock.time:.2f} s | v={ego.state.velocity:.2f} m/s | "
            f"return={episode_reward:.3f}"
        )
        self.surface.blit(pygame.font.Font(None, 22).render(text, True, BOUNDARY), (20, 42))
        if mode == "rgb_array":
            return np.asarray(
                pygame.surfarray.array3d(self.surface).transpose(1, 0, 2), dtype=np.uint8
            ).copy()
        if self._window_closed:
            return None
        if self._window is None:
            pygame.display.init()
            self._window = pygame.display.set_mode(self.surface.get_size())
            pygame.display.set_caption("TrafficGym - Single-agent environment")
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.close()
                self._window_closed = True
                return None
        self._window.blit(self.surface, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.fps)
        return None

    def close(self) -> None:
        if self._window is not None:
            pygame.display.quit()
            self._window = None
