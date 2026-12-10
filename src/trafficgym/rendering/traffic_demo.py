"""Optional Pygame front end for the framework-independent traffic manager."""

from pathlib import Path

import pygame

from trafficgym.rendering.camera import Camera
from trafficgym.rendering.renderer import BOUNDARY, RoadRenderer
from trafficgym.rendering.vehicle import VehicleRenderer
from trafficgym.traffic.traffic_manager import TrafficManager


def run_traffic_demo(
    manager: TrafficManager,
    camera: Camera,
    *,
    headless: bool = False,
    steps: int = 0,
    frames: int | None = None,
    fps: int = 60,
    output: Path | None = None,
    show_centerlines: bool = False,
) -> int:
    """Animate snapshots or render deterministic headless physics to PNG."""
    if headless:
        for _ in range(min(steps, manager.clock.config.max_steps)):
            manager.step()
        surface = pygame.Surface((camera.width, camera.height))
        output = output or Path("artifacts/traffic.png")
        frames = frames or 1
    else:
        pygame.display.init()
        surface = pygame.display.set_mode((camera.width, camera.height))
        pygame.display.set_caption("TrafficGym - Traffic and routing")
    roads, vehicles = RoadRenderer(), VehicleRenderer()
    timer = pygame.time.Clock()
    count = 0
    running = True
    try:
        while running:
            if not headless:
                elapsed = timer.tick(fps) / 1000.0
                single_step = False
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_SPACE, pygame.K_p):
                            if manager.clock.paused:
                                manager.clock.resume()
                            else:
                                manager.clock.pause()
                        elif event.key == pygame.K_n and manager.clock.paused:
                            single_step = True
                        elif event.key == pygame.K_r:
                            manager.reset()
                            elapsed = 0.0
                if not running:
                    break
                if single_step:
                    manager.step(force=True)
                manager.advance(elapsed)
            roads.draw(
                surface,
                manager.scene,
                camera,
                show_centerlines=show_centerlines,
                title="TrafficGym | Phase 3: traffic and routing",
                caption="Traffic drivers | Space/P: pause | N: step | R: reset | Esc: quit",
            )
            for vehicle in manager.vehicles.values():
                vehicles.draw(surface, vehicle, camera)
            stats = manager.stats
            status = (
                "finished"
                if manager.clock.finished
                else "paused"
                if manager.clock.paused
                else "running"
            )
            text = (
                f"t={manager.clock.time:.2f} s | active={stats.active} | "
                f"completed={stats.completed} | "
                f"blocked spawns={stats.blocked_spawns} | {status}"
            )
            surface.blit(pygame.font.Font(None, 22).render(text, True, BOUNDARY), (20, 42))
            count += 1
            if not headless:
                pygame.display.flip()
            if frames is not None and count >= frames:
                running = False
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(surface, str(output))
            print(f"Saved {output} ({camera.width}x{camera.height})")
        print(
            f"Physics steps: {manager.clock.steps}; time: {manager.clock.time:.6f} s; "
            f"stats: {manager.stats}"
        )
    finally:
        pygame.quit()
    return 0
