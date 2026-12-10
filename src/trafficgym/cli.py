"""Phase-scoped command line interface; graphics imports remain optional."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from trafficgym.core.clock import SimulationConfig
from trafficgym.core.geometry import Vec2
from trafficgym.rendering.camera import Camera
from trafficgym.roads.roundabout import RoundaboutConfig, build_roundabout
from trafficgym.scenarios.roundabout import create_vehicle_demo
from trafficgym.traffic.traffic_manager import TrafficConfig, TrafficManager
from trafficgym.vehicles.controller import manual_control
from trafficgym.vehicles.state import VehicleControl
from trafficgym.vehicles.vehicle import Vehicle


def _positive_integer(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative_integer(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    """Render a roundabout interactively or to an offscreen PNG."""
    parser = argparse.ArgumentParser(prog="trafficgym")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Render geometry or drive one vehicle")
    defaults = RoundaboutConfig()
    demo.add_argument("--scenario", choices=["roundabout"], default="roundabout")
    demo.add_argument("--headless", action="store_true", help="Render without a display or window")
    demo.add_argument("--output", type=Path, help="Save the final frame as PNG")
    demo.add_argument("--frames", type=_positive_integer, help="Stop after this many frames")
    demo.add_argument("--width", type=_positive_integer, default=1000)
    demo.add_argument("--height", type=_positive_integer, default=900)
    demo.add_argument("--fps", type=_positive_integer, default=60)
    demo.add_argument(
        "--center",
        type=float,
        nargs=2,
        default=(defaults.center.x, defaults.center.y),
        metavar=("X", "Y"),
    )
    demo.add_argument("--inner-radius", type=float, default=defaults.inner_radius)
    demo.add_argument("--lane-width", type=float, default=defaults.lane_width)
    demo.add_argument("--connection-radius", type=float, default=defaults.connection_radius)
    demo.add_argument("--road-length", type=float, default=defaults.road_length)
    demo.add_argument(
        "--centerlines", action="store_true", help="Overlay analytic lane centerlines"
    )
    demo.add_argument("--vehicle", choices=["manual", "follow"], help="Enable one driving vehicle")
    demo.add_argument(
        "--target-speed", type=float, default=6.0, help="Follow-mode cruise speed in m/s"
    )
    demo.add_argument(
        "--steps", type=_nonnegative_integer, default=0, help="Headless physics ticks"
    )
    demo.add_argument("--physics-frequency", type=_positive_integer, default=30)
    demo.add_argument("--policy-frequency", type=_positive_integer, default=5)
    demo.add_argument("--duration", type=float, default=120.0, help="Simulation horizon in seconds")
    demo.add_argument(
        "--traffic", action="store_true", help="Enable multiple routed background vehicles"
    )
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--max-vehicles", type=_positive_integer, default=16)
    demo.add_argument(
        "--spawn-rate", type=float, default=0.25, help="Requested arrivals per simulated second"
    )
    demo.add_argument("--random-driver-fraction", type=float, default=0.0)
    demo.add_argument(
        "--safety", action="store_true", help="Enable swept collision/off-road diagnostics"
    )
    demo.add_argument(
        "--sensors", action="store_true", help="Enable diagnostics and real LiDAR/neighbor overlays"
    )
    demo.add_argument("--collision-response", choices=["report", "pause"], default="report")
    demo.add_argument("--lidar-rays", type=_positive_integer, default=32)
    demo.add_argument("--lidar-range", type=float, default=50.0)
    demo.add_argument("--lidar-fov", type=float, default=360.0, help="Field of view in degrees")
    demo.add_argument(
        "--lidar-noise", type=float, default=0.0, help="Range noise standard deviation in meters"
    )
    args = parser.parse_args(argv)
    try:
        scene = build_roundabout(
            RoundaboutConfig(
                center=Vec2(*args.center),
                inner_radius=args.inner_radius,
                lane_width=args.lane_width,
                connection_radius=args.connection_radius,
                road_length=args.road_length,
            )
        )
        camera = Camera.fit(*scene.bounds, width=args.width, height=args.height)
        simulation_config = SimulationConfig(
            args.physics_frequency, args.policy_frequency, args.duration
        )
    except ValueError as error:
        parser.error(str(error))
    if args.output is not None and args.output.suffix.lower() != ".png":
        parser.error("--output must use a .png extension")
    if args.steps and (not args.headless or (args.vehicle is None and not args.traffic)):
        parser.error("--steps requires --headless and either --vehicle or --traffic")
    if args.traffic and args.vehicle is not None:
        parser.error("--traffic and --vehicle are mutually exclusive")
    monitor = None
    lidar_config = None
    if args.safety or args.sensors or args.collision_response != "report":
        if not args.traffic and args.vehicle is None:
            parser.error("--safety/--sensors requires --vehicle or --traffic")
        import math

        from trafficgym.core.safety import SafetyConfig, SafetyMonitor
        from trafficgym.roads.surface import RoadSurface, SurfaceConfig
        from trafficgym.vehicles.sensors import LidarConfig

        try:
            if args.sensors:
                lidar_config = LidarConfig(
                    rays=args.lidar_rays,
                    max_range=args.lidar_range,
                    field_of_view=math.radians(args.lidar_fov),
                    noise_std=args.lidar_noise,
                    seed=args.seed,
                )
            extension = (
                max(100.0, 2 * lidar_config.max_range) if lidar_config is not None else 100.0
            )
            monitor = SafetyMonitor(
                RoadSurface(scene, SurfaceConfig(portal_extension=extension)),
                SafetyConfig(response=args.collision_response),
            )
        except ValueError as error:
            parser.error(str(error))
    if args.traffic:
        try:
            traffic = TrafficManager(
                scene,
                TrafficConfig(
                    seed=args.seed,
                    max_vehicles=args.max_vehicles,
                    initial_vehicles=min(4, args.max_vehicles),
                    spawn_rate=args.spawn_rate,
                    random_driver_fraction=args.random_driver_fraction,
                ),
                simulation_config,
                monitor=monitor,
            )
        except ValueError as error:
            parser.error(str(error))
        try:
            from trafficgym.rendering.traffic_demo import run_traffic_demo

            overlay = None
            if monitor is not None:
                from trafficgym.rendering.overlays import PerceptionOverlay
                from trafficgym.vehicles.sensors import LidarSensor

                overlay = PerceptionOverlay(
                    monitor, LidarSensor(lidar_config) if lidar_config is not None else None
                )
        except ModuleNotFoundError as error:
            if error.name != "pygame":
                raise
            parser.error("Rendering requires: uv sync --extra dev --extra render --locked")
        return run_traffic_demo(
            traffic,
            camera,
            headless=args.headless,
            steps=args.steps,
            frames=args.frames,
            fps=args.fps,
            output=args.output,
            show_centerlines=args.centerlines,
            overlay=overlay,
        )
    simulation, follower = create_vehicle_demo(scene, simulation_config=simulation_config)
    simulation.monitor = monitor
    if args.vehicle == "follow" and not 0 <= args.target_speed <= min(
        simulation.vehicle.config.max_speed, scene.config.speed_limit
    ):
        parser.error("--target-speed must be finite and within [0, road/vehicle speed limit]")

    try:
        import pygame

        from trafficgym.rendering.renderer import RoadRenderer
        from trafficgym.rendering.vehicle import VehicleRenderer

        overlay = None
        if monitor is not None:
            from trafficgym.rendering.overlays import PerceptionOverlay
            from trafficgym.vehicles.sensors import LidarSensor

            overlay = PerceptionOverlay(
                monitor, LidarSensor(lidar_config) if lidar_config is not None else None
            )
    except ModuleNotFoundError as error:
        if error.name != "pygame":
            raise
        parser.error("Rendering requires: uv sync --extra dev --extra render --locked")

    renderer = RoadRenderer()
    vehicle_renderer = VehicleRenderer()
    held_control = VehicleControl()

    def control_for(vehicle: Vehicle) -> VehicleControl:
        if args.vehicle == "follow":
            return follower.control(vehicle.state, vehicle.config, target_speed=args.target_speed)
        return held_control

    if args.headless and args.vehicle is not None:
        for _ in range(min(args.steps, simulation_config.max_steps)):
            simulation.step(control_for(simulation.vehicle))
            if simulation.clock.paused:
                break
    output = args.output
    frame_limit = args.frames
    if args.headless:
        surface = pygame.Surface((camera.width, camera.height))
        output = output or Path("artifacts/roundabout.png")
        frame_limit = frame_limit or 1
    else:
        pygame.display.init()
        surface = pygame.display.set_mode((camera.width, camera.height))
        pygame.display.set_caption("TrafficGym - Roundabout geometry")
    clock = pygame.time.Clock()
    frames = 0
    running = True
    try:
        while running:
            elapsed = 0.0
            single_step = False
            if not args.headless:
                elapsed = clock.tick(args.fps) / 1000.0
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    elif event.type == pygame.KEYDOWN and args.vehicle is not None:
                        if event.key in (pygame.K_SPACE, pygame.K_p):
                            if simulation.clock.paused:
                                simulation.clock.resume()
                            else:
                                simulation.clock.pause()
                        elif event.key == pygame.K_n and simulation.clock.paused:
                            single_step = True
                        elif event.key == pygame.K_r:
                            simulation.reset()
                            if overlay is not None:
                                overlay.reset()
                            elapsed = 0.0
                if not running:
                    break
                if args.vehicle is not None:
                    keys = pygame.key.get_pressed()
                    held_control = manual_control(
                        simulation.vehicle.config,
                        accelerate=bool(keys[pygame.K_UP] or keys[pygame.K_w]),
                        brake=bool(keys[pygame.K_DOWN] or keys[pygame.K_s]),
                        left=bool(keys[pygame.K_LEFT] or keys[pygame.K_a]),
                        right=bool(keys[pygame.K_RIGHT] or keys[pygame.K_d]),
                    )
                    if single_step:
                        simulation.step(control_for(simulation.vehicle), force=True)
                    simulation.advance(elapsed, control_for)
            if args.vehicle is None:
                renderer.draw(surface, scene, camera, show_centerlines=args.centerlines)
            else:
                renderer.draw(
                    surface,
                    scene,
                    camera,
                    show_centerlines=args.centerlines,
                    title=f"TrafficGym | Phase 4: {args.vehicle} and perception"
                    if overlay is not None
                    else f"TrafficGym | Phase 2: {args.vehicle} control",
                    caption="WASD/arrows: drive | Space/P: pause | N: step | R: reset | Esc: quit",
                )
                vehicle_renderer.draw(surface, simulation.vehicle, camera)
                if overlay is not None:
                    overlay.draw(
                        surface, camera, {simulation.vehicle.vehicle_id: simulation.vehicle}
                    )
                state = simulation.vehicle.state
                status = (
                    "finished"
                    if simulation.clock.finished
                    else "paused"
                    if simulation.clock.paused
                    else "running"
                )
                text = f"t={simulation.clock.time:.2f} s | v={state.velocity:.2f} m/s | {status}"
                surface.blit(
                    pygame.font.Font(None, 22).render(text, True, (222, 225, 220)), (20, 42)
                )
            frames += 1
            if not args.headless:
                pygame.display.flip()
            if frame_limit is not None and frames >= frame_limit:
                running = False
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(surface, str(output))
            print(
                f"Saved {output} ({camera.width}x{camera.height}); {len(scene.network.lanes)} lanes"
            )
        if args.vehicle is not None:
            state = simulation.vehicle.state
            print(
                f"Physics steps: {simulation.clock.steps}; time: {simulation.clock.time:.6f} s; "
                f"position: ({state.x:.6f}, {state.y:.6f}); speed: {state.velocity:.6f} m/s"
            )
        if overlay is not None:
            print(overlay.summary())
    finally:
        pygame.quit()
    return 0
