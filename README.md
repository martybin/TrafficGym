# TrafficGym

An open-source, modular, and research-oriented autonomous driving simulation
framework for single-agent and multi-agent reinforcement learning.

**Status:** Phases 0–2 are approved. Phase 3 adds seeded multi-vehicle traffic,
shortest routes, validated spawning, rule-based/random drivers, car following,
entry yielding, and trip tracking, and awaits approval. Collision detection,
sensor APIs, environments, and learning algorithms are not implemented.
See [ROADMAP.md](ROADMAP.md).

## Requirements

- Python 3.12 or newer (CI targets 3.12, 3.13, and 3.14).
- [uv](https://docs.astral.sh/uv/) for the reproducible development workflow.
- Core geometry has no third-party runtime dependencies. No GPU is required.
- Rendering uses the optional `render` extra (pygame-ce, imported as `pygame`).

## Quick start

```bash
uv sync --extra dev --extra render --locked
uv run --locked python -c "import trafficgym; print(trafficgym.__version__)"
uv run --locked trafficgym demo --scenario roundabout
```

Close the window or press Escape to quit. To render without a display:

```bash
uv run --locked trafficgym demo --headless --output artifacts/roundabout.png
uv run --locked trafficgym demo --headless --centerlines --road-length 45
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
```

## Drive a vehicle

```bash
uv run --locked trafficgym demo --vehicle manual --road-length 35
uv run --locked trafficgym demo --vehicle follow --target-speed 6 --road-length 35
uv run --locked trafficgym demo --headless --vehicle follow --steps 600 --output artifacts/vehicle.png
```

Manual controls: W/Up accelerates, S/Down brakes, A/Left and D/Right steer.
Opposing steering buttons cancel and braking takes priority over acceleration.
Space or P pauses/resumes, N advances one tick while paused, R resets, and Escape
exits. Releasing controls maintains speed and centers the steering; there is no
automatic drag or reverse gear.

The follow mode uses **deterministic Pure Pursuit steering and proportional cruise
control** on a fixed circulating lane sequence. No driving behavior has been
learned. Headless `--steps` selects an exact number of physics ticks (bounded by
the horizon); `--frames` only repeats drawing. Without `--vehicle` or `--traffic`, the Phase 1
static geometry demo is preserved. Use `--physics-frequency`, `--policy-frequency`,
and `--duration` to configure the clock. The default horizon is 120 simulated
seconds. This is a simulation limit, not a Gymnasium episode API.

## Traffic and routing

```bash
uv run --locked trafficgym demo --traffic --seed 42 --road-length 40
uv run --locked trafficgym demo --traffic --max-vehicles 12 --spawn-rate 0.4
uv run --locked trafficgym demo --traffic --headless --steps 3600 --output artifacts/traffic.png
uv run --locked trafficgym demo --traffic --random-driver-fraction 0.25 --seed 42
```

`--traffic` and `--vehicle` are mutually exclusive. Space/P pauses, N single-steps
while paused, R resets the population and RNGs, and Escape quits. Defaults are
four initial cars on distinct incoming arms, at most 16 active cars, and one
arrival request every four simulated seconds. Requested arrivals use a controlled
rate, not a Poisson process. Occupied spawn points and capacity limits reject
requests without queuing them. Core APIs accept TrafficConfig, DriverConfig,
VehicleConfig, and SimulationConfig dataclasses.

Every vehicle receives a distinct-arm destination and a Dijkstra route on the
directed graph. Steering is deterministic Pure Pursuit. Rule-based longitudinal
driving uses IDM and an entry gap-acceptance heuristic; random drivers ignore
following and yielding and are intentionally not safe baselines. No behavior is
learned. IDM uses privileged simulation state, not a sensor implementation.

Completed trips require the entire body to clear the assigned outgoing endpoint.
Records include origin, destination, driver kind, travel time, waiting time, and
traveled distance. Vehicles active at the horizon remain active and are not
counted as completed trips. See [traffic mathematics](docs/traffic.md) and
[actual Phase 3 checks](docs/phase-3-verification.md).

The checked-in `.python-version` selects Python 3.12. `uv sync` creates an isolated
`.venv` without modifying system packages. The lockfile records development
dependency versions. On Windows, the same uv commands work in PowerShell.

Alternatively, install with pip in an existing virtual environment:

```bash
python -m pip install -e ".[dev,render]"
python -m pytest
```

The pip alternative resolves versions within the declared ranges; use uv and the
lockfile to reproduce the recorded development environment.

For core-only use, `python -m pip install -e .` installs no third-party runtime
dependencies. Rendering tests are skipped when the optional dependency is absent.
Do not install both `pygame` and `pygame-ce` in one environment; both provide the
same import namespace. pygame-ce is used for its published Python 3.14 wheels.

## Geometry API

```python
from trafficgym.core.geometry import Vec2
from trafficgym.roads.roundabout import RoundaboutConfig, build_roundabout

scene = build_roundabout(RoundaboutConfig(center=Vec2(0, 0), road_length=80))
scene.network.validate()
lane = scene.network.lanes[scene.approaches["north"].incoming]
position = lane.position(longitudinal=10, lateral=0)
projection = lane.project(position)
```

The map has 24 directed lanes and 24 validated links: eight circulating arcs,
four incoming roads, four outgoing roads, and eight entry/exit arcs. All 12
distinct-arm origin-destination pairs have generated routes and driven integration
tests. The CLI exposes center, radii, lane width, road
length, viewport size, finite frame counts, and centerline overlays; run
`trafficgym demo --help` for options. `road_length` measures each straight access
segment, beyond the circular connector.

## Architecture and mathematical contracts

The package uses a `src` layout so tests exercise an installed package. Analytic
geometry and the directed lane graph are independent of Pygame, Gymnasium,
PettingZoo, and PyTorch. Rendering reads immutable lane geometry and never changes
the graph. Small scalar geometry uses the standard library; NumPy is deferred
until vectorized computation is needed.

World coordinates will use SI units: position in meters, time in seconds, speed
in meters per second, acceleration in meters per second squared, and angles in
radians. The x-axis points right, the y-axis points up, and positive headings
rotate counterclockwise from the positive x-axis. Screen coordinates belong to
the rendering layer.

Physics uses a fixed timestep `dt = 1 / physics_frequency`. The initial
policy-to-physics relationship requires an integer ratio:
`physics_steps_per_action = physics_frequency / policy_frequency`.
At 30 Hz physics and 5 Hz policy, the configured ratio is six physics steps per
future policy action. Policy scheduling is deferred to the environment phase;
current feedback control is evaluated every physics tick. Rendering uses an
independent wall-time accumulator and never supplies a variable integration dt.
See [mathematical foundations](docs/geometry.md) for lane equations, tangent
connections, projection conventions, and camera transformations.
See [vehicle dynamics](docs/vehicle-dynamics.md) for the rear-axle reference,
velocity-first Euler scheme, physical limits, and Pure Pursuit equations.

## Development and limitations

See [CONTRIBUTING.md](CONTRIBUTING.md) for checks and build instructions,
[AGENTS.md](AGENTS.md) for development rules, and
[CHANGELOG.md](CHANGELOG.md) for implemented changes.
Actual checks are recorded in the [Phase 1 report](docs/phase-1-verification.md)
and [Phase 2 report](docs/phase-2-verification.md), with traffic results in the
[Phase 3 report](docs/phase-3-verification.md).

The vehicle model has no tire slip, reverse gear, collision/off-road detection,
or actuator-rate limits. Manual driving may leave the road. Traffic drivers use
heuristic car following/yielding; their collision-free operation has not been
established. Spawn circles only prevent overlapping creation, not later crashes.
Lane connections are position- and heading-continuous, but curvature may jump.
The generic finite-path tracker does not manage destination stopping; traffic
extends the terminal tangent until removal at the destination. Left-hand traffic and multilane maps
are deferred. There are no trained policies, benchmark results, or published
distributions.

A GPU being visible to the driver does not establish PyTorch
CUDA compatibility. PyTorch installation and device selection are deferred until
a learning phase requires them. Existing CUDA installations must be preserved.

The project is intended for research and education. Simulation results alone
cannot establish real-world autonomous-driving safety.

Licensed under the [MIT License](LICENSE). The package name must be checked for
conflicts before any public release; publication requires explicit approval.
The optional, unmodified [pygame-ce dependency](https://pypi.org/project/pygame-ce/)
is licensed under LGPL-2.1-or-later; its license is separate from TrafficGym's.
