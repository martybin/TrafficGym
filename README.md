# TrafficGym

An open-source, modular, and research-oriented autonomous driving simulation
framework for single-agent and multi-agent reinforcement learning.

**Status:** Phases 0–7 are approved. Phase 8 adds custom PPO and a matched optional
Stable-Baselines3 comparison and awaits approval. Actual smoke-training outcomes
and limitations are recorded for both DQN and PPO; multi-agent work starts in Phase 9.
See [ROADMAP.md](ROADMAP.md).

## Requirements

- Python 3.12 or newer (CI targets 3.12, 3.13, and 3.14).
- [uv](https://docs.astral.sh/uv/) for the reproducible development workflow.
- Numerical road-union/perception code uses NumPy and Shapely. No GPU is required.
- Rendering uses the optional `render` extra (pygame-ce, imported as `pygame`).
- The single-agent adapter uses the optional `env` extra (Gymnasium).
- Baseline PNG charts use the optional `eval` extra (Gymnasium and Matplotlib).
- DQN uses the optional `train` extra (Gymnasium, PyTorch, and TensorBoard).
- Custom PPO uses train; the optional `compare` extra adds Stable-Baselines3.

## Quick start

```bash
uv sync --extra dev --extra render --extra env --extra eval --locked
uv run --locked python -c "import trafficgym; print(trafficgym.__version__)"
uv run --locked trafficgym demo --scenario roundabout
```

Close the window or press Escape to quit. To render without a display:

```bash
uv run --locked trafficgym demo --headless --output artifacts/roundabout.png
uv run --locked trafficgym demo --headless --centerlines --road-length 45
uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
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
seconds. The Gymnasium adapter below uses the same fixed-step clock.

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

## Collision detection and perception

```bash
uv sync --extra dev --extra render --extra env --extra eval --locked
uv run --locked trafficgym demo --traffic --sensors --road-length 40
uv run --locked trafficgym demo --vehicle manual --sensors
uv run --locked trafficgym demo --traffic --safety --collision-response pause
uv run --locked trafficgym demo --traffic --sensors --headless --steps 600 --output artifacts/sensors.png
```

Monitoring is opt-in with `--safety`, `--sensors`, or the pause response. Previous
defaults and driver behavior are preserved. SAT detects touching/overlapping
bodies; continuous translation checks avoid between-tick tunneling. Rotational
enclosures are conservative and may report potential contacts. Whole-body road
coverage uses a lane union with 2 mm circular tessellation error and 5 mm coverage
tolerance. Finite access portals prevent false end-of-road curbs during trips.

`--sensors` selects the first active vehicle by ID. Green rays/yellow dots show
actual geometric intersections; orange dots show noisy measurements when noise
is enabled. Magenta/orange body outlines indicate current road/contact warnings.
Options include `--lidar-rays 32`, `--lidar-range 50`, `--lidar-fov 360`, and
`--lidar-noise 0.1` (meters). Missing neighbors and no-hit rays have explicit masks.

`report` records diagnostics without changing motion; `pause` freezes the clock
after a reported tick. Neither resolves collision impulses. The rule-based driver
is not collision-free: the documented 20 s example detects a contact. See
[the mathematical contracts](docs/perception.md) and [Phase 4 results](docs/phase-4-verification.md).

The checked-in `.python-version` selects Python 3.12. `uv sync` creates an isolated
`.venv` without modifying system packages. The lockfile records development
dependency versions. On Windows, the same uv commands work in PowerShell.

Alternatively, install with pip in an existing virtual environment:

```bash
python -m pip install -e ".[dev,render,env,eval,train,compare]"
python -m pytest
```

The pip alternative resolves versions within the declared ranges; use uv and the
lockfile to reproduce the recorded development environment.

For core-only use, `python -m pip install -e .` installs the numerical dependencies
without Pygame or Gymnasium. Adapter tests are skipped when their extras are absent.
Do not install both `pygame` and `pygame-ce` in one environment; both provide the
same import namespace. pygame-ce is used for its published Python 3.14 wheels.

## Gymnasium environment

```bash
uv sync --extra dev --extra render --extra env --locked
uv run --locked python scripts/env_demo.py --background 0 --spawn-rate 0 --output artifacts/environment.png
```

```python
import gymnasium as gym

env = gym.make("trafficgym.environments:TrafficGym/Roundabout-v0")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(1)
env.close()
```

Actions: 0 maintain, 1 accelerate, 2 brake, 3 strong brake. The agent controls
acceleration; Pure Pursuit still supplies steering. Default 30/5 Hz physics/policy
frequencies hold acceleration for six fixed ticks. Other vehicles read the same
pre-update snapshot. This fixed script does not use a trained model.

Observations contain float32 ego (28), neighbors (8,6), and LiDAR (32) arrays plus
boolean neighbor/ray masks. `terminated` denotes ego success/collision/off-road;
`truncated` denotes the external simulation horizon. The returned end observation
is the actual final snapshot, suitable for timeout bootstrapping. Reset is required
after either flag. Reward components and outcome details are exposed in info.

Use `render_mode="rgb_array"` for offscreen uint8 RGB frames, `"human"` for a
window, or None for headless use without Pygame. Rendering uses cached scans and
does not consume the observation-noise RNG. The example script is a fixed
accelerate/maintain API smoke demo, not a trained policy or scientific baseline.
See [environment contracts](docs/environment.md) and [Phase 5 results](docs/phase-5-verification.md).

## Viewing policies and evaluating baselines

For a graphical view of the existing scripted environment demonstration:

```bash
uv run --locked python scripts/env_demo.py --render
```

To watch the discrete IDM/yield comparator or a random policy:

```bash
uv run --locked python scripts/baseline_demo.py --policy rule-based
uv run --locked python scripts/baseline_demo.py --policy random
```

Add `--headless` to print the result without a window. These are fixed policies.
The saved DQN/PPO viewers and training commands are described below.

Run the measured baseline suite without opening a window:

```bash
uv sync --extra dev --extra render --extra env --extra eval --locked
uv run --locked python scripts/evaluate_baselines.py --output artifacts/baselines
```

Defaults compare both policies over 12 matched scenarios (24 episodes), all
distinct-arm routes, seeds 10000–10011, 40 m access roads, 60 s episode horizons,
and the existing background traffic. Seeds 0–9 are reserved for later training;
overlap and duplicate evaluation seeds are rejected. The output directory contains
results.json, episodes.csv, summary.md, and comparison.png. `--no-plot` supports
data-only export with the env extra and no Matplotlib. The rule comparator uses
privileged simulator state and quantizes acceleration at policy frequency;
it is not equivalent to the unquantized per-tick background driver.

All failure outcomes enter rate denominators. Successful travel times condition
on success. Contact counts include conservative sweep candidates, with exact
endpoint overlap counts reported separately. See [evaluation contracts](docs/evaluation.md)
and [actual Phase 6 results](docs/phase-6-verification.md).

## Train, evaluate, and view DQN

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --locked
uv run --locked python scripts/train_dqn.py --steps 20000 --output runs/dqn
uv run --locked python scripts/evaluate_dqn.py --checkpoint runs/dqn/last.pt --output artifacts/dqn-evaluation
uv run --locked python scripts/dqn_demo.py --checkpoint runs/dqn/last.pt
uv run --locked tensorboard --logdir runs/dqn/tensorboard
```

Training is headless. The viewer controls the orange vehicle with greedy local
observations and learned weights; steering remains Pure Pursuit. CPU is the
default. `--device cuda` requests a working CUDA build, and `--device auto` probes
availability. The core and fixed-policy demos do not require PyTorch. The locked
Linux training installation may download substantial optional CUDA runtime wheels;
no driver or system toolkit is changed. Preserve custom compatible PyTorch setups
with pip or `uv run --no-sync` as described in the DQN guide.

Choose a fresh output directory for each run. To continue a saved learner:

```bash
uv run --locked python scripts/train_dqn.py --resume runs/dqn/last.pt --steps 5000 --output runs/dqn-resumed
```

Resume restores networks, optimizer, replay, RNGs, and counters while starting a
fresh seeded episode; it does not restore a mid-episode simulator. Training seeds
remain separate from evaluation. Evaluations freeze the model and rerun matched
baselines under the checkpoint's environment configuration. A smoke run verifies
learning mechanics and produces a usable model file; it does not guarantee safe
or superior driving. See [DQN equations and usage](docs/dqn.md) and
[actual Phase 7 results](docs/phase-7-verification.md).

## Train, compare, and view PPO

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked
uv run --locked python scripts/train_ppo.py --steps 5120 --output runs/ppo
uv run --locked python scripts/train_ppo.py --implementation sb3 --steps 5120 --output runs/sb3-ppo
uv run --locked python scripts/evaluate_ppo.py --checkpoint runs/ppo/last.pt --sb3 runs/sb3-ppo/model.zip --output artifacts/ppo-comparison
uv run --locked python scripts/ppo_demo.py --checkpoint runs/ppo/last.pt
uv run --locked tensorboard --logdir runs/ppo/tensorboard
```

Both fixed-budget learners use the same local encoder, environment, training seed
schedule, network widths, and declared hyperparameters. They have independent
initialization/sampling implementations. SB3 requires a budget divisible by the
rollout length and a horizon aligned with policy steps for discount parity;
custom PPO also supports partial rollouts and time-limit intervals. No simulator
or reward changes are used to improve results. Use a new output directory.

Custom checkpoint resume restores learner/RNG state and begins a fresh episode:

```bash
uv run --locked python scripts/train_ppo.py --resume runs/ppo/last.pt --steps 5120 --output runs/ppo-resumed
```

Use `--headless` for the viewer's JSON result. Omit `--sb3` for custom-only
comparison against fixed baselines; custom PPO does not import SB3. Evaluation
uses deterministic actions, separate scenario seeds, and all-outcome denominators.
The smoke budget verifies implementation, not reliable driving. See
[PPO contracts](docs/ppo.md) and [actual Phase 8 results](docs/phase-8-verification.md).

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
policy action. The Gymnasium adapter holds acceleration for that interval;
steering and background feedback are evaluated every physics tick. Rendering uses an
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

The vehicle model has no tire slip, reverse gear, collision response impulses,
or actuator-rate limits. Manual driving may leave the road. Traffic drivers use
heuristic car following/yielding and can collide. Enable monitoring to record
events or pause. Spawn circles prevent overlapping creation, not later crashes.
Lane connections are position- and heading-continuous, but curvature may jump.
The generic finite-path tracker does not manage destination stopping; traffic
extends the terminal tangent until removal at the destination. Left-hand traffic and multilane maps
are deferred. Matched baseline measurements are recorded in the
[Phase 6 report](docs/phase-6-verification.md), with DQN smoke-training and measured
comparison results in the [Phase 7 report](docs/phase-7-verification.md).
Custom/SB3 PPO measurements are in the [Phase 8 report](docs/phase-8-verification.md).
Distributions have not been published.

A GPU being visible to the driver does not establish PyTorch
CUDA compatibility. The optional training adapter probes availability at runtime
and supports explicit CPU execution. Existing CUDA installations must be preserved.

The project is intended for research and education. Simulation results alone
cannot establish real-world autonomous-driving safety.

Licensed under the [MIT License](LICENSE). The package name must be checked for
conflicts before any public release; publication requires explicit approval.
The optional, unmodified [pygame-ce dependency](https://pypi.org/project/pygame-ce/)
is licensed under LGPL-2.1-or-later; its license is separate from TrafficGym's.
Shapely/GEOS and NumPy retain their bundled dependency licenses; see
[the dependency notes](docs/perception.md).
