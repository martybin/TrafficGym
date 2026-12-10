# Phase 2 implementation and verification

Date: 2026-12-10 (Asia/Tehran). Status: implemented and verified locally; awaiting
explicit user approval before Phase 3.

## Starting point

The user explicitly approved Phase 1. The development rules, roadmap, existing
source, tests, packaging, CI, and mathematical contracts were inspected. The
existing suite passed before implementation: **120 passed in 0.39 s**. Existing
uncommitted work was preserved. No Git commit, push, publication, or release was
performed, and no existing dependencies were replaced.

## Implementation and decisions

- Immutable rear-axle-referenced VehicleState and physical VehicleControl inputs.
- Configurable body dimensions, wheelbase, rear overhang, speed/acceleration/
  braking/steering limits, vehicle identity/type, and explicit lane/route metadata.
- Pure kinematic bicycle updates with velocity-first semi-implicit Euler,
  nonnegative speed, bounded inputs, normalized heading, and realized acceleration.
- Shared world-space body corners for geometry and rendering, with the rear axle
  marked in the display and front-wheel graphics positioned at the wheelbase.
- A fixed-step clock with integer ticks, a finite configurable horizon, validated
  physics/policy ratio, pause/resume, forced single-step, and deterministic reset.
- An elapsed-time accumulator that integrates whole fixed ticks and invokes
  feedback on every physics step, independently of display batching.
- LanePath tracking over an explicit connected lane sequence, Pure Pursuit
  steering, and a configurable proportional cruise demo. This does not implement
  strategic route generation or learned behavior.
- A single demo vehicle on the existing eight-lane circulating ring. No traffic
  manager, spawn population, or phase-3 routing subsystem was introduced.
- Keyboard manual driving, optional follow mode, bounded headless physics steps,
  render-only repeated frames, pause/single-step/reset controls, and status text.
- Preserved the original no-vehicle geometry command and independent optional
  rendering dependency. No new third-party dependencies were needed.

See [vehicle-dynamics.md](vehicle-dynamics.md) for the equations, coordinate
reference, exact numerical update order, clock contracts, controls, and limits.

## Created files

```text
src/trafficgym/core/clock.py
src/trafficgym/core/simulation.py
src/trafficgym/vehicles/__init__.py
src/trafficgym/vehicles/state.py
src/trafficgym/vehicles/vehicle.py
src/trafficgym/vehicles/dynamics.py
src/trafficgym/vehicles/controller.py
src/trafficgym/scenarios/__init__.py
src/trafficgym/scenarios/roundabout.py
src/trafficgym/rendering/vehicle.py
tests/unit/test_dynamics.py
tests/unit/test_clock_simulation.py
tests/unit/test_controller.py
tests/integration/test_vehicle_simulation.py
tests/integration/test_vehicle_rendering.py
docs/vehicle-dynamics.md
docs/phase-2-verification.md
```

Modified: src/trafficgym/cli.py, src/trafficgym/rendering/renderer.py,
tests/test_package.py, tests/unit/test_cli.py, .github/workflows/ci.yml, README.md,
ROADMAP.md, AGENTS.md, and CHANGELOG.md. Version 0.0.1 and dependency lock remain
unchanged. Generated screenshots in artifacts/ are ignored local files.

## Executed commands and results

Local environment: Linux, CPython 3.12.15, pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2,
pygame-ce 2.5.8, SDL 2.32.10, build 1.6.1, and isolated Hatchling 1.33.0 builds.

```bash
uv sync --extra dev --extra render --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
uv run --locked python -m build
git diff --check
uv run --locked trafficgym demo --headless --vehicle follow --steps 600 --road-length 35 --output artifacts/vehicle-phase-2.png
uv run --locked trafficgym demo --headless --vehicle manual --output artifacts/vehicle-manual-phase-2.png
```

- Final local suite: **191 passed in 1.61 s**, with no skips or failures.
- Ruff lint: **passed**, `All checks passed!`.
- Ruff formatting: **passed**.
- Strict Mypy: **passed**, no issues in 34 source/test files.
- sdist and wheel build: **passed**; the wheel was built from the sdist.
- `git diff --check`: **passed**.
- Core-only wheel installed into a temporary Python 3.12 environment outside the
  checkout: **passed**; geometry, vehicle creation, Pure Pursuit, and a physics
  step worked without Pygame installed.
- CLI without the render extra: **passed**; exit status 2 with a clear rendering
  installation instruction.
- All tests copied outside the checkout and executed against the installed wheel
  with isolated Python mode and no display/PYTHONPATH variables:
  **191 passed in 1.66 s** after installing render and pytest.
- Installed-wheel driving CLI: **passed**; 600 physics ticks produced 20 simulated
  seconds and a valid 1000x900 PNG.
- Keyboard/event integration: **passed** using the real CLI and an SDL dummy
  window with synthetic held buttons and pause/step/reset events. This verifies
  software wiring, not a physical keyboard/display session.
- Both preview PNGs were opened and visually inspected. The blue body, oriented
  wheels, rear-axle marker, map, controls, and simulated-time/speed display are
  visible. The follow preview uses 35 m access roads; default road length is 80 m.
- Existing static rendering, geometry, projection, connectivity, and packaging
  tests remain successful in the full suite.

Clean-wheel verification used a temporary `uv venv --python 3.12`, installed the
built wheel with `uv pip install --python`, verified core-only physics and the
missing-extra error, then installed the wheel's render extra and pytest 9.2.0.
It copied tests and pyproject.toml outside the checkout, removed DISPLAY,
WAYLAND_DISPLAY, and PYTHONPATH, and ran `python -I -m pytest -q`. It then invoked
the installed trafficgym executable for a 600-tick headless follow demo. The
temporary environment was removed automatically.

During test authoring, a fixture containing a forbidden ring-to-exit edge was
correctly rejected by the existing graph validation and was corrected to use the
actual allowed edge. A decimal-horizon roundoff issue was fixed and regression
tested: 0.14 s at 50 Hz produces seven ticks instead of a spurious eighth tick.
No unresolved verification errors remain.

## Numerical experiments actually measured

For the default ring, default vehicle/controller, 30 Hz physics, target speed
6 m/s, initial speed zero, and a 120 s horizon (3600 ticks): maximum rear-axle
distance to the assigned centerline was **0.02752967909446502 m**. The integration
test also verifies visiting every circulating lane and finite bounded speed.
This is a tracking test of a specific deterministic controller, not an RL result,
traffic benchmark, collision test, or whole-body road-clearance guarantee.

For straight acceleration 2 m/s^2 from rest over 2 s, continuous distance is 4 m:

```text
dt = 1/30 s: position = 4.066666666666669 m
dt = 1/60 s: position = 4.033333333333334 m
```

Both final speeds were approximately 4 m/s, with floating-point roundoff. Halving
dt halves distance error, as expected from the first-order method. Separate
tests validate braking distance and signed constant-steering circular motion.

Render-batching tests produce identical immutable states for the same control
history over 300 physics ticks using 10, 30, and 60 Hz frame schedules or a single
10 s batch. Pure Pursuit feedback is separately checked at 10 and 60 render Hz.
The headless CLI produces identical final summaries and PNG bytes with one versus
three repeated draws and different FPS arguments. These results do not imply
that differently sampled human button histories are identical.

## Running instructions and limitations

```bash
uv sync --extra dev --extra render --locked
uv run --locked trafficgym demo --vehicle manual --road-length 35
uv run --locked trafficgym demo --vehicle follow --target-speed 6 --road-length 35
uv run --locked trafficgym demo --headless --vehicle follow --steps 600 --output artifacts/vehicle.png
```

W/Up accelerates, S/Down brakes, A/Left and D/Right steer. Space/P pauses,
N advances one tick while paused, R resets, and Escape quits. Headless defaults
to zero physics ticks and one rendered frame unless --steps is supplied.

No tire forces/slip, reverse gear, actuator slew limits, collision/off-road
detection, yield enforcement, traffic manager, learned policy, or destination
stopping is implemented. Open paths require caller-managed completion and may
have ambiguous nearest-point association if self-intersecting or repeated.
current_lane is nearest assigned-path metadata, not verified lane occupancy.
The first-order integrator has finite-step error; curvature can still jump at
road connections. Manual driving can leave the road and is not constrained by
painted lane boundaries.

Local execution was Linux/Python 3.12. Windows and Python 3.13–3.14 remote CI are
configured but were not executed here. A physical interactive display and manual
keyboard session were not tested. No GPU or PyTorch modification was needed.

Suggested commit message:

```text
feat: add fixed-step vehicle dynamics and manual driving demo
```

Next phase: validated spawning, destination assignment, general route generation,
traffic management, multiple vehicles, random/rule-based drivers, car following,
and yielding. Start only after explicit user approval of Phase 2.
