# Phase 4 implementation and verification

Date: 2026-12-10 (Asia/Tehran). Status: implemented and locally verified; awaiting
explicit user approval before Phase 5.

## Starting point and scope

The user approved Phase 3. Work began from clean commit `9edfa6c`, containing
phases 0–3. Existing rules, roadmap, geometry, vehicle reference, traffic updates,
rendering, packaging, and tests were inspected. Baseline: **260 passed in 4.28 s**.
No new commit, push, publication, or release was performed during this phase.

Phase 4 implements body bounding geometry, collision/static-obstacle checks,
between-tick sweeps, whole-body off-road monitoring, ego-frame nearby observations,
actual geometric LiDAR, and debug overlays. No environment, reward, learned
policy, collision impulse solver, or new avoidance policy was introduced.

## Decisions and integration

- Rear-axle state and body-center OBB conversion share the existing physical
  dimensions and body corners. Broad phase uses circles/AABBs, narrow phase SAT.
- Vehicle/static-obstacle touching counts as contact. Translational continuous
  SAT catches between-tick intersections; rotating sweeps are conservative and
  explicitly flagged, using bounded midpoint-orientation inflation.
- Whole-body polygon coverage, including holes, uses a Shapely lane union with
  2 mm circular tessellation error and 5 mm coverage tolerance. Swept footprints
  can detect leaving/crossing the road between on-road endpoint poses.
- Incoming/outgoing portals extend finitely beyond existing endpoints; CLI portal
  extension is at least twice the requested LiDAR range. Normal traffic clears
  destinations without hitting an artificial end cap.
- Monitoring is explicit. report preserves motion, pause freezes the clock after
  a reported step, and reset clears diagnostics. Catch-up loops return actual
  performed ticks when paused. Existing unmonitored defaults remain available.
- Monitored spawns also reject off-road bodies and static obstacles. Completed
  traffic trips are still separate from diagnostic history; report mode does not
  classify every collided trip as failed or silently delete a vehicle.
- Normalized neighbor data uses stable six-column ordering, read-only float32
  arrays, explicit boolean masks, and ID/None padding.
- LiDAR uses metric OBB slab and road-boundary segment intersections, excluding
  ego, with explicit masks/kinds/IDs, configurable field of view, and sensor-local
  seeded Gaussian noise. Truth and measured ranges remain separate.
- Optional overlays show physical hit points, noisy returns, neighbors, current
  warnings, and contact-entry counts. Drawing never advances physics or controls.
- NumPy 2.5.5 and Shapely 2.2.0 were added for numerical arrays and robust polygon
  operations. GEOS is 3.14.1; development stubs are types-shapely 2.2.0.20261204.
  Existing development tools, Pygame, drivers, and any PyTorch installation were
  not replaced. Lightweight pre-perception imports still pass the original
  NumPy/Pygame/ML import-blocking test.

See [perception.md](perception.md) for all equations, motion/accuracy assumptions,
API examples, feature ordering, numerical conventions, and dependency licenses.

## Files

Created:

```text
src/trafficgym/core/collision.py
src/trafficgym/core/safety.py
src/trafficgym/roads/surface.py
src/trafficgym/vehicles/sensors.py
src/trafficgym/rendering/overlays.py
tests/unit/test_collision.py
tests/unit/test_road_surface.py
tests/unit/test_sensors.py
tests/integration/test_safety.py
tests/integration/test_perception_rendering.py
docs/perception.md
docs/phase-4-verification.md
```

Modified: pyproject.toml, uv.lock, src/trafficgym/core/simulation.py,
src/trafficgym/traffic/traffic_manager.py, src/trafficgym/cli.py,
src/trafficgym/rendering/traffic_demo.py, tests/unit/test_cli.py,
.github/workflows/ci.yml, AGENTS.md, ROADMAP.md, README.md, and CHANGELOG.md.
Version remains 0.0.1. Generated PNGs are ignored local artifacts.

## Commands and actual results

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
uv run --locked trafficgym demo --traffic --sensors --headless --steps 600 --road-length 40 --output artifacts/sensors-phase-4.png
uv run --locked trafficgym demo --traffic --safety --collision-response pause --headless --steps 600 --road-length 40 --output artifacts/collision-pause-phase-4.png
```

- Final local suite: **305 passed in 5.42 s**, no skips or failures.
- Ruff lint/format: **passed**.
- Strict Mypy: **passed**, no issues in 56 source/test files.
- Isolated sdist and wheel build: **passed**; the wheel was built from the sdist.
- `git diff --check`: **passed**.
- Installed numerical/core wheel without Pygame: **passed**, exercising road union,
  monitoring, traffic, and a 32-ray scan without graphics dependencies or a GPU.
- Missing render-extra CLI error: **passed**, clear instruction and exit status 2.
- Full copied suite against the installed wheel outside the checkout:
  **305 passed in 5.40 s**, isolated Python mode and no display/PYTHONPATH variables.
- Installed console perception command: **passed**, produced a valid 1000x900 PNG
  after 60 physics ticks / 2 simulated seconds with zero diagnostic entries.
- Headless one-versus-three-frame tests preserve final physics summaries and PNG
  bytes with noise disabled. Overlay tests with nonzero noise preserve physics
  snapshots, clock, counters, and event history.
- Prior static, manual, follow, traffic, deterministic-reset, and dummy-window
  tests remain successful in the full suite.
- Both local preview PNGs were opened and visually inspected. Rays terminate on
  lane-union boundaries/vehicles, neighbor outlines are visible, and the pause
  preview highlights the affected vehicles.

The clean-wheel check created a temporary `uv venv --python 3.12`, installed the
built wheel and its numerical dependencies, and verified perception without
Pygame. It checked the missing-render error, installed the render extra and
pytest 9.2.0, copied tests/pyproject.toml outside the checkout, removed DISPLAY,
WAYLAND_DISPLAY, and PYTHONPATH, and ran `python -I -m pytest -q`. It then executed
the installed trafficgym perception CLI. The temporary environment was removed.

Initial lint/type checks found annotation, import, and formatting issues that were
corrected. No unresolved test/type errors remain. This is implementation
verification, not a performance benchmark or training experiment.

## Specific mathematical/behavioral evidence

- SAT agrees with independent Shapely polygon intersection for 150 seeded random
  pairs of rotated rectangles; explicit overlap, edge/corner contact, symmetry,
  separation, and rear-axle/body-center cases pass.
- Two fast boxes swapping positions collide at fraction 0.45 despite separated
  endpoints. A rotating thin body contacting an obstacle only between endpoint
  poses is detected as conservative. Inflated boxes enclose sampled true corners.
- Whole-area coverage rejects a box whose four corners are on the ring but whose
  interior covers the island. A sweep crossing the island is rejected even when
  both endpoint bodies fit the road.
- LiDAR measures a known vehicle rear-bumper distance of 9.1 m and a nearer static
  obstacle at 4 m. It distinguishes an exact max-range hit from a no-hit return.
  Island and shared-divider tests verify actual road-union intersections.
- Neighbor tests validate local position/velocity signs, rotation/translation
  invariance, fixed ordering, dtype, range clipping, missing masks, and read-only
  arrays. Noise resets reproduce measurements without changing geometric truth.
- Monitor tests check contact-entry deduplication, static spawn blocking, whole
  body off-road detection, pause/catch-up counts, reset, and unchanged reporting
  trajectories for a matched short seeded traffic run.

## Actual demo finding: baseline drivers can contact

Report-mode preview settings: seed 42, 40 m straight roads, default rule-based
drivers, 30 Hz physics, and 600 ticks / 20 seconds:

```text
spawned=9, blocked_spawns=0, completed=0, removed=0, active=9
diagnostic entries=1: vehicle=1, obstacle=0, offroad=0
```

The first entry is between vehicle-000000 and vehicle-000004 at reporting time
18.933333333333334 s and is flagged conservative because the sweep includes
rotation. A separate direct endpoint-SAT inspection over the same 600-tick run
confirmed body overlap in **two ticks**. Thus this example is not explained only
by rotational enclosure false positives, and the Phase 3 rule-based driver is
not collision-free. Existing avoidance behavior was preserved rather than
changing the baseline policy inside this phase.

With response=pause, the same scenario stops at **568 ticks / 18.933333 s**,
8 active vehicles, and one vehicle-contact entry. This stops time on the candidate;
it is not a continuous impulse response or proof that every collision is prevented.
Contacts and possible contacts are diagnostic outputs, not fabricated success or
collision-rate benchmark results.

## Running and limitations

```bash
uv run --locked trafficgym demo --traffic --sensors --road-length 40
uv run --locked trafficgym demo --vehicle manual --sensors
uv run --locked trafficgym demo --traffic --safety --collision-response pause
```

Space/P pauses/resumes, N single-steps while paused, R resets, Escape exits.
Configure rays, metric range, field of view in degrees, noise in meters, and seed
using --lidar-rays, --lidar-range, --lidar-fov, --lidar-noise, and --seed.

Road boundaries are tessellated, coverage has tolerance, rotational sweeps are
conservative, and the continuous-motion model interpolates body centers linearly
with shortest heading rotation. Large rotations beyond pi per tick are outside
that model. Finite portal extensions have far caps. Sensors are ideal geometric
queries with optional uncalibrated Gaussian noise, not physical optical sensing.
Debug scans occur per displayed frame; different draw counts can change noisy
measurements, while physics remains independent. No impulse response, off-road
recovery, improved baseline safety, Gymnasium observation/reward API, or RL is
claimed. Manual driving may leave the road; report mode intentionally continues.

Windows/Python 3.13–3.14 CI and physical interactive display/keyboard operation
were not executed in this session. CI is configured for CPU/headless checks and
installed-wheel perception. No GPU or PyTorch modification was required.

Suggested commit message:

```text
feat: add collision monitoring and geometric vehicle perception
```

Next: Phase 5 single-agent Gymnasium interface, complete observation/action spaces,
reward components, reset/step, termination/truncation, and API validation. Start
only after explicit user approval of Phase 4.
