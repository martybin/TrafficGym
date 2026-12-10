# Phase 3 implementation and verification

Date: 2026-12-10 (Asia/Tehran). Status: implemented and locally verified; awaiting
explicit user approval before Phase 4.

## Starting point and scope

The user approved Phase 2 before this work. Existing rules, roadmap, vehicle
dynamics/controller, graph/roundabout geometry, rendering, CLI, tests, and package
configuration were inspected. The previous **191 tests passed** before changes.
Existing uncommitted files were preserved. No commit, push, publication, or release
was performed. Version 0.0.1 and the dependency lock remain unchanged.

Phase 3 adds generated routes, destinations, validated spawning, a traffic manager,
multiple vehicles, random/rule-based longitudinal drivers, car following, entry
yielding, removal at the destination, and completed-trip records. It preserves
the existing static geometry and single-vehicle modes.

## Implementation decisions

- Dijkstra uses total lane length and stable successor order for all twelve
  distinct-arm origin/destination pairs, without adding geometry or teleport links.
- Incoming spawns fit the complete body and reject nearby enclosing circles with
  a configurable clearance. Occupied points or full capacity reject a request;
  rejected requests are not queued or counted as spawned vehicles.
- Defaults: seed 42, four initial vehicles on distinct incoming arms, at most 16
  active vehicles, 0.25 arrival requests/s, and all rule-based drivers.
- Arrivals use a controlled cumulative-rate budget, not Poisson sampling. Routes,
  driver kinds, and random longitudinal behavior have separate local RNG streams.
- Rule-based drivers use bounded IDM acceleration with true rear-axle/front/rear
  body extents in the approximate route-distance bumper gap.
- Entry gap acceptance estimates circulating approach and clearance arc distances;
  blocked entries track a stationary virtual leader at the same yield marking
  used by the renderer. Committed vehicles do not stop again for entry priority.
- All driver decisions read one pre-step snapshot. New vehicle states are committed
  together, completed vehicles removed, and new arrivals attempted afterward.
- Random drivers sample bounded longitudinal requests and deliberately ignore
  car following and yielding. All steering remains deterministic Pure Pursuit;
  no learned behavior or traffic-policy performance is claimed.
- Optional terminal tangent extrapolation keeps traffic tracking forward until
  the entire body clears the outgoing end plane. Phase 2 defaults still clamp
  finite paths. No extra graph lane or pose snapping was introduced.
- Travel time, waiting time below 0.1 m/s, and actual rear-axle traveled distance
  are recorded for completed trips. Active vehicles at the horizon remain active.
- No new third-party dependencies, GPU/PyTorch changes, collision subsystem,
  sensor API, environment wrapper, or learning algorithm was introduced.

Mathematical definitions and limitations are in [traffic.md](traffic.md).

## Files

Created:

```text
src/trafficgym/roads/routing.py
src/trafficgym/traffic/__init__.py
src/trafficgym/traffic/behavior.py
src/trafficgym/traffic/spawning.py
src/trafficgym/traffic/yielding.py
src/trafficgym/traffic/traffic_manager.py
src/trafficgym/rendering/traffic_demo.py
tests/unit/test_routing.py
tests/unit/test_traffic_behavior.py
tests/unit/test_spawning_yielding.py
tests/integration/test_traffic_manager.py
tests/integration/test_traffic_rendering.py
docs/traffic.md
docs/phase-3-verification.md
```

Modified: src/trafficgym/vehicles/controller.py, src/trafficgym/cli.py,
tests/test_package.py, tests/unit/test_cli.py, .github/workflows/ci.yml, AGENTS.md,
ROADMAP.md, README.md, and CHANGELOG.md. PNGs in artifacts/ are ignored local
outputs, not distributed assets.

## Executed commands and actual results

Environment: Linux, CPython 3.12.15, pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2,
pygame-ce 2.5.8, SDL 2.32.10, build 1.6.1, and isolated Hatchling 1.33.0 builds.

```bash
uv sync --extra dev --extra render --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
uv run --locked python -m build
git diff --check
uv run --locked trafficgym demo --traffic --headless --steps 3600 --output artifacts/traffic-default-120s.png
uv run --locked trafficgym demo --traffic --headless --steps 1200 --road-length 40 --output artifacts/traffic-phase-3.png
```

- Final local suite: **260 passed in 4.13 s**, no skips or failures.
- Ruff lint/format: **passed**.
- Strict Mypy: **passed**, no issues in 46 source/test files.
- sdist and wheel build: **passed**; the wheel was built from the sdist.
- `git diff --check`: **passed**.
- Core-only wheel installed outside the checkout: **passed**; ten traffic ticks
  worked with Pygame absent, confirming graphics-independent traffic execution.
- CLI missing-render-extra error: **passed**; exit status 2 and a clear install
  instruction instead of an unhandled optional-import error.
- Entire suite against the installed wheel outside the checkout:
  **260 passed in 4.28 s** after installing render and pytest.
- Installed-wheel traffic console command: **passed**, generated a valid 1000x900
  PNG and the same 40 s traffic counts as the local execution.
- Headless CLI repeat-draw/FPS invariance: **passed**; final physics summaries and
  PNG bytes match with one versus three draws and 10 versus 60 FPS arguments.
- Real-time batching/reset tests with mixed random/rule drivers: **passed**;
  states and counters match after identical physics histories and seeded reset.
- Dummy-window traffic pause/single-step wiring: **passed** with synthetic events.
  A physical display/keyboard session was not manually tested.
- The regenerated 40 s preview was opened and visually inspected. It shows
  multiple vehicles on access roads and circulating lanes, along with counts.

The clean-wheel check used a temporary `uv venv --python 3.12`, installed the
built wheel with `uv pip install --python`, verified core-only traffic and the
missing-extra error, then installed the wheel's render extra and pytest 9.2.0.
It copied tests and pyproject.toml outside the checkout, removed DISPLAY,
WAYLAND_DISPLAY, and PYTHONPATH, and ran `python -I -m pytest -q`. It then invoked
the installed executable for the 1200-tick, 40 m access-road preview. Temporary
files and the environment were removed automatically.

Initial lint/type checks caught heap tuple annotations, numeric return typing,
reset method typing, and formatting issues. They were corrected before the final
successful checks; no unresolved verification failures remain.

## Behavioral evidence and measured runs

Integration tests drive every one of the twelve distinct-arm routes to the
correct exit without snapping vehicle poses. A separate four-vehicle test starts
one car at each arm and verifies that all four trips complete. Tests also cover
capacity/overlap rejection, identity accounting, cross-lane leader detection,
pre-update decisions, and global RNG isolation.

In the controlled yield test, a circulating stationary vehicle blocks the entry.
The entering car stops with approximately the configured 2 m bumper gap before
the yield line, then proceeds beyond the merge after that blocker is removed
from the decision snapshot. This is a rule-controller test, not a sensor or
collision test.

Actual default run (seed 42, 80 m straight roads, all rule-based, 30 Hz physics,
120 simulated seconds / 3600 ticks):

```text
spawned=30, blocked_spawns=4, completed=21, removed=0, active=9
```

Actual preview run (same settings except 40 m roads and 40 seconds / 1200 ticks):

```text
spawned=13, blocked_spawns=1, completed=4, removed=0, active=9
```

Both satisfy `spawned = completed + removed + active`. These are trip/population
counts for specific runs, not benchmark comparisons, collision-free evidence,
or success rates: vehicles still active have unfinished outcomes.

## Run and limitations

```bash
uv run --locked trafficgym demo --traffic --seed 42 --road-length 40
uv run --locked trafficgym demo --traffic --max-vehicles 12 --spawn-rate 0.4
uv run --locked trafficgym demo --traffic --random-driver-fraction 0.25 --seed 42
```

Space/P pauses/resumes, N single-steps while paused, R resets, Escape exits.
Use the previous --vehicle manual/follow modes separately from --traffic.

The phase does not measure or guarantee collision-free operation. Spawn circles
are conservative placement checks only. IDM/yielding use privileged state,
route-distance/body-extent approximations, and constant-speed merge estimates.
They can miss branch-transition overlap and cannot handle arbitrary unexpected
motion. Random drivers intentionally ignore gap safety. No SAT, swept checks,
off-road detection, sensors, deadlock recovery, traffic signals, or multi-lane
driving was implemented. Those limits must not be hidden by completed-trip counts.

Local verification ran on Linux/Python 3.12. Remote Windows and Python 3.13–3.14 CI
are configured but were not executed here. No performance benchmark or training
experiment was performed.

Suggested commit message:

```text
feat: add seeded traffic routing and rule-based roundabout driving
```

Next: Phase 4 bounding geometry, collision/off-road detection, nearby/local-frame
observations, real LiDAR intersections, sensor overlays, and dedicated tests.
Start only after explicit user approval of Phase 3.
