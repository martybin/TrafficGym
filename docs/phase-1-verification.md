# Phase 1 implementation and verification

Date: 2026-12-10 (Asia/Tehran). Status: implemented and verified locally; awaiting
explicit user approval before Phase 2.

## Starting point and scope

The user approved Phase 0 before this work. Existing files, development rules,
roadmap, package settings, CI, and Phase 0 results were inspected. The three
existing tests were rerun successfully before implementation. Existing uncommitted
Phase 0 files were preserved. No commit, push, publication, or release was made.

Phase 1 adds world geometry, lanes, a directed graph, a tangent-connected four-way
roundabout, camera transforms, optional rendering, and a geometry demo. It does
not implement vehicles, physics, traffic routing, collision detection, sensors,
environments, or reinforcement learning.

## Implementation and decisions

- Immutable finite Vec2 values, Euclidean operations, and angle normalization.
- Straight and signed circular lanes parametrized by physical arc length, with
  positive-left lateral displacement, finite nearest-centerline projections,
  width, speed limit, start/end points, and tangent headings.
- A directed lane graph with unique IDs, deterministic predecessor/successor
  queries, read-only lane views, and connection validation before mutation.
- A configurable right-hand-traffic, counterclockwise, single-lane roundabout.
  Four clockwise entry/exit fillet pairs join straight roads to eight circulating
  arcs. No hardcoded screen positions determine road connectivity.
- All 24 lanes and 24 edges are position- and tangent-continuous. Tests cover all
  12 distinct-arm origin-destination reachability pairs. This does not implement
  the route-generation system planned for Phase 3.
- An invertible camera with aspect-preserving bounds fitting and y-axis inversion.
- Pygame drawing of road surfaces, borders, a central island, direction arrows,
  yield markings, dividers, and optional actual-centerline overlays. Static
  yield markings do not enforce traffic rules.
- A CLI with interactive and offscreen modes, finite frame limits, configurable
  center/dimensions/radii, validation, and PNG output. Rendering does not change
  geometry, graph relationships, or a simulation clock.
- No NumPy dependency for these small scalar computations. Pygame remains an
  optional `render` extra; core geometry imports without optional frameworks.
- pygame-ce 2.5.8 was installed in the project virtual environment. It provides
  the pygame import namespace and published Python 3.14 wheels. The unmodified
  dependency retains its LGPL license. No new external artwork is bundled.
- The package version remains 0.0.1; no release version was announced or published.

See [geometry.md](geometry.md) for derivations, equations, defaults, and conventions.

## Files created

```text
src/trafficgym/cli.py
src/trafficgym/core/__init__.py
src/trafficgym/core/geometry.py
src/trafficgym/roads/__init__.py
src/trafficgym/roads/lane.py
src/trafficgym/roads/network.py
src/trafficgym/roads/roundabout.py
src/trafficgym/rendering/__init__.py
src/trafficgym/rendering/camera.py
src/trafficgym/rendering/renderer.py
tests/unit/test_geometry.py
tests/unit/test_lanes.py
tests/unit/test_network.py
tests/unit/test_camera.py
tests/unit/test_cli.py
tests/integration/test_roundabout.py
tests/integration/test_rendering.py
docs/geometry.md
docs/phase-1-verification.md
```

Modified: pyproject.toml, uv.lock, tests/test_package.py,
.github/workflows/ci.yml, .gitignore, README.md, ROADMAP.md, AGENTS.md,
CONTRIBUTING.md, and CHANGELOG.md.

## Commands and actual results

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
uv run --locked trafficgym demo --headless --output artifacts/roundabout-phase-1.png --road-length 45
uv run --locked trafficgym demo --headless --output artifacts/roundabout-centerlines.png --road-length 45 --centerlines
```

- Baseline before changes: **3 passed**.
- Final local suite: **120 passed in 0.41 s**, no skips or failures.
- Ruff lint: **passed**, `All checks passed!`.
- Ruff formatting: **passed**.
- Strict Mypy: **passed**, no issues in 19 source/test files.
- Isolated sdist and wheel build: **passed**. The wheel was built from the sdist.
- `git diff --check`: **passed**.
- Core-only wheel installed into a temporary Python 3.12 environment outside the
  checkout: **passed**; geometry and camera worked with no pygame installed.
- CLI without the render extra: **passed**; returned exit status 2 and a clear
  installation instruction, instead of an unhandled optional-import traceback.
- After installing the render extra and pytest in that temporary environment:
  **120 passed in 0.43 s**, using copied tests and configuration outside the
  checkout, no display variables, no PYTHONPATH, and isolated Python mode.
- Installed-wheel console command: **passed**, produced a 1000x900 PNG.
- Interactive display-loop test: **passed** with SDL's dummy backend and two
  bounded frames. This is not a physical-display manual test.
- Both local preview PNGs were opened and visually inspected. They show four
  connected arms, separated traffic directions, a closed circulating lane,
  tangent entry/exit connections, yield markings, and the optional centerlines.
  Previews use 45 m straight roads; the API/CLI default remains 80 m.

The temporary-wheel check used `uv venv --python 3.12`, `uv pip install --python`
with the built wheel, and an isolated core import. It checked the missing-extra
CLI result, installed the wheel's render extra and pytest 9.2.0, copied tests and
pyproject.toml into the temporary directory, removed DISPLAY/WAYLAND_DISPLAY/
PYTHONPATH, and ran `python -I -m pytest -q`. The temporary directory was removed
automatically afterward.

For all default-map edges, direct numerical inspection measured a maximum endpoint
position mismatch of **7.105427357601002e-15 m** and a maximum wrapped heading
mismatch of **0.0 rad** in floating-point arithmetic. The graph tolerance is
1e-7 m/rad. These measurements establish numeric continuity for this map, not
physical vehicle feasibility or real-world safety.

Initial checks caught line formatting and test type-annotation/import-order issues;
they were corrected before the final successful checks. No unresolved test or
type errors remain.

## Running and limitations

```bash
uv sync --extra dev --extra render --locked
uv run --locked trafficgym demo --scenario roundabout
uv run --locked trafficgym demo --headless --output artifacts/roundabout.png
uv run --locked trafficgym demo --help
```

Use Escape or close the window to quit interactive mode. Headless defaults to
one frame. Generated screenshots are ignored local artifacts, not bundled assets.

Connections are C1 in centerline position/tangent, with possible curvature jumps.
No steering-rate, dynamics, collision, off-road, or driving-safety guarantee is
claimed. Road rasterization is an approximation for display only. Left-hand
traffic, multilane layouts, spline lanes, interactive camera controls, vehicles,
and dynamic rule enforcement remain outside this phase.

Local verification ran on Linux/Python 3.12. Remote CI and Windows/Python 3.13–3.14
jobs are configured, but their results were not observed in this session. A
physical interactive window was not manually tested. No GPU or PyTorch change
was needed or made.

Suggested commit message:

```text
feat: add tangent-connected roundabout geometry and optional pygame demo
```

Next phase: vehicle configuration/state, kinematic bicycle dynamics, fixed-step
integration, deterministic lane following, vehicle rendering, keyboard control,
and physics tests. Start only after explicit user approval of Phase 1.
