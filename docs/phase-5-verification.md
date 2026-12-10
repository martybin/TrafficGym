# Phase 5 implementation and verification

Date: 2026-12-10 (Asia/Tehran). Status: implemented and locally verified; awaiting
explicit user approval before Phase 6.

## Starting point and scope

The user approved Phase 4. Existing instructions, the original project brief,
roadmap, geometry, dynamics, routing, traffic, safety, sensors, rendering, tests,
and packaging were inspected. The Phase 4 baseline was rerun: **305 passed in
5.38 s**. The latest commit remains `9edfa6c`, covering phases 0–3; the approved
Phase 4 changes were already uncommitted and were preserved. No new commit,
push, publication, or release was performed in Phase 5.

Phase 5 adds a single-agent Gymnasium interface over the custom engine. One ego
vehicle chooses discrete longitudinal acceleration while Pure Pursuit continues
steering and other vehicles retain the existing traffic drivers. No training,
evaluation policy suite, baseline metrics, or future learning module was added.

## Implementation and decisions

- Optional `env` extra, Gymnasium 1.4.0 in the lockfile; registration uses the
  originally proposed ID `TrafficGym/Roundabout-v0`. Module-prefixed `gym.make`
  imports registration explicitly. Core imports still do not require Gymnasium.
- Immutable configuration; three initial background vehicles, ongoing seeded
  arrivals, 16-vehicle capacity, default 30 Hz physics / 5 Hz policy / 120 s horizon.
- Four physical acceleration actions; held for six physics ticks by default,
  with steering refreshed each tick and all traffic committed synchronously.
  Existing `TrafficManager.step()` behavior remains available; optional validated
  control overrides support the adapter without replacing driver code.
- Normalized Dict observations: ego (28,), neighbors (8,6), neighbor mask (8,),
  LiDAR (32,), and hit mask (32,). Float32 numerical arrays and boolean masks are
  copied on return. Empty LiDAR arrays preserve keys when that sensor is disabled.
  The local actor sees geometry and sensor features, not the driver's yield decision.
- Modular reward components: high-water route progress, destination, collision,
  off-road, unsafe gap, overspeed, elapsed time, acceleration variation, and one-shot
  blocked-yield crossing. Progress cannot pay twice for revisiting a section.
  Necessary stopped yielding/queuing exempts the time cost only. Components are
  returned in info; no training logs are claimed before a training phase exists.
- Ego contact/off-road/success terminate immediately inside the action interval.
  An external horizon truncates only if no task outcome happened. Failure wins
  over success. Immutable final vehicle snapshots survive manager removal so
  returned end observations represent the actual terminal state.
- `reset(seed=...)` uses local scenario/sensor child streams. `reset(seed=None)`
  continues its RNG sequence. Repeated rendering consumes neither physics time
  nor observation-noise draws.
- Pygame is imported only for requested rendering. Offscreen RGB does not initialize
  a display. Human mode is checked with SDL dummy, not a physical window.

See [environment mathematics and contracts](environment.md) for all 28 ego
feature definitions, reward equations/units, masks, timing, terminal priority,
seed behavior, bootstrapping implications, and conservative safety limitations.

## Files affected in this phase

Created:

```text
src/trafficgym/environments/__init__.py
src/trafficgym/environments/config.py
src/trafficgym/environments/observations.py
src/trafficgym/environments/single_agent.py
src/trafficgym/rewards/__init__.py
src/trafficgym/rewards/roundabout.py
src/trafficgym/rendering/environment.py
scripts/env_demo.py
tests/environments/test_single_agent.py
tests/environments/test_env_rendering.py
tests/unit/test_rewards.py
docs/environment.md
docs/phase-5-verification.md
```

Modified: src/trafficgym/traffic/traffic_manager.py (control overrides and final
snapshots), src/trafficgym/rendering/vehicle.py (optional body color),
src/trafficgym/core/clock.py (current adapter docstring),
tests/integration/test_traffic_manager.py, pyproject.toml, uv.lock,
.github/workflows/ci.yml, AGENTS.md, ROADMAP.md, README.md, CONTRIBUTING.md,
and CHANGELOG.md. Existing Phase 4 files remain present. Version stays 0.0.1;
generated preview PNGs and build products remain ignored artifacts.

## Commands and actual local results

Environment: Linux, CPython 3.12.15, Gymnasium 1.4.0, NumPy 2.5.5, Shapely 2.2.0,
pygame-ce 2.5.8 / SDL 2.32.10, pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2,
build 1.6.1, and isolated Hatchling 1.33.0 builds.

```bash
uv sync --extra dev --extra render --extra env --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked python -m build
git diff --check
uv run --locked python scripts/env_demo.py --background 0 --spawn-rate 0 --output artifacts/environment-phase-5.png
uv run --locked python scripts/env_demo.py --output artifacts/environment-with-traffic-phase-5.png
```

- Final local suite: **348 passed in 8.47 s**, no skips or failures; 43 additional
  cases relative to the 305-test Phase 4 baseline.
- Ruff lint: **passed**. Format check: **83 files already formatted**.
- Strict Mypy: **passed**, no issues in 67 source/test/script files.
- Isolated sdist and wheel build: **passed**, wheel built from the sdist.
- `git diff --check`: **passed**.
- Official Gymnasium checker passes for the registered headless environment,
  RGB mode, and human mode using SDL dummy.

Implementation checks initially found formatting/typing details and Gymnasium's
boolean Box bound convention; these were corrected. A later overspeed integration
test initially requested a spawn above the legal incoming speed limit and correctly
failed existing spawn validation. Its setup was corrected to spawn at the limit
and accelerate through six ticks, verifying the integrated excess-speed cost
without weakening placement rules. No unresolved failures remain.

## Installed-wheel verification

A temporary `uv venv --python 3.12` was created outside the checkout. The wheel
and numerical dependencies were installed, and core traffic advanced without
Gymnasium, Pygame, or PyTorch installed. The env extra was then installed and the
registered checker exercised without Pygame. Requested RGB rendering correctly
raised `DependencyNotInstalled` with the `trafficgym[render]` installation hint.

The render extra and pytest 9.2.0 were installed next. The complete tests and
pyproject.toml were copied outside the checkout. Tests ran against installed code
with `python -I -m pytest -q`, with DISPLAY, WAYLAND_DISPLAY, and PYTHONPATH removed.
Result: **348 passed in 8.42 s**, no skips or failures. The temporary environment
was removed after checking. An additional installed RGB smoke check passed,
validating a uint8 (900,1000,3) frame without display initialization.

This verifies the built package, not only an editable checkout. CI is updated
for the env extra and installed headless checker. Remote CI, Windows, Python
3.13–3.14, and physical display/keyboard use were not executed here.

## Mathematical and behavioral evidence

- All twelve distinct-arm routes reach the correct outgoing destination in
  controlled no-traffic tests; success pays once and preserves the final ego
  snapshot after manager removal. Further steps require reset.
- Four actions yield the expected velocities after exactly six ticks. Background
  cars advance during the same interval. Invalid controls/actions do not advance
  time; the existing shared-snapshot traffic regression remains successful.
- An obstacle contact terminates after one physics tick, before six ticks elapse,
  even when the horizon coincides. Off-road terminates with the correct penalty.
- A 0.1 s horizon executes three ticks and truncates with the genuine final speed,
  no destination bonus, and a required reset rather than an implicit new episode.
- Repeated fixed-seed resets/actions reproduce arrays, noise, rewards, flags, and
  info; extra RGB renders preserve subsequent noisy observations exactly.
- Returned arrays/frames are independent copies. Default FlattenObservation has
  shape (148,); two SyncVectorEnv instances operate independently.
- Progress-credit cycle/revisit tests cap total credit at one route. Ordinary
  stationary behavior incurs time cost; necessary close stopped waits exempt it.
  Waiting far from a blocked marking does not qualify.
- A one-second synthetic transition sequence at 30 and 60 Hz yields the same
  integrated time/unsafe/overspeed cost (-1.25). The environment integration test
  independently verifies overspeed cost from actual accelerating physics states.
- Default failure costs dominate all available route-progress credit. Event
  weights, normalized acceleration variation, and invalid numerical inputs pass.
- Existing static/manual/follow/traffic/perception CLI and core headless tests
  remain successful in the full suite. Import blockers exercise core operation
  without learning frameworks and headless env operation without Pygame.

## Actual API demonstrations

These are fixed seven-accelerate-then-maintain smoke sequences, not a baseline
policy implementation, policy training, or scientific evaluation. Settings: seed
42, east to north, 40 m access straights, default physical limits/frequencies.

Without background traffic or future spawns:

```text
policy_steps=147, simulated_time=29.266666666666666 s
outcome=success, terminated=True, truncated=False
episode_return=99.51585084762108
```

With three initial background vehicles and default 0.25 vehicles/s arrivals:

```text
policy_steps=147, simulated_time=29.266666666666666 s
outcome=success, terminated=True, truncated=False
episode_return=94.51585084762108
total progress=0.9925175142877443
destination=100, time=-1.4633333333333345
jerk=-0.013333333333333353, yield_violation=-5
collision=0, offroad=0, unsafe_distance=0, overspeed=0
traffic: spawned=10, blocked_spawns=1, completed=2, removed=0, active=8
```

The scripted ego crossed a blocked yield marking and was penalized despite
reaching its destination. This is not a safe-driving guarantee. Ego success is
distinct from background traffic completion statistics. Progress is slightly
below 1 because the initial spawn station is already credited at reset.

Both terminal PNGs and an additional in-progress preview at 12 simulated seconds
were opened and visually inspected. The latter shows the orange ego, blue traffic,
and cached geometric LiDAR on the roundabout. On success the ego can be beyond
the finite drawn road, as full-body destination clearance requires.

## Running, limitations, and phase gate

```bash
uv run --locked python scripts/env_demo.py
uv run --locked python scripts/env_demo.py --render
```

The headless script prints actual outcome JSON; `--output` writes an offscreen
PNG and cannot be combined with `--render`. API usage is in README and the
environment contracts. The original CLI modes remain available.

Observations are partial, gap features are approximations, and reward weights
are engineering defaults. No explicit penalty measures delay imposed on other
vehicles, and these checks do not prove global reward optimality or safe learned
behavior. Full exploit/policy comparisons need the later evaluation phases.
Existing drivers can collide. Phase 4 rotating sweeps are conservative and road
coverage uses tessellation/tolerance, so some candidate contacts/off-road events
may terminate conservatively. No response impulses, physical optical sensing,
learned steering, GPU dependency, or trained policy is included.

Suggested commit message:

```text
feat: add validated single-agent Gymnasium roundabout environment
```

Next: Phase 6 random/rule-based evaluation policies, explicit metrics, separate
reproducible evaluation seeds, and actual matched baseline measurements. Phase 6
has not started and requires explicit user approval of Phase 5.
