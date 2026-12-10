# TrafficGym development instructions

## Scope and phase gate

- Read the existing code, tests, and ROADMAP.md before making changes.
- Implement one phase at a time. Stop after reporting its actual results and wait
  for explicit user approval before starting another phase.
- Explain the phase, purpose, mathematics, affected files, and connection to
  previous work in Persian before implementation.
- Communicate with the user in Persian. Write source, comments, docstrings,
  repository documentation, and commit messages in English.
- Do not silently remove working behavior, overwrite unrelated files, or create
  empty modules for future phases.
- Record reasonable engineering defaults when a decision is ambiguous.
- Never fabricate test results, training outcomes, or benchmark measurements.
- Do not publish, push, or release without explicit authorization. Never commit
  credentials, private data, generated environments, or experiment artifacts.

## Architecture

- Use Python >=3.12, a src layout, and pyproject.toml. The development interpreter
  is Python 3.12; keep headless CPU-compatible tests.
- Keep the simulation engine independent of rendering and learning frameworks.
  Do not base the core engine on an existing simulator.
- Add dependencies only when required by the current phase. Preserve working
  PyTorch/CUDA installations and detect device availability at runtime in future
  learning components.
- Use SI units and right-handed 2D world coordinates: x right, y up, angles in
  radians counterclockwise from +x. Separate world and screen coordinates.
- Use fixed physics timesteps independent of rendering. Require an integer
  physics-to-policy frequency ratio initially. Rendering must not mutate state.
- Seed stochastic simulation explicitly. Keep evaluation seeds separate from
  training seeds and report matched scenarios for comparisons.
- Document the vehicle reference point before implementing dynamics and use it
  consistently in geometry, rendering, collision detection, and sensors.
- VehicleState x/y is the rear-axle center. The body extends rear_overhang meters
  behind it and length minus rear_overhang meters ahead; preserve this contract.
- Distinguish deterministic lane following from learned longitudinal behavior.
- Traffic decisions must use one pre-step snapshot and commit vehicle updates
  together. Keep local seeded RNGs; do not mutate Python's global random stream.
- Spawn enclosing-circle checks are conservative placement validation, not a
  substitute for the collision detection and sensor system planned for Phase 4.
- Prefer simple, typed, testable components. Avoid premature abstractions or
  performance claims without profiling.
- Do not implement MineGym or future phases preemptively.

## Verification

Install the locked development environment with
`uv sync --extra dev --extra render --locked`. The render extra is optional for
core-only consumers; development and CI install it to exercise rendering tests.
Run the relevant checks after every implementation:

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
uv run --locked python -m build
```

Add meaningful tests for mathematical components and behavioral changes. Core
tests must require neither a physical display nor a GPU. Verify installability
from built artifacts when packaging changes. Fix errors before reporting a phase
as implemented; distinguish local checks from unexecuted CI jobs.

## Phase report

Report the implementation, affected files, decisions, commands, actual test
results, limitations, running instructions, suggested commit message, and the next
phase. A phase remains awaiting review until the user explicitly approves it.
