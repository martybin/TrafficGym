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
- After completing and verifying a coherent change, commit all task-related code,
  tests, documentation, and configuration with a descriptive English message.
  The user has authorized local commits as the default for future work; report
  the resulting commit hash without requesting separate permission. Keep unrelated
  user changes separate. A commit does not approve the next development phase.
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
- Collision monitoring is explicit and independent of rendering. Report exact
  translational contacts separately from conservative rotating-sweep candidates.
  Document road tessellation error, coverage tolerance, and finite open portals.
- Preserve normalized sensor feature ordering, float32 data, boolean missing/hit
  masks, ego-frame conventions, and sensor-local seeded noise streams.
- The Gymnasium adapter controls longitudinal acceleration only; steering remains
  deterministic. Hold an action for the integer physics/policy ratio and stop
  immediately on an ego outcome. Preserve the actual final observation.
- Separate task termination from external time truncation. Reward event terms are
  one-shot, rate costs scale with elapsed simulation time, and progress credit
  must not be farmed by revisiting the same region.
- DQN actors consume local observations only. Replay keeps actual final states,
  separate termination/truncation flags, and elapsed-time discounts. Timeouts
  bootstrap while task terminals do not. Keep replay/exploration RNGs local.
- Checkpoints include the observation schema and learner state. Resume starts a
  fresh scenario unless collector state is explicitly supported and verified.
  Never tune on held-out evaluation seeds or claim smoke training proves mastery.
- PPO uses current-policy rollouts. Bootstrap timeouts from actual final states,
  stop GAE traces at either episode flag, and keep rollout-boundary bootstrapping
  separate from episode resets. Record old log probabilities before updates.
- SB3 comparisons must use matched encoder, environment, training seed pool,
  budget, and declared hyperparameters. Reject unsupported discount/horizon parity.
- Prefer simple, typed, testable components. Avoid premature abstractions or
  performance claims without profiling.
- Do not implement MineGym or future phases preemptively.

## Verification

Install the locked development environment with
`uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked`.
Rendering, Gymnasium, Matplotlib, and learning dependencies remain optional for
core consumers; development and CI exercise all implemented components.
Run the relevant checks after every implementation:

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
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
