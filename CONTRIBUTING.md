# Contributing to TrafficGym

Read [AGENTS.md](AGENTS.md) and [ROADMAP.md](ROADMAP.md) before making changes.
Keep changes scoped to the approved phase and preserve working functionality.
Use English for code and repository documentation.

## Development setup

Install Python 3.12 and uv, then run:

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked python -m build
```

The build command creates a wheel and source distribution in `dist/`; it does not
publish them. The CI workflow runs headless checks on Linux and Windows with
Python 3.12–3.14, including offscreen rendering and the dummy video backend, then
builds and installs the wheel on Linux. Core-only installation does not require
Pygame or Gymnasium; tests for either optional adapter skip if its extra is absent.
The optional eval extra adds Gymnasium and Matplotlib for PNG baseline charts;
JSON/CSV/Markdown exports need only the env extra.
The train extra adds PyTorch and TensorBoard. Tests use CPU; CUDA is optional.
Do not replace an existing compatible CUDA installation to run CPU tests. For
custom PyTorch environments, install the editable package with pip without an
upgrade request and run Python directly or use `uv run --no-sync`.
The compare extra adds Stable-Baselines3 for the independent PPO reference.
Custom DQN/PPO do not require SB3. Include compare for the full verification suite.

When intentionally changing dependencies, update `pyproject.toml`, run
`uv lock`, inspect the changes, and rerun checks. Do not update unrelated packages
or replace an existing functional CUDA-enabled PyTorch installation.

Add meaningful regression tests for changed behavior. Keep the simulation engine
independent from graphics and learning libraries. Report measured results and
limitations; do not imply that smoke tests establish training performance.

## Pull requests

Explain the concrete change, its reason, relevant tests, and known limitations.
Keep generated environments, build products, credentials, and experiment outputs
out of Git. No release or publication is authorized by development work alone.
