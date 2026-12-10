# Phase 0 verification report

Date: 2026-12-10 (Asia/Tehran).

## Repository inspection

The initial checkout contained only a 12-byte README.md and Git metadata. The
working tree was clean at commit `6eda84f` (`Initial commit`). No source, tests,
ROADMAP.md, AGENTS.md, project virtual environment, or inherited AGENTS.md files
were present. There was no completed implementation to regression-test. The
provided project specification therefore determined the Phase 0 scope.

Git was already initialized with the existing GitHub origin. No commit, push,
release, or publication was performed.

## Observed environment

- OS: Ubuntu 26.04.1 LTS, Linux x86_64, kernel 7.0.0-48-generic.
- System Python: 3.14.4; no unqualified `python` command was available initially.
- Other installed interpreters: Python 3.12.15 and 3.13.17.
- uv: 0.13.5.
- Selected project interpreter: CPython 3.12.15 in a newly created `.venv`.
- No active virtual environment or project `.venv` existed initially.
- PyTorch was absent in the inspected system Python 3.14 and base Python 3.12.
  This does not claim that every unrelated environment on the computer was checked.
- NVIDIA GPU: GeForce RTX 5070 Laptop GPU, 8151 MiB reported by `nvidia-smi`.
- NVIDIA driver: 595.112.07; the driver reports CUDA capability 13.2.
- PyTorch CUDA runtime and tensor execution: not verified because PyTorch is not
  installed in the inspected interpreters. Driver capability is not an installed
  toolkit or proof of working PyTorch CUDA kernels.

No system packages, GPU drivers, or existing PyTorch installations were modified.
Phase 0 requires no numerical, rendering, or machine-learning dependencies.

## Implementation decisions

- Use a src-layout package and Hatchling with distribution version 0.0.1.
- Require Python >=3.12; select 3.12 locally and configure CI for 3.12–3.14.
- Keep runtime dependencies empty until a phase requires them.
- Record development dependencies in uv.lock; use `--locked` for verification.
- Use strict Mypy, Ruff lint/format checks, and pytest importlib mode without
  adding the source directory to PYTHONPATH.
- Test isolated imports outside the checkout with display variables removed and
  imports of optional frameworks explicitly rejected.
- Document SI coordinates and fixed-timestep contracts without implementing
  geometry, simulation, rendering, or learning prematurely.
- Keep user approval separate from implementation and verification status.

Installed development tools: pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2, and build 1.6.1.
Their transitive dependencies and artifact hashes are recorded in uv.lock.

Packaging follows the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).
Future PyTorch installation must use the
[official platform/CUDA selector](https://docs.pytorch.org/get-started/).

## Executed checks

```bash
uv sync --extra dev
uv sync --extra dev --locked
uv run --locked python -c "import trafficgym; print(trafficgym.__version__)"
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests
uv run --locked python -m build
```

- Editable installation and locked synchronization: passed.
- Package import: passed, reported 0.0.1.
- pytest: **3 passed** on Python 3.12.15 (first run: 0.04 seconds).
- Ruff lint: passed, `All checks passed!`.
- Ruff format: passed.
- Mypy: passed, `Success: no issues found in 2 source files`.
- Distribution build: passed with Hatchling 1.33.0 in isolated build environments;
  produced `dist/trafficgym-0.0.1.tar.gz` and
  `dist/trafficgym-0.0.1-py3-none-any.whl`. The wheel was built from the sdist.
- Clean wheel installation: passed in a temporary Python 3.12 environment;
  imported from that environment's site-packages outside the checkout. Confirmed
  that the wheel declares no unconditional runtime requirements.
- Installed-wheel tests: **3 passed in 0.03 seconds**, using a copy of the test file
  outside the checkout and with display variables and PYTHONPATH removed.
- Artifact inspection: wheel contains the package, typing marker, distribution
  metadata, and MIT license; sdist contains source, tests, and development files.
- `git diff --check`: passed.
- Remote CI and Windows execution: configured, not executed in this session.

The wheel verification used Python's `tempfile.TemporaryDirectory` to run
`uv venv --python 3.12`, install the absolute wheel path with `uv pip install
--python`, check an isolated `python -I` import and distribution metadata, install
pytest 9.2.0, and run `python -I -m pytest -q --import-mode=importlib -W error
test_package.py`. The temporary environment was removed automatically. uv emitted
a benign cross-filesystem hardlink fallback warning and successfully copied files.

## Files

Modified: README.md.

Created: pyproject.toml, uv.lock, .python-version, .gitignore,
src/trafficgym/__init__.py, src/trafficgym/py.typed, tests/test_package.py,
.github/workflows/ci.yml, ROADMAP.md, AGENTS.md, CONTRIBUTING.md, CHANGELOG.md,
LICENSE, and this report. `.venv`, caches, and `dist` are local ignored artifacts.

## Limitations and next step

These checks validate package installation, import isolation, and tooling only.
No simulation, mathematical implementation, trained policy, benchmark, or GPU
execution is available or claimed. Windows CI results remain unobserved. The
package name has not been cleared for publication and no package was published.

Suggested commit message:

```text
chore: establish tested TrafficGym package and development foundation
```

Next is Phase 1: world/road geometry, a connected four-way roundabout, camera
transforms, and independent Pygame rendering. Start only after explicit approval
of Phase 0.
