# Phase 6 implementation and verification

Date: 2026-12-12 (Asia/Tehran). Status: implemented and verified locally; awaiting
explicit user approval before Phase 7.

## Starting point and scope

The user asked how to view the environment and train a model, and authorized
proceeding to the next phase if training was not implemented yet. Phase 5 has an
environment but no learner, so this authorizes progression to Phase 6 baseline
evaluation. DQN remains Phase 7; no phase was skipped. Existing rules, roadmap,
implementation, tests, and original project brief were inspected. The repository
was clean at `bcd6d63`. Baseline rerun: **348 passed in 8.99 s**.

Phase 6 adds fixed policies and reproducible evaluation, not training. Existing
scripted environment/traffic/manual demos remain available. No PyTorch/CUDA
installation or modification, HighwayEnv dependency, push, or publication occurred.
The user's standing local-commit instruction applies after verification.

## Implementation and decisions

- Uniform independent random Discrete(4) policy with its own local RNG.
- Privileged IDM/yield policy reusing the existing traffic decision, quantized
  to the existing action set at policy frequency. Exact ties choose the smaller
  acceleration. Steering remains the existing per-tick Pure Pursuit controller.
- Stable scenario manifest: seeds 10000–10011 cover all 12 routes. Route mapping
  depends on seed, not iteration order. Policy seeds are independent of environment
  RNGs; training seeds 0–9 are reserved and overlap is rejected. All policies get
  identical reset conditions and configuration.
- Per-physics-tick telemetry in info for distance, waiting, unsafe/overspeed
  exposure, absolute acceleration/jerk integrals, steering variation, and minimum
  approximate route TTC. A reward-independent episode yield flag preserves the
  metric even with zero penalty weights. Existing observations and rewards are
  unchanged. Telemetry neither advances time nor draws randomness.
- All-outcome rate denominators, Wilson intervals, means/sample standard errors,
  paired per-seed return differences, and explicit nulls for undefined statistics.
  Success-only travel time is reported with its own count and survivor-bias note.
- Conservative contact counts are separate from exact endpoint body overlaps;
  neither is silently relabeled as the other.
- JSON, flattened CSV, Markdown, optional headless PNG, full configuration,
  dependency versions, seed manifest, and installed Python-source SHA-256 digest.
  Matplotlib 3.11.2 is an optional eval dependency, imported lazily for Agg charts.
- Scripts for watching fixed policies and running evaluation. README explains
  that trained weights and training commands do not exist yet, and lists the
  actual viewing commands and later DQN/PPO phases.

The complete mathematics, units, averaging conventions, information privileges,
statistical assumptions, and limitations are in [evaluation.md](evaluation.md).

## Files

Created:

```text
src/trafficgym/agents/__init__.py
src/trafficgym/agents/baselines.py
src/trafficgym/environments/metrics.py
src/trafficgym/evaluation/__init__.py
src/trafficgym/evaluation/scenarios.py
src/trafficgym/evaluation/statistics.py
src/trafficgym/evaluation/runner.py
src/trafficgym/evaluation/reporting.py
scripts/baseline_demo.py
scripts/evaluate_baselines.py
tests/unit/test_evaluation_statistics.py
tests/environments/test_baseline_evaluation.py
docs/evaluation.md
docs/phase-6-verification.md
```

Modified: src/trafficgym/environments/single_agent.py, pyproject.toml, uv.lock,
.github/workflows/ci.yml, AGENTS.md, CONTRIBUTING.md, README.md, ROADMAP.md,
and CHANGELOG.md. No existing driver, physics, collision, routing, observation,
or reward equation was changed. Version stays 0.0.1. Generated evaluation data,
PNGs, environments, and distributions remain ignored artifacts.

## Commands and actual verification

Local Linux CPython 3.12.15; Gymnasium 1.4.0, NumPy 2.5.5, Shapely 2.2.0,
pygame-ce 2.5.8 / SDL 2.32.10, Matplotlib 3.11.2, pytest 9.2.0, Ruff 0.17.6,
Mypy 1.20.2, build 1.6.1, and isolated Hatchling 1.33.0 builds.

```bash
uv lock
uv sync --extra dev --extra render --extra env --extra eval --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked python -m build
uv lock --check
git diff --check
uv run --locked python scripts/evaluate_baselines.py --output artifacts/baselines-phase-6
uv run --locked python scripts/evaluate_baselines.py --output artifacts/baselines-phase-6-replay
uv run --locked python scripts/baseline_demo.py --headless
```

- New evaluation/statistics tests: **32 passed in 1.45 s**.
- Final complete local suite: **380 passed in 12.79 s**, no skips or failures.
- Ruff lint/format: **passed**, 97 files formatted; strict Mypy: **passed**,
  79 Python files.
- Locked dependency check and `git diff --check`: **passed**.
- Isolated sdist/wheel build: **passed**, wheel built from sdist.
- Official Gymnasium checker and prior static/manual/follow/traffic/perception/
  environment regressions remain successful in the full suite.
- Headless viewer script: rule-based seed 10000, east->north, **success at 23.1 s**,
  return **99.82418418095442**.

Initial lint/type checks found line formatting and Optional mean/SE annotations
at the chart boundary; these were corrected before final checks. Scenario mapping
was made subset/order-independent before the final replay. No unresolved errors
remain. Test durations are verification timings, not simulator performance claims.

### Installed package outside the checkout

A temporary Python 3.12 environment installed the built wheel. Core traffic,
baseline policy imports, seed generation, and statistics passed without Gymnasium,
Pygame, Matplotlib, or PyTorch installed. After installing only the env extra,
matched evaluation and JSON/CSV/Markdown export passed without graphics/plotting.
Requested plotting without Matplotlib raised the documented eval-extra hint.

After installing render/eval extras and pytest 9.2.0, tests/scripts/pyproject.toml
were copied outside the checkout. `python -I -m pytest -q` ran against installed
code with DISPLAY, WAYLAND_DISPLAY, and PYTHONPATH removed:
**380 passed in 14.82 s**, no skips or failures. The installed evaluation script
also produced JSON/CSV/Markdown and a valid PNG for a short two-policy smoke run.
The temporary environment was removed after verification.

CI now installs the eval extra for development checks and exercises installed
headless evaluation after installing only Gymnasium. Remote Linux/Windows CI,
Python 3.13–3.14, and a physical interactive display were not executed here.
The existing human renderer uses SDL dummy in tests. The baseline viewer script
also completed a 0.1 s episode with SDL dummy successfully.

## Actual measured baseline results

Configuration: 12 scenes per policy, all distinct-arm routes, environment seeds
10000–10011, policy seeds 1010000–1010011, 40 m access straights, 60 s horizon,
three initial background cars, 0.25 vehicles/s arrivals, 16-car capacity,
30/5 Hz physics/policy, default 32-ray LiDAR, and no sensor noise. These are fixed
policies, not learned models. No tuning was performed after looking at these seeds.

| Policy | Success | Contact | Off-road | Timeout | Return mean (SE) | Successful travel time, s (n) |
| --- | --- | --- | --- | --- | --- | --- |
| Random | 0/12 (0%) | 0/12 | 0/12 | 12/12 | -4.669316 (0.031605) | undefined (0) |
| Rule-based, privileged | 11/12 (91.67%) | 1/12 | 0/12 | 0/12 | 82.895638 (16.668260) | 28.333333 (11) |

Success 95% Wilson intervals: random **[0%, 24.2494%]**, rule-based
**[64.6120%, 98.5135%]**. Paired rule-minus-random return mean is
**87.56495496498214**, SE **16.657579404298506**, n=12. These are descriptive
small-suite results, not statistically certified safety or a trained-policy result.

| Policy | Mean wait, s | Pooled speed, m/s | Mean absolute acceleration, m/s² | Mean absolute jerk, m/s³ |
| --- | --- | --- | --- | --- |
| Random | 31.311111 | 0.350667 | 1.440000 | 13.595833 |
| Rule-based, privileged | 0.000000 | 5.227608 | 0.195161 | 0.216846 |

Both policies had zero recorded overspeed time, longitudinal unsafe-headway time,
and yield-violation episodes in this suite. Neither had a finite closing-route-
leader TTC estimate. These metrics do not measure crossing-traffic collision risk;
zero longitudinal headway cost is not proof of no contact.

The rule-based failure is seed **10011**, south->west, **20.366666666666667 s**,
return **-100.4538067231028**. It has one reported ego swept
contact flagged conservative and **zero endpoint SAT overlaps**. The report
retains the environment's collision termination and records both facts. This
does not establish that the candidate is a false positive, since endpoint-only
testing cannot exclude between-tick contact. No driver or safety threshold was
changed to improve the result.

The random policy's negative mean requested acceleration and speed-zero clamp
help explain its long waits and timeouts. Its lack of observed contacts does not
make it an efficient driving policy.

### Replay and provenance

All **24 complete episode records** and all summary objects reproduced exactly
on the second full evaluation. The final replay metadata matches current package
sources. The final report's Python-source SHA-256 is:

```text
af804586f49a55c2232c27edb46b3a8e36f100550313f869f0e9adb8dd216747
```

Both generated charts were opened and visually inspected. The final chart places
count labels above confidence bars and shows meaningful uncertainty without
clipping. Export tests validate valid PNG dimensions and finite/null JSON values.

## Limits, commit, and next phase

Only one seed per route was measured here; use larger held-out manifests for
broader comparisons. The rule policy has privileged state; future local actors
do not. Fixed discrete acceleration differs from background continuous feedback.
Existing conservative rotating sweeps/tessellated road coverage remain unchanged.
No global traffic throughput/congestion metrics, learning performance, optical
sensor calibration, collision response, or safety guarantees are claimed.

Suggested commit message (used for the verified implementation):

```text
feat: add reproducible matched baseline evaluation
```

Next: Phase 7 custom DQN, replay buffer, target network, Bellman updates,
exploration, checkpoints, TensorBoard, smoke training, and matched baseline
evaluation. Phase 7 has not started. Stop for explicit user approval first.
