# Phase 8 implementation and verification

Date: 2026-12-13 (Asia/Tehran). Status: implementation, smoke training, and
matched reference evaluation verified; awaiting approval before Phase 9.
Neither short-trained PPO policy demonstrates driving competence.

## Starting point and scope

The user approved progression from Phase 7. The repository was clean at
`ab56428`. Existing instructions, roadmap, code/tests, and original project brief
were reviewed. Baseline rerun: **403 passed in 17.54 s**.

Phase 8 adds custom single-agent PPO and an independently trained SB3 reference.
The simulation, observations, physical actions, reward, steering, background
drivers, and safety thresholds were preserved. No multi-agent, curriculum,
continuous-control, or later-phase module was added. The standing local-commit
instruction applies after verification. No push/publication/release occurred.

## Implementation and decisions

- Separate local-observation categorical actor and scalar critic, 148 input
  features, two 64-wide Tanh layers per head, orthogonal initialization, 27717
  trainable parameters. Actor sampling/shuffling use local RNGs.
- Owned on-policy rollouts, stored old log probabilities/values, actual next
  values, duration-scaled gamma/lambda, and distinct bootstrap/trace masks.
  Timeouts bootstrap but terminate GAE traces; task terminals do neither.
- Clipped surrogate objective, raw-GAE critic targets, per-minibatch advantage
  normalization, entropy regularization, Adam, gradient clipping, optional KL
  stopping, partial rollout updates, and finite-value guards.
- TensorBoard/JSON/CSV logs, atomic schema-checked tensor/primitive checkpoints,
  optimizer/RNG restoration, and fresh-episode resume after consuming rollouts.
- Optional SB3 2.9.2 comparison using the identical encoded observation/action
  spaces and explicit training-seed reset schedule. SB3 retains true final
  observations through autoreset. Unsupported fractional-horizon discount parity
  and nondivisible SB3 rollout budgets are rejected.
- Train, frozen-evaluation, and saved-policy viewer scripts; matched budgets,
  configurations, seed pools, paired comparisons, and file hashes in reports.
- Shared device/configuration helpers preserve prior DQN import paths and real
  checkpoint behavior. Baseline and DQN APIs remain usable.

Equations, averaging conventions, assumptions, commands, and comparison limits
are in [ppo.md](ppo.md). Matching settings does not imply identical weight
initialization, stochastic samples, numerical arithmetic, or training trajectories.

## Files

Created:

```text
src/trafficgym/agents/ppo.py
src/trafficgym/training/device.py
src/trafficgym/training/environment.py
src/trafficgym/training/ppo_config.py
src/trafficgym/training/rollout.py
src/trafficgym/training/ppo_trainer.py
src/trafficgym/training/sb3_comparison.py
scripts/train_ppo.py
scripts/evaluate_ppo.py
scripts/ppo_demo.py
tests/unit/test_gae.py
tests/training/test_ppo.py
tests/training/test_sb3_comparison.py
docs/ppo.md
docs/phase-8-verification.md
```

Modified: src/trafficgym/agents/dqn.py and training/trainer.py (compatible helper
extraction), evaluation/runner.py and reporting.py, pyproject.toml, uv.lock,
.github/workflows/ci.yml, AGENTS.md, CONTRIBUTING.md, README.md, ROADMAP.md, and
CHANGELOG.md. Version stays 0.0.1. Models, logs, evaluation outputs, images,
environments, and built distributions remain ignored local artifacts.

## Dependencies and environment

Linux CPython 3.12.15, unchanged PyTorch **2.15.0+cu132** / CUDA build 13.2,
TensorBoard 2.22.0, Gymnasium 1.4.0, NumPy 2.5.5, Shapely 2.2.0,
Matplotlib 3.11.2, pygame-ce 2.5.8, pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2,
build 1.6.1, and isolated Hatchling 1.33.0 builds.

Only optional Stable-Baselines3 **2.9.2** was added for comparison. Its metadata
permits Gymnasium <2, NumPy <3, and PyTorch <3, matching existing installations;
no working PyTorch/CUDA package or system driver/toolkit was replaced. CPU is the
default for the measured runs. Custom PPO also loaded the CPU checkpoint onto
the available RTX 5070 Laptop GPU, performed restored-optimizer updates, and
saved/reloaded to CPU with exactly matching saved parameters. This is a portability
check, not a GPU training benchmark or cross-device determinism claim.

## Commands and actual verification

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked python -m build
uv lock --check
git diff --check
uv run --locked python scripts/train_ppo.py --steps 5120 --output runs/ppo-phase8
uv run --locked python scripts/train_ppo.py --implementation sb3 --steps 5120 --output runs/sb3-phase8
uv run --locked python scripts/evaluate_ppo.py --checkpoint runs/ppo-phase8/last.pt --sb3 runs/sb3-phase8/model.zip --output artifacts/ppo-phase8-evaluation
uv run --locked python scripts/ppo_demo.py --checkpoint runs/ppo-phase8/last.pt --headless
uv run --locked python scripts/train_ppo.py --resume runs/ppo-phase8/last.pt --steps 4 --output runs/ppo-phase8-resume --no-tensorboard
```

- New GAE/PPO/SB3 tests: **16 passed in 7.15 s**.
- Full local suite: **419 passed in 23.05 s**, no skips or failures.
- Strict Mypy: **passed**, 103 Python files. Ruff lint/format: **passed**.
- Locked dependency and Git whitespace checks: **passed**.
- Isolated sdist and wheel build: **passed**, wheel built from sdist.
- Fresh installed wheel outside the checkout: **419 passed in 52.93 s**, no
  skips/failures, with isolated Python and DISPLAY/WAYLAND_DISPLAY/PYTHONPATH removed.
- Before optional dependencies were installed, core traffic worked without
  Gymnasium/PyTorch/Pygame/SB3. Installed full extras then exercised real custom
  and SB3 updates, checkpoint/event/CLI tests, and an additional four-policy
  installed-script comparison producing valid JSON/CSV/Markdown/PNG.
- Prior core, traffic, safety, rendering, Gymnasium, rewards, baseline, and DQN
  tests remain successful. The unmodified Phase 7 checkpoint/viewer reproduced
  its prior seed-10000 evaluation record exactly after helper extraction.

Tests verify numerical GAE without timeout/reset leakage, actual final-state
bootstrapping, rollout-tail bootstrapping, owned/consumed batches, surrogate loss
values and clipped gradients, categorical probability/entropy against PyTorch,
actor/critic parameter changes, gradient norms, KL stopping before update,
local/global CPU RNG behavior, optimizer/shuffle/sample restoration, deterministic
small CPU training, partial-budget records, TensorBoard events, seed separation,
SB3 terminal_observation/reset handling, and actual train/evaluate/viewer CLIs.

Initial checks found ordinary format/type details. PyTorch's categorical log_prob
and entropy methods lacked annotations in this build; the equivalent stable
log-softmax/gather/sum equations are implemented explicitly and checked against
the distribution implementation. Type guards clarify SB3's array/dict/tuple
observation union in tests. No unresolved errors remain.

Remote CI, Windows/Python 3.13–3.14, and physical interactive display operation
were not run locally. CI is configured for CPU tests and installed PPO/SB3 smoke
training. Timings are verification timings under local load, not throughput claims.

## Fixed-budget actual training

The budget **5120 policy transitions per learner** was declared before examining
held-out results. Both used the same environment: 40 m access straights, 60 s
horizon, three initial background vehicles, 0.25 vehicles/s arrivals, capacity
16, 30 Hz physics / 5 Hz policy, default sensors/rewards, and no noise. Training
scenario seeds 0–9 cycle; learner seed is 42. Neither used evaluation data.

Settings: separate (64,64) Tanh heads, Adam lr=0.0003 / eps=1e-5,
gamma=0.99, lambda=0.95, rollout=256, batch=64, epochs=10, clip=0.2,
value coefficient=0.5, entropy coefficient=0.01, gradient norm limit=0.5,
target KL=0.03. No reward/observation normalization wrapper, shield, curriculum,
or per-learner map simplification was introduced.

Custom PPO actual results:

```text
collected transitions=5120, consumed rollouts=20, optimizer updates=800
completed training episodes=17, all timeout; additional collector segment=1
first rollout mean value loss=0.01532079337630421
last rollout mean value loss=0.0003287657033069991
first rollout entropy=1.3809863954782486
last rollout entropy=1.1062498211860656
last rollout approximate KL=0.009764409251511097
last rollout clip fraction=0.141015625
KL early-stop rollouts=0
```

SB3 collected exactly **5120** transitions and completed **17** episodes:
16 timeouts and one collision. The collision occurred on training seed 4 at
49.53333333333333 s, return -103.78631397142018. The final partial return was
-0.7458735619821919 and is not labeled a completed episode. No success was seen
by either learner during training. Different trajectories/episode durations
naturally alter seed exposure under the same transition budget.

Custom resume actually continued to **5124 transitions / 810 optimizer updates /
21 consumed rollouts**, using a fresh episode and a final partial rollout.
Tests reproduce small CPU training and exact learner continuation; the full
5120-step experiments were each executed once, without retrying for better scores.

## Frozen held-out comparison: actual outcomes

Evaluated 12 scenarios per policy, **48 total**, environment seeds 10000–10011,
all distinct-arm routes, identical checkpoint environment settings, deterministic
actions for both learned policies, no updates or tuning on these outcomes.

| Policy | Success | Contact | Off-road | Timeout | Return mean (SE) |
| --- | --- | --- | --- | --- | --- |
| Random | 0/12 | 0/12 | 0/12 | 12/12 | -4.669316 (0.031605) |
| Rule-based, privileged | 11/12 | 1/12 | 0/12 | 0/12 | 82.895638 (16.668260) |
| Custom PPO, local | 0/12 | 0/12 | 0/12 | 12/12 | -3.000000 (0.000000) |
| SB3 PPO, local | 0/12 | 0/12 | 0/12 | 12/12 | -3.000000 (0.000000) |

Both PPO policies remained stationary: speed/distance zero, waiting time
approximately 60 s in every episode. Custom PPO chose action 0 (maintain) 300
times per episode; SB3 chose action 2 (brake) 300 times. From zero initial speed,
both produce zero realized acceleration, and only the time cost accumulates.
Thus equal returns do not mean identical policies or proof of algorithm equivalence.
Zero contacts for a parked car is not evidence of learned safe navigation.

Both learned success Wilson intervals are **[0%, 24.2494%]**. Their paired
custom-minus-SB3 return mean and SE are zero on this suite. Each has a return
advantage over random of **1.6693164930793398** (SE **0.03160525141869391**), but
this is not task improvement: neither arrives. Each minus-rule-based return is
**-85.8956384719028** (SE **16.668260040654495**). Successful PPO travel times are
undefined, not zero. Constant observed returns do not establish population certainty.

Baseline aggregate results reproduce prior measurements. The rule-based failure
retains its conservative swept contact with zero endpoint overlaps; it is not
silently discarded or proved a false positive by endpoint testing.

The actual saved-policy viewer on seed 10000 exactly reproduced the custom PPO
record: timeout at 60 s, return -2.99999999999998, distance zero. The exported
four-policy chart was opened and visually inspected. Full reports remain in
ignored artifacts/ppo-phase8-evaluation.

## Provenance and saved local models

Both training runs and evaluation report the same package-source SHA-256:

```text
90dff2e86309cf684897e8b0a68c11e048776ed8858505605c8408d1a5cf2f21
```

Custom checkpoint `runs/ppo-phase8/last.pt`: **354768 bytes**, SHA-256:

```text
63964b4d7dc712204b192dbfc2cda6c5ba155ead9488008a110f7b7db0c3e571
```

SB3 checkpoint `runs/sb3-phase8/model.zip`: **366614 bytes**, SHA-256:

```text
fbbdf03c2a98d5b2eb0d9f8ba863d80a990f478fdefc09e685afa215f0a50acb
```

The GPU portability check used a temporary checkpoint, not either evaluated file.
Models and generated experiment artifacts are not committed; commands/configs,
measured summaries, code, tests, and documentation are committed.

## Interpretation, commit, and next phase

The PPO implementation and comparison pipeline function, but this short run
learned an undesirable stationary policy rather than roundabout driving.
Neither training run observed a destination success. More training coverage,
credit-assignment/reward diagnostics, and separate validation experiments may be
needed. This is not a causal ablation, a scientific multi-seed performance claim,
or a reason to tune on the already observed held-out seeds. No automatic retraining
or reward changes were performed after evaluation.

Additional limits: feed-forward partial observations, one learner seed, ten
training scenario seeds, conservative safety sweeps, finite road portals,
fresh-episode custom resume, and restricted SB3 horizon/budget parity.

Commit message:

```text
feat: add custom PPO and matched SB3 comparison
```

Next planned phase: Phase 9 PettingZoo Parallel environment with simultaneous
actions, multiple learning vehicles, per-agent observations/rewards, masks, and
multi-agent tests. It has not started; explicit user approval is required first.
