# Phase 7 implementation and verification

Date: 2026-12-12 (Asia/Tehran). Status: implementation and smoke experiment
verified; awaiting explicit user approval before Phase 8. The saved smoke policy
does not yet demonstrate reliable driving.

## Starting point and scope

The user approved progression from Phase 6. The repository was clean at
`0c81d51`. Rules, roadmap, existing implementation/tests, and original brief were
reviewed. Baseline rerun: **380 passed in 9.65 s**. Phase 7 implements custom DQN
and actual smoke training/evaluation; no PPO or later phase is implemented.
Code is committed after verification under the user's standing instruction.
No push, publication, or release was performed.

## Implementation and decisions

- Stable local observation encoding, explicit feature order/masks, default 148
  float32 inputs, and a 128/128 ReLU MLP with four outputs and 36100 parameters.
  The greedy actor never reads the environment argument or privileged traffic.
- Seeded uniform replay with owned arrays, separate terminated/truncated flags,
  actual final observations, and elapsed-time discount gamma**(elapsed/policy_dt).
  Timeouts bootstrap; task terminals do not.
- Vanilla DQN with frozen target weights, Huber loss, Adam, gradient norm clipping,
  epsilon-greedy exploration, warmup/update frequencies, and hard target copies.
- Real training collection, completed/partial episode records, JSON/CSV logs,
  TensorBoard losses/TD error/gradient norms/epsilon/replay/return/success.
- Versioned atomic tensor/primitive checkpoints with model, target, optimizer,
  replay, local RNGs, counters, observation/action schema, and configuration.
  Loading uses weights_only=True. Resume starts a fresh episode at the saved
  scenario cursor and does not claim exact mid-episode simulator restoration.
- Saved-policy viewer, frozen evaluation against matched baselines, checkpoint
  provenance, and paired DQN-minus-baseline return summaries. Existing baseline
  APIs/results and the legacy paired statistic remain available.
- Optional train dependencies, CPU default, runtime CPU/CUDA/auto selection.
  Core simulation, observations, rewards, drivers, and geometry are unchanged.

Equations, defaults, units, checkpoint/resume limits, commands, and references are
in [dqn.md](dqn.md). No imitation data, safety shield, curriculum, or change in
reward weights was used to improve results.

## Files

Created:

```text
src/trafficgym/agents/dqn.py
src/trafficgym/training/__init__.py
src/trafficgym/training/config.py
src/trafficgym/training/observations.py
src/trafficgym/training/replay.py
src/trafficgym/training/trainer.py
scripts/train_dqn.py
scripts/evaluate_dqn.py
scripts/dqn_demo.py
tests/unit/test_dqn_replay.py
tests/training/test_dqn.py
docs/dqn.md
docs/phase-7-verification.md
```

Modified: src/trafficgym/evaluation/runner.py and reporting.py, pyproject.toml,
uv.lock, .github/workflows/ci.yml, AGENTS.md, CONTRIBUTING.md, README.md,
ROADMAP.md, and CHANGELOG.md. Version stays 0.0.1. Models, event files, run data,
charts, environments, and distributions remain ignored local artifacts.

## Dependencies and hardware actually checked

Project environment initially contained no PyTorch or TensorBoard. Installed
optional PyPI dependencies in the project .venv: PyTorch **2.15.0+cu132**
(distribution metadata 2.15.0), CUDA runtime **13.2**, TensorBoard **2.22.0**.
CPython 3.12.15, NumPy 2.5.5, Gymnasium 1.4.0, Shapely 2.2.0, Matplotlib 3.11.2,
pygame-ce 2.5.8, pytest 9.2.0, Ruff 0.17.6, Mypy 1.20.2, build 1.6.1,
and isolated Hatchling 1.33.0 were used. No existing CUDA-enabled project PyTorch
was replaced, and no system toolkit or driver was changed.

NVIDIA RTX 5070 Laptop GPU, capability **12.0**, driver **595.112.07** was detected.
CUDA availability was true. Actual CUDA tensor computation and a network/Adam
update passed, not only nvidia-smi detection. A CPU-trained learner checkpoint
loaded on CUDA, performed another optimizer update with restored Adam/replay,
saved, and round-tripped to CPU with exactly matching saved parameters.
The main smoke runs used CPU and one PyTorch thread. No CPU/GPU speed comparison
or cross-device training determinism is claimed.

CUDA wheel downloads were substantial. A separate attempt to reach the official
CPU-wheel index timed out after retries; that attempt is not reported as a CPU
wheel test. CPU execution and full tests passed using the installed CUDA-capable
PyPI build. The separate temporary CPU environment did not change the project.

## Commands and actual verification

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked python -m build
uv lock --check
git diff --check
uv run --locked python scripts/train_dqn.py --steps 5000 --epsilon-decay-steps 4000 --output runs/dqn-phase7
uv run --locked python scripts/evaluate_dqn.py --checkpoint runs/dqn-phase7/last.pt --output artifacts/dqn-phase7-evaluation
uv run --locked python scripts/dqn_demo.py --checkpoint runs/dqn-phase7/last.pt --headless
uv run --locked python scripts/train_dqn.py --resume runs/dqn-phase7/last.pt --steps 4 --output runs/dqn-phase7-resume-check --no-tensorboard
```

- New DQN/replay tests: **23 passed in 10.35 s**.
- Final full local suite: **403 passed in 19.67 s**, no skips or failures.
- Strict Mypy: **passed**, 90 Python files. Ruff lint/format: **passed**.
- Dependency lock and Git whitespace checks: **passed**.
- Isolated sdist/wheel build: **passed**, wheel built from sdist.
- Fresh wheel outside the checkout: **403 passed in 21.60 s**, isolated Python
  mode, DISPLAY/WAYLAND_DISPLAY/PYTHONPATH removed, copied tests/scripts.
- Before optional dependencies were installed in that temporary environment,
  core traffic, fixed policy imports, and data-only evaluation worked without
  PyTorch/Matplotlib/Pygame. Full training extras were then installed, exercising
  actual installed DQN updates/checkpoint continuation/TensorBoard/CLI tests.
- Existing CLI, rendering, safety, observation, reward, traffic, Gymnasium checker,
  and baseline regression tests remain successful.

Initial tests caught a NumPy weak-scalar overflow warning in the large-reward
guard; comparison now uses a Python float bound before float32 storage. Strict
typing caught the unannotated Tensor.backward method in this PyTorch version;
the typed torch.autograd.backward entry point performs the same operation.
The completed repeated training runs verified identical numerical results.
No unresolved test/type errors remain. Timing is verification timing, not a
simulation/training performance benchmark.

Tests cover exact terminal/timeout Bellman values, half-interval discounts,
replay ownership/eviction/RNG restoration, target synchronization, online-weight
changes, bounded gradients, frozen target gradients, exploration determinism,
CPU RNG restoration, schema/version rejection, optimizer continuation,
TensorBoard scalar events, seed leakage guards, genuine collector cutoffs,
CPU fallback, deterministic CPU training, and train/evaluate/viewer CLIs.

Remote CI, Windows/Python 3.13–3.14, and physical graphical interaction were not
run locally. CI includes training dependencies, CPU tests, and an installed-wheel
train/restore smoke check. Human rendering continues to use the previously tested
Pygame adapter and SDL dummy tests; the saved-policy headless viewer was executed.

## Actual smoke training

Fixed budget declared before evaluation: **5000 collected policy transitions**,
default 128/128 network, gamma=0.99, Adam lr=0.001, replay capacity 50000, batch
64, warmup 512, update frequency 4, target interval 500 optimizer updates,
gradient clip 10. Epsilon decay was explicitly set to **4000** for this smoke
run; the normal CLI default remains 10000. No held-out result selected a checkpoint.

Environment: 40 m access straights, 60 s horizon, three initial background cars,
0.25 vehicles/s arrivals, 16-car capacity, 30/5 Hz physics/policy, default 32-ray
LiDAR, no sensor noise, and the original reward/safety settings. Training scenario
seeds **0–9** cycle; network/exploration seed **42**. Evaluation seeds are separate.

Actual final run:

```text
device=cpu, PyTorch threads=1
collected transitions=5000, optimizer updates=1123, replay size=5000
first sampled Huber loss=0.003625690471380949
last sampled Huber loss=0.0003208709822501987
completed episodes=21: success=4, collision=5, offroad=2, timeout=10
unfinished collector segment=1 (not counted as a terminal/timeout episode)
```

First/last sampled losses are not a smoothed convergence measure. Four training
successes under epsilon-greedy exploration do not imply good greedy generalization.
Two independent 5000-step runs reproduced all episode records and online/target
parameters exactly in the tested CPU setup. The first run preceded the typed
backpropagation spelling correction; the final run and model use current code.

The saved local checkpoint is `runs/dqn-phase7/last.pt`, **6605492 bytes**.
Final training/evaluation source SHA-256:

```text
8527545b699fd58b98b48f57cfd1ae965a8bcc132490ae75a27b7e5463ed4320
```

Checkpoint SHA-256:

```text
13b434b1d024efb28c989ae8c417bf4e5bda905f5d94991fe32b38b956777939
```

The actual resumed CLI run continued to **5004 transitions / 1124 updates** in a
new output directory. It intentionally started a fresh episode. The CPU/CUDA
portability check used a separate temporary checkpoint, not the evaluated model.

## Actual frozen matched evaluation

Evaluated 12 episodes per policy, **36 total**, on seeds **10000–10011**, all
distinct-arm routes, using the checkpoint's unchanged environment configuration.
DQN epsilon was zero; no gradients, replay insertion, parameter updates, or
hyperparameter changes followed inspection of the held-out results.

| Policy | Success | Contact | Off-road | Timeout | Return mean (SE) |
| --- | --- | --- | --- | --- | --- |
| Random | 0/12 | 0/12 | 0/12 | 12/12 | -4.669316 (0.031605) |
| Rule-based, privileged | 11/12 | 1/12 | 0/12 | 0/12 | 82.895638 (16.668260) |
| DQN, local observations | 0/12 | 0/12 | 11/12 | 1/12 | -47.770208 (3.759858) |

DQN success 95% Wilson interval: **[0%, 24.2494%]**. Paired DQN-minus-random
return: **-43.10089124606242**, SE **3.756802121489181**. DQN-minus-rule-based:
**-130.66584621104454**, SE **16.744624180236872**. Baseline outcomes/returns
reproduced the Phase 6 measured values. The one rule-based contact remains a
conservative swept candidate with zero endpoint overlaps, not a silently
discarded failure or a proven false positive.

The DQN usually chose acceleration for 25–28 decisions and went off-road around
5.83–5.97 simulated seconds; seed 10005 timed out instead. Pooled overspeed
exposure was **34.8339%**. These observations indicate poor speed selection in
this learned snapshot; they are not an ablation proving one unique cause.
No successful DQN travel time exists, so it remains null. Low longitudinal
unsafe-headway time does not measure crossing-traffic/road-boundary safety.

The saved-policy viewer on seed 10000 reproduced that evaluation record exactly:
offroad at **5.833333333333333 s**, return **-51.454934387157756**. The generated
three-policy chart was opened and visually inspected. Full episode records,
components, uncertainty, source/dependency metadata, and checkpoint identity are
in ignored artifacts/dqn-phase7-evaluation JSON/CSV/Markdown/PNG outputs.

## Interpretation, commit, and next phase

The implementation demonstrably collects, updates, saves, restores, evaluates,
and displays a learned DQN. The fixed smoke policy **has not learned reliable
driving and underperforms the measured baselines**. Passing unit tests and a
small final TD loss do not establish task success. More training/validation may
be needed, with a separate tuning set rather than using these held-out outcomes
to select a favorable run. No automatic retraining-until-success was performed.

Other limits: feed-forward partial observations, vanilla-DQN overestimation,
ten training scenario seeds, a single learner seed, sparse destination rewards,
conservative sweep termination, no physical actuator smoothing, and fresh-episode
collector resume. The phase does not establish safety or scientific multi-seed
training superiority.

Commit message:

```text
feat: implement custom DQN training and matched evaluation
```

Next planned phase: Phase 8 PPO with actor/critic, rollouts, GAE, clipped losses,
correct timeout handling, training, and baseline comparison. Phase 8 has not
started; explicit approval of Phase 7 is required first.
