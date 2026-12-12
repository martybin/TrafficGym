# Custom DQN: mathematics, training, and saved-policy use

Phase 7 implements DQN directly in PyTorch over the existing single-agent task.
It does not wrap another simulator or delegate learning to Stable-Baselines3.
The engine, traffic, observations, rewards, and safety thresholds are unchanged.
No PPO or later-phase component is introduced.

## Install, train, evaluate, and watch

In this project's isolated environment:

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --locked
uv run --locked python scripts/train_dqn.py --steps 20000 --output runs/dqn
uv run --locked python scripts/evaluate_dqn.py --checkpoint runs/dqn/last.pt --output artifacts/dqn-evaluation
uv run --locked python scripts/dqn_demo.py --checkpoint runs/dqn/last.pt
uv run --locked tensorboard --logdir runs/dqn/tensorboard
```

The viewer opens the existing Pygame window with greedy learned actions. Add
`--headless` for JSON without a window. `--seed 10011` selects that exact evaluation
scene/route. Training itself is headless; TensorBoard and viewing are separate.
The learner defaults to CPU with one PyTorch thread during training; the tiny
network and Python simulator do not require a GPU. `--device cuda` requests CUDA
explicitly and errors if unavailable; `--device auto` probes an actual CUDA tensor
operation and otherwise chooses CPU. Auto selection is availability-based, not
a throughput benchmark. Device portability does not imply identical CPU/GPU runs.

PyTorch and TensorBoard are optional train dependencies. The lockfile uses the
PyPI distribution; Linux CUDA runtime wheels may be large even for CPU execution.
No machine CUDA toolkit or driver is installed or modified. Preserve an existing
compatible CUDA-enabled environment: pip can install the editable package's
train extra without requesting an upgrade, and Python or `uv run --no-sync`
can execute it without re-resolving a custom installation. Check the official
[installation selector](https://pytorch.org/get-started/locally/) for custom setups.

Output directories must be new or empty to protect existing models/logs. Training
produces `last.pt`, `training.json`, `episodes.csv`, and TensorBoard event files.
All live under ignored runs/checkpoints/artifacts paths and are never committed.
`--no-tensorboard` disables only event logging. The fixed baseline scripts remain
available without PyTorch.

## Local input and Q-network

The encoder concatenates, in explicit order: ego, neighbors flattened row-wise,
neighbor mask, LiDAR, and LiDAR mask. This order is independent of dictionary
ordering and is not assumed to be Gymnasium FlattenObservation's ordering.
Float32 normalized features are retained, boolean masks become 0/1 floats, and
shape/dtype/finiteness/range are checked. Default input length is
28 + 8*6 + 8 + 32 + 32 = 148; output length is four actions. The default MLP is
148 -> 128 -> ReLU -> 128 -> ReLU -> 4. There is no dropout, batch normalization,
privileged traffic state, yield oracle, or global critic input.

The actor's environment argument exists only to satisfy the shared policy
protocol; it is not read. Evaluation uses epsilon=0 and does not advance replay,
exploration RNG, optimizer, or training counters. Feed-forward local sensing is
partially observable, so this is not a proof of a Markov state representation.

## Bellman update and time limits

Q_theta(s,a) estimates discounted return. A replay item stores state, action,
raw aggregate reward, actual next state, terminated, truncated, and discount.
For elapsed action time delta_t and nominal policy interval T=1/f_policy:

```text
discount = gamma ** (delta_t / T)
y = r + discount * (1 - terminated) * max_a Q_target(next_state, a)
TD error = y - Q_online(state, action)
loss = mean(Huber(TD error, delta=1))
```

Gamma defaults to 0.99 per nominal policy interval, not per physics tick.
Full six-tick actions at 30/5 Hz use gamma; a three-tick timeout uses sqrt(gamma).
Terminated success/contact/off-road never bootstraps. External time truncation
does bootstrap from the genuine last observation. Both flags end collection for
that episode, and reset occurs only after the transition has been stored.
The environment's undiscounted within-action reward sum is used directly;
no per-tick reward reweighting, clipping, or hidden rescaling is applied.

Uniform replay samples without replacement using a buffer-local NumPy RNG.
The ring buffer owns float32 copies, retains both flags, and evicts old entries
at capacity. It validates finite representable rewards, actions, discounts, and
restored array shapes/dtypes/cursors. Defaults: capacity 50000, batch size 64,
warmup 512 collected transitions, one gradient update every four collected steps.

The target network is a separate frozen copy initialized from online weights.
Targets use no autograd. Adam learning rate is 0.001. After backpropagation,
global L2 gradient norm is clipped to 10; the pre-clip norm is logged. Nonfinite
loss/gradient fails explicitly. Target weights copy online every 500 optimizer
updates, not 500 simulation ticks. This is vanilla DQN, not Double/Dueling DQN.

Epsilon decreases linearly from 1 to 0.05 over 10000 collected policy transitions
and stays at 0.05. Random exploration uses a local Python RNG. Network
initialization temporarily seeds/restores the CPU generator without changing
global traffic or CUDA RNG streams. Reproducibility is verified in the tested
CPU setup, not guaranteed across devices, versions, or BLAS implementations.

## Training scenarios and budget boundaries

Default scenario seeds 0–9 cycle as episodes begin, using the environment's
seeded route/background generation. They are distinct from reserved evaluation
seeds 10000–10011; overlap is rejected. The network/exploration seed defaults
to 42 and is a different purpose from scenario seeds. No held-out evaluation
episode is inserted into replay, used for gradients, or used to select checkpoints.
Default training uses 40 m access roads, a 60 s horizon, three initial background
cars, 0.25 vehicles/s arrivals, and unchanged observations/rewards/safety.

`--steps` is the number of additional collected policy transitions. A budget
ending mid-episode records `collector_cutoff`, not a fabricated environment
timeout or task failure. Its last replay item keeps the actual flags and next
state. Partial returns are logged separately from completed-episode success.
Longer training is a user-controlled experiment; this phase does not automatically
extend training until a favorable evaluation result appears.

## Checkpoint contract and resume

`last.pt` uses a versioned tensor/primitive payload loaded with
`torch.load(..., weights_only=True, map_location="cpu")`. It contains:

- Online/target weights, Adam state, replay contents and sampling RNG.
- Exploration RNG, collected-step and optimizer-update counters.
- Algorithm configuration, observation dimensions and feature-order signature.
- Environment configuration, training seed manifest, and next episode index.
- Package/dependency/source provenance and an explicit collector-resume description.

Writes use a temporary file followed by atomic replacement. Version/schema,
state-dictionary shapes, weight finiteness, replay arrays, and counters are
checked on restore. This is not arbitrary object unpickling. Checkpoints should
still be treated as data from the producer rather than executed Python code.

```bash
uv run --locked python scripts/train_dqn.py --resume runs/dqn/last.pt --steps 5000 --output runs/dqn-resumed
```

Resume preserves learner state, epsilon schedule, and recorded configuration.
It begins a fresh seeded episode at the saved cursor; it does not restore the
mid-episode simulator, sensor RNG state, or partial return. Consequently resumed
rollout trajectories are not claimed bit-identical to an uninterrupted collector.
Identical next replay samples/optimizer updates after learner restore are tested.
Choose a fresh output directory for resume. CLI configuration overrides are
rejected on resume; steps/device/output and event logging may be chosen.

## Logs and matched evaluation

TensorBoard records training loss, absolute TD error, gradient norm before clip,
epsilon, replay population, and completed episode return/success. Partial return
uses a separate collector tag. JSON records exact configuration, seeds, device,
steps/updates, first/last sampled losses, episodes, and code/dependency metadata.
Loss decrease alone is not evidence of policy competence.

Evaluation loads frozen greedy weights and evaluates DQN, random, and privileged
rule-based policies on the same held-out initial scenes under the checkpoint's
environment configuration. It reruns baselines instead of comparing different
road lengths or horizons to cached Phase 6 metrics. Training-seed leakage is
rejected, including for custom evaluation ranges. No network update occurs.

The existing JSON/CSV/Markdown/PNG reporting adds DQN labels, checkpoint SHA-256,
training step/update counts, and paired DQN-minus-baseline return estimates.
The legacy rule-minus-random estimate is preserved. All failure outcomes enter
denominators; conservative contacts and exact endpoint overlaps remain distinct.
Use `--policy dqn` for DQN-only evaluation and `--no-plot` for data-only output.

See [evaluation contracts](evaluation.md), the official
[DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html),
[serialization semantics](https://docs.pytorch.org/docs/2.15/notes/serialization.html),
and [TensorBoard API](https://docs.pytorch.org/docs/2.15/tensorboard.html).
Actual smoke training, test counts, measured outcomes, and limitations are in
[the Phase 7 verification report](phase-7-verification.md).
