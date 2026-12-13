# Custom PPO and a matched Stable-Baselines3 reference

Phase 8 adds single-agent categorical PPO over the unchanged roundabout task.
Only longitudinal actions are learned; steering remains per-tick Pure Pursuit.
There is no multi-agent API, MAPPO critic, curriculum, or continuous control.
The custom implementation does not use Stable-Baselines3 for its updates.

## Install, train, compare, and watch

```bash
uv sync --extra dev --extra render --extra env --extra eval --extra train --extra compare --locked
uv run --locked python scripts/train_ppo.py --steps 5120 --output runs/ppo
uv run --locked python scripts/train_ppo.py --implementation sb3 --steps 5120 --output runs/sb3-ppo
uv run --locked python scripts/evaluate_ppo.py --checkpoint runs/ppo/last.pt --sb3 runs/sb3-ppo/model.zip --output artifacts/ppo-comparison
uv run --locked python scripts/ppo_demo.py --checkpoint runs/ppo/last.pt
uv run --locked tensorboard --logdir runs/ppo/tensorboard
```

Custom PPO needs the existing train extra. The optional compare extra adds SB3;
evaluation plots need eval and graphical viewing needs render. All main training
and tests run on CPU without a display. The default full training budget is
20480 additional policy transitions; 5120 is the explicit phase smoke budget.
Choose an empty/new output directory. `--no-tensorboard`, `--no-plot`, and viewer
`--headless` support the corresponding noninteractive paths. CPU is default;
device cuda/auto uses the shared verified device-selection helper.

`train_ppo.py` accepts seed, rollout length, batch size, epochs, road length,
duration, background count, and spawn rate. Configuration dataclasses expose the
remaining learning settings. A saved custom learner can continue in a fresh directory:

```bash
uv run --locked python scripts/train_ppo.py --resume runs/ppo/last.pt --steps 5120 --output runs/ppo-resumed
```

Resume preserves configuration, optimizer, counters, action/shuffle RNGs, and
network weights. It starts a fresh scenario at the saved cursor. It does not
restore an in-progress simulator or reuse a partially collected on-policy batch.
Custom checkpoints are written after consuming the final rollout. The comparison
CLI does not implement SB3 training resume; SB3 archives are used for frozen viewing
through the shared evaluation runner.

## Local actor and critic

The existing explicit encoder is reused: ego, flattened neighbors, neighbor mask,
LiDAR, and hit mask, default 148 float32 inputs. The schema/order and four physical
action names are stored in checkpoints. Actor and critic both consume this same
local input. There is no privileged yield signal or global critic input.

Separate actor/critic MLPs use widths (64,64), Tanh activations, and orthogonal
initialization. Hidden gains are sqrt(2), actor output gain 0.01, critic output
gain 1, and biases zero. The actor returns four logits; the critic returns a scalar.
Categorical log probabilities and entropy use stable log-softmax. Actions during
training are sampled with torch.multinomial using a policy-local CPU generator.
Shuffle order uses a local NumPy generator. Network initialization restores the
global CPU generator. Deterministic evaluation uses argmax without sampling or
changing training counters/RNGs.

This is feed-forward partially observable control, not a claim that local sensing
is a complete Markov state. Shared device/configuration helpers were extracted
while preserving the old DQN import paths and checkpoint interfaces.

## Rollouts and the two boundary masks

Rollouts contain copies of observations plus sampled actions, rewards, old log
probabilities, old values, actual next values, both episode flags, discount, and
trace decay. No autograd graph is retained during collection. A full batch is
consumed for PPO updates and then discarded; there is no off-policy replay.

Let h be actual elapsed simulation time divided by nominal policy interval:

```text
d_t = gamma ** h
l_t = gae_lambda ** h
bootstrap_t = 1 - terminated_t
trace_t = 1 - (terminated_t OR truncated_t)
delta_t = reward_t + d_t * bootstrap_t * V(actual_next_observation) - V(observation_t)
advantage_t = delta_t + d_t * l_t * trace_t * advantage_(t+1)
critic_return_t = advantage_t + old_value_t
```

Reverse recursion starts with next advantage zero at a rollout boundary. A
nonterminal rollout tail still bootstraps using its actual next value. A timeout
bootstraps from the true final observation but stops the trace before reset.
A task terminal neither bootstraps nor propagates a later episode's advantage.
These masks are deliberately different. Reset is performed only after collecting
the transition. Finite shape/range checks guard data, and overflow fails explicitly.

The collector stops at exactly the requested custom step budget, including a
partial rollout. That last batch is still optimized. A mid-episode budget end
is recorded as collector_cutoff, without forging termination/truncation. Partial
return uses a separate log tag and never counts as completed-episode success.

## PPO objective and optimization

For the stored old log probability and current log probability:

```text
ratio = exp(new_log_probability - old_log_probability)
actor_loss = -mean(min(ratio*A, clip(ratio,1-eps,1+eps)*A))
value_loss = mean((new_value - fixed_critic_return)**2)
entropy = mean(-sum_a p(a)*log(p(a)))
total_loss = actor_loss + value_coefficient*value_loss - entropy_coefficient*entropy
```

Raw GAE determines the fixed critic targets before normalization. Actor advantages
are normalized per minibatch with sample standard deviation plus 1e-8; singleton
partial minibatches skip normalization. Old log probabilities never receive
gradients. There is no clipped value loss. Adam uses lr=0.0003 and eps=1e-5.
Defaults: gamma=0.99, lambda=0.95, clip=0.2, entropy coefficient=0.01, value
coefficient=0.5, rollout length 256, batch size 64, epochs 10, max gradient norm 0.5.

Approximate KL is mean((exp(log_ratio)-1)-log_ratio). An optional target KL,
default 0.03, stops the remaining updates when a minibatch exceeds 1.5*target_kl,
before applying that update. Diagnostics distinguish evaluated minibatches from
actual optimizer steps. Gradient norm is reported only when measured, before
clipping. Nonfinite objectives/gradients fail. TensorBoard/JSON record loss terms,
entropy, KL, clip fraction, gradient norm, updates, episode return/success, and
partial collector returns. A low value loss or high entropy alone is not mastery.

## Stable-Baselines3 comparison protocol

The installed reference is SB3 2.9.2. Its training adapter exposes the same encoded
Box vector and Discrete(4) action space while cycling the reserved training seed
pool 0–9. SB3's external seed initializes the adapter RNG but does not replace
that scenario schedule. Every reset records the actual selected scenario seed.
SB3's DummyVecEnv receives the true final encoded observation and preserves it
as terminal_observation when returning an autoreset observation; this is tested.

The comparator matches network widths/activation/gains, Adam eps/lr, gamma/lambda,
epochs, batch and rollout sizes, clipping, entropy/value coefficients, gradient
norm, KL threshold, seed pool, environment, and interaction budget. It does not
claim identical initial weights, action samples, shuffles, arithmetic, or complete
trajectories. Episode durations affect how often each seed is visited under the
same transition budget. Framework-specific logging and parameter construction
also differ. One learner seed is an implementation comparison, not a scientific
multi-seed superiority result.

SB3 uses a fixed per-policy-step gamma and its own timeout reward-bootstrap
correction. To preserve parity, the wrapper rejects horizons that are not an
integer number of policy intervals; terminal partial actions do not bootstrap
in either implementation. SB3 budgets must be divisible by rollout length so
its learning loop does not silently overshoot. Custom PPO supports fractional
timeout steps and partial final rollouts. No normalization wrapper, reward change,
shield, or simplified traffic is introduced for one learner.

Evaluation loads custom last.pt and optional SB3 model.zip, verifies adjacent
SB3 training metadata against the custom checkpoint's configuration, schema,
seed pool, and collected-step budget, then runs fixed-policy baselines and both
deterministic learned policies on the same explicit held-out manifest. Training
seed overlap is rejected. SB3 is not imported for custom-only learning/evaluation.
Reports preserve the legacy rule/random comparison and add paired learner-minus-
baseline and custom-minus-SB3 return estimates. Hashes identify evaluated files.

Custom checkpoints load tensor/primitive state with weights_only=True and include
network, Adam, local RNGs, counters, observation/action schema, and environment/
seed metadata. SB3 uses its own archive format for models produced by this local
comparison workflow; it is not the custom checkpoint format.

See [PPO-Clip equations](https://spinningup.openai.com/en/latest/algorithms/ppo.html),
[SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html),
[SB3 terminal-observation conventions](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html),
and [actual Phase 8 results](phase-8-verification.md). The simulator's conservative
sweeps, numerical road coverage, and partial sensing limits remain unchanged.
