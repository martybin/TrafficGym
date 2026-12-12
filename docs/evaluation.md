# Matched baseline evaluation

Phase 6 evaluates existing behavior before training any model. The simulator,
four-action interface, observations, rewards, and safety outcomes remain those
of Phase 5. There are no neural networks, optimizers, checkpoints, training loops,
or HighwayEnv dependency in this phase. Custom DQN training is Phase 7 and
requires approval of Phase 6 first.

## Viewing and running

```bash
uv sync --extra dev --extra render --extra env --extra eval --locked
uv run --locked python scripts/env_demo.py --render
uv run --locked python scripts/baseline_demo.py --policy rule-based
uv run --locked python scripts/baseline_demo.py --policy random
uv run --locked python scripts/evaluate_baselines.py --output artifacts/baselines
```

The environment demo retains its original seven-accelerate-then-maintain
sequence. The baseline viewer runs a selected fixed policy until an environment
outcome. Its seed selects the same route as the evaluation manifest, even when
replaying one scene in isolation. Add `--headless` for a JSON result without a
window. Closing the human window closes the view; the remaining episode can
finish without that view, consistent with the existing environment renderer.

Evaluation is headless. Defaults run random and rule-based over 12 scenes each,
40 m access straights, 60 s horizons, three initial background vehicles,
0.25 vehicles/s arrivals, 16-vehicle capacity, 30 Hz physics, 5 Hz policy,
default 32-ray LiDAR, and no measurement noise. CLI options change episode count,
seed start, policy selection, duration, road length, background count, spawn rate,
and output path. `--no-plot` needs only the env extra; the optional eval extra
adds Matplotlib for automatic PNG output. Rendering still needs the render extra.

## Policies and information access

`RandomPolicy` samples uniformly and independently from all four actions at each
policy decision using its own Python `random.Random`. It never uses the action
space RNG or global RNG. Mean requested acceleration is negative with the default
asymmetric acceleration/braking limits, and speed clamps at zero. This baseline
can therefore spend much time stopped; it is deliberately not a tuned random
cruise controller.

`RuleBasedPolicy` requests the existing manager's IDM/yield acceleration from
the complete current traffic snapshot. It maps that scalar to the closest of
0, +a_max, -b_max/2, -b_max, breaking exact ties toward the smaller acceleration.
It acts at 5 Hz by default, with the environment holding acceleration for six
ticks while Pure Pursuit updates steering every tick. It is a privileged
comparator, not a sensor-only policy or an exact copy of the background driver's
unquantized 30 Hz feedback. Quantization can cause lower cruise speed, oscillation,
or waiting; no safety shield or special future lookahead is added.

Both policies use the same action interface and physical limits as future
longitudinal learners. Neither modifies the engine, traffic state, or environment
RNG while selecting an action. Source policies import environment types only
for type checking; importing them does not require Gymnasium or Pygame.

## Scenario protocol and leakage guard

The default held-out seeds are 10000–10011. Seeds 0–9 are explicitly reserved for
future training; no training has occurred. `make_scenarios` rejects empty,
duplicate, negative, boolean, or overlapping evaluation seeds. APIs can provide
a different reserved training set, which is recorded in the report. Future
training must honor the manifest and extend the reserved set when necessary.
Disjoint seeds alone do not prove broad distributional generalization.

Enumerate the 12 distinct-arm routes with origin order east, north, west, south
and destination order from that list excluding the origin. A scenario's route
index is `(seed - 10000) % 12`; the policy-local seed is `1000000 + seed`.
Thus default scenes cover all routes once, and route assignment is independent
of evaluation order and subset selection. Each episode has an explicit route,
environment seed, policy seed, and reset-derived traffic child seed in its record.

Every policy gets a fresh environment reset to the same manifest entry and
identical configuration. Policy randomness is independent of traffic/sensor RNGs.
Changing actions naturally changes interactions, blocked spawns, episode duration,
and later traffic; matched initial scenes do not imply identical whole trajectories.
No per-policy tuning or selection of successful seeds is performed.

## Metric definitions and units

Let N be all evaluated ego episodes, including collision, off-road, and timeout.
Success rate is successful arrivals / N. Contact rate is episodes with an ego
contact / N. Off-road rate and timeout rate use the same N. The environment's
task outcome label is exclusive, but contact and off-road flags can coexist;
their rates should not be assumed to sum to one. Background-only contacts do
not terminate the ego and are not counted as ego failures.

Episode return is the undiscounted sum of actual returned rewards. Every reward
component is also summed independently. Yield violation uses an episode-level
truth flag rather than inferring an event from its penalty: setting a reward
weight to zero must not erase the metric.

For binomial rate p=k/N, the displayed model-based 95% Wilson interval uses
z=NormalDist().inv_cdf(0.975):

```text
d = 1 + z²/N
c = (p + z²/(2N)) / d
h = z * sqrt(p*(1-p)/N + z²/(4N²)) / d
interval = [max(0,c-h), min(1,c+h)]
```

Zero/all-success samples retain uncertainty. Wilson intervals assume independent
Bernoulli trials under the statistical model; this small fixed suite has differing
routes, so treat intervals as descriptive model-based uncertainty rather than
calibrated evidence of safety across scenarios. Numerical means use the sample
standard deviation s (N-1 denominator) and standard error s/sqrt(N). With one
sample, deviation/SE are null, not zero. With no successful trips, successful
travel-time mean is null, not a fictional zero-second trip. Return comparisons
also report the paired per-seed rule-minus-random difference and its SE; this is
not a significance test or an uncertainty interval over training seeds.

Every policy summary includes all-episode durations and successful-only travel
times with their separate counts. Successful-only times have survivor bias and
must be read alongside outcome rates. Episode durations are simulated time,
not wall-clock runtime or a throughput benchmark.

The environment adds `info["motion_metrics"]` for the latest action only. It
accumulates each physics tick actually performed, including a partial terminal
or timeout action. Reset values are zero with minimum TTC null; dictionaries are
copied on return. No existing observation shape or reward changes.

- Distance: sum of rear-axle Euclidean displacement, meters.
- Waiting time: sum dt when right-endpoint speed is below 0.1 m/s, seconds.
  This includes legitimate yielding and is separate from the time-reward exemption.
- Unsafe time: sum dt with an approximate route leader bumper gap below
  s0+v*T, seconds; this is longitudinal headway, not crossing-traffic safety.
- Overspeed time: sum dt with speed above lane limit +1e-9 m/s, seconds.
- Absolute acceleration integral: sum |a_new|*dt, m/s; divide by exposure for
  pooled mean absolute acceleration in m/s².
- Absolute jerk integral: sum |a_new-a_old|, m/s²; divide by exposure for pooled
  mean absolute jerk in m/s³. Instantaneous controls can cause large jerk values;
  no actuator smoothing or physical comfort calibration is implied.
- Steering variation: sum |delta_steering|, radians.
- Minimum TTC: minimum nonnegative gap/(v_ego-v_leader) when closing a route
  leader; nonpositive gap gives zero, and no finite closing case gives null.
  This is a constant-speed longitudinal approximation, not intersection TTC.

Pooled speed is total distance / total episode exposure, m/s. Acceleration/jerk
and unsafe/overspeed fractions also divide by pooled exposure, rather than
averaging episodes with very different durations equally. Waiting time and route
completion have episode-level mean/SE. Route completion is the clipped projected
route station from the final observation; reaching 1 alone is not full-body success.

Contact records distinguish the number of ego swept contacts, the subset flagged
conservative, and exact SAT endpoint overlap count among reported partners. An
endpoint overlap confirms body contact at the final pose; lack of overlap does
not disprove between-tick contact. These checks do not replace a rotational
continuous-collision solver or alter the environment's conservative termination.

No global throughput, queues, congestion/deadlock metrics, all-traffic safety
rates, harsh-braking event model, or training performance is claimed in this
single-ego baseline phase. Future expanded metrics must define their populations,
exposure, and event thresholds explicitly.

## Reproducible outputs and plotting

The output directory contains results.json (full config, metadata, manifest,
episode records, summaries, paired return estimate), episodes.csv (flattened
episode records), summary.md, and comparison.png unless plotting is disabled.
JSON uses null for undefined measurements and rejects NaN/Infinity. CSV nested
columns use dot names; action counts are encoded as a JSON list.

Metadata records Python and relevant package versions plus a SHA-256 digest of
sorted relative Python-source paths and contents under the installed trafficgym
package. This identifies code even before a commit or in an installed wheel;
the digest is not a signature or a promise of cross-platform bitwise equality.
Timestamps and wall-clock measurements are excluded from deterministic reports.
Generated outputs remain in ignored artifacts, never committed as experiments.
The verification document records the actual command, configuration, and results.

PNG output uses Matplotlib's object-oriented Figure and noninteractive Agg canvas,
without importing pyplot or initializing a Pygame display. The success chart
shows Wilson intervals and counts; the return chart shows ±1 SE where defined.
See the official [Figure API](https://matplotlib.org/stable/api/figure_api.html)
and [Agg backend](https://matplotlib.org/stable/api/backend_agg_api.html).
Matplotlib is optional and is never imported for data-only evaluation.
