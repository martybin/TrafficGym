# Single-agent environment contracts

Phase 5 wraps the custom simulator in an optional Gymnasium adapter. The engine
does not depend on Gymnasium, Pygame, PyTorch, or a third-party simulator. No
policy training or scientific baseline evaluation is included in this phase.

## Task, API, and action timing

Install `trafficgym[env]` for the environment and add `[render]` for graphics.
Development uses `uv sync --extra dev --extra render --extra env --locked`.
The lockfile selects Gymnasium 1.4.0, an MIT-licensed dependency supporting
Python >=3.10; this project continues to require Python >=3.12. See the
[Gymnasium package metadata](https://pypi.org/project/gymnasium/).

```python
import gymnasium as gym

env = gym.make("trafficgym.environments:TrafficGym/Roundabout-v0")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(1)
env.close()
```

Alternatively import `trafficgym.environments` to register the ID before
`gym.make("TrafficGym/Roundabout-v0")`. Importing `trafficgym` alone does not
import/register Gymnasium. The adapter follows the
[custom environment contract](https://gymnasium.farama.org/introduction/create_custom_env/)
and is validated with the official
[environment checker](https://gymnasium.farama.org/api/utils/).

One ego vehicle chooses longitudinal acceleration. Pure Pursuit supplies steering
from the assigned lane path at every physics tick. Background vehicles retain
the existing IDM/yield drivers. The action space is `Discrete(4)`:

- 0: maintain, a = 0 m/s².
- 1: accelerate, a = +a_max, default +3 m/s².
- 2: brake, a = -b_max/2, default -3 m/s².
- 3: strong brake, a = -b_max, default -6 m/s².

The existing velocity-first Euler bicycle integrator clamps speed and steering.
Holding acceleration does not prescribe a target speed; action 0 also preserves
a stopped car. With f_physics = 30 Hz and f_policy = 5 Hz, each action is held
for N = f_physics/f_policy = 6 fixed ticks, each dt = 1/f_physics seconds.
The integer ratio is validated. The last action may execute fewer ticks when
the ego terminates or the clock reaches its horizon. All vehicles read one
pre-update traffic snapshot and are committed together; overridden ego control
does not make the other drivers observe a partially updated world.

`TrafficManager.step(controls)` accepts optional validated vehicle-control
overrides. Its original no-argument behavior is preserved. Unknown IDs and wrong
control types fail before time/RNG mutation. `last_completed_vehicles` exposes
immutable final vehicle snapshots from the latest physics tick before route
completion removes them, allowing a genuine terminal observation.

## Observation and partial observability

The `Dict` observation is copied on return, so caller mutation cannot alter the
engine. Numerical features are float32 and clipped to their declared ranges.
Masks are boolean arrays. Default keys and shapes are:

- `ego`: (28,), range [-1,1].
- `neighbors`: (8,6), range [-1,1].
- `neighbor_mask`: (8,), true for a populated row.
- `lidar`: (32,), range [0,1].
- `lidar_mask`: (32,), true for an actual geometric hit.

Neighbor count and ray count are configurable; disabling LiDAR with `lidar=None`
retains both keys with shape (0,). Gymnasium `FlattenObservation` yields 148
features with defaults: 28 + 48 + 8 + 32 + 32. No centralized traffic state or
hardcoded gap-acceptance decision is supplied to the actor. Limited sensing,
neighbor padding/clipping, and optional noise make this a partially observable
task rather than a claim of a complete Markov observation.

`EGO_FEATURES` fixes this order:

1. Speed / vehicle maximum speed.
2. Actual acceleration / acceleration limit (positive) or braking limit (negative).
3. World heading sine.
4. World heading cosine.
5. Steering angle / maximum steering angle.
6. Current lane speed limit / vehicle maximum speed.
7. Projected route station / route length L.
8. Highest station already credited by the reward / L.
9. Nonnegative distance to the incoming straight's end / L.
10. Nonnegative distance to the current lane's end / L.
11. Nonnegative distance to the route end / L.
12. Signed lateral projection error / lane half-width.
13. Sine of desired lane heading minus vehicle heading.
14. Cosine of the same error.
15. Whether the current lane is a circulating ring arc.
16. Nonnegative front-bumper distance to the entry yield marking / L.
17. Approximate route leader bumper gap / sensor range; 1 if missing.
18. Leader-present flag.
19. Approximate route follower bumper gap / sensor range; 1 if missing.
20. Follower-present flag.
21–24. Origin one-hot in east, north, west, south order.
25–28. Destination one-hot in the same order.

Route gaps use shared route lanes and the configured Euclidean rear-axle sensor
range. They are longitudinal approximations, not SAT distances. The yield marking
is at merge station minus lane width, matching the existing driver. Its distance
is geometric; no `yield_required` flag is leaked into the actor observation.

Each nearest-neighbor row contains relative x/range, y/range, vx/velocity_scale,
vy/velocity_scale, relative heading sine and cosine. Coordinates rotate by
-ego_heading, with x forward and y left. Range defaults to 50 m and velocity
scale to 30 m/s. Neighbors sort by Euclidean distance then vehicle ID; missing
rows are zero. LiDAR uses Phase 4 geometric intersections against vehicles,
obstacles, and road-union boundaries, normalized by maximum range. A max-range
hit and no-hit ray are distinguished by the hit mask. See [perception](perception.md).

## Reward and prevention of repeated progress credit

The environment sums rewards over the physics ticks actually executed. Let s_t
be the projected station, L route length, and m_t the highest credited station:

```text
m_(t+1) = max(m_t, clip(s_(t+1), 0, L))
delta_p = (m_(t+1) - m_t) / L
```

The initial station is already credited at reset. Total progress reward cannot
exceed one route's credit, so revisiting a section or circling cannot pay again.
The credited fraction is observable; the reward's memory is not hidden from
the agent. Success requires the full body to clear the final outgoing lane,
not merely station reaching L.

The default per-physics-tick reward components are:

```text
progress         = +1 * delta_p
destination      = +100 * success_event
collision        = -100 * ego_contact_event
offroad          = -50 * ego_offroad_event
unsafe_distance  = -2 * unsafe_fraction * dt
overspeed        = -1 * overspeed_fraction * dt
time             = -0.05 * dt, except legitimate stopped waiting
jerk             = -0.02 * abs(a_(t+1) - a_t) / (a_max + b_max)
yield_violation  = -5 * first_blocked_yield_crossing
```

All weights are configurable finite nonnegative numbers. Gap risk uses
desired_gap = s0 + v*T and unsafe_fraction = clip(1-gap/desired_gap,0,1), zero
without a route leader. Overspeed is clip(v/road_speed_limit-1,0,1). These rate
costs multiply dt and sum consistently across physics frequencies.
Jerk is the normalized integral of absolute jerk: |delta_a|/(a_max+b_max),
not a per-action penalty that grows merely by increasing the policy frequency.
The default denominator is 9 m/s². There are no actuator-rate limits.

The time exemption requires speed below the existing waiting threshold (0.1 m/s)
and either a currently blocked yield line with front gap within [0,s0+1 m], or
a stationary route leader with bumper gap in the same interval. s0 defaults to
2 m. Stopping far from the marking does not qualify. Only the time cost is
exempted; close-gap risk may still cost reward. No positive reward is paid for
standing still. Yield violation means the front bumper crosses the blocked
marking according to the pre-step traffic snapshot, and costs at most once per
episode. This privileged reward computation is not an actor input.

Failure suppresses the destination bonus when events coincide. At defaults,
the total progress credit cannot offset either failure penalty. Conservative
collision/off-road events end the episode, so failure costs cannot repeat across
subsequent actions. `info["reward_components"]` reports the latest action's
summed components; `info["episode_reward"]` reports the running total.

## Termination, truncation, and final state

`terminated=True` means ego success, contact (including a conservative sweep
candidate), or off-road detection. Failure takes priority over success, and
contact takes outcome-label priority over off-road if both occur. Background-only
contacts do not terminate the ego episode. Safety is checked every physics tick,
not only at policy boundaries. A coincident task outcome takes precedence over
the clock limit, producing terminated=True and truncated=False.

`truncated=True` means the external simulation clock horizon was reached without
an ego task outcome. Default horizon is 120 s. Tick rounding follows the existing
clock. This is an external cutoff rather than an observed task deadline. The
returned observation contains the actual last state, including on route removal;
it is never replaced with an auto-reset state. `info` includes outcome, success,
route, current lane, scenario seed, elapsed action time, actual physics ticks,
traffic statistics, and latest contacts with conservative flags.

For future learning, a timeout can bootstrap from that final observation while
task termination cannot. For example, a value target uses
`r + gamma * (1-terminated) * V(final_observation)`, with episode collection
reset after either flag. See Gymnasium's
[time-limit explanation](https://github.com/Farama-Foundation/Gymnasium/blob/main/docs/tutorials/gymnasium_basics/handling_time_limits.py).
This phase implements no learner or target calculation.

`step` before reset or after either done flag raises `ResetNeeded`. Invalid bool,
float, array, out-of-range, and negative actions are rejected. `close` is
idempotent; a later reset can initialize a fresh episode.

## Reset, rendering, and reproducibility

Reset supports origin/destination (distinct cardinal arms), initial_speed, and
spawn_longitudinal. Unknown options fail. Omitted arms are sampled using the
environment-local NumPy RNG initialized by `super().reset(seed=seed)`.
Child seeds separate traffic spawning/driver randomness and LiDAR noise. The
action sampler is seeded for repeatable API demonstrations. `reset(seed=None)`
continues the environment RNG stream rather than restarting it. Replaying a fixed
seed and actions reproduces observations, rewards, and flags in the tested setup;
this is not a guarantee of bitwise identity across platforms/library versions.

Ego spawns before background cars with monitored body/obstacle/road validation.
Defaults create three background cars on the other arms and continue spawning
at 0.25 vehicles/s up to 16 total. Failed later spawns are counted rather than
forcing overlaps. Initial background count is configurable from zero through
three. Zero background and zero spawn rate allow controlled route/API tests.

`render_mode=None` never imports Pygame. `rgb_array` returns an independent uint8
(height,width,3) frame, default (900,1000,3), without initializing a display.
`human` uses a window and wall-clock rate limiting; dummy SDL exercises its API in
tests. Ego is orange and background vehicles blue. LiDAR scans once per reset or
returned step, is cached for rendering, and true geometric ranges are displayed.
Extra renders neither advance physics nor consume the sensor-noise RNG. Missing
render dependencies produce a Gymnasium dependency error with installation help.

The existing conservative swept-body and tessellated road assumptions remain:
some rotating sweep candidates can terminate without exact continuous contact;
finite portals have far caps, and road coverage has numerical tolerance. Existing
background drivers can collide. The environment is an API foundation, not a
validated safe controller. Reward weights are engineering defaults awaiting
evaluation in later approved phases. They do not prove that speeding, unnecessary
delay, or making other drivers wait is globally suboptimal; no explicit traffic
externality cost is implemented. No physical optical sensor model, collision impulse
response, continuous learned steering, training, or baseline metrics are claimed.
