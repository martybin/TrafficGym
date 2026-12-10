# Phase 3 traffic, routes, and drivers

## Routes and paths

Dijkstra search minimizes the sum of directed lane lengths, including the source
and destination lanes. Positive lane lengths and sorted successor IDs make the
search deterministic. Unknown IDs raise KeyError; unreachable targets raise
ValueError. Roundabout routes accept the twelve distinct-cardinal-arm pairs and
reject same-arm U-turns. Each trip starts on its origin incoming lane, follows
allowed edges, and ends on the assigned outgoing lane. Routes do not replan.

The existing LanePath/Pure Pursuit steering is retained. The new optional
extend_end/extend_open_end settings extrapolate the final tangent for traffic
clearing the outgoing endpoint. Their defaults remain false, preserving Phase 2
clamping behavior. No virtual lane is added to the graph, and no vehicle pose is
snapped to a centerline. The whole body must clear the outgoing end plane before
the traffic manager records a completed trip and removes the vehicle.

## Spawn placement

Spawn rear-axle station must lie in `[rear_overhang, lane_length-front_extent]`,
where `front_extent = length-rear_overhang`. Width must fit the incoming lane.
Initial speed must respect vehicle and lane limits. The default initial speed is
zero. The body center is rear axle plus `(length/2-rear_overhang)` along heading;
its enclosing-circle radius is `hypot(length,width)/2`.

Reject a candidate if any existing body-center distance is less than or equal to
the sum of both radii plus spawn_clearance (default 2 m). This sufficient
non-overlap condition is deliberately conservative, including for rotated bodies.
It can reject bodies that would not intersect. It checks creation only and does
not implement collision detection, collision response, or sensor observations.

## IDM following

Let v be ego speed, v0 desired speed, s the net bumper gap, dv = v-v_lead,
a the ego maximum acceleration, b comfortable braking, s0 minimum standstill gap,
and T desired headway. Implement the standard Intelligent Driver Model:

```text
s_star = s0 + max(0, v*T + v*dv/(2*sqrt(a*b)))
a_requested = a * (1 - (v/v0)^exponent - (s_star/s)^2)
```

Without a leader the interaction term is zero. Nonpositive gap requests maximum
braking. Final acceleration is clipped to the vehicle's physical limits. Defaults
are v0=6 m/s, s0=2 m, T=1.5 s, b=2 m/s^2, and exponent=4. These are configurable
engineering defaults, not fitted human-driver measurements. Desired speed is
bounded by the road and vehicle limits. Reference:
[Treiber's IDM explanation](https://traffic-simulation.de/info/info_IDM.html).

Leader selection uses shared lanes on ego's remaining route, including successor
segments. Put each shared-lane rear axle at ego-route cumulative station q_lead;
then `gap = q_lead-q_ego-front_extent_ego-rear_overhang_lead`. Behind-ego vehicles
and unrelated lane IDs are excluded. This path-length/body-extent approximation
is not an oriented-box collision calculation and can miss transient body overlap
as a leader changes onto a branch outside ego's route. Driver decisions use exact
simulator state; the sensor API remains for Phase 4.

## Entry gap acceptance

The merge point is the analytic entry endpoint, with polar angle phi_merge and
circulating centerline radius R. For a circulating vehicle at rear-axle polar
angle phi, calculate counterclockwise approach/clearance distances:

```text
d_approach = R * ((phi_merge-phi) mod 2*pi)
d_clear   = R * ((phi-phi_merge) mod 2*pi)
```

The merge is blocked if `d_approach <= front_extent + yield_distance + v*yield_time_gap`
or `d_clear <= rear_overhang + yield_distance`. Defaults are yield_distance=6 m
and yield_time_gap=3 s. Only vehicles assigned to circulating lanes have this
priority. The constant-speed estimate is a gap-acceptance heuristic, not a
forecast of arbitrary acceleration or a safety proof.

While blocked, a virtual stationary leader is placed at the yield marking one
lane width before the merge. Its net gap is `yield_station-q_ego-front_extent`.
IDM chooses the nearer of that virtual leader and the real leader. Once the
front crosses the yield marking, the trip is committed and does not repeatedly
stop on the circulating lane for newly approaching traffic. Ordinary following
remains active. Yield markings and rule-based stop targets use the same station.

## Random drivers and deterministic updates

Random drivers share deterministic steering but sample longitudinal requests
from comfortable braking, zero acceleration, and maximum acceleration. Requests
are held for random_action_period (default 1 s), rounded to at least one physics
tick, relative to each vehicle's spawn time. Acceleration is capped to avoid
accelerating through the desired speed. These drivers intentionally ignore IDM
following and yielding; they are not safe policies or learned policies.

Each physics tick samples due random requests, freezes all Participant snapshots,
computes all controls, integrates all vehicles with the existing bicycle model,
and then commits the updated population. Completed trips are removed before new
arrival requests. No driver's update can read a previously updated vehicle in
that same tick. Rendering does not advance physics or RNG state.

The route/destination RNG, driver-kind RNG, and per-vehicle longitudinal RNGs are
local seeded Random instances; Python's global random stream is untouched. IDs
are monotonic per run and not reused after removal. Reset recreates initial cars,
IDs, clock, and RNG streams. Reproducibility is verified within the tested Python
environment, without promising cross-version RNG behavior.

## Population settings and records

TrafficConfig defaults: seed=42, max_vehicles=16, initial_vehicles=4,
spawn_rate=0.25 requested vehicles/s, spawn_clearance=2 m, random_driver_fraction=0,
and waiting_speed_threshold=0.1 m/s. Initial cars occupy distinct arms; initial
count cannot exceed four or active capacity. Arrival origin is uniform among four
arms, destination uniform among the other three. Driver kinds use a separate RNG.

Arrivals occur when the cumulative request budget `floor(t*spawn_rate)` increases,
with a small floating-point boundary tolerance. This is controlled-rate traffic,
not Poisson arrivals. Rate cannot exceed one request per physics tick. Occupied
spawn points and full capacity reject a request without adding an external queue.
Thus actual arrival rate may be below requested rate. Active-car capacity and
arrival rate are explicit density controls, not guaranteed occupancy targets.

TrafficStats tracks successful spawns, blocked requests, completed trips, explicit
removals, and active population. The accounting identity is:
`spawned = completed + removed + active`. Invalid arguments are errors, not
blocked requests. Each completed TripRecord contains origin, destination, driver,
travel time from spawn tick, simulated time below waiting_speed_threshold, and
sum of actual rear-axle movement distances. Active vehicles at the horizon remain
active; they are not converted into completed trips or silently removed.

## CLI and scope

```bash
uv run --locked trafficgym demo --traffic --seed 42 --road-length 40
uv run --locked trafficgym demo --traffic --max-vehicles 12 --spawn-rate 0.4
uv run --locked trafficgym demo --traffic --headless --steps 3600 --output artifacts/traffic.png
```

Space/P pauses/resumes, N single-steps while paused, R resets, Escape exits.
Headless --steps specifies physics ticks; --frames only repeats the final draw.
The previous static and single-vehicle modes retain their defaults. No traffic
manager import requires Pygame, NumPy, Gymnasium, PettingZoo, or PyTorch.

The phase does not establish collision-free operation. It omits full body/swept
collision tests, off-road detection, sensors, deadlock recovery, traffic signals,
multilane driving, and RL. These are not implied by successful trip counts.
