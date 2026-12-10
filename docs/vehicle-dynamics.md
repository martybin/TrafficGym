# Phase 2 vehicle dynamics and control

## State and physical reference

VehicleState is an immutable snapshot `(x, y, heading, velocity, acceleration,
steering_angle)` in SI units. The position is the center of the rear axle, not the
body center. Positive heading and positive steering turn counterclockwise/left.
Velocity is a nonnegative forward scalar; reverse driving is not implemented.
All scalar inputs must be finite. VehicleControl requests physical acceleration
and steering, not normalized actions or reinforcement-learning decisions.

VehicleConfig defaults:

```text
length = 4.5 m                  width = 1.8 m
wheelbase = 2.7 m               rear_overhang = 0.9 m
max_speed = 15 m/s              max_acceleration = 3 m/s^2
max_braking = 6 m/s^2           max_steering_angle = 0.5 rad
```

The body spans local x coordinates `[-rear_overhang, length-rear_overhang]` and
local y coordinates `[-width/2, width/2]`. Rotation by heading and translation by
the rear-axle position produce body_corners. The rendering layer uses these exact
corners, and places front wheels wheelbase meters ahead of the rear axle. The
yellow rear-axle marker makes this reference visible. Body corners do not yet
implement collision detection.

Length, width, wheelbase, and limits must be positive. The front overhang must be
positive, rear overhang nonnegative, and the maximum steering magnitude below
pi/2 to avoid the tangent singularity. Initial vehicle states must respect their
configuration's speed, acceleration, and steering limits.

## Kinematic bicycle equations

With rear-axle coordinates `(x,y)`, heading `theta`, speed `v`, wheelbase `L`,
front steering `delta`, and longitudinal acceleration `a`:

```text
dx/dt     = v*cos(theta)
dy/dt     = v*sin(theta)
dtheta/dt = (v/L)*tan(delta)
dv/dt     = a
```

This is a low-complexity, no-slip kinematic model. It does not model tire forces,
mass, suspension, friction limits, or safe cornering speeds. For constant speed
and steering, rear-axle curvature is `tan(delta)/L`, with signed turning radius
`R = L/tan(delta)` and angular speed `omega = v/R`.

## Fixed-step integration

Each call to bicycle_step is a pure transformation of immutable inputs. It uses
a documented first-order, velocity-first semi-implicit Euler variant:

```text
a_clipped     = clip(a_requested, -max_braking, max_acceleration)
delta_clipped = clip(delta_requested, -max_steering_angle, max_steering_angle)
v_next        = clip(v + a_clipped*dt, 0, max_speed)
x_next        = x + v_next*cos(theta)*dt
y_next        = y + v_next*sin(theta)*dt
theta_next    = normalize(theta + (v_next/L)*tan(delta_clipped)*dt)
```

Position and heading both use the new speed and old heading. Stored acceleration
is the realized mean velocity change `(v_next-v)/dt`, bounded against floating
roundoff. At an active speed cap or while braking at rest, realized acceleration
is zero. Inputs and initial state are not modified; heading is wrapped to
`[-pi, pi)`. Steering changes are instantaneous but bounded. Actuator slew limits
and comfort metrics belong to later phases.

The method has global error of order dt. Under acceleration it overshoots the
continuous straight-line distance; under braking it underestimates stopping
distance. Coarse steps are not exact event-time handling at a stop or speed cap.
Tests compare with continuous constant-acceleration motion and constant-steering
circular motion and verify that halving dt approximately halves position error.
No position is snapped to a lane centerline or waypoint.

## Clock and simulation runner

SimulationConfig defaults to 30 Hz physics, a 5 Hz future-policy frequency, and a
120 s horizon. Frequencies must be positive integers, with physics an integer
multiple of policy. The steps_per_action property records this ratio; policy
action scheduling is not implemented until a later environment phase.

SimulationClock uses integer tick counts with `time = steps*dt`; it does not
accumulate a floating dt repeatedly. The horizon rounds up to a whole physics
tick, with one ULP of tolerance when decimal-duration multiplication lands just
above an integer (for example 0.14 s at 50 Hz). It always allows at least one
tick for a positive duration. No tick is allowed after the horizon, even forced.

VehicleSimulation.step applies one tick. Pausing freezes state and time;
`step(..., force=True)` advances exactly one tick while remaining paused. Reset
restores the initial vehicle, clears pending wall time, and resumes the clock.

For real-time use, advance(elapsed, control) accumulates wall time, integrates
whole fixed ticks, and retains the fractional remainder. Running catch-up time
is not dropped before the horizon. A control callback is evaluated **on every
physics tick**, so deterministic feedback is independent of render batching.
Manual buttons are sampled once per display frame and held for that frame's
physics ticks; different human input sampling times need not produce identical
trajectories. Paused wall time and fractional remainder are discarded to prevent
catch-up after a pause.

Accelerated/headless execution calls step directly, without sleeping or reading
wall time. Changing render FPS or the number of repeated draws cannot change a
headless physics result. The renderer reads snapshots and never advances time.

## Explicit paths and Pure Pursuit

LanePath receives an explicit tuple of existing lane objects. from_network checks
allowed edges and geometry; it does not search for or generate a route. Open
paths clamp samples at the ends. Closed paths wrap cumulative arc length. The
nearest centerline projection locates the rear axle and provides a signed lateral
offset; it is not an off-road detector. Repeated or self-intersecting paths can
make this nearest-point association ambiguous and are not addressed here.

At each physics step, choose a point ahead by path arc length:

```text
lookahead = lookahead_distance + lookahead_time*v
defaults: lookahead_distance = 3 m, lookahead_time = 0.4 s
target = path.position(projected_arc_length + lookahead)
```

Transform the target displacement into the ego frame, with x forward and y left.
If its lateral coordinate is `y_t` and its actual squared Euclidean distance is
`d_squared`, Pure Pursuit commands:

```text
curvature = 2*y_t/d_squared
delta = clip(atan(wheelbase*curvature), -max_steering_angle, max_steering_angle)
```

The denominator is the actual chord distance, not the lookahead arc length.
On an exact circular centerline this gives `delta = atan(wheelbase/R)`. A
coincident target yields zero steering. This follows the geometric construction
in [Coulter's Pure Pursuit report](https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm),
using forward-x/left-y ego coordinates.

The optional cruise demo uses `a = clip(speed_gain*(target_speed-v))`, with
configurable gain 1.5 /s and default target 6 m/s. CLI follow mode also limits
target speed by the road limit. There is no learned steering, learned speed
control, yielding, collision avoidance, strategic lane choice, or destination
stopping. The supplied demo path is the eight circulating arcs in fixed order.
Tracking current_lane metadata means nearest lane on that explicit path, not
verified road membership. assigned_route merely stores the supplied lane IDs.

## Interactive and headless modes

```bash
uv run --locked trafficgym demo --vehicle manual --road-length 35
uv run --locked trafficgym demo --vehicle follow --target-speed 6
uv run --locked trafficgym demo --headless --vehicle follow --steps 600 --output artifacts/vehicle.png
```

W/Up accelerates; S/Down brakes; A/Left and D/Right steer. Braking wins over gas,
opposite steering cancels, and released controls mean zero acceleration and
centered steering. Space/P pauses/resumes, N steps once while paused, R resets,
and Escape exits. A finite horizon freezes physics until reset.

The existing no-vehicle geometry command is unchanged. Headless defaults to zero
physics ticks and one rendered frame unless --steps is supplied. Headless
--frames only repeats rendering of the final snapshot. Interactive rendering
uses Pygame's millisecond Clock.tick result as elapsed wall time, never as the
physics integration timestep. See [Pygame time documentation](https://www.pygame.org/docs/ref/time.html).
