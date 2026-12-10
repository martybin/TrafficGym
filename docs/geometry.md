# Phase 1 mathematical foundations

## Coordinates and units

Positions are finite two-dimensional vectors measured in meters. The x-axis points
right, the y-axis points up, and headings increase counterclockwise from +x.
Angles are radians and normalized to `[-pi, pi)`. `Vec2` is immutable. A zero vector
has no defined normalized direction and raises ValueError.

Scalar analytic geometry uses the Python standard library. No graphics, array,
environment, or machine-learning package is imported by the core or road graph.

## Directed lanes and local coordinates

Every lane has a unique ID, width, speed limit in m/s, centerline length, endpoint
positions, tangent heading, and projection operation. Its direction is defined
by its endpoints or signed circular sweep. Predecessors and successors belong to
the road graph, not duplicated mutable metadata on each lane. Lateral neighbors
are deferred because this phase has one lane in each travel direction.

Let `s` be arc length in `[0, length]` and `l` be lateral displacement, positive to
the left of the direction of travel. For a straight lane with endpoints `a`, `b`:

```text
L = ||b - a||
t = (b - a) / L
n = (-t_y, t_x)
p(s, l) = a + s*t + l*n
heading(s) = atan2(t_y, t_x)
```

For a circular lane with center `c`, radius `R`, starting polar angle `phi0`, and
signed sweep `sweep`, use `sigma = sign(sweep)`:

```text
L = R * abs(sweep)
phi(s) = phi0 + sigma*s/R
p(s, l) = c + (R - sigma*l) * (cos(phi(s)), sin(phi(s)))
heading(s) = normalize(phi(s) + sigma*pi/2)
```

Positive sweep is counterclockwise. Sweep magnitude must lie in `(0, 2*pi]`,
radius must exceed half-width, and all physical dimensions must be finite and
positive. `position` and `heading` reject arc lengths outside the finite lane;
they do not silently extrapolate. Circular connectors reuse CircularLane.

Projection returns `(longitudinal, lateral, distance)`. `longitudinal` is clamped
to the finite centerline. `lateral` is the signed component along the left normal
at the projected point. `distance` is the full Euclidean distance to that point;
it also accounts for longitudinal overshoot beyond an endpoint. Circular
projection checks angular progress with wraparound and otherwise chooses the
nearest endpoint. At the circle center all stations are equally distant, so the
start is selected. The endpoint seam of a full circle has two equivalent station
representations. Projection is not an off-road detector or collision sensor.

## Tangent roundabout construction

Only a four-way, single-lane, right-hand-traffic, counterclockwise roundabout is
implemented. Defaults: central island radius 18 m, lane width 3.5 m, connector
radius 12 m, straight road length 80 m, and speed limit 8.33 m/s. Configuration
uses a validated immutable dataclass; a YAML dependency is unnecessary here.

Consider the east access road before rotating it to each cardinal direction.
Let `h = lane_width/2`, `R = inner_radius + h`, and `r = connection_radius`.
Incoming traffic travels west at `y = h`, while outgoing traffic travels east at
`y = -h`. Entry and exit are clockwise circular fillets with centers `(d,h+r)`
and `(d,-h-r)`, externally tangent to the circulating centerline:

```text
d = sqrt((R+r)^2 - (h+r)^2)
alpha = asin((h+r)/(R+r))
entry contact = R * (cos(alpha), sin(alpha))
exit contact  = R * (cos(alpha), -sin(alpha))
entry arc: start_angle = -pi/2, sweep = alpha - pi/2
exit arc:  start_angle = pi-alpha, sweep = alpha - pi/2
```

The center distance is `R+r`, so the circles are tangent. Their tangent vectors
agree at the connection despite opposite curvature signs. Enforce `alpha < pi/4`
so adjacent approaches retain a positive circulating arc. Connector radius must
exceed lane half-width. Invalid configurations are rejected, not repaired by
moving endpoints. Each arm rotates this construction by `0, pi/2, pi, 3*pi/2`
and translates it by the configured world center.

Each arm contributes two counterclockwise circulating arcs: from `angle-alpha`
to `angle+alpha`, then to the following arm's exit at `angle+pi/2-alpha`. Together
these eight arcs form one complete circle. Each arm also has incoming, entry,
exit, and outgoing lanes, giving 24 lanes and 24 directed edges in total.

At every edge `(u,v)`, the graph checks:

```text
||u.end - v.start|| <= 1e-7 meters
abs(normalize(u.end_heading - v.start_heading)) <= 1e-7 radians
```

Lane boundaries also coincide at joins because widths and tangent normals match.
These are C1 connections in centerline position and tangent, not C2 curvature
connections. Curvature jumps from zero to a connector and from a clockwise
connector to the counterclockwise ring. Vehicle steering, curvature smoothing,
and feasible dynamic speed profiles are not implemented or validated here.

Graph edges describe geometric choices only. Tests verify all 12 distinct-arm
origin-destination pairs are reachable without implementing route generation,
car following, yield enforcement, or traffic management from later phases.

## Camera and rendering

For world point `(x,y)`, camera center `(cx,cy)`, viewport `(W,H)`, and scale `k`
in pixels per meter:

```text
screen_x = W/2 + k*(x-cx)
screen_y = H/2 - k*(y-cy)
x = cx + (screen_x-W/2)/k
y = cy + (H/2-screen_y)/k
```

No rounding occurs in the camera transform; pixel rasterization occurs only in
Pygame. `Camera.fit` preserves aspect ratio and fits world bounds with pixel
padding. Panning is represented by center and zoom by scale; interactive camera
controls are deferred.

RoadRenderer samples the analytic lane boundaries at intervals no greater than
0.4 m, draws all border outlines and then all pavement polygons to avoid internal
seams at merges, and adds arrows, dashed access-road dividers, and yield markings.
The optional debug overlay shows actual centerline geometry. Sampling affects
display approximation only; it does not change lane length, projection, or graph
connectivity. No rasterized boundary is used as physics or collision geometry.

`trafficgym demo` runs the Pygame display loop with a rendering-only FPS cap.
`--headless` renders to an offscreen Surface without initializing a display or
requiring display environment variables. `--frames` allows bounded execution;
headless defaults to one frame and `artifacts/roundabout.png`. No simulation clock
or physics is advanced. Rendering must not mutate the graph or lane geometry.

pygame-ce 2.5.8 supplies the `pygame` module and published Python 3.14 wheels;
do not install it alongside the separate pygame distribution. The optional
dependency remains unmodified and retains its LGPL-2.1-or-later license. No new
external artwork is distributed. The package supplies its own default font.

References: [pygame-ce package and license](https://pypi.org/project/pygame-ce/),
[Pygame surfaces](https://www.pygame.org/docs/ref/surface.html), and
[Pygame dummy display backend](https://www.pygame.org/wiki/DummyVideoDriver).
