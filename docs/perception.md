# Phase 4 collision and perception contracts

## Geometry and SAT

OrientedBox uses the body center, dimensions, and heading. from_vehicle translates
the rear-axle reference forward by `length/2-rear_overhang`. Its corners agree
with Vehicle.body_corners; no screen coordinates enter these calculations.

Broad-phase rejection uses enclosing circles and axis-aligned bounds. SAT tests
the forward/left axes of both rectangles. On unit axis u, a rectangle's radius is
`length/2*abs(forward dot u) + width/2*abs(left dot u)`. The shapes are separate if
the projected center distance exceeds the sum of radii plus 1e-9 m tolerance on
any axis. Edge/corner touching counts as a vehicle/static-obstacle collision.

StaticObstacle is an explicitly identified stationary OBB. Obstacles can be
supplied through the SafetyMonitor and LidarSensor APIs; the default CLI scene
adds no arbitrary static obstacles. The roundabout island is represented by the
road surface's hole rather than an oversized rectangular obstacle.

## Between-step collision checks

For fixed headings and linearly interpolated body centers, every SAT projection
has `d(t)=d0+relative_rate*t`, where t is the fraction in [0,1]. Intersect the time
intervals satisfying `-radius_sum <= d(t) <= radius_sum` on all four axes. This
detects fast vehicles crossing between nonoverlapping endpoint poses, including
two simultaneously moving vehicles. Translation is exact for this motion model,
subject to floating-point tolerance.

For rotation, choose the shortest wrapped heading difference and split it into
intervals no larger than max_rotation_step (default 0.05 rad). Freeze each interval
at its midpoint heading and inflate length/width by twice the corner displacement
bound `margin=2*corner_radius*sin(abs(interval_angle)/4)`. Sweep these enclosing
boxes using the translation algorithm. It cannot miss contact under the stated
linear-center/shortest-rotation interpolation, but can report false positives.
SweepHit/Contact.conservative explicitly marks a rotating-sweep candidate.

The returned fraction is an earliest bound for the enclosure, not an exact time
of impact for rotating bodies. The interpolation is not the exact continuous
bicycle trajectory. Motions rotating more than pi between snapshots are aliased
by wrapped headings; increase physics frequency for such parameter regimes.
Body dimensions must remain constant during a sweep. No collision impulse,
damage, restitution, or penetration resolution is implemented.

## Road union and off-road detection

RoadSurface tessellates analytic straight/circular lane strips, then computes their
polygonal union with Shapely/GEOS. It does not derive roads from rendered pixels.
Shared dividers and internal merge seams are not road boundaries. Central-island
and splitter holes remain nondrivable.

For circular outer radius R and segment angle alpha, chord sagitta is
`R*(1-cos(alpha/2))`. Choose subdivision count so each lane-boundary sagitta is at
most SurfaceConfig.boundary_error (default 0.002 m). Straight edges are exact.
This is a bounded-error polygonal representation, not exact circular clipping.
Coverage uses a 0.005 m buffer tolerance. Lane-edge grazing inside that tolerance
is allowed, unlike the touching-contact convention for two solid boxes.

Whole-area polygon coverage is required: checking only the rear axle, corners,
or perimeter would miss a road hole entirely enclosed by a body. For translation,
the convex hull of endpoint box corners is the swept rectangle footprint. For
rotation, apply the same midpoint inflation to each interval and test all convex
footprints. Rotating swept off-road candidates may be conservative; road
classification also depends on tessellation and coverage tolerance.

Incoming/outgoing portals extend straight by a finite configured distance
(default 100 m) to prevent false curb hits as cars enter/leave. Traffic removes
cars once their complete body clears the assigned outgoing endpoint. The CLI
extends portals to at least twice the requested LiDAR range. These are finite
extensions, not infinite roads; manually driving beyond them leaves the modeled
domain and can see their far caps.

## Monitoring and response

SafetyMonitor.inspect receives before/after ID-keyed vehicle snapshots and the
ending tick's time. It checks vehicle pairs, static obstacles, and swept road
coverage before traffic destination removal. SafetyReport contains all current
contacts and off-road IDs; history records entry into a contact signature once,
not every persistent frame. Separating then contacting again creates a new entry.
History time is the reporting tick time, not an exact impact timestamp. Off-road
history is conservatively flagged. This is diagnostic history, not a fully
specified scientific collision-rate metric.

Monitoring is opt-in. The default report response records diagnostics while
preserving trajectories. Pause freezes the simulation clock after the reported
step; the committed snapshot may already overlap. Catch-up loops stop immediately
and return the number of ticks actually performed. A forced single-step remains
available while paused. Reset clears event history and retains the monitor/scene.
Monitored spawns also reject off-road bodies and static obstacles. No Gymnasium
termination/truncation API is introduced before Phase 5.

```python
from trafficgym.core.collision import OrientedBox, StaticObstacle
from trafficgym.core.geometry import Vec2
from trafficgym.core.safety import SafetyConfig, SafetyMonitor
from trafficgym.roads.roundabout import build_roundabout
from trafficgym.roads.surface import RoadSurface
from trafficgym.traffic.traffic_manager import TrafficManager

scene = build_roundabout()
surface = RoadSurface(scene)
obstacle = StaticObstacle("barrier", OrientedBox(Vec2(50, 1.75), 1, 1))
monitor = SafetyMonitor(surface, SafetyConfig(response="pause"), obstacles=(obstacle,))
traffic = TrafficManager(scene, monitor=monitor)
traffic.step()
```

## Nearby observations

NearbyConfig defaults: count=8, max_range=50 m, velocity_scale=30 m/s. Neighbors
are selected by rear-axle distance, then ID for exact ties, excluding ego. World
displacements and relative world velocities are rotated by `R(-ego_heading)` to
forward-x/left-y ego coordinates. Relative heading is wrapped before sin/cos.

Stable column order is defined by NEIGHBOR_FEATURES:

```text
relative_x/range, relative_y/range,
relative_vx/velocity_scale, relative_vy/velocity_scale,
sin(relative_heading), cos(relative_heading)
```

Values are clipped to [-1,1] and returned as a read-only float32 array of shape
(count,6). A separate read-only boolean mask and ID/None tuple disambiguate
missing slots, whose six values are all zero. Own state is still exposed through
VehicleState; the complete environment observation space belongs to Phase 5.
These are geometric simulator observations, not occlusion-aware camera sensors.

## Geometric LiDAR

Each ray starts at the observing rear axle: `p(t)=origin+t*unit_direction`, with
0 <= t <= max_range. OBB intersection uses local-axis slabs; Shapely intersects
the actual ray segment with the polygonal road union's boundary. Static OBBs are
also tested. Take the nearest intersection, excluding the ego body. An origin
inside another solid returns zero. Ties use (distance, kind, ID) lexical order.

Defaults are 32 rays, 50 m range, 2*pi field of view, zero noise, and seed 42.
Full-circle bearings are [-pi,pi) without a duplicate ray. Partial fields include
both endpoints, and a single ray points forward. Arrays include read-only float64
bearings/true_ranges, float32 measured ranges, boolean hit_mask, hit kinds, and
IDs. No-hit ranges equal max_range; a hit exactly at max_range has mask=True.
normalized_ranges scales measured ranges to [0,1].

Optional Gaussian noise in meters uses a sensor-local Python Random instance,
then clips measured ranges to [0,max_range]. True ranges and hit metadata remain
unchanged. Reset reproduces the measurement sequence for the same scan calls.
Rendering never drives physics. In the debug UI, scans occur per displayed frame;
changing draw count can change noisy measurements but cannot change trajectories.
Green lines/yellow dots show true intersections and orange dots show noisy
returns. This is real geometric ray casting with idealized sensing, not a
physical optical LiDAR/noise calibration model.

## Dependencies and limitations

NumPy is used for typed normalized sensor arrays. Shapely/GEOS is justified for
robust polygon union, whole-area coverage with holes, and line-boundary queries.
SAT and sweeps remain custom algorithms; this is not a wrapper around a traffic
simulator. Lightweight pre-perception geometry/dynamics still import and run
without loading NumPy or Shapely. Rendering and ML frameworks remain independent.

Observed versions are NumPy 2.5.5, Shapely 2.2.0, GEOS 3.14.1, and development
stubs types-shapely 2.2.0.20261204. Shapely uses BSD-3-Clause; GEOS retains LGPL
2.1. NumPy's wheel reports BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 for
its included components; development stubs use Apache-2.0. Libraries remain
unmodified and retain bundled licenses. See [Shapely](https://pypi.org/project/shapely/)
and [its set-operation documentation](https://shapely.readthedocs.io/en/stable/set_operations.html).

The phase does not make the Phase 3 driver collision-free. The documented short
run finds a contact, confirmed by endpoint SAT in two ticks. It does not add
new avoidance rules, calibrated sensors, collision impulses, automatic traffic
removal on a collision, environment rewards, or RL.
