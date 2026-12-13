# TrafficGym roadmap

Implement phases in order and obtain explicit approval between phases. A working
implementation and passing checks are not user approval. The repository began
with only a title-only README; no previous implementation or tests were present.

## Current status

- Phase 0: approved by the user on 2026-12-10; see
  [the verification report](docs/phase-0-verification.md).
- Phase 1: approved by the user on 2026-12-10; see
  [mathematical foundations](docs/geometry.md) and
  [verification results](docs/phase-1-verification.md).
- Phase 2: approved by the user on 2026-12-10; see
  [vehicle mathematics](docs/vehicle-dynamics.md) and
  [verification results](docs/phase-2-verification.md).
- Phase 3: approved by the user on 2026-12-10; see
  [traffic mathematics](docs/traffic.md) and [verification results](docs/phase-3-verification.md).
- Phase 4: approved by the user on 2026-12-10; see
  [collision/perception mathematics](docs/perception.md) and
  [verification results](docs/phase-4-verification.md).
- Phase 5: approved for progression by the user's request to begin the next phase
  on 2026-12-12; see [environment contracts](docs/environment.md) and
  [verification results](docs/phase-5-verification.md).
- Phase 6: approved by the user's request to proceed on 2026-12-12; see
  [evaluation protocol](docs/evaluation.md) and [verification results](docs/phase-6-verification.md).
- Phase 7: approved by the user's request to proceed on 2026-12-13; see
  [DQN mathematics and usage](docs/dqn.md) and [verification results](docs/phase-7-verification.md).
- Phase 8: implemented; see [PPO mathematics and usage](docs/ppo.md) and
  [verification results](docs/phase-8-verification.md). Awaiting user approval.
- Phases 9–15: not started.

## Phase 0 — Repository and development environment

Inspect the repository, OS, Python, environments, and PyTorch/CUDA availability.
Provide an installable package, project metadata, development rules, documentation,
linting, typing, headless import tests, and CPU-compatible CI.

Deliverable: a verified package foundation. No simulation implementation.

## Phase 1 — World and road geometry

Implement world coordinates, vector and angle utilities, straight and circular
lanes, a directed road-network graph, a four-way single-lane roundabout, continuous
entry and exit connections, camera transformations, and Pygame rendering.
Verify position and heading continuity at every lane connection.

Deliverable: a rendered roundabout with four connected roads and no vehicles.

## Phase 2 — Vehicle simulation

Implement vehicle configuration and state, kinematic bicycle dynamics, fixed-step
integration, deterministic lane following, vehicle rendering, keyboard control,
and physics tests. Document the reference point and integration method.

Deliverable: a manually controllable vehicle.

## Phase 3 — Traffic and routing

Implement validated spawning, destination assignment, all valid origin-destination
routes, traffic management, random and rule-based drivers, car following, and
yield-at-entry behavior.

Deliverable: multiple vehicles entering and exiting the roundabout.

## Phase 4 — Collision detection and sensors

Implement broad-phase bounding geometry, oriented boxes and SAT, off-road checks,
nearby observations, local coordinate transforms, real ray-intersection LiDAR,
sensor overlays, and collision/sensor tests. Address discrete-step tunneling.

Deliverable: traffic simulation with collision detection and perception.

## Phase 5 — Gymnasium environment

Implement a single-agent environment, stable normalized observations with neighbor
masks, discrete longitudinal actions, rewards, reset/step, termination/truncation,
headless operation, seeded determinism, and API validation.

Deliverable: a validated environment with one learning vehicle and background traffic.

## Phase 6 — Baseline evaluation

Implement random and rule-based policies, defined evaluation metrics, separate
reproducible evaluation seeds, and evaluation scripts. HighwayEnv may be an
optional reference, never the simulation core.

Deliverable: actual measured baseline metrics.

## Phase 7 — DQN

Implement a Q-network, replay buffer, target network, Bellman updates, exploration,
checkpoints, TensorBoard logging, smoke training, and baseline evaluation.

Deliverable: custom DQN with measured evaluation results.

## Phase 8 — PPO

Implement actor/critic networks, rollouts, GAE, clipped PPO losses, entropy and
value optimization, correct terminal/truncation handling, training, evaluation,
and a Stable-Baselines3 comparison.

Deliverable: custom PPO with measured evaluation results.

## Phase 9 — Multi-agent environment

Implement the PettingZoo Parallel API, simultaneous actions, multiple learning
vehicles, per-agent observations/rewards, active masks, and multi-agent tests.

Deliverable: multiple learning vehicles in the same world.

## Phase 10 — Independent and shared PPO

Implement independent PPO, parameter-sharing PPO, multi-agent rollouts, batched
inference, and multi-agent evaluation without crossing agent or episode boundaries.

Deliverable: PPO-based multi-agent learning baselines.

## Phase 11 — MAPPO

Implement centralized training and decentralized execution, a shared local actor,
centralized critic, padded global state, agent-specific advantages, active and
terminal masks, multi-agent checkpoints, and baseline comparisons. Document tensor
dimensions and keep actor inputs separate from critic inputs.

Deliverable: custom MAPPO with measured comparisons.

## Phase 12 — Curriculum and robustness

Implement evaluation-gated difficulty, progressive density, mixed drivers,
scenario randomization, sensor noise, and robustness experiments. Do not promote
difficulty on a single evaluation or training-step counts alone.

Deliverable: measured performance across increasing difficulty.

## Phase 13 — Advanced visualization

Implement a professional HUD, vehicle selection, sensor and trajectory views,
collision overlays, training metrics, optional video recording, and demo GIFs.

Deliverable: a polished graphical demonstration.

## Phase 14 — Continuous control and SAC

Implement continuous acceleration/steering, bounded actions, continuous PPO,
optional custom SAC, and driving-comfort metrics.

Deliverable: policies learning more complete vehicle control.

## Phase 15 — Benchmarking and release

Run multi-seed comparisons and profiling, report uncertainty, prepare reproducible
scientific reports, finish documentation, packaging, and CI/CD. Check package-name
conflicts and third-party licenses before release. Publication requires approval.

Deliverable: a reproducible release candidate.

## Release targets

These are future milestones, not published releases: v0.1.0 simulation core,
v0.2.0 dynamics/sensors, v0.3.0 Gymnasium, v0.4.0 DQN, v0.5.0 PPO, v0.6.0 multi-agent
environment, v0.7.0 MAPPO, v0.8.0 curriculum, v0.9.0 benchmarking, and v1.0.0 stable.
The Phase 0 foundation uses version 0.0.1.
