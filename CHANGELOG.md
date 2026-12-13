# Changelog

All notable changes are documented here. Versions follow semantic versioning.

## [Unreleased]

### Added

- Phase 8 custom categorical PPO with separate actor/critic heads, owned rollouts,
  duration-aware boundary-safe GAE, clipped policy losses, entropy/value learning,
  KL stopping, gradient clipping, checkpoints, and fresh-episode resume.
- Optional matched Stable-Baselines3 PPO reference, seed-scheduled encoded adapter,
  training/viewer/evaluation scripts, and frozen paired PPO comparison reports.
- Shared device/configuration restoration helpers retaining DQN import compatibility.
- Phase 7 custom PyTorch DQN with local-observation encoding, seeded replay,
  epsilon-greedy exploration, target network, duration-aware Bellman updates,
  Huber loss, Adam, gradient clipping, and target synchronization.
- Training/TensorBoard logs, portable learner checkpoints and fresh-episode
  resume, frozen matched evaluation, and saved-policy viewing scripts.
- Optional train dependencies with runtime CPU/CUDA selection; simulation core
  and existing baseline interfaces remain independently usable.
- Phase 6 random and privileged IDM/yield discrete baseline policies, stable
  held-out scenario manifests, matched evaluation, and Wilson/standard-error summaries.
- Physics-tick motion/comfort telemetry and reward-independent yield flags in info.
- Baseline viewing/evaluation scripts and JSON/CSV/Markdown/headless PNG exports,
  with an optional Matplotlib evaluation extra and reproducibility metadata.
- Phase 5 optional registered Gymnasium single-agent environment with normalized
  Dict observations, boolean masks, and four discrete longitudinal actions.
- Seeded resets, synchronous background traffic, integer action holding, actual
  final snapshots, task termination, and external time-limit truncation.
- Configurable progress/event/rate reward components, high-water progress credit,
  legitimate-wait exemptions, and explicit reward terms in info.
- Lazy human/RGB rendering, cached LiDAR rendering, standard-wrapper checks, and
  a scripted API demonstration (not a learned policy or benchmark).
- Phase 4 body-centered OBB/AABB/circle geometry, SAT contact detection, exact
  translational sweeps, conservative rotational sweeps, and static obstacles.
- Whole-body/swept off-road monitoring over a bounded-error polygonal road union,
  open access portals, event-entry history, and optional report/pause responses.
- Normalized ego-frame neighbor observations with masks and geometric LiDAR with
  true/measured ranges, hit masks, configurable field of view, and seeded noise.
- Optional safety/perception CLI modes and read-only debug overlays.
- NumPy/Shapely numerical dependencies and Shapely development stubs.
- Phase 3 length-weighted directed routing for all twelve distinct-arm trips.
- Seeded traffic management, validated conservative spawn placement, configurable
  arrival rate/capacity, destination assignment, removal, and completed-trip records.
- IDM car following, analytic entry gap acceptance, per-vehicle random driver
  streams, synchronous updates, and deterministic reset.
- A `demo --traffic` mode with optional Pygame display and headless PNG output.
- Routing, spawn, driver, yielding, traffic, replay, and UI integration tests.
- Phase 2 rear-axle vehicle states/configuration, physical controls, body geometry,
  and bounded kinematic bicycle dynamics with velocity-first Euler integration.
- Fixed-step clock, simulation horizon, pause/resume, single-step, deterministic
  reset, and render-independent feedback updates.
- Explicit lane-path tracking, deterministic Pure Pursuit steering, proportional
  cruise demonstration, keyboard driving, and vehicle rendering.
- Vehicle CLI modes, headless physics step counts, physics/convergence tests, and
  keyboard/event integration tests using SDL's dummy backend.
- Phase 1 immutable SI vectors, angle utilities, finite straight/circular lanes,
  nearest-centerline projections, and a validated directed lane graph.
- Configurable single-lane roundabout with four right-hand-traffic access roads,
  analytic tangent entry/exit arcs, and counterclockwise circulation.
- Invertible camera, optional Pygame rendering, centerline overlays, and a
  `trafficgym demo` command with offscreen PNG output.
- Mathematical, graph, camera, rendering, and CLI regression tests.
- Phase 0 package foundation at version 0.0.1 with a src layout and MIT license.
- Locked development environment, pytest, Ruff, strict Mypy, and artifact builds.
- Package import, distribution metadata, and isolated headless import tests.
- CPU-compatible Linux/Windows CI for Python 3.12–3.14.
- Development rules, phased roadmap, contribution guide, and environment report.

Phases 0–4 were approved on 2026-12-10, Phases 5–6 on 2026-12-12, and Phase 7 on
2026-12-13. Phase 8 awaits user review. No release has been
published; the foundation version remains 0.0.1.
