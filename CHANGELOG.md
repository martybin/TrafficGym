# Changelog

All notable changes are documented here. Versions follow semantic versioning.

## [Unreleased]

### Added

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

Phases 0–2 were approved on 2026-12-10. Phase 3 awaits user review. No release has been
published; the foundation version remains 0.0.1.
