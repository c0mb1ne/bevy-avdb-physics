# Goal

Reimplement AVBD (Augmented Vertex Block Descent), a primal position-based
rigid-body solver (SIGGRAPH 2025), in Rust, integrated with Bevy 0.20.

## What we build

- `avbd-solver`: pure Rust solver crate, **no Bevy dependency**, unit-testable:
  bodies, forces (spring, ball-socket joint, manifold/contacts), OBB-OBB SAT,
  coupled 6x6 LDL^T solve.
- `avbd-bevy`: Bevy 0.20 app crate that renders scenes driven by the solver.

## Scope

- VBD core: inertial position, adaptive warmstart, N-iteration sequential
  Gauss-Seidel primal loop, BDF1 velocity update.
- Augmented Lagrangian joints: ball-socket, world-anchored, fracture.
- Contacts: OBB-OBB SAT narrow phase, friction cone, stick detection,
  contact merging, COLLISION_MARGIN.
- Scenes: box pile, 50-link pendulum (50,000:1 mass ratio), flag, card tower.
- Fixed timestep + accumulation; frame-rate independent.

Do NOT use bevy_rapier or any other physics plugin — the custom solver is the
single source of truth for body state.

## Code rules

- One module per feature, one file per module. Keep files under about 300 lines.
- Keep solver logic in plain structs/functions, testable headlessly (no window).
- Pin versions: bevy 0.20, glam 0.34, rayon 1.12. Do not change them.
- Do not delete or weaken existing tests.
- The C++ reference implementation (savant117/avbd-demo3d) is the source of
  truth for algorithm details. See PLAN.md for the port map, parameter
  defaults and test setups.

## Success criteria

- `cargo build` and `cargo test` pass.
- Bevy app renders and simulates in real time: box pile stable with 3-5
  iterations, pendulum without excessive stretching, flag, card tower.
- Solver unit tests: LDL solve vs naive solve, spring chain stability,
  pendulum, 10-block stack, friction slide, ball on chain-mail.
