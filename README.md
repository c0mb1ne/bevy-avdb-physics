# AVBD Solver

A Rust reimplementation of **AVBD — Augmented Vertex Block Descent** (SIGGRAPH 2025), a primal
position-based rigid-body solver, integrated with [Bevy](https://bevyengine.org) 0.20.

## Workspace

| Crate | Purpose |
|-------|---------|
| `avbd-solver` | Pure-Rust solver (no Bevy dependency, unit-testable). Bodies, forces (spring, ball-socket
  joint, manifold/contacts), OBB-OBB SAT narrow phase, coupled 6×6 LDLᵀ solve. |
| `avbd-bevy` | Bevy 0.20 app crate that renders scenes driven by the solver. |

The solver is the single source of truth for body state; no Rapier or other physics plugin is used.
For the full algorithm summary, parameter defaults, and the C++→Rust port map see [`PLAN.md`](PLAN.md)
and [`GOAL.md`](GOAL.md).

## Usage

### Building, testing, benchmarking

```sh
cargo build --workspace   # build everything
cargo test --workspace    # unit tests (avbd-solver + avbd-bevy)
cargo bench --package avbd-solver --bench solver_step   # Criterion benchmarks
```

### Running the app

```sh
cargo run --package avbd-bevy
```

This opens the "AVBD" window and renders the flag scene (paper Fig. 5): a 20-segment
pole (ball joints + angular springs that resist bending) with a mass-spring cloth
attached via infinite-stiffness joints, fluttering under a periodic wind. The
solver steps at a fixed timestep (default `dt = 1/60` s) accumulated from frame
time, so the simulation is frame-rate independent.

### User interface

| Key | Action |
|-----|--------|
| `G` | Toggle debug draw: contact-point markers, constraint-normal lines, and body velocity arrows, updated each frame from the solver state |

The scene needs no other input: the flag flutters on its own. The camera is fixed
at `(0, 3, 5)` looking at the origin (45° FOV). The box pile scene (left-mouse drag
picks a body via `Solver::pick` and drives it to follow the cursor; see
`avbd-bevy/src/box_pile.rs`) and the 50-link pendulum scene (`avbd-bevy/src/pendulum.rs`)
are kept in the codebase as headlessly verified reference scenes; the live app
renders the flag scene.

## Solver parameters

The defaults below are those of the C++ reference implementation (`Solver::defaultParams` in
`savant117/avbd-demo3d`, `solver.cpp`) as mirrored by `Solver::new()` in
[`avbd-solver/src/solver.rs`](avbd-solver/src/solver.rs); the penalty/collision constants are
ported from the C++ `solver.h` and live in [`avbd-solver/src/forces/manifold.rs`](avbd-solver/src/forces/manifold.rs)
(`PENALTY_MIN`, `PENALTY_MAX`, `COLLISION_MARGIN`, `STICK_THRESH`) and
[`avbd-solver/src/forces/joint.rs`](avbd-solver/src/forces/joint.rs) (`PENALTY_MIN`, `PENALTY_MAX`).
They correspond to [Table 2 of the paper](https://doi.org/10.1145/3731195)
(Giles, Diaz, Yuksel, *Augmented Vertex Block Descent*, ACM Trans. Graph., 2025) — note the demo
intentionally deviates from the paper's "used" values (β = 10, α = 0.95, γ = 0.99): the C++
`defaultParams()` comment states the choice of β "depends on the length, mass, and constraint
function scales (ie units) of your simulation", and the demo uses larger β values for that reason.

| Parameter | Default | What it controls | Recommended range | Symptoms of mis-tuning |
|-----------|---------|------------------|-------------------|------------------------|
| `dt` | `1/60` s | Timestep. The Bevy app accumulates frame time and steps in integer multiples of `dt`, so the simulation is frame-rate independent. | `1/120`–`1/30` | Too large: stiff joints/contacts overshoot, jitter, unstable stacks. Too small: more CPU work per simulated second, no stability benefit. |
| `gravity` | `-10.0` (along Y; the C++ reference applies it along Z) | Gravity strength. Scenes can override per-scene (e.g. the flag scene uses `−5` to reduce cloth sag). | Scene-dependent; `−10` matches the reference | Too large: objects fall faster, stronger contact forces. Too small: floaty behavior, weak contact pressure. |
| `iterations` | `10` | Number of Gauss–Seidel primal/dual iterations per step — how far the solve converges in one step. | 5–20 (paper parameter tests use 20; benchmarks use 4) | Too few: joint stretching, contact penetration, visible constraint error. Too many: CPU cost with little visible benefit. |
| `beta_lin` | `10000.0` | Ramping rate of the linear penalty per iteration (`penalty += \|C\|·β`), i.e. how fast linear constraints (contact normal, joint position) become stiff. | Paper suggests ~1–1000; the demo uses 10000 to match its units | Too small: slow convergence — it takes many frames to build up sufficient stiffness and dual variables. Too large: excessive stiffness, energy injection, possible instability. |
| `beta_ang` | `100.0` | Same as `beta_lin`, but for angular constraints (joint orientation). | Paper suggests ~1–1000; the demo uses 100 | Same as `beta_lin` |
| `alpha` | `0.99` | Stabilization: the fraction of the previous frame's constraint error corrected in the current frame (Baumgarte-like spread of error correction). | `[0, 1]` (paper uses 0.95) | Too small: explosive error correction → jitter and energy injection. Too close to 1: old error is never corrected and accumulates over time. |
| `gamma` | `0.999` | Warmstarting decay: multiplies the penalty and dual λ each step (new constraints start at `PENALTY_MIN` and ramp up from there). | `[0, 1)` — must be `< 1` (paper uses 0.99) | Too small (→ 0): warmstarting disabled → poor convergence, everything recomputed from scratch each frame. `1`: invalid — the penalty could never decrease. |
| `PENALTY_MIN` | `1.0` | Lower clamp on the penalty; the initial penalty of a newly created constraint. | — | Too large: new contacts start out overly stiff. |
| `PENALTY_MAX` | `1e10` | Upper clamp on the penalty ramp. Joints additionally cap the ramp at their material stiffness. | — | Too small: constraints never get stiff enough. |
| `COLLISION_MARGIN` | `0.01` | Contact dead zone: contact force only acts when penetration exceeds this margin (prevents flickering contacts). | Scene-scale dependent (e.g. 0.005–0.05) | Too small: contacts flicker at the boundary. Too large: bodies visibly sink before force engages (resting gap settles at the margin). |
| `STICK_THRESH` | `1e-5` | Tangential residual below which a contact counts as "sticking" (static friction). | Scene-scale dependent (e.g. 1e-6–1e-3) | Too large: sliding contacts mis-detected as sticking → stick-slip jitter. Too small: contacts always slide, no static friction. |

`dt`, `gravity`, `iterations`, and `params` (`alpha`, `gamma`, `beta_lin`, `beta_ang`) are public
fields on [`Solver`](avbd-solver/src/solver.rs) and can be set per scene at build time (see the
flag and pendulum scenes for examples). The penalty/collision constants are module-level `const`s
in this port and are not tunable at runtime.

## Performance

The Phase 7 target (see [`PLAN.md`](PLAN.md)) is **≥ 5,000 boxes @ 60 fps on a desktop CPU with
≤ 4 iterations** — a single `Solver::step()` must fit the ~16.67 ms frame budget.

### Criterion benchmark

The Criterion benchmark (`avbd-solver/benches/solver_step.rs`) runs the canonical 5,000-box
scene — a 50 × 50 × 2 grid of unit cubes at 1.1 spacing (~31,704 broad-phase candidate pairs
per step) — with `iterations = 4`. Measured with [Criterion](https://criterion.rs) (median of
100 samples, release build, 16-core desktop CPU).

| Benchmark | Median time / step | 60 fps budget | Status |
|-----------|--------------------|---------------|--------|
| `Solver::step` (sequential) | ~10.62 ms `[10.571, 10.666]` | 16.67 ms | ✅ within budget |
| `Solver::step_parallel` (rayon) | ~10.42 ms `[10.350, 10.502]` | 16.67 ms | ✅ within budget |

### Iterations vs. stability

Total constraint error (sum of per-force constraint violations) after 60 steps on the
flag scene (paper Fig. 5 — a high stiffness-ratio case with infinite-stiffness joints
against soft cloth springs):

| iterations | AVBD constraint error | VBD constraint error | VBD / AVBD |
|------------|-----------------------|----------------------|------------|
| 1   | 1.463 | 7.977 | 5.45× |
| 5   | 0.248 | 3.573 | 14.4× |
| 20  | 0.085 | 2.547 | 30.1× |
| 100 | 0.069 | 2.328 | 33.7× |

The AVBD constraint error decreases monotonically with the iteration count, reaching
near-convergence (`< 0.1`) by 20 iterations, while VBD (fixed penalty, no dual update)
plateaus ~30× higher. The augmented-Lagrangian penalty ramp makes this advantage grow
as the iteration count increases. Full sweep (flag + spring-ratio scenes, both methods):
[`logs/us022-convergence-sweep.md`](logs/us022-convergence-sweep.md).

### Body count vs. FPS

Step cost on the canonical grid (unit cubes at 1.1 spacing, 2 layers, no ground — so no
active contacts; see [Notes](#notes) below), release build, best of 3 runs. "FPS" is the
physics-only ceiling: `1000 ms / step time` (i.e. the maximum frame rate physics alone can
sustain, excluding rendering).

| Body count | Step (sequential) | Step (parallel) | FPS (sequential) | FPS (parallel) |
|------------|-------------------|-----------------|------------------|----------------|
| 100 | 0.135 ms | — | ~7,400 | — |
| 500 | 0.829 ms | — | ~1,200 | — |
| 1,000 | 1.669 ms | — | ~599 | — |
| 2,500 | 3.970 ms | 3.884 ms | ~252 | ~258 |
| 5,000 | 11.692 ms | 11.495 ms | ~85.5 | ~87.0 |

At the default `iterations = 10`, the 5,000-box step is 13.811 ms (sequential) /
12.215 ms (parallel) — still within the 16.67 ms frame budget.

### Notes

- **The canonical grid has no active contacts.** The scene has no ground; the two layers fall
  together at the same acceleration, so the 1.1 spacing between them is preserved and the boxes
  never overlap — the force set stays empty (`forces = 0`) for the entire run. The measured
  time therefore reflects the per-step cost of the spatial-hash broad phase, body initialization,
  and the (empty) primal loop — **not** the cost of solving active contact manifolds.
- **With a ground (active-contact stress test).** Adding a ground so all 5,000 boxes rest on it
  produces 5,000 active contact manifolds. Measured in release (20 steps after settle):
  `Solver::step` ≈ **430 ms/step** and `Solver::step_parallel` ≈ **104 ms/step** — both well over
  the 16.67 ms budget. At this load the dominant cost is the primal loop solving the active
  manifolds (4 iterations × 5,000 forces). This is the case the Phase 7 milestone (box-pile at 60
  fps) targets and remains open work.
- **Hardware.** Numbers are host-specific (16-core desktop CPU, release profile). Re-run the
  benchmark on your machine to compare against the target.

## References

- **Paper:** Giles, Diaz, Yuksel, *Augmented Vertex Block Descent*, ACM Transactions on
  Graphics, 2025 (SIGGRAPH 2025). <https://doi.org/10.1145/3731195>
- **C++ reference implementation:** [savant117/avbd-demo3d](https://github.com/savant117/avbd-demo3d)
  — the Rust port mirrors this demo's parameters and behavior; see [`PLAN.md`](PLAN.md) for
  the C++→Rust port map and [`GOAL.md`](GOAL.md) for the project goals.
- **Engine:** [Bevy 0.20](https://bevyengine.org).
