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

## Building, testing, benchmarking

```sh
cargo build --workspace   # build everything
cargo test --workspace    # unit tests (avbd-solver + avbd-bevy)
cargo bench --package avbd-solver --bench solver_step   # Criterion benchmarks
```

## Performance

The Phase 7 target (see [`PLAN.md`](PLAN.md)) is **≥ 5,000 boxes @ 60 fps on a desktop CPU with
≤ 4 iterations** — a single `Solver::step()` must fit the ~16.67 ms frame budget.

The Criterion benchmark (`avbd-solver/benches/solver_step.rs`) runs the canonical 5,000-box scene —
a 50 × 50 × 2 grid of unit cubes at 1.1 spacing (~31,704 broad-phase candidate pairs per step) —
with `iterations = 4`. Measured with [Criterion](https://criterion.rs) (median of 100 samples,
release build, 16-core desktop CPU).

| Benchmark | Median time / step | 60 fps budget | Status |
|-----------|--------------------|---------------|--------|
| `Solver::step` (sequential) | ~10.62 ms `[10.571, 10.666]` | 16.67 ms | ✅ within budget |
| `Solver::step_parallel` (rayon) | ~10.42 ms `[10.350, 10.502]` | 16.67 ms | ✅ within budget |

### Notes

- **The canonical grid has no active contacts.** The scene has no ground; the two layers fall
  through each other, so the force set stays empty (`forces = 0`) for the entire run. The measured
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
