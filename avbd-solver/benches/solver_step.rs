//! Criterion benchmarks for the AVBD solver step.
//!
//! Headline target (see PLAN.md Phase 7 and US-019): **5,000 boxes at 60 fps
//! with <= 4 iterations**, i.e. a single `Solver::step()` must fit in the
//! ~16.67 ms frame budget.
//!
//! The scene is the canonical 5,000-box grid: a 50 x 50 x 2 arrangement of
//! unit cubes at 1.1 spacing (matching `build_5000_grid()` in `broad_phase.rs`),
//! which yields ~31,704 broad-phase candidate pairs per step.

use avbd_solver::body::RigidBody;
use avbd_solver::solver::Solver;
use criterion::{criterion_group, criterion_main, Criterion};
use glam::Vec3;
use std::hint::black_box;

/// A unit cube (density 1, friction 0.5) at `position` — same as the test
/// helper in `broad_phase.rs`.
fn cube(position: Vec3) -> RigidBody {
    RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, position, Vec3::ZERO)
}

/// Build the 5,000-box scene (50 x 50 x 2 grid at 1.1 spacing) with
/// `iterations = 4`.
fn build_scene() -> Solver {
    const GRID: usize = 50;
    let mut bodies: Vec<RigidBody> = Vec::with_capacity(GRID * GRID * 2);
    for layer in 0..2 {
        for y in 0..GRID {
            for x in 0..GRID {
                let position = Vec3::new(x as f32 * 1.1, layer as f32 * 1.1, y as f32 * 1.1);
                bodies.push(cube(position));
            }
        }
    }
    let mut solver = Solver::new(bodies, vec![]);
    solver.iterations = 4;
    solver
}

/// Benchmark the sequential Gauss-Seidel step.
fn bench_step(c: &mut Criterion) {
    let mut solver = build_scene();
    // Warm up: warm the CPU caches and settle the force set so the measured
    // iterations reflect steady-state step cost rather than one-off effects.
    for _ in 0..10 {
        solver.step();
    }
    let mut group = c.benchmark_group("Solver::step (5000 boxes, 4 iterations)");
    group.bench_function("step", |b| {
        b.iter(|| black_box(solver.step()));
    });
    group.finish();
}

/// Benchmark the rayon-parallel primal step.
fn bench_step_parallel(c: &mut Criterion) {
    let mut solver = build_scene();
    for _ in 0..10 {
        solver.step_parallel();
    }
    let mut group = c.benchmark_group("Solver::step_parallel (5000 boxes, 4 iterations)");
    group.bench_function("step_parallel", |b| {
        b.iter(|| black_box(solver.step_parallel()));
    });
    group.finish();
}

criterion_group!(benches, bench_step, bench_step_parallel);
criterion_main!(benches);
