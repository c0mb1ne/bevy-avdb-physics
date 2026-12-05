//! AVBD (Augmented Vertex Block Descent) — a primal position-based rigid-body solver.
//!
//! Pure Rust, no Bevy dependency: the solver is the single source of truth for
//! body state and is unit-testable headlessly (no window).
//!
//! Planned modules (see PLAN.md for the port map):
//! - `maths` — glam-based linear algebra helpers + coupled 6x6 LDL^T solve
//! - `body` — `RigidBody` (6-DOF: position, orientation, velocities, mass, inertia)
//! - `coloring` — greedy vertex coloring of the body graph (parallel-primal groundwork)
//! - `force` — `Force` trait (`initialize`, `update_primal`, `update_dual`)
//! - `forces` — `spring`, `joint` (ball-socket), `manifold` (contacts)
//! - `collision` — OBB-OBB SAT narrow phase, naive O(n²) broad phase
//! - `broad_phase` — spatial hash grid broad phase
//! - `solver` — `Solver` struct + `step()` (inertial position, warmstart,
//!   N-iteration sequential Gauss-Seidel primal loop, BDF1 velocity update)
//! - `sequential_impulse` — Box2D-style sequential-impulse velocity solver
//!   (reference for the US-034 friction comparison against AVBD)
//! - `gpu` — (optional `gpu` feature) wgpu-based GPU primal step: the per-body
//!   6x6 LDL^T solve + delta application run in parallel on the GPU, consuming
//!   the stamped systems exposed by [`solver::Solver::stamp_body_systems`]

pub mod maths;
pub mod body;
pub mod coloring;
pub mod force;
pub mod forces;
pub mod collision;
pub mod broad_phase;
pub mod solver;
pub mod sequential_impulse;
#[cfg(feature = "gpu")]
pub mod gpu;
