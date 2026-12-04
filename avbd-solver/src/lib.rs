//! AVBD (Augmented Vertex Block Descent) — a primal position-based rigid-body solver.
//!
//! Pure Rust, no Bevy dependency: the solver is the single source of truth for
//! body state and is unit-testable headlessly (no window).
//!
//! Planned modules (see PLAN.md for the port map):
//! - `maths` — glam-based linear algebra helpers + coupled 6x6 LDL^T solve
//! - `body` — `RigidBody` (6-DOF: position, orientation, velocities, mass, inertia)
//! - `force` — `Force` trait (`initialize`, `update_primal`, `update_dual`)
//! - `forces` — `spring`, `joint` (ball-socket), `manifold` (contacts)
//! - `collision` — OBB-OBB SAT narrow phase, broad phase
//! - `solver` — `Solver` struct + `step()` (inertial position, warmstart,
//!   N-iteration sequential Gauss-Seidel primal loop, BDF1 velocity update)

pub mod maths;
pub mod body;
pub mod force;
pub mod forces;
pub mod collision;
pub mod solver;
