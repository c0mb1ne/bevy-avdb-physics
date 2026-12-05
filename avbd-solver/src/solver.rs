//! `Solver` — the AVBD solver that steps all bodies forward in time.
//!
//! Ported from the C++ `Solver` struct in `solver.cpp` / `solver.h`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles).
//!
//! The solver owns all bodies (`Vec<RigidBody>`) and all forces
//! (`Vec<Box<dyn Force>>`) and implements one timestep (`step`) that mirrors
//! the C++ reference:
//!
//! ```text
//! 1. Collision detection (broad phase)    (spatial hash grid; creates a
//!    Manifold for every overlapping bounding-sphere pair not already
//!    constrained)
//! 2. Initialize + warmstart forces        (remove forces that report inactive)
//! 3. Initialize + warmstart bodies        (inertial position, adaptive warmstart)
//! 4. N-iteration sequential Gauss-Seidel primal loop (6x6 LDL^T solve per body)
//!    + dual update per force
//! 5. BDF1 velocity update
//! ```
//!
//! **Gravity convention:** the C++ reference applies its scalar `gravity`
//! along the Z axis (`float3{0, 0, gravity}`) because the demo is Z-up. This
//! port targets Bevy, which is Y-up, so the same scalar `gravity` is applied
//! along the **Y** axis (`Vec3::new(0, gravity, 0)`). With `gravity = -10` a
//! body accelerates 10 units/s^2 downward. The algorithm itself is unchanged.
//!
//! **Inertial position:** the C++ reference computes
//! `inertialLin = positionLin + velocityLin * dt + gravity * dt^2` — note there
//! is **no `0.5` factor** (the gravity term is `gravity * dt^2`, not
//! `0.5 * gravity * dt^2`). This port keeps that exactly, since the C++
//! reference is the source of truth for the algorithm details.

use crate::body::RigidBody;
use crate::broad_phase::broad_phase_hash;
use crate::coloring::color_bodies;
use crate::force::{Force, SolverParams};
use crate::forces::manifold::Manifold;
use crate::maths::{self, rotate, Mat3, Quat, Vec3};

use rayon::prelude::*;
use std::collections::HashSet;

/// The AVBD solver: owns the bodies, the forces, and the step logic.
///
/// Mirrors the C++ `Solver` struct. `dt`, `gravity` and `iterations` are the
/// global simulation parameters; [`SolverParams`] holds the per-force
/// stabilization/penalty parameters (`alpha`, `gamma`, `beta_lin`, `beta_ang`).
pub struct Solver {
    /// All rigid bodies in the simulation.
    pub bodies: Vec<RigidBody>,
    /// All forces acting in the simulation (polymorphic).
    pub forces: Vec<Box<dyn Force>>,
    /// Color of each body, from the greedy vertex coloring (see
    /// [`crate::coloring::color_bodies`]). Adjacent bodies (connected by a
    /// force) always carry different colors — what lets the primal step be
    /// parallelized per color class in a future step. Recomputed every step
    /// once the force set is finalized.
    pub body_colors: Vec<usize>,
    /// Timestep, in seconds.
    pub dt: f32,
    /// Gravity scalar (applied along Y in this port; C++ applies along Z).
    pub gravity: f32,
    /// Number of primal-dual iterations per step.
    pub iterations: usize,
    /// Per-force stabilization/penalty parameters.
    pub params: SolverParams,
    /// Total number of times [`Solver::step`] has been called.
    pub steps: usize,
}

/// A per-body linear system stamped for the primal step.
///
/// This is the complete input the primal solve needs for a single body: the
/// body's mass and current state (position, orientation) plus the 6x6 Hessian
/// blocks and the force right-hand side, after every force has been stamped
/// into them. The Hessian blocks use the lower-triangle convention that
/// [`crate::maths::solve`] expects (`lhs_lin`/`lhs_ang` are read as lower
/// triangles, `lhs_cross` is read in full).
///
/// The GPU primal step ([`crate::gpu::Gpu::primal_step`]) consumes these
/// systems and runs the solve + delta application in parallel on the GPU; the
/// CPU primal loop uses the same systems (see [`Solver::stamp_body_systems`]).
pub struct BodySystem {
    /// Mass of the body (0 for static / kinematic bodies, which get no update).
    pub mass: f32,
    /// Current linear position (center of mass).
    pub position: Vec3,
    /// Current orientation (unit quaternion).
    pub orientation: Quat,
    /// Linear-linear Hessian block (lower triangle is read).
    pub lhs_lin: Mat3,
    /// Angular-angular Hessian block (lower triangle is read).
    pub lhs_ang: Mat3,
    /// Angular x linear Hessian block (read in full).
    pub lhs_cross: Mat3,
    /// Linear force right-hand side.
    pub rhs_lin: Vec3,
    /// Angular force right-hand side.
    pub rhs_ang: Vec3,
}

/// A hit reported by [`Solver::pick`]: the body the ray strikes first, the hit
/// point and the outward normal of the face it struck.
///
/// Both [`PickHit::local`] and [`PickHit::normal`] are in the hit body's
/// **local frame** (before the body's position/orientation is applied),
/// matching the C++ reference, which writes the hit point into the body-local
/// `local` parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit {
    /// Index of the hit body in [`Solver::bodies`].
    pub body: usize,
    /// Hit point in the body's local frame.
    pub local: Vec3,
    /// Outward normal of the struck face in the body's local frame.
    pub normal: Vec3,
}

impl Solver {
    /// Create a solver with the given bodies and forces, using the C++
    /// reference default parameters (`Solver::defaultParams`).
    pub fn new(bodies: Vec<RigidBody>, forces: Vec<Box<dyn Force>>) -> Self {
        // Compute the coloring before moving `bodies`/`forces` into the struct.
        let body_colors = color_bodies(&bodies, &forces);
        Self {
            bodies,
            forces,
            body_colors,
            dt: 1.0 / 60.0,
            gravity: -10.0,
            iterations: 10,
            params: SolverParams {
                alpha: 0.99,
                gamma: 0.999,
                beta_lin: 10000.0,
                beta_ang: 100.0,
                vbd_mode: false,
            },
            steps: 0,
        }
    }

    /// Advance the simulation by one timestep — C++ `Solver::step()`.
    ///
    /// Uses the sequential Gauss-Seidel primal loop (bodies updated in
    /// body-index order). See [`Solver::step_parallel`] for the rayon-parallel
    /// variant.
    pub fn step(&mut self) {
        self.step_impl(false);
    }

    /// Advance the simulation by one timestep, using the rayon-parallel primal
    /// loop (bodies processed per color class, see
    /// [`Solver::primal_iteration_parallel`]).
    ///
    /// Every part of the step is identical to [`Solver::step`] except the
    /// primal loop: here, all bodies of the same color are updated concurrently
    /// (a valid body coloring guarantees that no two bodies of the same color
    /// are connected by a force, so there is no data race), and the color
    /// classes are applied in order. The result is equivalent to the
    /// sequential step up to floating-point tolerance.
    pub fn step_parallel(&mut self) {
        self.step_impl(true);
    }

    /// Stamp the per-body linear systems for the current primal step.
    ///
    /// This runs the force stamping on the CPU (forces are heterogeneous
    /// `Box<dyn Force>`, so the stamping can't be moved to the GPU) and returns
    /// the complete 6x6 system — Hessian blocks plus force right-hand side —
    /// for every body, in body order. The returned [`BodySystem`]s are the only
    /// input the GPU primal step needs to run the solve and delta application
    /// (see [`crate::gpu::Gpu::primal_step`]).
    ///
    /// The body state is read as-is; this method does not mutate the solver.
    pub fn stamp_body_systems(&self) -> Vec<BodySystem> {
        let dt2 = self.dt * self.dt;
        self.bodies
            .iter()
            .enumerate()
            .map(|(body_idx, _)| {
                stamp_body_system(&self.bodies, &self.forces, &self.params, body_idx, dt2)
            })
            .collect()
    }

    /// Shared implementation of [`Solver::step`] / [`Solver::step_parallel`].
    ///
    /// `parallel_primal` selects whether the primal loop of each iteration
    /// runs in parallel (bodies grouped by color class) or sequentially (in
    /// body-index order).
    fn step_impl(&mut self, parallel_primal: bool) {
        self.steps += 1;
        // 1. Broadphase collision detection (spatial hash grid, C++ `Solver::step`).
        //    The broad phase reports every pair of bodies whose bounding
        //    spheres (half the space diagonal of each box, C++ `Rigid::radius`)
        //    overlap; for each candidate pair that has no existing force
        //    between the two bodies, create a new `Manifold` so the narrow
        //    phase (`Manifold::initialize` -> `collide`) can test it. A
        //    surviving manifold is itself a force, so the `constrained_to`
        //    check keeps the existing manifold for a pair that is still
        //    touching — its per-contact state (penalty, lambda, stick, C0)
        //    persists across frames via the feature-key merge in
        //    [`Manifold::initialize`].
        //
        //    The "already constrained" check is an O(1) hash-set lookup
        //    (built once from the current forces' `body_indices`) instead of an
        //    O(n_forces) linear scan per candidate pair: with many candidate
        //    pairs and many forces the scan was O(n_pairs * n_forces) and
        //    dominated the whole step on large scenes. For every force type
        //    `constrained_to(a, b)` is equivalent to the normalized
        //    `body_indices()` pair, so the set is an exact stand-in.
        let mut existing_pairs: HashSet<(usize, usize)> = self.forces
            .iter()
            .filter_map(|f| f.body_indices())
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        for (a, b) in broad_phase_hash(&self.bodies) {
            // `broad_phase_hash` yields pairs with `a < b`.
            if !existing_pairs.contains(&(a, b)) {
                self.forces.push(Box::new(Manifold::new(a, b)));
                existing_pairs.insert((a, b));
            }
        }

        // 2. Initialize forces, dropping any that report inactive.
        //    (drain gives ownership of each Box so `initialize(&mut self, ..)`
        //    can be called; `Vec::retain` only hands out shared references)
        let mut active_forces = Vec::with_capacity(self.forces.len());
        for mut force in self.forces.drain(..) {
            if force.initialize(&self.params, &self.bodies) {
                active_forces.push(force);
            }
        }
        self.forces = active_forces;

        // Recompute the body coloring from the final set of forces. The
        // coloring (adjacent bodies never share a color) is what allows the
        // primal step to be parallelized per color class.
        // This runs after the broad phase (which may add manifolds) and after
        // the force initialization (which may drop inactive forces), so the
        // graph exactly matches the forces stamped in the primal loop below.
        self.body_colors = color_bodies(&self.bodies, &self.forces);

        // 3. Initialize and warmstart the bodies (inertial position + warmstart).
        //    Copy dt/gravity out so we don't hold a borrow of self across the loop.
        let dt = self.dt;
        let gravity = self.gravity;
        for body in self.bodies.iter_mut() {
            compute_inertial_position(body, dt, gravity);
            adaptive_warmstart(body, dt, gravity);
        }

        // 4. Main solver loop: N iterations of (primal update, dual update).
        for _ in 0..self.iterations {
            if parallel_primal {
                self.primal_iteration_parallel();
            } else {
                self.primal_iteration();
            }
            self.dual_iteration();
        }

        // 5. Compute velocities (BDF1) after the final iteration.
        for body in self.bodies.iter_mut() {
            bdf1_velocity(body, self.dt);
        }
    }

    /// One pass of the sequential Gauss-Seidel primal update — C++ primal loop
    /// body. For each dynamic body, build the 6x6 Hessian/right-hand-side, stamp
    /// every force, solve with LDL^T, and apply the update.
    fn primal_iteration(&mut self) {
        let dt2 = self.dt * self.dt;
        for body_idx in 0..self.bodies.len() {
            // Stamp this body's linear system (reads the bodies and forces).
            let system = stamp_body_system(&self.bodies, &self.forces, &self.params, body_idx, dt2);
            // Skip static / kinematic bodies.
            if system.mass <= 0.0 {
                continue;
            }

            // Solve the SPD linear system using LDL and apply the update (Eq. 4).
            let (dx_lin, dx_ang) = maths::solve(
                system.lhs_lin,
                system.lhs_ang,
                system.lhs_cross,
                -system.rhs_lin,
                -system.rhs_ang,
            );
            let body = &mut self.bodies[body_idx];
            body.position = system.position + dx_lin;
            body.orientation = quat_add_vec3(body.orientation, dx_ang);
        }
    }

    /// One pass of the parallel primal update — bodies grouped by color.
    ///
    /// Unlike [`Solver::primal_iteration`], which updates bodies strictly in
    /// body-index order (sequential Gauss-Seidel), this processes all bodies of
    /// one color at once: because a valid body coloring guarantees that no two
    /// bodies of the same color are connected by a force, every body in a color
    /// class can read the current body state and stamp its forces concurrently,
    /// with no data race. Color classes are then applied in increasing order, so
    /// a body only ever reads the (possibly already-updated) state of bodies in
    /// earlier color classes.
    ///
    /// The result is equivalent to the sequential step up to floating-point
    /// tolerance: both are valid (block) Gauss-Seidel schemes on the same
    /// system, differing only in the order in which each body observes its
    /// neighbors' mid-iteration updates.
    fn primal_iteration_parallel(&mut self) {
        let dt2 = self.dt * self.dt;
        let n = self.bodies.len();

        // Maximum color in use, so we iterate over every color class.
        let max_color = self.body_colors.iter().max().copied().unwrap_or(0);

        for color in 0..=max_color {
            // Body indices carrying this color.
            let indices: Vec<usize> = (0..n).filter(|&i| self.body_colors[i] == color).collect();
            if indices.is_empty() {
                continue;
            }

            // Phase 1 (parallel): compute each body's displacement. The force's
            // `update_primal` only reads the bodies and the forces themselves, so
            // all bodies in this color class can be processed concurrently.
            let bodies = &self.bodies;
            let forces = &self.forces;
            let params = &self.params;
            let deltas: Vec<(Vec3, Vec3)> = indices.par_iter()
                .map(|&body_idx| compute_body_delta(bodies, forces, params, body_idx, dt2))
                .collect();

            // Phase 2: apply the displacements. Each write targets a distinct
            // body (no two bodies in a color class share a force), so this is
            // data-race free; it runs sequentially because the work per body is
            // trivial compared with the parallel solve above.
            for (body_idx, &(dx_lin, dx_ang)) in indices.iter().zip(deltas.iter()) {
                let body = &mut self.bodies[*body_idx];
                body.position += dx_lin;
                body.orientation = quat_add_vec3(body.orientation, dx_ang);
            }
        }
    }

    /// One pass of the dual update — C++ dual loop body.
    fn dual_iteration(&mut self) {
        for force in self.forces.iter_mut() {
            force.update_dual(&self.params, &self.bodies);
        }
    }

    /// Ray-cast against every dynamic body's oriented bounding box (OBB slab
    /// test) and return the body the ray hits first — C++ `Solver::pick`.
    ///
    /// The ray is transformed into each body's local frame (inverting its
    /// orientation and subtracting its position), then the standard OBB slab
    /// test runs: for each axis the near/far distances to the two box faces
    /// are computed, and the ray hits only if every axis keeps the near
    /// distance ahead of the far one. Bodies with `mass <= 0` (static) are
    /// skipped.
    ///
    /// Returns [`None`] when the ray misses every dynamic body. The hit point
    /// and normal are reported in the hit body's local frame (see
    /// [`PickHit`]).
    pub fn pick(&self, origin: Vec3, dir: Vec3) -> Option<PickHit> {
        const EPSILON: f32 = 1.0e-6;
        let mut best_t = f32::INFINITY;
        let mut best_body: Option<usize> = None;
        let mut best_local = Vec3::ZERO;
        let mut best_normal = Vec3::ZERO;

        // Ray-cast against each OBB by transforming the ray into body local space.
        for (idx, body) in self.bodies.iter().enumerate() {
            if body.mass <= 0.0 {
                continue;
            }

            let inv_rot = body.orientation.conjugate();
            let o = rotate(inv_rot, origin - body.position);
            let d = rotate(inv_rot, dir);
            let half = body.size * 0.5;

            let mut t_enter = 0.0;
            let mut t_exit = f32::INFINITY;
            let mut hit = true;
            // The axis whose near (resp. far) face set `t_enter` (resp.
            // `t_exit`); used to choose the struck face's normal.
            let mut t_enter_axis: Option<usize> = None;
            let mut t_exit_axis: Option<usize> = None;

            for i in 0..3 {
                if d[i].abs() < EPSILON {
                    if o[i] < -half[i] || o[i] > half[i] {
                        hit = false;
                        break;
                    }
                    continue;
                }

                let inv_d = 1.0 / d[i];
                let mut t0 = (-half[i] - o[i]) * inv_d;
                let mut t1 = (half[i] - o[i]) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }

                if t0 > t_enter {
                    t_enter = t0;
                    t_enter_axis = Some(i);
                }
                if t1 < t_exit {
                    t_exit = t1;
                    t_exit_axis = Some(i);
                }
                if t_enter > t_exit {
                    hit = false;
                    break;
                }
            }

            if !hit {
                continue;
            }

            // C++: `tHit = tEnter >= 0.0 ? tEnter : tExit` — `t_enter` is
            // initialised to 0 and only ever increased, so the `t_exit` branch
            // is unreachable; kept for faithfulness to the reference.
            let t_hit = if t_enter >= 0.0 { t_enter } else { t_exit };
            if t_hit < 0.0 {
                continue;
            }

            if t_hit < best_t {
                best_t = t_hit;
                best_body = Some(idx);
                best_local = o + d * t_hit;
                best_normal = pick_face_normal(t_enter_axis, t_exit_axis, d);
            }
        }

        best_body.map(|body| PickHit {
            body,
            local: best_local,
            normal: best_normal,
        })
    }
}

/// Outward normal of the face the ray struck, in the body's local frame.
///
/// When the ray arrives from outside the box, the struck face is the *entry*
/// face (the axis that set `t_enter`); its outward normal points opposite to
/// the ray direction. When the ray starts inside (or exactly on) the box, no
/// axis sets `t_enter` and the hit is the *exit* face (the axis that set
/// `t_exit`); its outward normal points along the ray direction.
fn pick_face_normal(t_enter_axis: Option<usize>, t_exit_axis: Option<usize>, dir: Vec3) -> Vec3 {
    match (t_enter_axis, t_exit_axis) {
        (Some(i), _) => {
            let axis = axis_unit(i);
            if dir[i] > 0.0 {
                -axis
            } else {
                axis
            }
        }
        (None, Some(i)) => {
            let axis = axis_unit(i);
            if dir[i] > 0.0 {
                axis
            } else {
                -axis
            }
        }
        // Degenerate zero ray: no face is well defined.
        (None, None) => Vec3::ZERO,
    }
}

/// Local-frame unit axis vector for OBB slab axis `i` (0 = X, 1 = Y, 2 = Z).
#[inline]
fn axis_unit(i: usize) -> Vec3 {
    match i {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

/// Gravity as a world-space vector. Bevy is Y-up, so the scalar `gravity` is
/// applied along the Y axis (the C++ reference applies it along Z, which is up
/// in that demo).
#[inline]
fn gravity_vec(gravity: f32) -> Vec3 {
    Vec3::new(0.0, gravity, 0.0)
}

/// C++ `quat + float3`: `normalize(a + quat{b.x, b.y, b.z, 0} * a * 0.5)`.
/// Applies a small angular displacement `b` (in radians) to orientation `a`.
#[inline]
fn quat_add_vec3(a: Quat, b: Vec3) -> Quat {
    let q = Quat::from_xyzw(b.x, b.y, b.z, 0.0);
    (a + q * a * 0.5).normalize()
}

/// C++ `quat - quat`: `(a * inverse(b)).vec() * 2.0`.
/// The angular displacement (in radians) from orientation `b` to `a`.
#[inline]
fn orientation_sub(a: Quat, b: Quat) -> Vec3 {
    (a * b.inverse()).xyz() * 2.0
}

/// Stamp a single body's linear system for the primal step.
///
/// Reads the body's current state, initializes the 6x6 Hessian / right-hand-side
/// (Eqs. 5, 6), and stamps every active force into them. Returns the complete
/// [`BodySystem`] (mass, position, orientation, Hessian blocks, RHS) that the
/// primal solve consumes. This is the per-body work shared by the sequential
/// loop (`Solver::primal_iteration`), the parallel loop
/// (`Solver::primal_iteration_parallel`) and the GPU primal step
/// (`crate::gpu::Gpu::primal_step`); they differ only in which neighbor state
/// each body reads.
fn stamp_body_system(
    bodies: &[RigidBody],
    forces: &[Box<dyn Force>],
    params: &SolverParams,
    body_idx: usize,
    dt2: f32,
) -> BodySystem {
    // Read the body's current state into locals (all Copy types).
    let body = &bodies[body_idx];
    let mass = body.mass;
    let position = body.position;
    let inertial_lin = body.inertial_lin;
    let orientation = body.orientation;
    let inertial_ang = body.inertial_ang;
    let moment = body.moment;

    // Initialize the left and right hand sides of the linear system (Eqs. 5, 6).
    let mlin = Mat3::from_diagonal(Vec3::new(mass, mass, mass));
    let mang = Mat3::from_diagonal(Vec3::new(moment.x, moment.y, moment.z));
    let mut lhs_lin = mlin / dt2;
    let mut lhs_ang = mang / dt2;
    let mut lhs_cross = Mat3::ZERO;
    let mut rhs_lin = mlin / dt2 * (position - inertial_lin);
    let mut rhs_ang = mang / dt2 * orientation_sub(orientation, inertial_ang);

    // Stamp every force into the body's linear system. The force reads `bodies`
    // immutably and is read immutably here (shared across the parallel loop).
    for force in forces.iter() {
        force.update_primal(
            bodies,
            body_idx,
            params,
            &mut lhs_lin,
            &mut lhs_ang,
            &mut lhs_cross,
            &mut rhs_lin,
            &mut rhs_ang,
        );
    }

    BodySystem {
        mass,
        position,
        orientation,
        lhs_lin,
        lhs_ang,
        lhs_cross,
        rhs_lin,
        rhs_ang,
    }
}

/// Compute the primal displacement `(dx_lin, dx_ang)` for a single body, given
/// the current body state and the active forces.
///
/// This is the per-body work of the parallel primal iteration: stamp the body's
/// linear system ([`stamp_body_system`]), solve it with LDL^T, and return the
/// update to apply. Static bodies (mass <= 0) yield a zero displacement. The
/// same body is updated by the sequential loop ([`Solver::primal_iteration`])
/// and the parallel loop ([`Solver::primal_iteration_parallel`]); they differ
/// only in which neighbor state each body reads.
fn compute_body_delta(
    bodies: &[RigidBody],
    forces: &[Box<dyn Force>],
    params: &SolverParams,
    body_idx: usize,
    dt2: f32,
) -> (Vec3, Vec3) {
    let system = stamp_body_system(bodies, forces, params, body_idx, dt2);
    // Skip static / kinematic bodies.
    if system.mass <= 0.0 {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    // Solve the SPD linear system using LDL and return the update (Eq. 4).
    maths::solve(
        system.lhs_lin,
        system.lhs_ang,
        system.lhs_cross,
        -system.rhs_lin,
        -system.rhs_ang,
    )
}

/// Compute the inertial position (Eq 2): `position + velocity*dt + gravity*dt^2`.
///
/// Note: the C++ reference has **no `0.5`** on the gravity term.
fn compute_inertial_position(body: &mut RigidBody, dt: f32, gravity: f32) {
    body.inertial_lin = body.position + body.velocity * dt;
    if body.mass > 0.0 {
        body.inertial_lin += gravity_vec(gravity) * (dt * dt);
    }
    body.inertial_ang = quat_add_vec3(body.orientation, body.angular_velocity * dt);
}

/// Adaptive warmstart (from the original VBD paper): estimate the acceleration,
/// clamp the gravity-aligned component, and advance the initial guess. Also
/// saves the pre-warmstart position as the "initial" reference used by BDF1.
fn adaptive_warmstart(body: &mut RigidBody, dt: f32, gravity: f32) {
    let accel = (body.velocity - body.prev_velocity_lin) / dt;
    let accel_ext = accel.y * gravity.signum();
    let accel_weight = (accel_ext / gravity.abs()).clamp(0.0, 1.0);
    let accel_weight = if accel_weight.is_finite() { accel_weight } else { 0.0 };

    body.initial_lin = body.position;
    body.initial_ang = body.orientation;
    if body.mass > 0.0 {
        body.position = body.position + body.velocity * dt + gravity_vec(gravity) * (accel_weight * dt * dt);
        body.orientation = quat_add_vec3(body.orientation, body.angular_velocity * dt);
    }
}

/// BDF1 velocity update: `v = (x - x^-)/dt`, taken after the final iteration.
fn bdf1_velocity(body: &mut RigidBody, dt: f32) {
    body.prev_velocity_lin = body.velocity;
    if body.mass > 0.0 {
        body.velocity = (body.position - body.initial_lin) / dt;
        body.angular_velocity = orientation_sub(body.orientation, body.initial_ang) / dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::force::Force;
    use crate::maths::{Quat, Vec3};
    use crate::forces::joint::Joint;
    use crate::forces::spring::Spring;

    /// A force that reports itself as permanently inactive (or active), used to
    /// verify that the solver removes forces whose `initialize` returns false.
    struct MockActiveFlag {
        active: bool,
    }

    impl Force for MockActiveFlag {
        fn initialize(&mut self, _params: &SolverParams, _bodies: &[RigidBody]) -> bool {
            self.active
        }

        fn constrained_to(&self, _body_a: usize, _body_b: usize) -> bool {
            // The mock acts on no specific pair of bodies.
            false
        }
        fn update_primal(
            &self,
            _bodies: &[RigidBody],
            _body_idx: usize,
            _params: &SolverParams,
            _lhs_lin: &mut Mat3,
            _lhs_ang: &mut Mat3,
            _lhs_cross: &mut Mat3,
            _rhs_lin: &mut Vec3,
            _rhs_ang: &mut Vec3,
        ) {
        }
        fn update_dual(&mut self, _params: &SolverParams, _bodies: &[RigidBody]) {
        }
    }

    #[test]
    fn t14_solver_new_uses_cpp_default_params() {
        // `Solver::new` must mirror `Solver::defaultParams` from solver.cpp.
        let mut solver = Solver::new(vec![], vec![]);
        assert!((solver.dt - 1.0 / 60.0).abs() < 1e-9, "dt = {}", solver.dt);
        assert!((solver.gravity - -10.0).abs() < 1e-9, "gravity = {}", solver.gravity);
        assert_eq!(solver.iterations, 10, "iterations = {}", solver.iterations);
        assert!((solver.params.alpha - 0.99).abs() < 1e-9, "alpha = {}", solver.params.alpha);
        assert!((solver.params.gamma - 0.999).abs() < 1e-9, "gamma = {}", solver.params.gamma);
        assert!((solver.params.beta_lin - 10000.0).abs() < 1e-9, "beta_lin = {}", solver.params.beta_lin);
        assert!((solver.params.beta_ang - 100.0).abs() < 1e-9, "beta_ang = {}", solver.params.beta_ang);
    }

    #[test]
    fn t14_solver_inertial_position_formula() {
        // inertialLin = position + velocity*dt + gravity*dt^2 (no 0.5 factor,
        // gravity along Y — see module docs for the C++/Bevy convention notes).
        let p0 = Vec3::new(1.0, 2.0, 3.0);
        let v0 = Vec3::new(1.0, 2.0, 3.0);
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            p0,
            v0,
        );
        let mut solver = Solver::new(vec![body], vec![]);
        let dt = solver.dt;
        solver.step();

        // The inertial position is set at the start of the step and never
        // touched again by the primal loop or the BDF1 update.
        let expected = p0 + v0 * dt + Vec3::new(0.0, solver.gravity, 0.0) * dt * dt;
        assert!((solver.bodies[0].inertial_lin - expected).length() < 1e-6,
            "inertial_lin = {:?} expected {:?}", solver.bodies[0].inertial_lin, expected);

        // Explicit check: with gravity = -10 and dt = 1/60 the y component is
        // p0.y + v0.y * dt + gravity * dt^2 (NOT gravity * 0.5 * dt^2). The 0.5
        // factor would shift the result by 5*dt^2 ≈ 0.00139, well above tolerance.
        let body = &solver.bodies[0];
        let expected_y = p0.y + v0.y * dt + solver.gravity * dt * dt;
        assert!((body.inertial_lin.y - expected_y).abs() < 1e-6,
            "inertial_lin.y = {} expected {}", body.inertial_lin.y, expected_y);

        // Zero angular velocity -> inertial orientation equals current orientation.
        assert!((solver.bodies[0].inertial_ang - Quat::IDENTITY).length() < 1e-6,
            "inertial_ang = {:?}", solver.bodies[0].inertial_ang);
    }

    #[test]
    fn t14_solver_adaptive_warmstart_clamps_weight() {
        // accel = (velocity - prev_velocity_lin) / dt; with prev = 0 and
        // velocity = (0, -10, 0) the y-acceleration is -600, so
        // accelWeight = |accel_y|/|gravity| = 60 -> clamped to 1.0. The
        // position advances by velocity*dt + gravity*dt^2 (full weight).
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -10.0, 0.0),
        );
        let mut solver = Solver::new(vec![body], vec![]);
        let dt = solver.dt;
        solver.step();

        // initial_lin is the pre-warmstart position (0,0,0).
        assert!(solver.bodies[0].initial_lin.abs_diff_eq(Vec3::ZERO, 1e-9),
            "initial_lin = {:?}", solver.bodies[0].initial_lin);
        // After the full step (no forces) position lands on the inertial
        // position: p0 + v0*dt + gravity*dt^2.
        let expected = Vec3::ZERO + Vec3::new(0.0, -10.0, 0.0) * dt + Vec3::new(0.0, solver.gravity, 0.0) * dt * dt;
        assert!((solver.bodies[0].position - expected).length() < 1e-6,
            "position = {:?} expected {:?}", solver.bodies[0].position, expected);
    }

    #[test]
    fn t14_solver_adaptive_warmstart_partial_weight() {
        // velocity = (0, -0.1, 0), prev = 0 -> accel_y = -6. accelWeight =
        // 6/10 = 0.6 (below the clamp). Position advances by
        // velocity*dt + gravity*(0.6*dt^2).
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, -0.1, 0.0),
        );
        let mut solver = Solver::new(vec![body], vec![]);
        let dt = solver.dt;
        solver.step();

        // After the full step (no forces) the position is the inertial position:
        // p0 + v0*dt + gravity*dt^2 (the primal loop drives it there).
        let expected = Vec3::ZERO + Vec3::new(0.0, -0.1, 0.0) * dt + Vec3::new(0.0, solver.gravity, 0.0) * dt * dt;
        assert!((solver.bodies[0].position - expected).length() < 1e-6,
            "position = {:?} expected {:?}", solver.bodies[0].position, expected);

        // And the BDF1 velocity is (position - initial_lin)/dt = v0 + gravity*dt.
        let expected_v = Vec3::new(0.0, -0.1, 0.0) + Vec3::new(0.0, solver.gravity, 0.0) * dt;
        assert!((solver.bodies[0].velocity - expected_v).length() < 1e-6,
            "velocity = {:?} expected {:?}", solver.bodies[0].velocity, expected_v);
    }

    #[test]
    fn t14_solver_bdf1_velocity_free_fall() {
        // No forces: one step must reproduce semi-implicit Euler exactly —
        // position = p0 + v0*dt + g*dt^2, velocity = v0 + g*dt, and
        // angular velocity stays zero.
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let v0 = Vec3::new(1.0, 2.0, 3.0);
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            p0,
            v0,
        );
        let mut solver = Solver::new(vec![body], vec![]);
        let dt = solver.dt;
        solver.step();

        let body = &solver.bodies[0];
        let expected_pos = p0 + v0 * dt + Vec3::new(0.0, solver.gravity, 0.0) * dt * dt;
        assert!((body.position - expected_pos).length() < 1e-6,
            "position = {:?} expected {:?}", body.position, expected_pos);
        let expected_vel = v0 + Vec3::new(0.0, solver.gravity, 0.0) * dt;
        assert!((body.velocity - expected_vel).length() < 1e-6,
            "velocity = {:?} expected {:?}", body.velocity, expected_vel);
        assert!(body.angular_velocity.abs_diff_eq(Vec3::ZERO, 1e-6),
            "angular_velocity = {:?}", body.angular_velocity);
        // prev_velocity_lin is the pre-step velocity (BDF1 saves it first).
        assert!((body.prev_velocity_lin - v0).length() < 1e-6,
            "prev_velocity_lin = {:?}", body.prev_velocity_lin);
    }

    #[test]
    fn t14_solver_step_static_body_unchanged() {
        // A massless body (mass = 0) is skipped by warmstart, the primal loop
        // and BDF1: its state must be left completely untouched.
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            0.0,
            0.5,
            Vec3::new(5.0, 5.0, 5.0),
            Vec3::new(1.0, 2.0, 3.0),
        );
        assert!(body.mass <= 0.0, "mass = {}", body.mass);
        let mut solver = Solver::new(vec![body], vec![]);
        solver.step();

        let body = &solver.bodies[0];
        assert!((body.position - Vec3::new(5.0, 5.0, 5.0)).length() < 1e-9,
            "position = {:?}", body.position);
        assert!((body.orientation - Quat::IDENTITY).length() < 1e-9,
            "orientation = {:?}", body.orientation);
        assert!((body.velocity - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-9,
            "velocity = {:?}", body.velocity);
        assert!(body.angular_velocity.abs_diff_eq(Vec3::ZERO, 1e-9),
            "angular_velocity = {:?}", body.angular_velocity);
    }

    #[test]
    fn t14_solver_step_removes_inactive_forces() {
        // Forces whose `initialize` returns false are dropped from the solver
        // (C++ uses the same mechanism: `delete` on forces that report false).
        let body = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let mut solver = Solver::new(vec![body], vec![
            Box::new(MockActiveFlag { active: false }),
            Box::new(MockActiveFlag { active: true }),
        ]);
        solver.step();
        assert_eq!(solver.forces.len(), 1, "one inactive force should be removed");
    }

    /// Build the 3-block chain used by the t15_ tests:
    ///   block 0 — fixed (mass 0) at (0, 0, 0)
    ///   block 1 — free (mass 1) at (0, -2, 0)
    ///   block 2 — free (mass 1) at (0, -4, 0)
    /// with spring 0-1 (rest 2, stiffness 100) and spring 1-2 (rest 2, stiffness 100).
    fn build_3block_chain() -> Solver {
        let block = |position: Vec3, density: f32| -> RigidBody {
            RigidBody::new(Vec3::new(1.0, 1.0, 1.0), density, 0.5, position, Vec3::ZERO)
        };
        let block0 = block(Vec3::new(0.0, 0.0, 0.0), 0.0); // fixed (mass 0)
        let block1 = block(Vec3::new(0.0, -2.0, 0.0), 1.0);
        let block2 = block(Vec3::new(0.0, -4.0, 0.0), 1.0);
        let bodies = vec![block0, block1, block2];
        let spring1 = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 2.0);
        let spring2 = Spring::new(&bodies, 1, 2, Vec3::ZERO, Vec3::ZERO, 100.0, 2.0);
        Solver::new(bodies, vec![Box::new(spring1), Box::new(spring2)])
    }

    #[test]
    fn t14_solver_step_spring_converges_to_rest_length() {
        // Two unit boxes, 3 apart, connected by a spring of rest length 2 and
        // stiffness 100. The implicit solve should relax the distance to the
        // rest length; gravity moves both bodies equally so the separation is
        // preserved.
        let body_a = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::ZERO,
        );
        let body_b = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::ZERO,
        );
        let bodies = vec![body_a, body_b];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 2.0);
        let mut solver = Solver::new(bodies, vec![Box::new(spring)]);

        solver.step();
        // The spring must pull the bodies together (distance strictly less
        // than the initial 3.0 after one step).
        let d_after_one = (solver.bodies[1].position - solver.bodies[0].position).length();
        assert!(d_after_one < 3.0, "distance did not decrease");

        // The undamped mass-spring settles to rest length via the implicit
        // solve's numerical damping: measured convergence is ~2.0003 by step
        // 300 and 2.000001 by step 600. Run enough steps to be comfortably in
        // the converged regime.
        for _ in 1..600 {
            solver.step();
        }

        let d = (solver.bodies[1].position - solver.bodies[0].position).length();
        assert!((d - 2.0).abs() < 1e-2, "distance = {} expected 2", d);
    }

    #[test]
    fn t15_chain_3block_converges_to_rest_positions() {
        // 3-block chain (top block fixed) hanging under gravity. The springs
        // stretch to support the weight of the blocks below, so the equilibrium
        // is NOT at the spring rest length:
        //   d1 = r1 + 2*m*|g|/k1 = 2.0 + 2*1*10/100 = 2.2  (supports blocks 1 & 2)
        //   d2 = r2 + m*|g|/k2   = 2.0 + 1*10/100 = 2.1   (supports block 2)
        // Expected rest (equilibrium) positions: block1 = (0, -2.2, 0), block2 = (0, -4.3, 0).
        //
        // The implicit solve converges with numerical damping (measured: at step
        // 1500, d1 = 2.20006, d2 = 2.10003, velocities ~5.7e-5; by step 2000 the
        // system is exactly at rest). We run 1500 steps to be comfortably in the
        // converged regime, and assert with a 1e-2 tolerance (the actual error is
        // ~6e-5, well inside the bound).
        let mut solver = build_3block_chain();
        for _ in 0..1500 {
            solver.step();
        }
        let b = &solver.bodies;

        // The fixed top block never moves (mass 0 is skipped by the solver).
        assert!((b[0].position - Vec3::ZERO).length() < 1e-9,
            "fixed block moved: {:?}", b[0].position);

        // Spring lengths converge to the stretched equilibrium.
        let d1 = (b[0].position - b[1].position).length();
        let d2 = (b[1].position - b[2].position).length();
        assert!((d1 - 2.2).abs() < 1e-2, "d1 = {} expected 2.2", d1);
        assert!((d2 - 2.1).abs() < 1e-2, "d2 = {} expected 2.1", d2);

        // The blocks settle at their expected rest positions.
        assert!((b[1].position - Vec3::new(0.0, -2.2, 0.0)).length() < 1e-2,
            "block1 = {:?} expected (0, -2.2, 0)", b[1].position);
        assert!((b[2].position - Vec3::new(0.0, -4.3, 0.0)).length() < 1e-2,
            "block2 = {:?} expected (0, -4.3, 0)", b[2].position);

        // The free blocks come to rest.
        assert!(b[1].velocity.length() < 1e-2, "block1 velocity = {:?}", b[1].velocity);
        assert!(b[2].velocity.length() < 1e-2, "block2 velocity = {:?}", b[2].velocity);
    }

    #[test]
    fn t15_chain_3block_stability_no_nan() {
        // The chain must remain numerically stable over a long run: every
        // position and velocity must be finite (no NaN/Inf) and stay bounded
        // near the origin (no explosion / runaway drift).
        let mut solver = build_3block_chain();
        const STEPS: usize = 2000;
        for step in 0..STEPS {
            solver.step();
            for (i, body) in solver.bodies.iter().enumerate() {
                assert!(body.position.is_finite(),
                    "step {}: block {} position not finite: {:?}", step, i, body.position);
                assert!(body.velocity.is_finite(),
                    "step {}: block {} velocity not finite: {:?}", step, i, body.velocity);
                // Bounded: the chain hangs near the origin; a runaway would
                // quickly leave this box.
                assert!(body.position.length() < 50.0,
                    "step {}: block {} drifted too far: {:?}", step, i, body.position);
                assert!(body.velocity.length() < 100.0,
                    "step {}: block {} velocity too high: {:?}", step, i, body.velocity);
            }
        }
    }

    /// Count the forces connecting the pair `(body_a, body_b)` in the solver's
    /// force list. The broad phase is the only thing that creates forces, and it
    /// only ever creates a `Manifold`, so in these tests (which control the
    /// initial force list) this count is the number of manifolds for the pair.
    fn force_count_for_pair(solver: &Solver, body_a: usize, body_b: usize) -> usize {
        solver.forces.iter().filter(|f| f.constrained_to(body_a, body_b)).count()
    }

    #[test]
    fn t18_solver_broad_phase_creates_manifold_for_overlapping_pair() {
        // Two unit cubes with a 0.1 penetration (B at y = 0.9): the broad
        // phase (bounding-sphere overlap) must create a Manifold for the pair
        // on the first step (C++ `new Manifold(this, bodyA, bodyB)`).
        let body_a = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let body_b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(0.0, 0.9, 0.0), Vec3::ZERO);
        let mut solver = Solver::new(vec![body_a, body_b], vec![]);

        solver.step();

        // No forces were supplied, so the only force that can exist is the
        // manifold created by the broad phase for the overlapping pair.
        assert_eq!(solver.forces.len(), 1, "expected one manifold, got {}", solver.forces.len());
        assert_eq!(force_count_for_pair(&solver, 0, 1), 1, "the manifold must connect the pair (0, 1)");
    }

    #[test]
    fn t18_solver_broad_phase_ignores_non_overlapping_pairs() {
        // Two cubes 5 units apart: well outside the sum of their bounding
        // radii (each radius is half the space diagonal, sqrt(3)/2, so the
        // sum is sqrt(3) ~= 1.732). No Manifold must be created.
        let body_a = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let body_b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO);
        let mut solver = Solver::new(vec![body_a, body_b], vec![]);

        solver.step();

        assert!(solver.forces.is_empty(), "no manifold expected for a non-overlapping pair");
    }

    #[test]
    fn t18_solver_broad_phase_skips_constrained_pairs() {
        // Two overlapping cubes connected by a spring: the broad phase must not
        // create a manifold for a pair that already has a force between them
        // (C++ `!bodyA->constrainedTo(bodyB)`).
        let body_a = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let body_b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(0.0, 0.9, 0.0), Vec3::ZERO);
        let bodies = vec![body_a, body_b];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 2.0);
        let mut solver = Solver::new(bodies, vec![Box::new(spring)]);

        solver.step();

        // Exactly one force remains: the spring. If the broad phase had created
        // a manifold for the (already constrained) pair, there would be two.
        assert_eq!(solver.forces.len(), 1, "expected only the spring, got {}", solver.forces.len());
        assert_eq!(force_count_for_pair(&solver, 0, 1), 1,
            "a manifold must not be created for a constrained pair");
    }

    #[test]
    fn t18_solver_manifold_persists_across_frames() {
        // A cube resting on a fixed ground: the broad phase must keep the same
        // manifold for the pair across frames — no duplicates are created
        // (a surviving manifold is itself a force, so `constrained_to` skips
        // the pair) and the manifold is not removed while the bodies are still
        // in contact.
        let ground = RigidBody::new(Vec3::new(10.0, 1.0, 10.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let cube = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(0.0, 0.95, 0.0), Vec3::ZERO);
        let mut solver = Solver::new(vec![ground, cube], vec![]);

        for step in 0..10 {
            solver.step();
            // The pair (0, 1) must have exactly one force at every frame: the
            // original manifold, never duplicated and never dropped.
            assert_eq!(force_count_for_pair(&solver, 0, 1), 1,
                "step {}: expected one manifold for the pair, got {}", step, force_count_for_pair(&solver, 0, 1));
            assert_eq!(solver.forces.len(), 1, "step {}: expected exactly one force, got {}", step, solver.forces.len());
        }

        // The cube is still supported after the run.
        assert!(solver.bodies[1].position.y > 0.5, "cube fell through the ground: {:?}", solver.bodies[1].position);
        assert!(solver.bodies[1].position.y < 3.0, "cube flew away: {:?}", solver.bodies[1].position);
    }

    #[test]
    fn t18_solver_manifold_removed_when_bodies_separate() {
        // The manifold must be dropped when the pair stops touching: after the
        // first step the bodies overlap and a manifold exists; once they are
        // pulled apart the manifold's `initialize` reports inactive and the
        // solver removes it.
        let body_a = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let body_b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(0.0, 0.9, 0.0), Vec3::ZERO);
        let mut solver = Solver::new(vec![body_a, body_b], vec![]);

        solver.step();
        assert_eq!(force_count_for_pair(&solver, 0, 1), 1, "manifold expected while overlapping");

        // Pull the bodies apart beyond the bounding-sphere radius.
        solver.bodies[1].position = Vec3::new(0.0, 5.0, 0.0);
        solver.step();

        assert_eq!(force_count_for_pair(&solver, 0, 1), 0, "manifold should be removed after separation");
        assert!(solver.forces.is_empty(), "no forces expected after separation");
    }

    /// US-010: headless friction-slide test.
    ///
    /// A block with an initial velocity slides on a fixed ground plane. Under
    /// Coulomb friction with coefficient `mu` the block decelerates at `mu * g`
    /// and stops after the distance `v0^2 / (2 * mu * g)` (paper Fig. 11).
    ///
    /// The solver's effective friction between two bodies is `sqrt(mu_a * mu_b)`,
    /// so both the ground and the block are given the same coefficient `mu`,
    /// making the effective coefficient exactly `mu`. The block is a unit cube
    /// (density 1) with initial velocity 5.0 along x, resting on a fixed (mass 0)
    /// 100x1x100 ground at the origin.
    ///
    /// For the coefficients probed (mu <= 0.8) the block slides flat (no tip or
    /// lift-off) and the measured stopping distance agrees with the analytic
    /// value to within ~3% (measured: 0.33%, 1.28%, 2.38%, 2.93%); a 5%
    /// relative tolerance is used. At mu = 1.0 the friction-induced torque
    /// visibly tips the block (it lifts off the ground and lands short of the
    /// analytic distance), so it is excluded from the model-consistency check.
    #[test]
    fn t21_solver_friction_slide_stops_at_expected_distance() {
        const V0: f32 = 5.0;
        const MU_VALUES: [f32; 4] = [0.1, 0.3, 0.5, 0.8];
        const STEPS: usize = 600; // 10 s at 60 Hz; the slowest slide (mu = 0.1)
        // takes v0 / (mu * g) = 5 s to stop, so every run is well into rest.

        let mut stopping_distances = Vec::new();
        for &mu in &MU_VALUES {
            let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, mu, Vec3::ZERO, Vec3::ZERO);
            let block = RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                mu,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(V0, 0.0, 0.0),
            );
            let mut solver = Solver::new(vec![ground, block], vec![]);
            let mut max_y = 0.0f32;
            for _ in 0..STEPS {
                solver.step();
                max_y = max_y.max(solver.bodies[1].position.y);
            }

            let ground = &solver.bodies[0];
            let block = &solver.bodies[1];

            // The ground never moves (it is fixed).
            assert!(ground.position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved: {:?}", ground.position);

            // All state is finite.
            assert!(block.position.is_finite(), "position not finite: {:?}", block.position);
            assert!(block.velocity.is_finite(), "velocity not finite: {:?}", block.velocity);
            assert!(block.orientation.is_finite(), "orientation not finite: {:?}", block.orientation);
            assert!(block.angular_velocity.is_finite(), "angular velocity not finite: {:?}", block.angular_velocity);

            // The block came to rest.
            assert!(block.velocity.length() < 1e-3, "block still moving: velocity = {:?}", block.velocity);
            assert!(block.angular_velocity.length() < 1e-3, "block still rotating: angular velocity = {:?}", block.angular_velocity);

            // The block stayed on the ground: no lift-off, no tipping, no sideways drift.
            assert!(max_y < 1.05, "block lifted off the ground: max y = {}", max_y);
            assert!(block.position.y > 0.95, "block fell through the ground: {:?}", block.position);
            assert!((block.orientation - Quat::IDENTITY).length() < 0.01, "block tipped: {:?}", block.orientation);
            assert!(block.position.z.abs() < 0.01, "block drifted sideways: {:?}", block.position);

            // The stopping distance is consistent with the friction model:
            // d = v0^2 / (2 * mu * g) within a 5% relative tolerance.
            let expected = V0 * V0 / (2.0 * mu * 10.0);
            assert!((block.position.x - expected).abs() < 0.05 * expected,
                "mu = {}: stopping distance {} expected {}", mu, block.position.x, expected);

            stopping_distances.push(block.position.x);
        }

        // The stopping distance decreases as mu increases.
        for i in 1..stopping_distances.len() {
            assert!(stopping_distances[i] < stopping_distances[i - 1],
                "stopping distance did not decrease with mu: {:?}", stopping_distances);
        }
    }

    /// US-009: headless card-tower stack stability test.
    ///
    /// A 10-block stack (boxes stacked vertically) on a fixed ground, ported
    /// from the C++ reference scene (`sceneStack` in scenes.h, Z-up -> Y-up):
    /// a fixed (mass 0) 100x1x100 ground at the origin, and 10 unit cubes
    /// (density 1, friction 0.5) at (0, i * 1.5 + 1.0, 0) — 0.5 gap between
    /// consecutive blocks.
    ///
    /// The solver runs with only 5 iterations (the default is 10) for 600
    /// steps, to verify that stacking works with few iterations (paper Fig. 6):
    /// the stack settles into a compact pile — every block falls no further
    /// than the total initial gap below it, the blocks keep their vertical
    /// order, and penetration stays bounded.
    #[test]
    fn t19_solver_card_tower_10_blocks_stable_at_5_iterations() {
        let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let mut bodies = vec![ground];
        for i in 0..10 {
            bodies.push(RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                0.5,
                Vec3::new(0.0, i as f32 * 1.5 + 1.0, 0.0),
                Vec3::ZERO,
            ));
        }
        let mut solver = Solver::new(bodies, vec![]);
        // Fewer iterations than the default of 10 (paper Fig. 6).
        solver.iterations = 5;
        const STEPS: usize = 600;
        for step in 0..STEPS {
            solver.step();
            for (i, body) in solver.bodies.iter().enumerate() {
                assert!(body.position.is_finite(),
                    "step {}: body {} position not finite: {:?}", step, i, body.position);
                assert!(body.velocity.is_finite(),
                    "step {}: body {} velocity not finite: {:?}", step, i, body.velocity);
                assert!(body.orientation.is_finite(),
                    "step {}: body {} orientation not finite: {:?}", step, i, body.orientation);
                assert!(body.angular_velocity.is_finite(),
                    "step {}: body {} angular velocity not finite: {:?}", step, i, body.angular_velocity);
            }
        }

        let b = &solver.bodies;
        // The ground never moves (it is fixed).
        assert!(b[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved: {:?}", b[0].position);

        for i in 1..10 {
            // The stack keeps its vertical order: no block falls through the
            // one below it.
            assert!(b[i].position.y > b[i - 1].position.y,
                "block {} fell through block {}: {:?}", i, i - 1, b[i].position);
            // Bounded penetration between consecutive unit cubes: the gap
            // stays above 0.9 (i.e. penetration below 0.1).
            assert!(b[i].position.y - b[i - 1].position.y > 0.9,
                "blocks {} and {} penetrated too much: gap = {}",
                i, i - 1, b[i].position.y - b[i - 1].position.y);
        }
        // The bottom block is supported by the ground (top face at y = 0.5),
        // within the bounded-penetration tolerance.
        assert!(b[1].position.y > 0.4, "bottom block fell through the ground: {:?}", b[1].position);

        // No sideways collapse: every block stays in the central column.
        for i in 1..10 {
            assert!(b[i].position.x.abs() < 0.1, "block {} drifted sideways: {:?}", i, b[i].position);
            assert!(b[i].position.z.abs() < 0.1, "block {} drifted sideways: {:?}", i, b[i].position);
        }

        // The blocks stay near their initial positions: block i (bodies[1]..bodies[10])
        // can fall at most the total initial gap below it ((i - 1) * 0.5), and
        // nothing more — and nothing is pushed back above its initial height.
        for i in 1..10 {
            let initial_y = 1.0 + 1.5 * (i as f32 - 1.0);
            assert!(b[i].position.y > initial_y - (0.5 * (i as f32 - 1.0) + 0.5),
                "block {} fell more than its initial gaps allow: {:?}", i, b[i].position);
            assert!(b[i].position.y < initial_y + 0.5,
                "block {} moved above its initial position: {:?}", i, b[i].position);
        }

        // The top of the stack stays up (no collapse) and does not fly away.
        assert!(b[10].position.y > 9.5, "top block collapsed: {:?}", b[10].position);
        assert!(b[10].position.y < 15.0, "top block flew away: {:?}", b[10].position);
    }

    /// US-011: headless ball-on-chain-mail test (paper Fig. 12).
    ///
    /// A flat "chain-mail" lattice of boxes on a fixed ground, with a ball
    /// (a cube, since this solver only has box bodies) dropped onto the
    /// centre of the lattice. The ball straddles the four boxes at the lattice
    /// centre, so it lands on multiple boxes at once — a good stress test for
    /// contact robustness.
    ///
    /// Layout (Y-up):
    ///   - fixed (mass 0) 100x1x100 ground at the origin (top face y = 0.5);
    ///   - 5x5 grid of unit cubes (density 1, friction 0.5) with 1.1 spacing
    ///     (0.1 gap between boxes), centred at y = 1.0 so they rest on the
    ///     ground, spanning x, z in {-2.2, -1.1, 0, 1.1, 2.2};
    ///   - ball: a 1.2 cube (density 1, friction 0.5) dropped from rest at
    ///     (0.55, 4.0, 0.55) — the centre of the four boxes at the lattice
    ///     centre, so its 1.2x1.2 footprint overlaps each of those four boxes.
    ///
    /// Verifies that the contact solver keeps the lattice intact (no box is
    /// knocked out of its lattice position or tipped over) while the ball
    /// falls onto and comes to rest on top of the chain mail.
    #[test]
    fn t22_solver_ball_on_chain_mail_stays_intact() {
        const GRID: i32 = 5;
        const SPACING: f32 = 1.1;
        const BOX_Y: f32 = 1.0;
        const BALL_HALF: f32 = 0.6; // ball size 1.2

        let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let mut bodies = vec![ground];
        // Record each box's initial lattice position for the "stays intact" check.
        let mut box_initial = Vec::new();
        for i in 0..GRID {
            for j in 0..GRID {
                let x = (i as f32 - (GRID as f32 - 1.0) / 2.0) * SPACING;
                let z = (j as f32 - (GRID as f32 - 1.0) / 2.0) * SPACING;
                box_initial.push(Vec3::new(x, BOX_Y, z));
                bodies.push(RigidBody::new(
                    Vec3::new(1.0, 1.0, 1.0),
                    1.0,
                    0.5,
                    Vec3::new(x, BOX_Y, z),
                    Vec3::ZERO,
                ));
            }
        }
        // The ball is the last body.
        let ball_index = bodies.len();
        bodies.push(RigidBody::new(
            Vec3::new(1.2, 1.2, 1.2),
            1.0,
            0.5,
            Vec3::new(0.55, 4.0, 0.55),
            Vec3::ZERO,
        ));
        let mut solver = Solver::new(bodies, vec![]);
        const STEPS: usize = 600; // 10 s at 60 Hz; the ball lands in ~0.6 s and rests well before then.

        for step in 0..STEPS {
            solver.step();
            // All positions and velocities stay finite (no NaN/Inf blow-up).
            for (i, body) in solver.bodies.iter().enumerate() {
                assert!(body.position.is_finite(),
                    "step {}: body {} position not finite: {:?}", step, i, body.position);
                assert!(body.velocity.is_finite(),
                    "step {}: body {} velocity not finite: {:?}", step, i, body.velocity);
            }
        }

        let b = &solver.bodies;
        let ball = &b[ball_index];

        // The ground never moves (it is fixed).
        assert!(b[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved: {:?}", b[0].position);

        // All orientations and angular velocities are finite as well.
        for (i, body) in b.iter().enumerate() {
            assert!(body.orientation.is_finite(),
                "body {} orientation not finite: {:?}", i, body.orientation);
            assert!(body.angular_velocity.is_finite(),
                "body {} angular velocity not finite: {:?}", i, body.angular_velocity);
        }

        // The chain mail stays intact: every box remains in its lattice
        // position (no sideways drift, no collapse, no tipping).
        for (k, initial) in box_initial.iter().enumerate() {
            let cube = &b[1 + k];
            assert!((cube.position.x - initial.x).abs() < 0.05,
                "box {} drifted off its lattice position (x): {:?} expected x = {}", k, cube.position.x, initial.x);
            assert!((cube.position.z - initial.z).abs() < 0.05,
                "box {} drifted off its lattice position (z): {:?} expected z = {}", k, cube.position.z, initial.z);
            // The box stays at its lattice height: it did not collapse down or
            // get pushed above its starting height.
            assert!(cube.position.y > 0.95 && cube.position.y < 1.05,
                "box {} left its lattice height: {:?}", k, cube.position.y);
            // The box did not tip over.
            assert!((cube.orientation - Quat::IDENTITY).length() < 0.01,
                "box {} tipped over: {:?}", k, cube.orientation);
        }

        // The ball came to rest on top of the chain mail. The lattice top face
        // is at y = 1.5; with the ball's half-height (0.6) and the collision
        // margin (~0.01) the ball's centre rests at ~2.08. The band below
        // covers that rest height while excluding both a fall-through (ball on
        // the ground, centre ~1.1) and a fly-away.
        assert!(ball.position.y > 2.0 && ball.position.y < 2.15,
            "ball did not come to rest on top of the chain mail: y = {}", ball.position.y);
        // The ball landed in the centre of the lattice, not off to one side.
        assert!((ball.position.x - 0.55).abs() < 0.05, "ball drifted sideways: {:?}", ball.position);
        assert!((ball.position.z - 0.55).abs() < 0.05, "ball drifted sideways: {:?}", ball.position);
        // The ball is at rest.
        assert!(ball.velocity.length() < 1e-3, "ball still moving: velocity = {:?}", ball.velocity);
        assert!(ball.angular_velocity.length() < 1e-3, "ball still rotating: angular velocity = {:?}", ball.angular_velocity);
    }

    /// t23: OBB raycast (`pick`) — a ray at a unit cube at the origin entering
    /// through the z = -0.5 face hits body 0 with hit point (0, 0, -0.5) and
    /// outward normal (0, 0, -1), both in the body's local frame.
    #[test]
    fn t23_solver_pick_unit_cube_front_face() {
        let cube = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![cube], vec![]);

        let hit = solver.pick(Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 1.0)).unwrap();
        assert_eq!(hit.body, 0, "hit the only body");
        assert!((hit.local - Vec3::new(0.0, 0.0, -0.5)).length() < 1e-6, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6, "normal = {:?}", hit.normal);
    }

    /// t23: a ray flying away from the cube misses every body.
    #[test]
    fn t23_solver_pick_misses_returns_none() {
        let cube = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![cube], vec![]);

        // The ray (10, 10, 10) -> (1, 1, 1) moves away from the cube.
        assert!(solver.pick(Vec3::new(10.0, 10.0, 10.0), Vec3::new(1.0, 1.0, 1.0)).is_none());
    }

    /// t23: a rotated cube — the ray hits the face whose local-space normal is
    /// transformed by the body orientation. A (2, 1, 1) box rotated 90° about
    /// Y has its local +Z face on the world +X side, so a ray from (10, 0, 0)
    /// toward -X hits it: local hit point (0, 0, 0.5), normal (0, 0, 1).
    #[test]
    fn t23_solver_pick_rotated_cube() {
        let mut cube = RigidBody::new(
            Vec3::new(2.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        cube.orientation = Quat::from_rotation_y(std::f32::consts::PI / 2.0);
        let solver = Solver::new(vec![cube], vec![]);

        let hit = solver.pick(Vec3::new(10.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)).unwrap();
        assert_eq!(hit.body, 0, "hit the only body");
        assert!((hit.local - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-6, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-6, "normal = {:?}", hit.normal);
    }

    /// t23: a ray starting inside the cube — C++ semantics return the ray
    /// origin (t = 0) as the hit point, with the exit face's normal.
    #[test]
    fn t23_solver_pick_ray_origin_inside_cube() {
        let cube = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![cube], vec![]);

        let hit = solver.pick(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)).unwrap();
        assert_eq!(hit.body, 0, "hit the only body");
        assert!((hit.local - Vec3::ZERO).length() < 1e-9, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::X).length() < 1e-6, "normal = {:?}", hit.normal);
    }

    /// t23: static bodies (mass 0) are skipped — a ray through only the static
    /// ground returns None, and a ray through both the ground and a dynamic
    /// cube reports only the cube.
    #[test]
    fn t23_solver_pick_skips_static_bodies() {
        let mut ground = RigidBody::new(
            Vec3::new(10.0, 10.0, 10.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        ground.mass = 0.0;
        let cube = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(5.0, 0.0, 5.0),
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![ground, cube], vec![]);

        // The ray (0, 0, -10) -> (0, 0, 1) passes through the ground only
        // (it misses the cube at x = 5), and the ground is static: no hit.
        assert!(solver.pick(Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 1.0)).is_none());

        // The ray (5, 0, -10) -> (0, 0, 1) passes through both bodies; only
        // the dynamic cube is reported.
        let hit = solver.pick(Vec3::new(5.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 1.0)).unwrap();
        assert_eq!(hit.body, 1, "the dynamic cube, not the static ground");
        assert!((hit.local - Vec3::new(0.0, 0.0, -0.5)).length() < 1e-6, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6, "normal = {:?}", hit.normal);
    }

    /// t23: with two cubes on the ray, the closer one is picked.
    #[test]
    fn t23_solver_pick_closest_body_wins() {
        let cube_a = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let cube_b = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![cube_a, cube_b], vec![]);

        // The ray (0, 0, -10) -> (0, 0, 1) passes through both cubes; body 0
        // (entry at t = 9.5) beats body 1 (entry at t = 11.5).
        let hit = solver.pick(Vec3::new(0.0, 0.0, -10.0), Vec3::new(0.0, 0.0, 1.0)).unwrap();
        assert_eq!(hit.body, 0, "the closer cube wins");
        assert!((hit.local - Vec3::new(0.0, 0.0, -0.5)).length() < 1e-6, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6, "normal = {:?}", hit.normal);
    }

    /// t23: a ray parallel to the X and Y axes — those axes only require the
    /// origin to lie inside the slab; the hit is on the z = -0.5 face. An
    /// origin outside the X slab misses even though the ray direction is the
    /// same.
    #[test]
    fn t23_solver_pick_parallel_axis_ray() {
        let cube = RigidBody::new(
            Vec3::new(1.0, 1.0, 1.0),
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        );
        let solver = Solver::new(vec![cube], vec![]);

        let hit = solver.pick(Vec3::new(0.1, 0.1, -10.0), Vec3::new(0.0, 0.0, 1.0)).unwrap();
        assert!((hit.local - Vec3::new(0.1, 0.1, -0.5)).length() < 1e-6, "local = {:?}", hit.local);
        assert!((hit.normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6, "normal = {:?}", hit.normal);

        assert!(solver
            .pick(Vec3::new(1.0, 0.1, -10.0), Vec3::new(0.0, 0.0, 1.0))
            .is_none());
    }

    /// Build the card-tower scene (fixed ground + 10 unit-cube blocks) as fresh
    /// bodies/forces, so two independent solvers can be built from identical
    /// inputs.
    fn build_card_tower_scene() -> (Vec<RigidBody>, Vec<Box<dyn Force>>) {
        let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let mut bodies = vec![ground];
        for i in 0..10 {
            bodies.push(RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                0.5,
                Vec3::new(0.0, i as f32 * 1.5 + 1.0, 0.0),
                Vec3::ZERO,
            ));
        }
        (bodies, Vec::new())
    }

    /// US-031: the rayon-parallel primal step (bodies grouped by color) must
    /// produce results equivalent to the sequential step.
    ///
    /// Two identical solvers are built from the same card-tower scene (fixed
    /// ground + 10 blocks, which exercises contact manifolds and a non-trivial
    /// body coloring) and stepped in lockstep: one with the sequential
    /// Gauss-Seidel primal (`step`), one with the parallel color-grouped primal
    /// (`step_parallel`).
    ///
    /// Both schemes are valid block Gauss-Seidel iterations on the same system,
    /// differing only in the order each body observes its neighbors' mid-iteration
    /// updates. That means they track each other through the transient and
    /// converge to the same equilibrium, so:
    ///   * no body ever becomes non-finite (no data-race blowup),
    ///   * the per-body difference stays bounded during the transient, and
    ///   * the final equilibrium matches tightly.
    #[test]
    fn t30_parallel_primal_matches_sequential() {
        // Build two identical solvers from the same scene: one stepped
        // sequentially, one with the parallel (color-grouped) primal.
        let (bodies, forces) = build_card_tower_scene();
        let mut seq = Solver::new(bodies, forces);
        seq.iterations = 5;
        let (bodies, forces) = build_card_tower_scene();
        let mut par = Solver::new(bodies, forces);
        par.iterations = 5;

        const STEPS: usize = 600;
        let mut max_pos = 0.0f32;
        let mut max_ang = 0.0f32;
        let mut last_pos = 0.0f32;
        let mut last_ang = 0.0f32;
        for _ in 0..STEPS {
            seq.step();
            par.step_parallel();
            // Per-step max across all bodies.
            let mut step_pos = 0.0f32;
            let mut step_ang = 0.0f32;
            for (a, b) in seq.bodies.iter().zip(par.bodies.iter()) {
                assert!(a.position.is_finite() && b.position.is_finite(),
                    "a body position became non-finite");
                assert!(a.orientation.is_finite() && b.orientation.is_finite(),
                    "a body orientation became non-finite");
                step_pos = f32::max(step_pos, (a.position - b.position).length());
                step_ang = f32::max(step_ang, (a.orientation - b.orientation).length());
            }
            max_pos = f32::max(max_pos, step_pos);
            max_ang = f32::max(max_ang, step_ang);
            last_pos = step_pos;
            last_ang = step_ang;
        }

        // The two schemes track each other through the transient: the
        // per-body difference never exceeds ~half a block (measured ~0.23).
        assert!(max_pos < 0.5,
            "max transient position difference between parallel and sequential = {}", max_pos);
        assert!(max_ang < 0.5,
            "max transient orientation difference between parallel and sequential = {}", max_ang);

        // At the end they have converged to the same equilibrium: the per-body
        // difference is well below a centimeter (measured ~1e-3 position, ~0 angle).
        assert!(last_pos < 1e-2, "final position difference = {}", last_pos);
        assert!(last_ang < 1e-2, "final orientation difference = {}", last_ang);
    }

    /// US-033: record the key metrics for the card-tower scene — initial/final
    /// energy, contact counts, and the final per-body position/velocity/angular
    /// velocity plus orientation error.
    ///
    /// The scene and solver parameters are identical to the C++ reference
    /// (Z-up -> Y-up axis swap; see `t19_solver_card_tower_10_blocks_stable_at_5_iterations`
    /// for the scene description): fixed ground, 10 unit cubes with a 0.5 gap,
    /// `iterations = 5`, 600 steps. The metrics are printed so they can be
    /// compared against the C++ reference in `logs/us021-cpp-reference.md`;
    /// the assertions only check that the run is numerically sound.
    #[test]
    fn t33_us033_card_tower_metrics() {
        let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let mut bodies = vec![ground];
        for i in 0..10 {
            bodies.push(RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                0.5,
                Vec3::new(0.0, i as f32 * 1.5 + 1.0, 0.0),
                Vec3::ZERO,
            ));
        }
        let mut solver = Solver::new(bodies, vec![]);
        // Fewer iterations than the default of 10 (paper Fig. 6).
        solver.iterations = 5;
        const STEPS: usize = 600;

        let initial_energy = energy_of(&solver);
        let mut max_y = 0.0f32;
        let mut peak_contacts = (0usize, 0usize);
        // Total contacts at 0-based step indexes 1, 30, 100, 300, 599 — the same
        // milestones the C++ reference harness records (step == milestone after
        // the step has run).
        let mut contacts_at = [0usize; 5];
        let step_marks = [1, 30, 100, 300, 599];
        for step in 0..STEPS {
            solver.step();
            for (i, body) in solver.bodies.iter().enumerate() {
                assert!(body.position.is_finite(),
                    "step {}: body {} position not finite: {:?}", step, i, body.position);
                assert!(body.velocity.is_finite(),
                    "step {}: body {} velocity not finite: {:?}", step, i, body.velocity);
            }
            for body in solver.bodies.iter().filter(|b| b.mass > 0.0) {
                max_y = max_y.max(body.position.y);
            }
            let (manifolds, contacts) = contact_counts(&solver);
            peak_contacts = (peak_contacts.0.max(manifolds), peak_contacts.1.max(contacts));
            if let Some(k) = step_marks.iter().position(|&s| s == step) {
                contacts_at[k] = contacts;
            }
        }

        let final_energy = energy_of(&solver);
        let (final_manifolds, final_contacts) = contact_counts(&solver);

        println!("--- US-033 card tower (iterations = {}, {} steps) ---", solver.iterations, STEPS);
        println!("initial energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
            initial_energy.0, initial_energy.1, initial_energy.2);
        println!("final energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
            final_energy.0, final_energy.1, final_energy.2);
        println!("final contacts (manifolds / contacts): {} / {}", final_manifolds, final_contacts);
        println!("peak contacts (manifolds / contacts): {} / {}", peak_contacts.0, peak_contacts.1);
        println!("contacts at step 1 / 30 / 100 / 300 / 599: {} / {} / {} / {} / {}",
            contacts_at[0], contacts_at[1], contacts_at[2], contacts_at[3], contacts_at[4]);
        println!("max block height (y) over run: {:.4}", max_y);
        print_body_table(&solver);
        // Sanity: the ground never moves and the stack keeps its vertical order.
        assert!(solver.bodies[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved");
        for i in 1..10 {
            assert!(solver.bodies[i].position.y > solver.bodies[i - 1].position.y,
                "block {} fell through block {}", i, i - 1);
        }
    }

    /// US-033: record the key metrics for the friction-slide scene — one run
    /// per friction coefficient, matching the C++ reference in
    /// `logs/us021-cpp-reference.md`: fixed ground, a unit cube at y = 1.0
    /// with initial velocity 5.0 along x, `iterations = 10`, 600 steps.
    ///
    /// The metrics are printed so they can be compared against the C++
    /// reference; the assertions only check that each run is numerically sound.
    #[test]
    fn t33_us033_friction_slide_metrics() {
        const V0: f32 = 5.0;
        const MU_VALUES: [f32; 4] = [0.1, 0.3, 0.5, 0.8];
        const STEPS: usize = 600;

        for &mu in &MU_VALUES {
            let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, mu, Vec3::ZERO, Vec3::ZERO);
            let block = RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                1.0,
                mu,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(V0, 0.0, 0.0),
            );
            let mut solver = Solver::new(vec![ground, block], vec![]);
            let initial_energy = energy_of(&solver);
            let mut max_y = 0.0f32;
            let mut peak_contacts = (0usize, 0usize);
            for step in 0..STEPS {
                solver.step();
                let block = &solver.bodies[1];
                assert!(block.position.is_finite(),
                    "mu = {}: step {}: position not finite: {:?}", mu, step, block.position);
                assert!(block.velocity.is_finite(),
                    "mu = {}: step {}: velocity not finite: {:?}", mu, step, block.velocity);
                max_y = max_y.max(block.position.y);
                let (manifolds, contacts) = contact_counts(&solver);
                peak_contacts = (peak_contacts.0.max(manifolds), peak_contacts.1.max(contacts));
            }

            let final_energy = energy_of(&solver);
            let (final_manifolds, final_contacts) = contact_counts(&solver);
            let block = &solver.bodies[1];
            let expected = V0 * V0 / (2.0 * mu * 10.0);
            let deviation = (block.position.x - expected) / expected * 100.0;

            println!("--- US-033 friction slide (mu = {}, {} steps) ---", mu, STEPS);
            println!("initial energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
                initial_energy.0, initial_energy.1, initial_energy.2);
            println!("final block pos (x, y, z): ({:.4}, {:.4}, {:.4})",
                block.position.x, block.position.y, block.position.z);
            println!("final vel (x, y, z): ({:.4}, {:.4}, {:.4})",
                block.velocity.x, block.velocity.y, block.velocity.z);
            println!("final energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
                final_energy.0, final_energy.1, final_energy.2);
            println!("final contacts (manifolds / contacts): {} / {}", final_manifolds, final_contacts);
            println!("peak contacts (manifolds / contacts): {} / {}", peak_contacts.0, peak_contacts.1);
            println!("max block height (y) over run: {:.4}", max_y);
            println!("expected stop d = v0^2/(2*mu*g): {:.4}", expected);
            println!("measured deviation: {:.2}%", deviation);
            // Sanity: the ground never moves and the block came to rest.
            assert!(solver.bodies[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved");
            assert!(block.velocity.length() < 1e-3, "block still moving: {:?}", block.velocity);
        }
    }

    /// US-033: record the key metrics for the chain-mail scene — matching the
    /// C++ reference in `logs/us021-cpp-reference.md`: fixed ground, a 5x5
    /// lattice of unit cubes at 1.1 spacing on y = 1.0, a 1.2 cube dropped
    /// from rest at (0.55, 4.0, 0.55), `iterations = 10`, 600 steps.
    ///
    /// The metrics are printed so they can be compared against the C++
    /// reference; the assertions only check that the run is numerically sound.
    #[test]
    fn t33_us033_chain_mail_metrics() {
        const GRID: i32 = 5;
        const SPACING: f32 = 1.1;
        const BOX_Y: f32 = 1.0;

        let ground = RigidBody::new(Vec3::new(100.0, 1.0, 100.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let mut bodies = vec![ground];
        for i in 0..GRID {
            for j in 0..GRID {
                let x = (i as f32 - (GRID as f32 - 1.0) / 2.0) * SPACING;
                let z = (j as f32 - (GRID as f32 - 1.0) / 2.0) * SPACING;
                bodies.push(RigidBody::new(
                    Vec3::new(1.0, 1.0, 1.0),
                    1.0,
                    0.5,
                    Vec3::new(x, BOX_Y, z),
                    Vec3::ZERO,
                ));
            }
        }
        // The ball is the last body.
        let ball_index = bodies.len();
        bodies.push(RigidBody::new(
            Vec3::new(1.2, 1.2, 1.2),
            1.0,
            0.5,
            Vec3::new(0.55, 4.0, 0.55),
            Vec3::ZERO,
        ));
        let mut solver = Solver::new(bodies, vec![]);
        const STEPS: usize = 600;

        let initial_energy = energy_of(&solver);
        let mut max_y = 0.0f32;
        let mut peak_contacts = (0usize, 0usize);
        // Total contacts at 0-based step indexes 1, 30, 100, 300, 599 — the same
        // milestones the C++ reference harness records (step == milestone after
        // the step has run).
        let mut contacts_at = [0usize; 5];
        let step_marks = [1, 30, 100, 300, 599];
        for step in 0..STEPS {
            solver.step();
            for (i, body) in solver.bodies.iter().enumerate() {
                assert!(body.position.is_finite(),
                    "step {}: body {} position not finite: {:?}", step, i, body.position);
                assert!(body.velocity.is_finite(),
                    "step {}: body {} velocity not finite: {:?}", step, i, body.velocity);
            }
            for body in solver.bodies.iter().filter(|b| b.mass > 0.0) {
                max_y = max_y.max(body.position.y);
            }
            let (manifolds, contacts) = contact_counts(&solver);
            peak_contacts = (peak_contacts.0.max(manifolds), peak_contacts.1.max(contacts));
            if let Some(k) = step_marks.iter().position(|&s| s == step) {
                contacts_at[k] = contacts;
            }
        }

        let final_energy = energy_of(&solver);
        let (final_manifolds, final_contacts) = contact_counts(&solver);

        println!("--- US-033 chain mail (iterations = {}, {} steps) ---", solver.iterations, STEPS);
        println!("initial energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
            initial_energy.0, initial_energy.1, initial_energy.2);
        println!("final energy (KE / PE / total): {:.6} / {:.6} / {:.6}",
            final_energy.0, final_energy.1, final_energy.2);
        println!("final contacts (manifolds / contacts): {} / {}", final_manifolds, final_contacts);
        println!("peak contacts (manifolds / contacts): {} / {}", peak_contacts.0, peak_contacts.1);
        println!("contacts at step 1 / 30 / 100 / 300 / 599: {} / {} / {} / {} / {}",
            contacts_at[0], contacts_at[1], contacts_at[2], contacts_at[3], contacts_at[4]);
        println!("max block height (y) over run: {:.4}", max_y);
        print_body_table(&solver);
        // Sanity: the ground never moves and the ball came to rest.
        assert!(solver.bodies[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved");
        let ball = &solver.bodies[ball_index];
        assert!(ball.velocity.length() < 1e-3, "ball still moving: {:?}", ball.velocity);
        assert!(ball.angular_velocity.length() < 1e-3, "ball still rotating: {:?}", ball.angular_velocity);
    }

    /// Print the final per-body state in the same format as the C++ reference
    /// harness (`logs/us021-cpp-reference.md`): position, velocity, angular
    /// velocity and orientation error vs identity.
    fn print_body_table(solver: &Solver) {
        println!("| body | pos (x, y, z) | vel (x, y, z) | angVel (x, y, z) | rotErr |");
        for (i, body) in solver.bodies.iter().enumerate() {
            let rot_err = (body.orientation - Quat::IDENTITY).length();
            println!(
                "| {} | ({:.4}, {:.4}, {:.4}) | ({:.4}, {:.4}, {:.4}) | ({:.4}, {:.4}, {:.4}) | {:.6} |",
                i,
                body.position.x, body.position.y, body.position.z,
                body.velocity.x, body.velocity.y, body.velocity.z,
                body.angular_velocity.x, body.angular_velocity.y, body.angular_velocity.z,
                rot_err,
            );
        }
    }

    /// Total energy of all dynamic bodies, matching the C++ reference harness
    /// exactly: `KE = 1/2 * m * |v|^2 + 1/2 * omega^T * I * omega` (principal
    /// moments) and `PE = m * |g| * height` (gravity along Y in this port; the
    /// C++ reference uses Z). The accumulation is in f64 with the same
    /// operand order as the C++ `totalEnergy` helper so the two numbers are
    /// directly comparable; static bodies (mass 0) are excluded.
    fn energy_of(solver: &Solver) -> (f32, f32, f32) {
        let mut ke = 0.0f64;
        let mut pe = 0.0f64;
        for body in solver.bodies.iter() {
            if body.mass <= 0.0 {
                continue;
            }
            ke += 0.5 * body.mass as f64 * body.velocity.length_squared() as f64;
            ke += 0.5 * (body.moment.x as f64 * body.angular_velocity.x as f64 * body.angular_velocity.x as f64
                + body.moment.y as f64 * body.angular_velocity.y as f64 * body.angular_velocity.y as f64
                + body.moment.z as f64 * body.angular_velocity.z as f64 * body.angular_velocity.z as f64);
            pe += body.mass as f64 * (-solver.gravity as f64) * body.position.y as f64;
        }
        (ke as f32, pe as f32, (ke + pe) as f32)
    }

    /// Count active contact manifolds and total contacts. The solver's force
    /// list holds only active manifolds (zero-contact manifolds are removed
    /// each step), so the force count is the manifold count; the per-manifold
    /// contact count comes from the public `Force::debug_contacts`.
    fn contact_counts(solver: &Solver) -> (usize, usize) {
        let mut manifolds = 0usize;
        let mut contacts = 0usize;
        for force in &solver.forces {
            let cs = force.debug_contacts(&solver.bodies);
            if !cs.is_empty() {
                manifolds += 1;
                contacts += cs.len();
            }
        }
        (manifolds, contacts)
    }

    /// US-022: convergence sweep of AVBD vs VBD on high-stiffness-ratio cases.
    ///
    /// For each scene and each iteration count `N` in [1, 5, 20, 100], a fresh
    /// solver is built and stepped for `steps` timesteps (each step running
    /// `N` block-descent iterations), then the total constraint error (sum of
    /// per-force constraint violations) and the total energy are recorded and
    /// printed. AVBD (default: augmented-Lagrangian penalty ramp + dual update)
    /// is compared against VBD (`vbd_mode`: fixed penalty, no dual update) at
    /// the same iteration count. AVBD must reach at least as low a constraint
    /// error as VBD; with a single step the two methods are identical (one
    /// primal update with the same initial penalty), so the sweep uses multiple
    /// steps so the dynamics develop and the augmented penalty has time to do
    /// its work.
    fn sweep_convergence(
        name: &str,
        gravity: f32,
        steps: usize,
        assert_avbd_le_vbd: bool,
        build_scene: impl Fn() -> (Vec<RigidBody>, Vec<Box<dyn Force>>),
    ) {
        let iterations = [1usize, 5, 20, 100];
        let mut results: Vec<(usize, bool, f32, f32, f32)> = Vec::with_capacity(8);
        for &n in &iterations {
            for vbd in [false, true] {
                let (bodies, forces) = build_scene();
                let mut solver = Solver::new(bodies, forces);
                solver.iterations = n;
                solver.params.vbd_mode = vbd;
                solver.gravity = gravity;
                for _ in 0..steps {
                    solver.step();
                }
                let constraint_error: f32 = solver
                    .forces
                    .iter()
                    .map(|f| f.constraint_error(&solver.bodies))
                    .sum();
                let (ke, pe, total) = energy_of(&solver);
                println!(
                    "[US-022] {:<14} iterations={:<4} {:<4} constraint_error={:.6} ke={:.6} pe={:.6} total={:.6}",
                    name, n, if vbd { "VBD" } else { "AVBD" },
                    constraint_error, ke, pe, total,
                );
                assert!(
                    constraint_error.is_finite(),
                    "{}: constraint error not finite at iterations={}",
                    name, n
                );
                assert!(
                    ke.is_finite() && pe.is_finite() && total.is_finite(),
                    "{}: energy not finite at iterations={}",
                    name, n
                );
                results.push((n, vbd, constraint_error, total, pe));
            }
        }
        // For joint-dominated scenes the augmented-Lagrangian method must reach
        // at least as low a constraint error as VBD at the same iteration count.
        if assert_avbd_le_vbd {
            for &n in &iterations {
                let avbd = results.iter().find(|r| r.0 == n && !r.1).unwrap().2;
                let vbd = results.iter().find(|r| r.0 == n && r.1).unwrap().2;
                assert!(
                    avbd <= vbd + 1e-6,
                    "{}: AVBD constraint error {:.6} exceeds VBD {:.6} at iterations={}",
                    name, avbd, vbd, n,
                );
            }
        }
    }

    /// Paper Fig. 4 spring-ratio scene (C++ `sceneSpringsRatio`): 8 boxes in a
    /// row with alternating spring stiffness 10 / 10000 (a 1000:1 stiffness
    /// ratio), the end boxes pinned (mass 0) and the rest falling toward the
    /// ground. Y-up port of the Z-up C++ scene (ground at y = -10, boxes at
    /// y = 12).
    fn build_spring_ratio_scene() -> (Vec<RigidBody>, Vec<Box<dyn Force>>) {
        const N: usize = 8;
        let ground = RigidBody::new(
            Vec3::new(100.0, 1.0, 100.0),
            0.0,
            0.5,
            Vec3::new(0.0, -10.0, 0.0),
            Vec3::ZERO,
        );
        let mut bodies = vec![ground];
        for i in 0..N {
            let x = (i as f32 - (N - 1) as f32 * 0.5) * 3.0;
            let density = if i == 0 || i == N - 1 { 0.0 } else { 1.0 };
            bodies.push(RigidBody::new(
                Vec3::new(1.0, 0.75, 0.75),
                density,
                0.5,
                Vec3::new(x, 12.0, 0.0),
                Vec3::ZERO,
            ));
        }
        let mut forces: Vec<Box<dyn Force>> = Vec::with_capacity(N - 1);
        for i in 1..N {
            forces.push(Box::new(Spring::new(
                &bodies,
                i - 1,
                i,
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(-0.5, 0.0, 0.0),
                if i % 2 == 0 { 10.0 } else { 10000.0 },
                3.0,
            )));
        }
        (bodies, forces)
    }

    /// Paper Fig. 5 flag scene (ported from avbd-bevy's `build_flag_solver`): a
    /// 20-segment pole with a 10x6 cloth mass-spring net attached to it. The
    /// cloth is pinned to the pole with infinite-stiffness joints — a high
    /// stiffness ratio (cloth springs k = 2000 vs. hard joints). No wind is
    /// applied (the sweep studies constraint convergence, not flutter).
    fn build_flag_scene() -> (Vec<RigidBody>, Vec<Box<dyn Force>>) {
        const POLE_SEGMENTS: usize = 20;
        const CLOTH_COLS: usize = 10;
        const CLOTH_ROWS: usize = 6;
        const CLOTH_NODES: usize = CLOTH_COLS * CLOTH_ROWS;
        const CLOTH_SPACING: f32 = 0.4;
        const CLOTH_ATTACH_Y: f32 = 16.0;
        const CLOTH_LEFT_X: f32 = 0.2;
        const CLOTH_NODE_SIZE: f32 = 0.25;
        const CLOTH_NODE_DENSITY: f32 = 0.25;
        const CLOTH_SPRING_STIFFNESS: f32 = 2000.0;
        const POLE_DENSITY: f32 = 1.0;
        const POLE_ANG_STIFFNESS: f32 = 20000.0;

        let mut bodies = Vec::with_capacity(POLE_SEGMENTS + 1 + CLOTH_NODES);

        // Body 0: fixed pole base (density 0 -> mass 0).
        bodies.push(RigidBody::new(
            Vec3::new(0.4, 1.0, 0.4),
            0.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
        ));

        // Bodies 1..=20: pole segments stacked vertically at (0, i, 0).
        for i in 1..=POLE_SEGMENTS {
            bodies.push(RigidBody::new(
                Vec3::new(0.4, 1.0, 0.4),
                POLE_DENSITY,
                0.5,
                Vec3::new(0.0, i as f32, 0.0),
                Vec3::ZERO,
            ));
        }

        // Bodies 21..: cloth nodes on a 10x6 grid.
        for i in 0..CLOTH_ROWS {
            for j in 0..CLOTH_COLS {
                bodies.push(RigidBody::new(
                    Vec3::new(CLOTH_NODE_SIZE, CLOTH_NODE_SIZE, CLOTH_NODE_SIZE),
                    CLOTH_NODE_DENSITY,
                    0.5,
                    Vec3::new(
                        CLOTH_LEFT_X + (j as f32) * CLOTH_SPACING,
                        CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING,
                        0.0,
                    ),
                    Vec3::ZERO,
                ));
            }
        }

        // First cloth node body index (bodies 1..=20 are the pole).
        let cloth_base = 1 + POLE_SEGMENTS;

        // Pole ball joints: adjacent segments, infinite linear stiffness (hard
        // ball joint) plus an angular stiffness that resists bending.
        let r_a = Vec3::new(0.0, 0.5, 0.0);
        let r_b = Vec3::new(0.0, -0.5, 0.0);
        let mut forces: Vec<Box<dyn Force>> = Vec::with_capacity(POLE_SEGMENTS + CLOTH_NODES * 2);
        for i in 0..POLE_SEGMENTS {
            forces.push(Box::new(Joint::new(
                &bodies,
                Some(i),
                i + 1,
                r_a,
                r_b,
                f32::INFINITY, // infinite linear stiffness (hard ball joint)
                POLE_ANG_STIFFNESS, // angular stiffness -> resists bending
                f32::INFINITY, // no fracture
            )));
        }

        // Cloth mass-spring grid: springs between horizontal and vertical neighbors.
        for i in 0..CLOTH_ROWS {
            for j in 0..CLOTH_COLS {
                let a = cloth_base + i * CLOTH_COLS + j;
                if j + 1 < CLOTH_COLS {
                    forces.push(Box::new(Spring::new(
                        &bodies,
                        a,
                        cloth_base + i * CLOTH_COLS + (j + 1),
                        Vec3::ZERO,
                        Vec3::ZERO,
                        CLOTH_SPRING_STIFFNESS,
                        CLOTH_SPACING,
                    )));
                }
                if i + 1 < CLOTH_ROWS {
                    forces.push(Box::new(Spring::new(
                        &bodies,
                        a,
                        cloth_base + (i + 1) * CLOTH_COLS + j,
                        Vec3::ZERO,
                        Vec3::ZERO,
                        CLOTH_SPRING_STIFFNESS,
                        CLOTH_SPACING,
                    )));
                }
            }
        }

        // Hard-constraint attachments: the cloth's left edge is pinned to the
        // pole (each node to the segment whose center is nearest its height).
        for i in 0..CLOTH_ROWS {
            let y = CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING;
            let seg = y.round() as usize;
            let r_a = Vec3::new(CLOTH_LEFT_X, y - seg as f32, 0.0);
            forces.push(Box::new(Joint::new(
                &bodies,
                Some(seg),
                cloth_base + i * CLOTH_COLS,
                r_a,
                Vec3::ZERO,
                f32::INFINITY,
                0.0,
                f32::INFINITY,
            )));
        }

        (bodies, forces)
    }

    #[test]
    fn t34_convergence_sweep_spring_ratio() {
        // Paper Fig. 4: 8 boxes, alternating spring stiffness 10 / 10000.
        // Spring-dominated (no penalty-based constraints in steady state), so
        // only finiteness is asserted; the AVBD vs VBD claim is made on the
        // joint-dominated flag scene instead.
        sweep_convergence("spring-ratio", -10.0, 60, false, build_spring_ratio_scene);
    }

    #[test]
    fn t34_convergence_sweep_flag() {
        // Paper Fig. 5: 20-segment pole + 10x6 cloth net, hard joints.
        // Joint-dominated: assert AVBD reaches at least as low a constraint
        // error as VBD at every iteration count.
        sweep_convergence("flag", -5.0, 60, true, build_flag_scene);
    }

    /// 50-link pendulum (same setup as the t18 pendulum test): a fixed anchor
    /// (mass 0), 48 unit-mass links, and a heavy end ball carrying
    /// `mass_ratio` times the link mass. The whole chain is tilted 30° about Z
    /// and released from rest. Adjacent bodies are joined by linear-only
    /// infinite-stiffness joints (`stiffness_ang = 0.0`), so the links rotate
    /// and swing freely.
    fn build_pendulum_scene(mass_ratio: f32) -> (Vec<RigidBody>, Vec<Box<dyn Force>>) {
        const N: usize = 50;
        const TILT: f32 = 30.0 * std::f32::consts::PI / 180.0;
        let tilt = Quat::from_axis_angle(Vec3::Z, TILT);
        let mut bodies = Vec::with_capacity(N);
        for i in 0..N {
            let density = if i == 0 {
                0.0 // fixed anchor
            } else if i == N - 1 {
                mass_ratio // heavy end ball
            } else {
                1.0
            };
            // Tilt the whole chain about Z so the ball swings on release.
            let pos = Vec3::new((i as f32) * TILT.sin(), -(i as f32) * TILT.cos(), 0.0);
            let mut body = RigidBody::new(
                Vec3::new(1.0, 1.0, 1.0),
                density,
                0.5,
                pos,
                Vec3::ZERO,
            );
            body.orientation = tilt;
            bodies.push(body);
        }
        // Linear-only infinite-stiffness joints: the centers stay 1 unit apart
        // while the links rotate freely (no angular stiffness, no fracture).
        let r_a = Vec3::new(0.0, -0.5, 0.0);
        let r_b = Vec3::new(0.0, 0.5, 0.0);
        let mut forces: Vec<Box<dyn Force>> = Vec::with_capacity(N - 1);
        for i in 0..N - 1 {
            forces.push(Box::new(Joint::new(
                &bodies,
                Some(i),
                i + 1,
                r_a,
                r_b,
                f32::INFINITY, // infinite linear stiffness
                0.0, // no angular stiffness -> links rotate and swing freely
                f32::INFINITY, // no fracture
            )));
        }
        (bodies, forces)
    }

    /// US-023: mass-ratio sweep of the 50-link pendulum (paper Fig. 7).
    ///
    /// For each mass ratio `r` in [1, 10, 100, 1000, 10000, 50000] (the end
    /// ball's mass relative to each unit-mass link), a fresh pendulum solver is
    /// built and stepped for `steps` timesteps with `iterations` block-descent
    /// iterations per step. Per ratio, the recorded metrics are:
    ///   - max segment deviation from rest length over the whole run
    ///     (no excessive stretching),
    ///   - max displacement of the end ball from its start position (it must
    ///     swing),
    ///   - total joint constraint error at the final step,
    ///   - total energy at the final step.
    ///
    /// The iteration count must be high enough (500, matching the pendulum
    /// scene) for the extreme 50,000:1 ratio to stay within the stretch
    /// tolerance — at 100 iterations the end ball's weight stretches segments
    /// to ~16% of rest length, past the 10% tolerance.
    fn sweep_mass_ratio(steps: usize, iterations: usize) {
        const N: usize = 50;
        const REST: f32 = 1.0;
        /// A segment may not stretch or compress by more than 10% of rest length.
        const SEG_TOL: f32 = 0.1;
        /// The heavy ball must move by more than this to count as swinging.
        const SWING_EPS: f32 = 1.0;
        let ratios = [1.0, 10.0, 100.0, 1_000.0, 10_000.0, 50_000.0];
        for &ratio in &ratios {
            let (bodies, forces) = build_pendulum_scene(ratio);
            let mut solver = Solver::new(bodies, forces);
            solver.iterations = iterations;
            let ball_start = solver.bodies[N - 1].position;
            let mut max_seg_dev = 0.0f32;
            let mut max_displacement = 0.0f32;
            for _ in 0..steps {
                solver.step();
                // All positions, velocities and orientations stay finite.
                for body in &solver.bodies {
                    assert!(
                        body.position.is_finite(),
                        "mass ratio {}: body position not finite: {:?}",
                        ratio,
                        body.position
                    );
                    assert!(
                        body.velocity.is_finite(),
                        "mass ratio {}: body velocity not finite: {:?}",
                        ratio,
                        body.velocity
                    );
                    assert!(
                        body.orientation.is_finite(),
                        "mass ratio {}: body orientation not finite: {:?}",
                        ratio,
                        body.orientation
                    );
                    assert!(
                        body.angular_velocity.is_finite(),
                        "mass ratio {}: body angular velocity not finite: {:?}",
                        ratio,
                        body.angular_velocity
                    );
                }
                for i in 0..N - 1 {
                    let d = (solver.bodies[i].position - solver.bodies[i + 1].position).length();
                    max_seg_dev = max_seg_dev.max((d - REST).abs());
                }
                let d = (solver.bodies[N - 1].position - ball_start).length();
                max_displacement = max_displacement.max(d);
            }
            let constraint_error: f32 = solver
                .forces
                .iter()
                .map(|f| f.constraint_error(&solver.bodies))
                .sum();
            let (ke, pe, total) = energy_of(&solver);
            println!(
                "[US-023] mass_ratio={:<8} max_seg_dev={:<9} max_displacement={:<13} constraint_error={:<9} ke={:<9} pe={:<9} total={:.6}",
                ratio, max_seg_dev, max_displacement, constraint_error, ke, pe, total
            );
            // 1. No excessive stretching: every segment stays within tolerance
            //    of rest length over the whole run.
            assert!(
                max_seg_dev < SEG_TOL,
                "mass ratio {}: a segment stretched by more than the tolerance: max deviation = {} (tol = {})",
                ratio, max_seg_dev, SEG_TOL
            );
            // 2. The heavy end ball swings (its position varies over time).
            assert!(
                max_displacement > SWING_EPS,
                "mass ratio {}: end ball did not swing: max displacement = {} (expected > {})",
                ratio, max_displacement, SWING_EPS
            );
            // 3. All metric values are finite.
            assert!(
                constraint_error.is_finite() && ke.is_finite() && pe.is_finite() && total.is_finite(),
                "mass ratio {}: energy/constraint error not finite",
                ratio
            );
            // 4. The fixed anchor never moves.
            assert!(
                solver.bodies[0].position.is_finite()
                    && (solver.bodies[0].position - Vec3::ZERO).length() < 1e-9,
                "mass ratio {}: anchor moved: {:?}",
                ratio,
                solver.bodies[0].position
            );
        }
    }

    #[test]
    fn t35_mass_ratio_sweep_pendulum() {
        // Paper Fig. 7: the 50-link pendulum swept over mass ratios 1:1 up to
        // 50,000:1. 500 iterations keep every segment within 10% of rest
        // length at the extreme ratio (the pendulum scene's choice); 100 steps
        // (~1.67 s of simulation) cover the release transient — the stretching
        // transient peaks around step 50 for the extreme ratio — and part of the
        // first swing.
        sweep_mass_ratio(100, 500);
    }
}
