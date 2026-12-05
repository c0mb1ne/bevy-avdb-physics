//! The `Force` trait — the common interface for all constraint/force types.
//!
//! Ported from the C++ `Force` struct in `solver.h`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles):
//!
//! ```cpp
//! struct Force
//! {
//!     Solver *solver;
//!     Rigid *bodyA;
//!     Rigid *bodyB;
//!     // ...
//!     virtual bool initialize() = 0;
//!     virtual void updatePrimal(Rigid *body, float alpha, float3x3 &lhsLin,
//!         float3x3 &lhsAng, float3x3 &lhsCross, float3 &rhsLin, float3 &rhsAng) = 0;
//!     virtual void updateDual(float alpha) = 0;
//! };
//! ```
//!
//! Every constraint type the solver can use (spring, joint, manifold, ...)
//! implements this trait. The solver's main loop calls the three methods:
//!
//! * `initialize` — once per timestep, before the iteration loop. Lets the
//!   force cache quantities that are constant over the step (e.g. the Taylor
//!   approximation of the constraint function). Returns `false` when the force
//!   is inactive and should be removed from the solver.
//! * `update_primal` — once per body per iteration. Stamps the force and its
//!   (geometric) Hessian into that body's 6x6 linear system (Eqs. 5, 6).
//! * `update_dual` — once per force per iteration. Updates the augmented
//!   Lagrangian duals (lambda and penalty).
//!
//! **Type mapping:** C++ `float3` -> [`Vec3`], `float3x3` -> [`Mat3`], `float` -> `f32`.
//!
//! **Body access:** the C++ force holds `Rigid *bodyA` / `Rigid *bodyB`
//! pointers. The Rust solver owns its bodies in a `Vec`, so concrete forces
//! store body **indices** instead of pointers (a force cannot hold a reference
//! into the `Vec` it is stored in — that would be a self-referential borrow).
//! The solver therefore passes the full body list (and, for `update_primal`,
//! the index of the body currently being processed) to the force so it can
//! resolve both bodies it acts on.
//!
//! **Solver parameters:** the C++ force reaches the solver's parameters via its
//! `solver` pointer. Rust has no such pointer, so the parameters are passed
//! explicitly through [`SolverParams`].

use crate::body::RigidBody;
use crate::maths::{Mat3, Vec3};

/// Solver parameters a force needs access to during a step.
///
/// Mirrors the scalar fields of the C++ `Solver` struct that forces read
/// (see `Solver::defaultParams`): `alpha`, `gamma`, `betaLin`, `betaAng`.
#[derive(Clone, Copy, Debug)]
pub struct SolverParams {
    /// Stabilization parameter (Baumgarte-like error-correction spread).
    pub alpha: f32,
    /// Warmstarting decay parameter (penalty/lambda decay per step).
    pub gamma: f32,
    /// Penalty ramping parameter for linear constraints.
    pub beta_lin: f32,
    /// Penalty ramping parameter for angular constraints.
    pub beta_ang: f32,
    /// When `true`, run in VBD (vanilla vertex block descent) mode: the
    /// augmented-Lagrangian penalty is NOT ramped during the dual update, so it
    /// stays fixed at its (clamped) initial value. This is the non-augmented base
    /// method, used to compare against AVBD (the default). The primal block
    /// descent itself is unchanged between the two modes.
    pub vbd_mode: bool,
}

/// A single contact for debug drawing, expressed in world space.
///
/// Produced by [`Force::debug_contacts`]. It is exposed so the Bevy app can
/// render contact points, constraint normals, and contact forces without
/// reaching into the `Manifold`'s private fields (the solver stores forces as
/// `Box<dyn Force>`, so they cannot be downcast to a concrete type).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebugContact {
    /// World-space position of the contact point (on body A's face).
    pub position: Vec3,
    /// World-space contact normal, pointing from body B to body A.
    pub normal: Vec3,
    /// World-space contact force (the current dual lambda).
    pub force: Vec3,
}

/// A constraint or force that acts on one or two rigid bodies, mirroring the
/// C++ `Force` struct.
///
/// Concrete forces (spring, joint, manifold, ...) implement this trait. They
/// store the indices of the bodies they act on, and the solver drives them via
/// the three methods below.
///
/// `Send + Sync` so the solver's `Vec<Box<dyn Force>>` (and the `Solver` that
/// owns it) can be shared across threads — which is what lets the Bevy app store
/// the whole solver as a resource.
pub trait Force: Send + Sync {
    /// Initialize the force for this timestep.
    ///
    /// Called once per step, before the iteration loop. Allows the force to
    /// cache anything that is constant over the step (e.g. the Taylor
    /// approximation of the constraint function).
    ///
    /// Returns `true` if the force is active, or `false` if the force should
    /// be removed from the solver for this and subsequent steps.
    fn initialize(&mut self, params: &SolverParams, bodies: &[RigidBody]) -> bool;

    /// Returns `true` if this force connects the bodies `body_a` and `body_b`
    /// (in either order), i.e. the two bodies are constrained to each other by
    /// this force.
    ///
    /// The broad phase uses this to avoid creating a contact manifold between
    /// bodies that already have a force between them (e.g. bodies connected by
    /// a joint or spring), and — because a surviving manifold is itself a force
    /// — to keep the existing manifold for a pair that is still touching, so the
    /// per-contact state persists across frames. Forces that connect exactly two
    /// bodies must override this to report their body indices; a world-anchored
    /// force (which connects a single body to the world) returns `false` for
    /// every pair.
    fn constrained_to(&self, body_a: usize, body_b: usize) -> bool;

    /// Return the indices of the two bodies this force connects, or `None` if
    /// the force does not connect two bodies (e.g. a world-anchored joint,
    /// which connects a single body to the world).
    ///
    /// Used to build the body adjacency graph for vertex coloring (see
    /// [`crate::coloring::color_bodies`]): two bodies connected by a force must
    /// not share a color, so a valid parallel primal step can process bodies
    /// per color class. Forces that connect exactly two bodies override this to
    /// return their body indices; the default returns `None`, so existing
    /// implementors are unaffected.
    fn body_indices(&self) -> Option<(usize, usize)> {
        None
    }

    /// Stamp this force and its Hessian into the body's linear system.
    ///
    /// Called once per body per iteration. The solver accumulates the Hessian
    /// blocks into `lhs_lin`, `lhs_ang`, `lhs_cross` and the force into
    /// `rhs_lin`, `rhs_ang`:
    ///
    /// ```text
    /// lhs_lin   += K_ll
    /// lhs_ang   += K_aa
    /// lhs_cross += K_la
    /// rhs_lin   += F
    /// rhs_ang   += Tau
    /// ```
    ///
    /// `bodies` is the full body list and `body_idx` indexes the body
    /// currently being processed. The implementation resolves the two bodies
    /// it acts on from `bodies` and applies the appropriate sign for the body
    /// being processed. Forces that do not act on `body_idx` should make no
    /// change to the left/right-hand sides.
    fn update_primal(
        &self,
        bodies: &[RigidBody],
        body_idx: usize,
        params: &SolverParams,
        lhs_lin: &mut Mat3,
        lhs_ang: &mut Mat3,
        lhs_cross: &mut Mat3,
        rhs_lin: &mut Vec3,
        rhs_ang: &mut Vec3,
    );

    /// Update the dual variables (lambda and penalty) — the augmented
    /// Lagrangian update.
    ///
    /// Called once per force per iteration.
    fn update_dual(&mut self, params: &SolverParams, bodies: &[RigidBody]);

    /// Return the magnitude of this force's constraint violation for the current
    /// body configuration, in the force's natural units: a spring returns the
    /// absolute distance from its rest length, a joint returns the distance
    /// between its two attachment points. Forces without a meaningful constraint
    /// error return `0.0` by default.
    ///
    /// Used to record convergence metrics (US-022).
    fn constraint_error(&self, _bodies: &[RigidBody]) -> f32 {
        0.0
    }

    /// Return this force's contact data in world space, for debug drawing.
    ///
    /// Only contact forces (e.g. the `Manifold` contact force) have contacts;
    /// every other force returns an empty list by default, so existing
    /// implementors are unaffected. `bodies` is the full body list so the
    /// force can resolve the world-space contact position from its local
    /// offsets.
    fn debug_contacts(&self, _bodies: &[RigidBody]) -> Vec<DebugContact> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;

    /// A minimal, self-contained `Force` implementation used to exercise the
    /// trait's interface. It acts on bodies `body_a` and `body_b` and stamps a
    /// known constant into the Hessian and the body's position into the
    /// right-hand side.
    struct MockForce {
        body_a: usize,
        body_b: usize,
        /// Returned by [`Force::initialize`].
        active: bool,
        /// Parameters recorded by [`Force::update_dual`].
        last_alpha: f32,
        last_gamma: f32,
        last_beta_lin: f32,
        last_beta_ang: f32,
    }

    impl MockForce {
        fn new(body_a: usize, body_b: usize, active: bool) -> Self {
            Self {
                body_a,
                body_b,
                active,
                last_alpha: 0.0,
                last_gamma: 0.0,
                last_beta_lin: 0.0,
                last_beta_ang: 0.0,
            }
        }
    }

    impl Force for MockForce {
        fn initialize(&mut self, _params: &SolverParams, _bodies: &[RigidBody]) -> bool {
            self.active
        }

        fn constrained_to(&self, body_a: usize, body_b: usize) -> bool {
            (self.body_a == body_a && self.body_b == body_b)
                || (self.body_a == body_b && self.body_b == body_a)
        }

        fn update_primal(
            &self,
            bodies: &[RigidBody],
            body_idx: usize,
            _params: &SolverParams,
            lhs_lin: &mut Mat3,
            lhs_ang: &mut Mat3,
            lhs_cross: &mut Mat3,
            rhs_lin: &mut Vec3,
            rhs_ang: &mut Vec3,
        ) {
            // Only act if the body being processed is one this force acts on.
            if body_idx != self.body_a && body_idx != self.body_b {
                return;
            }
            let body = &bodies[body_idx];
            // Sign depends on which body is being processed (A is +, B is -).
            let sign = if body_idx == self.body_a { 1.0 } else { -1.0 };
            *lhs_lin += Mat3::from_diagonal(Vec3::new(1.0, 1.0, 1.0));
            *lhs_ang += Mat3::from_diagonal(Vec3::new(2.0, 2.0, 2.0));
            *lhs_cross += Mat3::from_diagonal(Vec3::new(0.5, 0.5, 0.5));
            *rhs_lin += body.position * sign;
            *rhs_ang += body.angular_velocity * sign;
        }

        fn update_dual(&mut self, params: &SolverParams, _bodies: &[RigidBody]) {
            self.last_alpha = params.alpha;
            self.last_gamma = params.gamma;
            self.last_beta_lin = params.beta_lin;
            self.last_beta_ang = params.beta_ang;
        }
    }

    fn params() -> SolverParams {
        // Match the C++ reference defaults (solver.cpp::defaultParams).
        SolverParams {
            alpha: 0.99,
            gamma: 0.999,
            beta_lin: 10000.0,
            beta_ang: 100.0,
            vbd_mode: false,
        }
    }

    #[test]
    fn t12_force_trait_initialize_returns_bool() {
        // initialize() reports whether the force is active; the solver removes
        // forces that return false.
        let mut active = MockForce::new(0, 1, true);
        assert!(active.initialize(&params(), &[]), "active force must return true");

        let mut inactive = MockForce::new(0, 1, false);
        assert!(!inactive.initialize(&params(), &[]), "inactive force must return false");
    }

    #[test]
    fn t12_force_trait_update_primal_stamps_lhs_and_rhs() {
        // When the body being processed is one the force acts on, the force
        // must stamp its Hessian into the LHS and its force into the RHS.
        let body = RigidBody::new(
            Vec3::new(1.0, 2.0, 3.0),
            1.0,
            0.5,
            Vec3::new(4.0, 5.0, 6.0),
            Vec3::new(1.0, 2.0, 3.0),
        );
        // Capture the expected values before the body is moved into the list.
        let expected_pos = body.position;
        let expected_ang_vel = body.angular_velocity;
        let bodies = vec![body];
        let force = MockForce::new(0, 1, true);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;

        force.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        // The force added its constant Hessian blocks...
        assert!((lhs_lin - Mat3::from_diagonal(Vec3::new(1.0, 1.0, 1.0))).abs_diff_eq(Mat3::ZERO, 1e-6));
        assert!((lhs_ang - Mat3::from_diagonal(Vec3::new(2.0, 2.0, 2.0))).abs_diff_eq(Mat3::ZERO, 1e-6));
        assert!((lhs_cross - Mat3::from_diagonal(Vec3::new(0.5, 0.5, 0.5))).abs_diff_eq(Mat3::ZERO, 1e-6));
        // ...and the body's position (positive sign, body 0 is body_a) into the RHS.
        assert!((rhs_lin - expected_pos).length() < 1e-6, "rhs_lin = {:?}", rhs_lin);
        assert!((rhs_ang - expected_ang_vel).length() < 1e-6, "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t12_force_trait_update_primal_applies_sign_by_body() {
        // The same force acting on body A (positive) vs body B (negative) must
        // stamp opposite signs into the right-hand side.
        let body_a = RigidBody::new(
            Vec3::new(1.0, 2.0, 3.0),
            1.0,
            0.5,
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::ZERO,
        );
        let body_b = RigidBody::new(
            Vec3::new(7.0, 8.0, 9.0),
            1.0,
            0.5,
            Vec3::new(7.0, 8.0, 9.0),
            Vec3::ZERO,
        );
        let bodies = vec![body_a, body_b];
        let force = MockForce::new(0, 1, true);

        // Process body A (index 0).
        let mut rhs_lin = Vec3::ZERO;
        force.update_primal(&bodies, 0, &params(), &mut Mat3::ZERO, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);
        let rhs_a = rhs_lin;

        // Process body B (index 1).
        rhs_lin = Vec3::ZERO;
        force.update_primal(&bodies, 1, &params(), &mut Mat3::ZERO, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);
        let rhs_b = rhs_lin;

        assert!((rhs_a - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6, "rhs_a = {:?}", rhs_a);
        assert!((rhs_b - Vec3::new(-7.0, -8.0, -9.0)).length() < 1e-6, "rhs_b = {:?}", rhs_b);
    }

    #[test]
    fn t12_force_trait_update_primal_skips_unrelated_bodies() {
        // A force must not modify the LHS/RHS when the body being processed is
        // not one of the bodies it acts on.
        let bodies = (0..3)
            .map(|i| {
                RigidBody::new(
                    Vec3::new(1.0, 1.0, 1.0),
                    1.0,
                    0.5,
                    Vec3::new(i as f32, 0.0, 0.0),
                    Vec3::ZERO,
                )
            })
            .collect::<Vec<_>>();
        let force = MockForce::new(0, 1, true);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;

        // Body index 2 is not body_a (0) nor body_b (1).
        force.update_primal(&bodies, 2, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin should be unchanged");
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang should be unchanged");
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross should be unchanged");
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin should be unchanged");
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang should be unchanged");
    }

    #[test]
    fn t12_force_trait_update_dual_receives_params() {
        // update_dual must receive the solver's parameters (alpha, gamma,
        // beta_lin, beta_ang) so it can update the duals and penalties.
        let mut force = MockForce::new(0, 1, true);
        let p = params();
        force.update_dual(&p, &[]);

        assert!((force.last_alpha - p.alpha).abs() < 1e-9, "alpha = {}", force.last_alpha);
        assert!((force.last_gamma - p.gamma).abs() < 1e-9, "gamma = {}", force.last_gamma);
        assert!((force.last_beta_lin - p.beta_lin).abs() < 1e-9, "beta_lin = {}", force.last_beta_lin);
        assert!((force.last_beta_ang - p.beta_ang).abs() < 1e-9, "beta_ang = {}", force.last_beta_ang);
    }

    #[test]
    fn t12_force_trait_is_object_safe() {
        // The trait must be usable behind `Box<dyn Force>` (the solver stores
        // forces polymorphically), and the methods must be callable through the
        // trait object.
        let body = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let bodies = vec![body];
        let mut force: Box<dyn Force> = Box::new(MockForce::new(0, 1, true));

        assert!(force.initialize(&params(), &bodies));

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        force.update_primal(
            &bodies,
            0,
            &params(),
            &mut lhs_lin,
            &mut lhs_ang,
            &mut lhs_cross,
            &mut rhs_lin,
            &mut rhs_ang,
        );
        assert!((lhs_lin - Mat3::from_diagonal(Vec3::new(1.0, 1.0, 1.0))).abs_diff_eq(Mat3::ZERO, 1e-6));
        assert!((rhs_lin - Vec3::ZERO).length() < 1e-6, "rhs_lin = {:?}", rhs_lin);

        force.update_dual(&params(), &bodies);
    }
}
