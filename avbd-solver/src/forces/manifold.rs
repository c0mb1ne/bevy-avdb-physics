//! `Manifold` force — contact forces between two bodies.
//!
//! Ported from the C++ `Manifold` struct in `manifold.cpp`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles), which uses
//! the OBB-OBB SAT narrow phase in `collide.cpp`.
//!
//! ```cpp
//! struct Manifold : Force
//! {
//!     float3x3 basis;
//!     float friction;
//!     Contact contacts[8];
//!     int numContacts;
//!
//!     Manifold(Solver *solver, Rigid *bodyA, Rigid *bodyB);
//!
//!     bool initialize() override;
//!     void updatePrimal(Rigid *body, float alpha, float3x3 &lhsLin, float3x3 &lhsAng,
//!         float3x3 &lhsCross, float3 &rhsLin, float3 &rhsAng) override;
//!     void updateDual(float alpha) override;
//! };
//! ```
//!
//! The narrow phase (`collide`) produces up to 8 contact points between the two
//! oriented boxes, plus an orthonormal basis whose first row is the contact
//! normal (pointing from B to A) and whose other rows are tangents. For each
//! contact the manifold keeps an augmented-Lagrangian penalty and dual lambda:
//! the normal force is clamped non-positive (`F[0] = min(F[0], 0)`), and the
//! friction force is clamped to the friction cone `|t| <= mu * n` with
//! `mu = sqrt(frictionA * frictionB)`.
//!
//! Contacts are matched across frames by their stable feature key so that the
//! penalty, lambda and stick state persist (and the contact points are only
//! refreshed when the contact is not sticking). A `COLLISION_MARGIN` is added to
//! the contact offset so that exactly-touching boxes still register a contact
//! (avoiding contact flickering).
//!
//! **Type mapping:** C++ `float3` -> [`Vec3`], `float3x3` -> [`Mat3`],
//! `float` -> `f32`.
//!
//! **Body access:** the C++ force stores `Rigid *bodyA` / `Rigid *bodyB`
//! pointers; the Rust force stores body indices and resolves the bodies from
//! the list passed to each `Force` method (see [`Force`]).

use crate::body::RigidBody;
use crate::collision::collide;
use crate::force::{DebugContact, Force, SolverParams};
use crate::maths::{self, Mat3, Quat, Vec3};

/// Minimum penalty parameter — C++ `PENALTY_MIN` (solver.h).
const PENALTY_MIN: f32 = 1.0;
/// Maximum penalty parameter — C++ `PENALTY_MAX` (solver.h).
const PENALTY_MAX: f32 = 10_000_000_000.0;
/// Margin for collision detection to avoid flickering contacts — C++
/// `COLLISION_MARGIN` (solver.h).
const COLLISION_MARGIN: f32 = 0.01;
/// Position threshold for sticking contacts (i.e. static friction) — C++
/// `STICK_THRESH` (solver.h).
const STICK_THRESH: f32 = 0.00001;

/// Per-contact state: the narrow-phase contact data plus the augmented-Lagrangian
/// state (`c0`, `penalty`, `lambda`, `stick`) that the manifold computes during
/// `initialize` and keeps with the contact.
struct ManifoldContact {
    /// Stable feature key used to match contacts across frames (persistence).
    feature_key: i32,
    /// Contact offset in A's local space (relative to A's center) — C++ `rA`.
    r_a: Vec3,
    /// Contact offset in B's local space (relative to B's center) — C++ `rB`.
    r_b: Vec3,
    /// Constraint value at the start of the timestep, C(x-) — C++ `C0`.
    c0: Vec3,
    /// Per-component penalty parameter (augmented-Lagrangian rho) — C++ `penalty`.
    penalty: Vec3,
    /// Dual variable — C++ `lambda`.
    lambda: Vec3,
    /// True while the contact is sticking (static-friction regime) — C++ `stick`.
    stick: bool,
}

/// Contact manifold between two rigid bodies — C++ `Manifold`.
pub struct Manifold {
    /// Index of the first body — C++ `bodyA`.
    body_a: usize,
    /// Index of the second body — C++ `bodyB`.
    body_b: usize,
    /// Orthonormal basis with the contact normal in the first row (pointing from
    /// B to A) and two tangents in the other rows — C++ `basis`.
    basis: Mat3,
    /// Per-contact state — C++ `contacts` / `numContacts`.
    contacts: Vec<ManifoldContact>,
    /// Friction coefficient `sqrt(frictionA * frictionB)` — C++ `friction`.
    friction: f32,
}

impl Manifold {
    /// Create a contact manifold between bodies `body_a` and `body_b`.
    ///
    /// Contacts are (re)computed from the current body state every timestep in
    /// [`Force::initialize`]; the constructor only records which two bodies this
    /// manifold acts on (mirroring the C++ constructor, which stores the body
    /// pointers).
    pub fn new(body_a: usize, body_b: usize) -> Self {
        Self {
            body_a,
            body_b,
            basis: Mat3::ZERO,
            contacts: Vec::new(),
            friction: 0.0,
        }
    }

    /// Clamp the penalty to `[PENALTY_MIN, PENALTY_MAX]` (element-wise) — C++
    /// `clamp(penalty * gamma, PENALTY_MIN, PENALTY_MAX)`.
    fn clamp_penalty(v: Vec3) -> Vec3 {
        v.clamp(
            Vec3::new(PENALTY_MIN, PENALTY_MIN, PENALTY_MIN),
            Vec3::new(PENALTY_MAX, PENALTY_MAX, PENALTY_MAX),
        )
    }
}

impl Force for Manifold {
    fn initialize(&mut self, params: &SolverParams, bodies: &[RigidBody]) -> bool {
        let body_a = &bodies[self.body_a];
        let body_b = &bodies[self.body_b];

        // Compute friction
        self.friction = (body_a.friction * body_b.friction).sqrt();

        // Compute new contacts
        let result = collide(body_a, body_b);
        self.basis = result.basis;
        let basis = self.basis;
        let new_contacts = result.contacts;

        // Merge old contact data with new contacts
        let mut merged = Vec::with_capacity(new_contacts.len());
        for new_contact in &new_contacts {
            // Find the old contact with the same feature key (if any)
            match self.contacts.iter().find(|old| old.feature_key == new_contact.feature_key) {
                Some(old) => {
                    // Carry over the old contact's state (penalty, lambda, stick, C0).
                    // If there was no static friction in the last frame, use the new
                    // contact point locations.
                    let mut contact = ManifoldContact {
                        feature_key: old.feature_key,
                        r_a: old.r_a,
                        r_b: old.r_b,
                        c0: old.c0,
                        penalty: old.penalty,
                        lambda: old.lambda,
                        stick: old.stick,
                    };
                    if !old.stick {
                        contact.r_a = new_contact.r_a;
                        contact.r_b = new_contact.r_b;
                    }
                    merged.push(contact);
                }
                None => {
                    // New contact: zero-initialized state (C++
                    // `Contact newContacts[8] = {0}`), with the fresh contact points.
                    merged.push(ManifoldContact {
                        feature_key: new_contact.feature_key,
                        r_a: new_contact.r_a,
                        r_b: new_contact.r_b,
                        c0: Vec3::ZERO,
                        penalty: Vec3::ZERO,
                        lambda: Vec3::ZERO,
                        stick: false,
                    });
                }
            }
        }
        self.contacts = merged;

        // Compute error at q- and update penalty and lambdas
        for contact in self.contacts.iter_mut() {
            // Error at q-
            let x_a = maths::transform(body_a.position, body_a.orientation, contact.r_a);
            let x_b = maths::transform(body_b.position, body_b.orientation, contact.r_b);
            contact.c0 = basis * (x_a - x_b) + Vec3::new(COLLISION_MARGIN, 0.0, 0.0);

            // Warmstart the dual variables and penalty parameters (Eq. 19)
            // Penalty is safely clamped to a minimum and maximum value
            contact.lambda = contact.lambda * params.alpha * params.gamma;
            contact.penalty = Self::clamp_penalty(contact.penalty * params.gamma);
        }

        return !self.contacts.is_empty();
    }

    fn constrained_to(&self, body_a: usize, body_b: usize) -> bool {
        (self.body_a == body_a && self.body_b == body_b)
            || (self.body_a == body_b && self.body_b == body_a)
    }

    fn body_indices(&self) -> Option<(usize, usize)> {
        Some((self.body_a, self.body_b))
    }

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
    ) {
        // Only act on the bodies this manifold connects (per the trait contract;
        // the C++ code only ever calls updatePrimal for the force's own bodies).
        if self.body_a != body_idx && self.body_b != body_idx {
            return;
        }

        let body_a = &bodies[self.body_a];
        let body_b = &bodies[self.body_b];

        let basis = self.basis;
        let friction = self.friction;

        // Deltas of the bodies' positions and orientations from the start of the step
        let dq_a_lin = body_a.position - body_a.initial_lin;
        let dq_a_ang = orientation_sub(body_a.orientation, body_a.initial_ang);
        let dq_b_lin = body_b.position - body_b.initial_lin;
        let dq_b_ang = orientation_sub(body_b.orientation, body_b.initial_ang);

        for contact in &self.contacts {
            let r_a_world = maths::rotate(body_a.orientation, contact.r_a);
            let r_b_world = maths::rotate(body_b.orientation, contact.r_b);

            // Compute the Taylor series approximation of the constraint function C(x) (Sec 4)
            let j_a_lin = basis;
            let j_b_lin = -basis;
            // Row i of jAAng is cross(rAWorld, row i of jALin) (C++ row-major layout).
            let j_a_ang = Mat3::from_rows(
                r_a_world.cross(basis.row(0)),
                r_a_world.cross(basis.row(1)),
                r_a_world.cross(basis.row(2)),
            );
            let j_b_ang = Mat3::from_rows(
                r_b_world.cross(j_b_lin.row(0)),
                r_b_world.cross(j_b_lin.row(1)),
                r_b_world.cross(j_b_lin.row(2)),
            );

            let k = maths::diagonal(contact.penalty.x, contact.penalty.y, contact.penalty.z);
            let c = contact.c0 * (1.0 - params.alpha)
                + j_a_lin * dq_a_lin
                + j_b_lin * dq_b_lin
                + j_a_ang * dq_a_ang
                + j_b_ang * dq_b_ang;

            // Compute force
            let mut f = k * c + contact.lambda;

            // Clamp normal force
            f.x = f.x.min(0.0);

            // Clamp norm of friction forces to achieve a friction cone
            let bounds = f.x.abs() * friction;
            let friction_scale = Vec3::new(f.y, f.z, 0.0).length();
            if friction_scale > bounds && friction_scale > 0.0 {
                f.y *= bounds / friction_scale;
                f.z *= bounds / friction_scale;
            }

            // Choose jacobian depending on input body
            let j_lin = if body_idx == self.body_a { j_a_lin } else { j_b_lin };
            let j_ang = if body_idx == self.body_a { j_a_ang } else { j_b_ang };

            // Stamp into LHS
            let j_lin_t = j_lin.transpose();
            let j_ang_t = j_ang.transpose();
            let j_ang_tk = j_ang_t * k;

            *lhs_lin += j_lin_t * k * j_lin;
            *lhs_ang += j_ang_tk * j_ang;
            *lhs_cross += j_ang_tk * j_lin;

            // Stamp into RHS
            *rhs_lin += j_lin_t * f;
            *rhs_ang += j_ang_t * f;
        }
    }

    fn update_dual(&mut self, params: &SolverParams, bodies: &[RigidBody]) {
        let body_a = &bodies[self.body_a];
        let body_b = &bodies[self.body_b];

        let basis = self.basis;
        let friction = self.friction;

        // Deltas of the bodies' positions and orientations from the start of the step
        let dq_a_lin = body_a.position - body_a.initial_lin;
        let dq_a_ang = orientation_sub(body_a.orientation, body_a.initial_ang);
        let dq_b_lin = body_b.position - body_b.initial_lin;
        let dq_b_ang = orientation_sub(body_b.orientation, body_b.initial_ang);

        for contact in self.contacts.iter_mut() {
            let r_a_world = maths::rotate(body_a.orientation, contact.r_a);
            let r_b_world = maths::rotate(body_b.orientation, contact.r_b);

            // Compute the Taylor series approximation of the constraint function C(x) (Sec 4)
            let j_a_lin = basis;
            let j_b_lin = -basis;
            let j_a_ang = Mat3::from_rows(
                r_a_world.cross(basis.row(0)),
                r_a_world.cross(basis.row(1)),
                r_a_world.cross(basis.row(2)),
            );
            let j_b_ang = Mat3::from_rows(
                r_b_world.cross(j_b_lin.row(0)),
                r_b_world.cross(j_b_lin.row(1)),
                r_b_world.cross(j_b_lin.row(2)),
            );

            let k = maths::diagonal(contact.penalty.x, contact.penalty.y, contact.penalty.z);
            let c = contact.c0 * (1.0 - params.alpha)
                + j_a_lin * dq_a_lin
                + j_b_lin * dq_b_lin
                + j_a_ang * dq_a_ang
                + j_b_ang * dq_b_ang;

            // Compute force
            let mut f = k * c + contact.lambda;

            // Clamp normal force
            f.x = f.x.min(0.0);

            // Clamp norm of friction forces to achieve a friction cone
            let bounds = f.x.abs() * friction;
            let friction_scale = Vec3::new(f.y, f.z, 0.0).length();
            if friction_scale > bounds && friction_scale > 0.0 {
                f.y *= bounds / friction_scale;
                f.z *= bounds / friction_scale;
            }

            // Store updated force
            contact.lambda = f;

            // Update the penalty parameter and clamp to material stiffness if we are within
            // the force bounds (Eq. 16). In VBD mode the penalty is held fixed (no ramp).
            if !params.vbd_mode {
                if f.x < 0.0 {
                    contact.penalty.x = (contact.penalty.x + params.beta_lin * c.x.abs()).min(PENALTY_MAX);
                }
                if friction_scale <= bounds {
                    contact.penalty.y = (contact.penalty.y + params.beta_lin * c.y.abs()).min(PENALTY_MAX);
                    contact.penalty.z = (contact.penalty.z + params.beta_lin * c.z.abs()).min(PENALTY_MAX);
                }
            }
            if friction_scale <= bounds {
                contact.stick = Vec3::new(c.y, c.z, 0.0).length() < STICK_THRESH;
            }
        }
    }

    fn debug_contacts(&self, bodies: &[RigidBody]) -> Vec<DebugContact> {
        let body_a = &bodies[self.body_a];
        // The basis normal is the first row (pointing from body B to body A).
        let normal = self.basis.row(0);
        self.contacts
            .iter()
            .map(|contact| {
                // World-space contact point: body A's position rotated by its
                // orientation and offset by the local contact offset (the same
                // transform used in `initialize` to compute C0).
                let position = maths::transform(
                    body_a.position,
                    body_a.orientation,
                    contact.r_a,
                );
                DebugContact {
                    position,
                    normal,
                    force: contact.lambda,
                }
            })
            .collect()
    }
}

/// C++ `quat - quat`: `(a * inverse(b)).vec() * 2.0`.
/// The angular displacement (in radians) from orientation `b` to `a`.
#[inline]
fn orientation_sub(a: Quat, b: Quat) -> Vec3 {
    (a * b.inverse()).xyz() * 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::maths::{Quat, Vec3};
    use crate::solver::Solver;

    /// Build a unit-cube body with a given position and orientation.
    fn body(position: Vec3, orientation: Quat, density: f32) -> RigidBody {
        let mut b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), density, 0.5, position, Vec3::ZERO);
        b.orientation = orientation;
        b
    }

    /// Solver parameters matching the C++ reference defaults (solver.cpp::defaultParams).
    fn params() -> SolverParams {
        SolverParams {
            alpha: 0.99,
            gamma: 0.999,
            beta_lin: 10000.0,
            beta_ang: 100.0,
            vbd_mode: false,
        }
    }

    /// Build a manifold with a single hand-set contact so the primal/dual
    /// updates can be checked against hand-computed values.
    fn single_contact_manifold(
        basis: Mat3,
        contact: ManifoldContact,
        friction: f32,
    ) -> Manifold {
        let mut m = Manifold::new(0, 1);
        m.basis = basis;
        m.contacts = vec![contact];
        m.friction = friction;
        m
    }

    #[test]
    fn t16_manifold_new_initializes_state() {
        // Fresh manifold: no contacts, zero basis, zero friction.
        let m = Manifold::new(0, 1);
        assert_eq!(m.body_a, 0, "body_a = {}", m.body_a);
        assert_eq!(m.body_b, 1, "body_b = {}", m.body_b);
        assert!(m.basis.abs_diff_eq(Mat3::ZERO, 1e-9), "basis = {:?}", m.basis);
        assert!(m.contacts.is_empty(), "no contacts yet");
        assert_eq!(m.friction, 0.0, "friction = {}", m.friction);
    }

    #[test]
    fn t16_manifold_initialize_returns_false_when_no_contact() {
        // Two separated bodies: the narrow phase finds nothing, so the manifold
        // reports itself inactive (the solver removes it).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = Manifold::new(0, 1);
        assert!(!m.initialize(&params(), &bodies), "no contact must be inactive");
        assert!(m.contacts.is_empty(), "no contacts should be stored");
    }

    #[test]
    fn t16_manifold_initialize_stores_contacts_and_warmstarts() {
        // Two unit cubes with a shallow 0.1 penetration (B at y = 0.9): the
        // best axis is A's +Y face, giving 4 face-face contacts. The basis
        // normal points from B to A: (0, -1, 0).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = Manifold::new(0, 1);
        assert!(m.initialize(&params(), &bodies), "overlapping bodies must be active");
        assert_eq!(m.contacts.len(), 4, "expected 4 contacts, got {}", m.contacts.len());

        // The basis normal points from B to A (downward).
        assert!((m.basis.row(0) - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-5, "basis = {:?}", m.basis);

        // All contacts lie on A's +Y face (y = 0.5) and B's -Y face (local y = -0.5).
        for c in &m.contacts {
            assert!((c.r_a.y - 0.5).abs() < 1e-5, "r_a.y = {}", c.r_a.y);
            assert!((c.r_b.y + 0.5).abs() < 1e-5, "r_b.y = {}", c.r_b.y);
        }

        // C0 = basis * (xA - xB) + (COLLISION_MARGIN, 0, 0). The basis normal is
        // row 0, so C0.x is the normal component: -0.1 (penetration) + 0.01 (margin)
        // = -0.09; the tangent components C0.y/C0.z are 0.
        for c in &m.contacts {
            assert!((c.c0.x + 0.09).abs() < 1e-5, "c0.x = {}", c.c0.x);
            assert!((c.c0.y - 0.0).abs() < 1e-5, "c0.y = {}", c.c0.y);
            assert!((c.c0.z - 0.0).abs() < 1e-5, "c0.z = {}", c.c0.z);
            // Penalty ramped from 0 to the minimum (clamped), lambda stays 0.
            assert!((c.penalty.x - 1.0).abs() < 1e-6, "penalty.x = {}", c.penalty.x);
            assert!(c.lambda.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda = {:?}", c.lambda);
            assert!(!c.stick, "new contact must not start sticking");
        }
    }

    #[test]
    fn t16_manifold_initialize_merges_contacts_by_feature_key() {
        // Re-initializing an overlapping pair must keep the per-contact manifold
        // state (penalty, lambda, stick) matched by feature key, and only refresh
        // the contact points when the contact is not sticking.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = Manifold::new(0, 1);
        m.initialize(&params(), &bodies);
        assert_eq!(m.contacts.len(), 4, "expected 4 contacts");

        // Mark every contact as sticking and give it a distinct penalty/lambda so we
        // can tell old state from fresh state.
        for c in m.contacts.iter_mut() {
            c.stick = true;
            c.penalty = Vec3::new(100.0, 100.0, 100.0);
            c.lambda = Vec3::new(1.0, 1.0, 1.0);
        }

        // Initialize again (same configuration). The merged contacts must preserve
        // the old penalty/lambda/stick (they were sticking, so the old contact points
        // are also kept).
        m.initialize(&params(), &bodies);
        assert_eq!(m.contacts.len(), 4, "expected 4 contacts after re-init");

        for c in &m.contacts {
            // Penalty was decayed by gamma and clamped: 100 * 0.999 = 99.9.
            assert!((c.penalty.x - 99.9).abs() < 1e-4, "penalty.x = {}", c.penalty.x);
            // Lambda was decayed by alpha * gamma: 1 * 0.99 * 0.999 = 0.98901.
            assert!((c.lambda.x - 1.0 * 0.99 * 0.999).abs() < 1e-6, "lambda.x = {}", c.lambda.x);
            assert!(c.stick, "sticking contact must stay sticking");
        }
    }

    #[test]
    fn t16_manifold_update_primal_stamps_hessian_and_force() {
        // Identity basis (normal = +X), a single contact with rA = rB = 0 (so the
        // angular Jacobians are zero) and C0 = (-1, 0, 0). With no body motion,
        // C = C0 * (1 - alpha) = (-0.01, 0, 0), F = K * C + lambda = (-0.1, 0, 0).
        // For body A: jLin = I, jAng = 0, so lhs_lin = K, rhs_lin = F, angular blocks
        // untouched.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::ZERO,
                stick: false,
            },
            0.5,
        );

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        m.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(10.0, 10.0, 10.0)), 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::new(-0.1, 0.0, 0.0), 1e-6), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t16_manifold_update_primal_opposite_signs_for_bodies() {
        // Newton's third law: body B gets the negative force while the Hessian
        // blocks are identical.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::ZERO,
                stick: false,
            },
            0.5,
        );

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        m.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);
        let (lhs_lin_a, rhs_lin_a) = (lhs_lin, rhs_lin);

        lhs_lin = Mat3::ZERO;
        lhs_ang = Mat3::ZERO;
        lhs_cross = Mat3::ZERO;
        rhs_lin = Vec3::ZERO;
        rhs_ang = Vec3::ZERO;
        m.update_primal(&bodies, 1, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(lhs_lin_a, 1e-9), "Kll must be equal for both bodies");
        assert!(rhs_lin_a.abs_diff_eq(-rhs_lin, 1e-6), "rhs_a = {:?}, rhs_b = {:?}", rhs_lin_a, rhs_lin);
    }

    #[test]
    fn t16_manifold_update_primal_skips_unrelated_bodies() {
        // A force must not modify the LHS/RHS for bodies it does not act on.
        let bodies = (0..3)
            .map(|i| body(Vec3::new(i as f32, 0.0, 0.0), Quat::IDENTITY, 1.0))
            .collect::<Vec<_>>();
        let m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::ZERO,
                stick: false,
            },
            0.5,
        );

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        m.update_primal(&bodies, 2, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t16_manifold_update_primal_clamps_normal_and_friction() {
        // Identity basis (normal = +X). C0 = (-1, 0, 0), penalty = (10, 10, 10),
        // lambda = (0, 5, 0) (a strong friction dual). With no motion, C =
        // (-0.01, 0, 0), so F = (-0.1, 5, 0). The normal is clamped to -0.1 (already
        // negative) and the friction (|F[1]| = 5) is scaled down to the cone bound
        // bounds = |F[0]| * mu = 0.1 * 0.5 = 0.05, giving F = (-0.1, 0.05, 0).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::new(0.0, 5.0, 0.0),
                stick: false,
            },
            0.5,
        );

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        m.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        // The stamped normal force is non-positive and the friction is on the cone
        // boundary.
        assert!((rhs_lin.x - (-0.1)).abs() < 1e-6, "rhs_lin.x = {}", rhs_lin.x);
        assert!((rhs_lin.y - 0.05).abs() < 1e-6, "rhs_lin.y = {}", rhs_lin.y);
        assert!((rhs_lin.z - 0.0).abs() < 1e-6, "rhs_lin.z = {}", rhs_lin.z);
        assert!(rhs_lin.x <= 0.0, "normal force must be non-positive");
        // Friction magnitude must not exceed mu * |normal|.
        assert!(Vec3::new(rhs_lin.y, rhs_lin.z, 0.0).length() <= 0.5 * rhs_lin.x.abs() + 1e-9, "friction cone violated");
    }

    #[test]
    fn t16_manifold_update_dual_updates_lambda_and_ramps_penalty() {
        // Identity basis (normal = +X), single contact, C0 = (-1, 0, 0), penalty =
        // (10, 10, 10), lambda = 0, friction = 0.5, no body motion. C = (-0.01, 0, 0),
        // F = (-0.1, 0, 0). The normal force is negative, so penalty[0] ramps by
        // beta_lin * |C[0]| = 10000 * 0.01 = 100 -> 110. The friction is within the
        // cone (frictionScale = 0 <= bounds = 0.05), so penalties 1/2 stay and the
        // contact is marked sticking (|C[1..2]| = 0 < STICK_THRESH).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::ZERO,
                stick: false,
            },
            0.5,
        );

        m.update_dual(&params(), &bodies);

        assert!(m.contacts[0].lambda.abs_diff_eq(Vec3::new(-0.1, 0.0, 0.0), 1e-6), "lambda = {:?}", m.contacts[0].lambda);
        assert!(m.contacts[0].penalty.abs_diff_eq(Vec3::new(110.0, 10.0, 10.0), 1e-3), "penalty = {:?}", m.contacts[0].penalty);
        assert!(m.contacts[0].stick, "contact should be sticking");
    }

    #[test]
    fn t16_manifold_update_dual_clamps_friction_to_cone() {
        // Identity basis (normal = +X), single contact, C0 = (-1, 0, 0), penalty =
        // (10, 10, 10), lambda = (0, 5, 0), friction = 0.5, no body motion. C =
        // (-0.01, 0, 0), F = (-0.1, 5, 0). The friction (|F[1]| = 5) exceeds the cone
        // bound (|F[0]| * mu = 0.05), so it is scaled to (0.05, 0) and lambda is
        // stored as (-0.1, 0.05, 0). Because the contact is sliding (frictionScale >
        // bounds), the friction penalties are not ramped and stick is left unchanged.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(-1.0, 0.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::new(0.0, 5.0, 0.0),
                stick: false,
            },
            0.5,
        );

        m.update_dual(&params(), &bodies);

        assert!(m.contacts[0].lambda.abs_diff_eq(Vec3::new(-0.1, 0.05, 0.0), 1e-6), "lambda = {:?}", m.contacts[0].lambda);
        // Friction penalty not ramped while sliding.
        assert!(m.contacts[0].penalty.abs_diff_eq(Vec3::new(110.0, 10.0, 10.0), 1e-3), "penalty = {:?}", m.contacts[0].penalty);
        assert!(!m.contacts[0].stick, "sliding contact must not be marked sticking");
    }

    #[test]
    fn t16_manifold_update_dual_no_normal_force_clamps_friction_to_zero() {
        // Identity basis (normal = +X), single contact, C0 = (0, 1, 0), penalty =
        // (10, 10, 10), lambda = (0, 5, 0), friction = 0.5, no body motion. C =
        // (0, 0.01, 0), F = (0, 5.1, 0). The normal force is clamped to 0, so the
        // cone bound is |F[0]| * mu = 0 and the friction is scaled entirely to zero.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = single_contact_manifold(
            Mat3::IDENTITY,
            ManifoldContact {
                feature_key: 0,
                r_a: Vec3::ZERO,
                r_b: Vec3::ZERO,
                c0: Vec3::new(0.0, 1.0, 0.0),
                penalty: Vec3::new(10.0, 10.0, 10.0),
                lambda: Vec3::new(0.0, 5.0, 0.0),
                stick: false,
            },
            0.5,
        );

        m.update_dual(&params(), &bodies);

        assert!(m.contacts[0].lambda.abs_diff_eq(Vec3::ZERO, 1e-6), "lambda = {:?}", m.contacts[0].lambda);
        // No normal force: penalty[0] not ramped (F[0] is not < 0), friction sliding
        // so penalties 1/2 not ramped.
        assert!(m.contacts[0].penalty.abs_diff_eq(Vec3::new(10.0, 10.0, 10.0), 1e-3), "penalty = {:?}", m.contacts[0].penalty);
    }

    #[test]
    fn t16_manifold_is_object_safe() {
        // The force must work behind Box<dyn Force> (the solver stores forces
        // polymorphically).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.95, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut force: Box<dyn Force> = Box::new(Manifold::new(0, 1));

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
        // After one initialize the penalty is 1 (clamped from 0) and lambda is 0.
        // The RHS normal component must be non-positive and the friction within the
        // cone.
        assert!(rhs_lin.x <= 0.0, "normal force must be non-positive: {:?}", rhs_lin);
        force.update_dual(&params(), &bodies);
    }

    /// US-007: box resting on a fixed ground.
    ///
    /// A free unit cube with a shallow 0.05 penetration sits on a fixed (mass 0)
    /// ground box. The contact manifold must support the cube: after stepping, all
    /// state must stay finite (no NaN/Inf) and the cube must not fall through the
    /// ground or fly away.
    #[test]
    fn t16_manifold_box_on_ground_stays_finite_and_supported() {
        let ground = RigidBody::new(Vec3::new(10.0, 1.0, 10.0), 0.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let cube = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::new(0.0, 0.95, 0.0), Vec3::ZERO);
        let bodies = vec![ground, cube];
        let manifold = Manifold::new(0, 1);
        let mut solver = Solver::new(bodies, vec![Box::new(manifold)]);

        for _ in 0..200 {
            solver.step();
        }

        for b in &solver.bodies {
            assert!(b.position.is_finite(), "position not finite: {:?}", b.position);
            assert!(b.orientation.is_finite(), "orientation not finite: {:?}", b.orientation);
            assert!(b.velocity.is_finite(), "velocity not finite: {:?}", b.velocity);
        }

        // The ground never moves (it is fixed).
        assert!(solver.bodies[0].position.abs_diff_eq(Vec3::ZERO, 1e-9), "ground moved: {:?}", solver.bodies[0].position);

        // The cube is supported by the ground: its centre stays well above the
        // ground's top face (y = 0.5) and far from exploding.
        let box_pos = solver.bodies[1].position;
        assert!(box_pos.y > 0.5, "box fell through the ground: {:?}", box_pos);
        assert!(box_pos.y < 3.0, "box flew away: {:?}", box_pos);
    }

    /// US-026: contact-state persistence across frames.
    ///
    /// While two bodies stay in contact, the solver reuses the same `Manifold`
    /// object across frames (the broad phase skips pairs that already have a
    /// force, so no duplicate is created) and calls `initialize` on it every
    /// frame. Each `initialize` must merge the new narrow-phase contacts with
    /// the old ones by feature key, carrying over the per-contact state
    /// (penalty, lambda, stick) instead of resetting it.
    ///
    /// A fresh contact starts with a zero penalty, which is clamped to
    /// PENALTY_MIN (1.0) on the first `initialize`. A sentinel penalty of 500
    /// injected before the second `initialize` decays to 500 * gamma = 499.5 —
    /// the 400 floor cleanly distinguishes the persisted state from a fresh
    /// contact (which would be ~1.0).
    #[test]
    fn t16_manifold_contact_state_persists_across_steps() {
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut m = Manifold::new(0, 1);

        // Frame 1: the manifold initializes and finds 4 face-face contacts.
        assert!(m.initialize(&params(), &bodies), "overlapping bodies must be active");
        assert_eq!(m.contacts.len(), 4, "expected 4 contacts, got {}", m.contacts.len());

        // Sentinel penalty: a freshly created contact would start at
        // PENALTY_MIN (1.0) after its zero penalty is clamped.
        for c in m.contacts.iter_mut() {
            c.penalty = Vec3::new(500.0, 500.0, 500.0);
        }

        // Frame 2: the same manifold is re-initialized. The penalty must decay
        // from the sentinel (500 * gamma = 499.5), not reset to PENALTY_MIN.
        assert!(m.initialize(&params(), &bodies), "contact must remain active");
        assert_eq!(m.contacts.len(), 4, "expected 4 contacts after re-init, got {}", m.contacts.len());
        for c in &m.contacts {
            // penalty = 500 * gamma (clamped) = 499.5; a fresh contact would be
            // ~1.0. The 400 floor cleanly separates the two.
            assert!(c.penalty.x > 400.0, "penalty.x = {} — contact state was not persisted", c.penalty.x);
        }
    }
}
