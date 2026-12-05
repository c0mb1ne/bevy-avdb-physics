//! `Joint` force — ball-socket constraint with infinite stiffness.
//!
//! Ported from the C++ `Joint` struct in `joint.cpp`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles):
//!
//! ```cpp
//! struct Joint : Force
//! {
//!     float3 rA, rB;
//!     float stiffnessLin, stiffnessAng, fracture;
//!     float3 penaltyLin, penaltyAng;
//!     float3 lambdaLin, lambdaAng;
//!     float3 C0Lin, C0Ang;
//!     float torqueArm;
//!     bool broken;
//!
//!     Joint(Solver *solver, Rigid *bodyA, Rigid *bodyB, float3 rA, float3 rB,
//!         float stiffnessLin, float stiffnessAng, float fracture);
//!
//!     bool initialize() override;
//!     void updatePrimal(Rigid *body, float alpha, float3x3 &lhsLin, float3x3 &lhsAng,
//!         float3x3 &lhsCross, float3 &rhsLin, float3 &rhsAng) override;
//!     void updateDual(float alpha) override;
//! };
//! ```
//!
//! The ball-socket joint aligns body B's attachment point (local offset
//! `r_b`) with body A's attachment point (local offset `r_a`) — the
//! **linear** constraint — and aligns body B's orientation with body A's —
//! the **angular** constraint.
//!
//! Infinite stiffness is handled via an augmented-Lagrangian penalty ramp
//! (Eq. 16): each step the penalty parameter `rho` is ramped up by
//! `|C| * beta` and clamped to `[PENALTY_MIN, PENALTY_MAX]`, then capped by
//! the material stiffness. The dual variable `lambda` is warm-started
//! (`lambda * alpha * gamma`, Eq. 19) and updated every iteration. When the
//! angular dual force (torque) exceeds the fracture threshold, the constraint
//! breaks and the force reports itself inactive so the solver removes it.
//!
//! If `body_a` is `None` the joint anchors body B to the fixed world position
//! `r_a` (and the world identity orientation) — the C++ null-`bodyA` case.
//!
//! Type mapping: C++ `float3` -> [`Vec3`], `float3x3` -> [`Mat3`],
//! `quat` -> [`Quat`], `float` -> `f32`.

use crate::body::RigidBody;
use crate::force::{Force, SolverParams};
use crate::maths::{self, Mat3, Quat, Vec3};

/// Minimum penalty parameter — C++ `PENALTY_MIN` (solver.h).
const PENALTY_MIN: f32 = 1.0;
/// Maximum penalty parameter — C++ `PENALTY_MAX` (solver.h).
const PENALTY_MAX: f32 = 10_000_000_000.0;

/// A ball-socket joint between two rigid bodies — C++ `Joint`.
pub struct Joint {
    /// Index of the first body (or `None` if the joint is world-anchored) — C++ `bodyA`.
    body_a: Option<usize>,
    /// Index of the second body — C++ `bodyB`.
    body_b: usize,
    /// Local attachment offset on body A — C++ `rA`.
    r_a: Vec3,
    /// Local attachment offset on body B — C++ `rB`.
    r_b: Vec3,
    /// Linear stiffness (`f32::INFINITY` for an infinite-stiffness joint).
    stiffness_lin: f32,
    /// Angular stiffness (`f32::INFINITY` for an infinite-stiffness joint).
    stiffness_ang: f32,
    /// Fracture threshold: the joint breaks when the angular dual force
    /// (torque) exceeds this.
    fracture: f32,
    /// Linear penalty parameter (augmented-Lagrangian rho) — C++ `penaltyLin`.
    penalty_lin: Vec3,
    /// Angular penalty parameter — C++ `penaltyAng`.
    penalty_ang: Vec3,
    /// Linear dual variable — C++ `lambdaLin`.
    lambda_lin: Vec3,
    /// Angular dual variable — C++ `lambdaAng`.
    lambda_ang: Vec3,
    /// Constraint value at the start of the timestep, C(x-) — C++ `C0Lin`.
    c0_lin: Vec3,
    /// Constraint value at the start of the timestep, C(x-) — C++ `C0Ang`.
    c0_ang: Vec3,
    /// Squared length of (sizeA + sizeB), scaling the angular constraint —
    /// C++ `torqueArm`.
    torque_arm: f32,
    /// True once the fracture threshold was exceeded — C++ `broken`.
    broken: bool,
}

impl Joint {
    /// Create a ball-socket joint between bodies `body_a` and `body_b` with
    /// local attachment offsets `r_a` / `r_b`.
    ///
    /// Pass `None` for `body_a` to anchor the joint to the world: body B's
    /// attachment point is constrained to the world position `r_a` (and the
    /// world identity orientation), mirroring the C++ null-`bodyA` case.
    pub fn new(
        bodies: &[RigidBody],
        body_a: Option<usize>,
        body_b: usize,
        r_a: Vec3,
        r_b: Vec3,
        stiffness_lin: f32,
        stiffness_ang: f32,
        fracture: f32,
    ) -> Self {
        // C++: torqueArm = lengthSq((bodyA ? bodyA->size : {0, 0, 0}) + bodyB->size)
        let size_a = body_a.map(|i| bodies[i].size).unwrap_or(Vec3::ZERO);
        let torque_arm = (size_a + bodies[body_b].size).length_squared();
        Self {
            body_a,
            body_b,
            r_a,
            r_b,
            stiffness_lin,
            stiffness_ang,
            fracture,
            penalty_lin: Vec3::ZERO,
            penalty_ang: Vec3::ZERO,
            lambda_lin: Vec3::ZERO,
            lambda_ang: Vec3::ZERO,
            c0_lin: Vec3::ZERO,
            c0_ang: Vec3::ZERO,
            torque_arm,
            broken: false,
        }
    }

    /// Clamp the penalty to the material stiffness — C++
    /// `penaltyLin = min(penaltyLin, stiffnessLin)` (element-wise).
    fn clamp_to_stiffness(penalty: Vec3, stiffness: f32) -> Vec3 {
        Vec3::new(
            penalty.x.min(stiffness),
            penalty.y.min(stiffness),
            penalty.z.min(stiffness),
        )
    }

    /// Ramp the penalty parameter and clamp it to the material stiffness —
    /// C++ `penaltyLin = min(penaltyLin + abs(C) * betaLin, min(stiffnessLin,
    /// PENALTY_MAX))` (element-wise).
    fn ramp_penalty(penalty: Vec3, c: Vec3, beta: f32, stiffness: f32) -> Vec3 {
        let p = penalty + c.abs() * beta;
        let cap = stiffness.min(PENALTY_MAX);
        Vec3::new(
            p.x.min(cap),
            p.y.min(cap),
            p.z.min(cap),
        )
    }

    /// C++ `clamp(float3 v, float a, float b)`: element-wise clamp to
    /// `[PENALTY_MIN, PENALTY_MAX]`.
    fn clamp_penalty(v: Vec3) -> Vec3 {
        v.clamp(
            Vec3::new(PENALTY_MIN, PENALTY_MIN, PENALTY_MIN),
            Vec3::new(PENALTY_MAX, PENALTY_MAX, PENALTY_MAX),
        )
    }
}

impl Force for Joint {
    fn initialize(&mut self, params: &SolverParams, bodies: &[RigidBody]) -> bool {
        // Store constraint function at beginnning of timestep C(x-).
        // Note: if body_a is None, it is assumed that the joint connects body B
        // to the world space position r_a.
        let body_b = &bodies[self.body_b];
        let p_b = maths::transform(body_b.position, body_b.orientation, self.r_b);
        let c0_lin = match self.body_a {
            Some(a) => maths::transform(bodies[a].position, bodies[a].orientation, self.r_a) - p_b,
            None => self.r_a - p_b,
        };
        let ang_a = self.body_a.map(|a| bodies[a].orientation).unwrap_or(Quat::IDENTITY);
        let c0_ang = orientation_sub(ang_a, body_b.orientation) * self.torque_arm;

        // Warmstart the dual variables and penalty parameters (Eq. 19).
        // Penalty is safely clamped to a minimum and maximum value.
        let warm = params.alpha * params.gamma;
        self.lambda_lin = self.lambda_lin * warm;
        self.lambda_ang = self.lambda_ang * warm;
        self.penalty_lin = Self::clamp_penalty(self.penalty_lin * params.gamma);
        self.penalty_ang = Self::clamp_penalty(self.penalty_ang * params.gamma);

        // Clamp penalty to material stiffness.
        self.penalty_lin = Self::clamp_to_stiffness(self.penalty_lin, self.stiffness_lin);
        self.penalty_ang = Self::clamp_to_stiffness(self.penalty_ang, self.stiffness_ang);

        self.c0_lin = c0_lin;
        self.c0_ang = c0_ang;

        return !self.broken;
    }

    fn constrained_to(&self, body_a: usize, body_b: usize) -> bool {
        self.body_a == Some(body_a) && self.body_b == body_b
            || self.body_a == Some(body_b) && self.body_b == body_a
    }

    fn body_indices(&self) -> Option<(usize, usize)> {
        // A world-anchored joint (body_a = None) connects only body B to the
        // world, so it has no body-body edge.
        self.body_a.map(|a| (a, self.body_b))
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
        // Only act on the bodies this joint connects (per the trait contract;
        // the C++ code implicitly falls through for any other body).
        if self.body_a != Some(body_idx) && self.body_b != body_idx {
            return;
        }

        let body_b = &bodies[self.body_b];

        // Linear constraint
        if self.penalty_lin.length_squared() > 0.0 {
            // Compute constraint and jacobians
            let k = maths::diagonal(self.penalty_lin.x, self.penalty_lin.y, self.penalty_lin.z);
            let c = match self.body_a {
                Some(a) => maths::transform(bodies[a].position, bodies[a].orientation, self.r_a)
                    - maths::transform(body_b.position, body_b.orientation, self.r_b),
                None => self.r_a - maths::transform(body_b.position, body_b.orientation, self.r_b),
            };

            // Stabilization
            let c = if self.stiffness_lin.is_infinite() {
                c - self.c0_lin * params.alpha
            } else {
                c
            };

            // Compute force
            let f = k * c + self.lambda_lin;

            // Choose jacobian depending on input body
            let (j_lin, j_ang, r) = if self.body_a == Some(body_idx) {
                let r = maths::rotate(bodies[self.body_a.unwrap()].orientation, self.r_a);
                // C++: jAng = skew(-rotate(bodyA->positionAng, rA))
                (Mat3::IDENTITY, maths::skew(-r), r)
            } else {
                let r = -maths::rotate(body_b.orientation, self.r_b);
                // C++: jAng = skew(rotate(bodyB->positionAng, rB)) = skew(-r)
                (Mat3::IDENTITY * -1.0, maths::skew(-r), r)
            };

            // Stamp into LHS
            let j_lin_t = j_lin.transpose();
            let j_ang_t = j_ang.transpose();
            let j_ang_tk = j_ang_t * k;

            *lhs_lin += j_lin_t * k * j_lin;
            *lhs_ang += j_ang_tk * j_ang;
            *lhs_cross += j_ang_tk * j_lin;

            // Diagonal approximation for higher order terms
            let h = geometric_stiffness_ball_socket(0, r) * f.x
                + geometric_stiffness_ball_socket(1, r) * f.y
                + geometric_stiffness_ball_socket(2, r) * f.z;
            *lhs_ang += maths::diagonalize(h);

            // Stamp into RHS
            *rhs_lin += j_lin_t * f;
            *rhs_ang += j_ang_t * f;
        }

        // Angular constraint
        if self.penalty_ang.length_squared() > 0.0 {
            // Compute constraint and jacobians
            let k = maths::diagonal(self.penalty_ang.x, self.penalty_ang.y, self.penalty_ang.z);
            let ang_a = self.body_a.map(|a| bodies[a].orientation).unwrap_or(Quat::IDENTITY);
            let c = orientation_sub(ang_a, body_b.orientation) * self.torque_arm;

            // Stabilization
            let c = if self.stiffness_ang.is_infinite() {
                c - self.c0_ang * params.alpha
            } else {
                c
            };

            // Compute force
            let f = k * c + self.lambda_ang;

            // Choose jacobian depending on input body
            let j_ang = if self.body_a == Some(body_idx) {
                Mat3::IDENTITY * self.torque_arm
            } else {
                Mat3::IDENTITY * -1.0 * self.torque_arm
            };

            // Stamp into LHS
            *lhs_ang += j_ang.transpose() * k * j_ang;

            // Stamp into RHS
            *rhs_ang += j_ang.transpose() * f;
        }
    }

    fn update_dual(&mut self, params: &SolverParams, bodies: &[RigidBody]) {
        let body_b = &bodies[self.body_b];

        // Linear constraint
        if self.penalty_lin.length_squared() > 0.0 {
            // Compute constraint and jacobians
            let k = maths::diagonal(self.penalty_lin.x, self.penalty_lin.y, self.penalty_lin.z);
            let c = match self.body_a {
                Some(a) => maths::transform(bodies[a].position, bodies[a].orientation, self.r_a)
                    - maths::transform(body_b.position, body_b.orientation, self.r_b),
                None => self.r_a - maths::transform(body_b.position, body_b.orientation, self.r_b),
            };

            // Stabilization (infinite stiffness only). The stabilized value is
            // used both by the dual update and the penalty ramp below, matching
            // the C++ reference which mutates the same variable.
            let c = if self.stiffness_lin.is_infinite() {
                c - self.c0_lin * params.alpha
            } else {
                c
            };

            if self.stiffness_lin.is_infinite() {
                // Compute force
                let f = k * c + self.lambda_lin;

                // Store updated force
                self.lambda_lin = f;
            }

            // Update the penalty parameter and clamp to material stiffness if
            // we are within the force bounds (Eq. 16). In VBD mode the penalty
            // is held fixed (no ramp) — the non-augmented base method.
            if !params.vbd_mode {
                let p = self.penalty_lin;
                self.penalty_lin = Self::ramp_penalty(p, c, params.beta_lin, self.stiffness_lin);
            }
        }

        // Angular constraint
        if self.penalty_ang.length_squared() > 0.0 {
            // Compute constraint and jacobians
            let k = maths::diagonal(self.penalty_ang.x, self.penalty_ang.y, self.penalty_ang.z);
            let ang_a = self.body_a.map(|a| bodies[a].orientation).unwrap_or(Quat::IDENTITY);
            let c = orientation_sub(ang_a, body_b.orientation) * self.torque_arm;

            // Stabilization (infinite stiffness only). The stabilized value is
            // used both by the dual update and the penalty ramp below, matching
            // the C++ reference which mutates the same variable.
            let c = if self.stiffness_ang.is_infinite() {
                c - self.c0_ang * params.alpha
            } else {
                c
            };

            if self.stiffness_ang.is_infinite() {
                // Compute force
                let f = k * c + self.lambda_ang;

                // Store updated force
                self.lambda_ang = f;
            }

            // Update the penalty parameter and clamp to material stiffness if
            // we are within the force bounds (Eq. 16). In VBD mode the penalty
            // is held fixed (no ramp) — the non-augmented base method.
            if !params.vbd_mode {
                let p = self.penalty_ang;
                self.penalty_ang = Self::ramp_penalty(p, c, params.beta_ang, self.stiffness_ang);
            }
        }

        // Fracture test
        if self.lambda_ang.length_squared() > self.fracture * self.fracture {
            self.penalty_lin = Vec3::ZERO;
            self.penalty_ang = Vec3::ZERO;
            self.lambda_lin = Vec3::ZERO;
            self.lambda_ang = Vec3::ZERO;
            self.broken = true;
        }
    }

    fn constraint_error(&self, bodies: &[RigidBody]) -> f32 {
        // Distance between the two attachment points in world space — the
        // linear joint constraint violation (0 when the joint is satisfied).
        let body_b = &bodies[self.body_b];
        let p_b = maths::transform(body_b.position, body_b.orientation, self.r_b);
        let p_a = match self.body_a {
            Some(a) => maths::transform(bodies[a].position, bodies[a].orientation, self.r_a),
            None => self.r_a,
        };
        (p_a - p_b).length()
    }
}

/// C++ `quat - quat`: `(a * inverse(b)).vec() * 2.0`.
/// The angular displacement (in radians) from orientation `b` to `a`.
#[inline]
fn orientation_sub(a: Quat, b: Quat) -> Vec3 {
    (a * b.inverse()).xyz() * 2.0
}

/// C++ `geometricStiffnessBallSocket`:
///
/// ```cpp
/// float3x3 m = diagonal(-v[k], -v[k], -v[k]);
/// m[0][k] += v[0];
/// m[1][k] += v[1];
/// m[2][k] += v[2];
/// ```
///
/// Column `k` of the result is `v` with its `k`-th component zeroed (the
/// diagonal `-v[k]` cancels it), and the other columns are `-v[k]` on the
/// diagonal.
#[inline]
fn geometric_stiffness_ball_socket(k: usize, v: Vec3) -> Mat3 {
    let d = -v[k];
    let col_k = match k {
        0 => Vec3::new(0.0, v.y, v.z),
        1 => Vec3::new(v.x, 0.0, v.z),
        2 => Vec3::new(v.x, v.y, 0.0),
        _ => unreachable!("k must be 0, 1 or 2"),
    };
    let c0 = if k == 0 { col_k } else { Vec3::new(d, 0.0, 0.0) };
    let c1 = if k == 1 { col_k } else { Vec3::new(0.0, d, 0.0) };
    let c2 = if k == 2 { col_k } else { Vec3::new(0.0, 0.0, d) };
    Mat3::from_cols(c0, c1, c2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::maths::{Quat, Vec3};
    use crate::solver::Solver;

    fn body(position: Vec3, orientation: Quat, density: f32) -> RigidBody {
        let mut b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), density, 0.5, position, Vec3::ZERO);
        b.orientation = orientation;
        b
    }

    fn params() -> SolverParams {
        SolverParams {
            alpha: 0.99,
            gamma: 0.999,
            beta_lin: 10000.0,
            beta_ang: 100.0,
            vbd_mode: false,
        }
    }

    #[test]
    fn t17_joint_new_computes_torque_arm() {
        // torqueArm = lengthSq(sizeA + sizeB) = |(1,1,1) + (1,1,1)|^2 = 12.
        // Initial state: zero duals/penalties, not broken.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);
        assert!((joint.torque_arm - 12.0).abs() < 1e-9, "torque_arm = {}", joint.torque_arm);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "penalty_lin = {:?}", joint.penalty_lin);
        assert!(joint.penalty_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "penalty_ang = {:?}", joint.penalty_ang);
        assert!(joint.lambda_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_lin = {:?}", joint.lambda_lin);
        assert!(joint.lambda_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_ang = {:?}", joint.lambda_ang);
        assert!(!joint.broken, "new joint must not be broken");
        assert_eq!(joint.fracture, 10.0, "fracture = {}", joint.fracture);
        assert_eq!(joint.stiffness_lin, f32::INFINITY);
        assert_eq!(joint.stiffness_ang, f32::INFINITY);
    }

    #[test]
    fn t17_joint_new_world_anchored_uses_body_b_size_only() {
        // World-anchored (body_a = None): sizeA is zero, so
        // torqueArm = |sizeB|^2 = 3 for a unit cube.
        let bodies = vec![body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0)];
        let joint = Joint::new(&bodies, None, 0, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);
        assert!((joint.torque_arm - 3.0).abs() < 1e-9, "torque_arm = {}", joint.torque_arm);
    }

    #[test]
    fn t17_joint_initialize_stores_constraint_and_warmstarts_duals() {
        // C0Lin = (0,0,0) - (1,0,0) = (-1, 0, 0); C0Ang = (I - I) * 12 = 0.
        // Penalty warmstart: 0 -> clamp(0, MIN, MAX) = 1 -> min(1, 100) = 1.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0);
        assert!(joint.initialize(&params(), &bodies), "active joint must return true");
        assert!(joint.c0_lin.abs_diff_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-9), "c0_lin = {:?}", joint.c0_lin);
        assert!(joint.c0_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "c0_ang = {:?}", joint.c0_ang);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(1.0, 1.0, 1.0), 1e-9), "penalty_lin = {:?}", joint.penalty_lin);
        assert!(joint.penalty_ang.abs_diff_eq(Vec3::new(1.0, 1.0, 1.0), 1e-9), "penalty_ang = {:?}", joint.penalty_ang);
        assert!(joint.lambda_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_lin = {:?}", joint.lambda_lin);
        assert!(joint.lambda_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_ang = {:?}", joint.lambda_ang);

        // Re-initializing keeps the force active and keeps the constraints stable.
        assert!(joint.initialize(&params(), &bodies));
        assert!(joint.c0_lin.abs_diff_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-9), "c0_lin = {:?}", joint.c0_lin);
    }

    #[test]
    fn t17_joint_initialize_warmstarts_lambda() {
        // lambda is decayed by alpha * gamma (Eq. 19 warmstart) each step.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.lambda_lin = Vec3::new(2.0, 4.0, 8.0);
        joint.initialize(&params(), &bodies);
        let expected = Vec3::new(2.0, 4.0, 8.0) * 0.99 * 0.999;
        assert!(joint.lambda_lin.abs_diff_eq(expected, 1e-9), "lambda_lin = {:?}", joint.lambda_lin);
    }

    #[test]
    fn t17_joint_initialize_clamps_penalty_to_stiffness() {
        // penalty = clamp(100 * 0.999, 1, 1e10) = 99.9, then min(99.9, 5) = 5.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 5.0, 100.0, 10.0);
        joint.penalty_lin = Vec3::new(100.0, 100.0, 100.0);
        joint.initialize(&params(), &bodies);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(5.0, 5.0, 5.0), 1e-6), "penalty_lin = {:?}", joint.penalty_lin);
    }

    #[test]
    fn t17_joint_initialize_clamps_penalty_to_max() {
        // penalty = clamp(1e12 * 0.999, 1, 1e10) = PENALTY_MAX (stiffness is infinite).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);
        joint.penalty_lin = Vec3::new(1e12, 1e12, 1e12);
        joint.initialize(&params(), &bodies);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(1e10, 1e10, 1e10), 1e-3), "penalty_lin = {:?}", joint.penalty_lin);
    }

    #[test]
    fn t17_joint_update_primal_linear_stamps_hessian_and_force() {
        // Body A at (0,0,0), body B at (1,0,0), central anchors, identity
        // orientations: C = (-1, 0, 0), F = K * C + lambda = (-10, 0, 0)
        // (finite stiffness: no stabilization). For body A: jLin = I,
        // jAng = 0, so lhs_lin = K, rhs_lin = F, angular blocks untouched.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_lin = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_lin = Vec3::ZERO;
        joint.penalty_ang = Vec3::ZERO;

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(10.0, 10.0, 10.0)), 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::new(-10.0, 0.0, 0.0), 1e-6), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t17_joint_update_primal_opposite_signs_for_bodies() {
        // Newton's third law: body B gets the negative force while the
        // Hessian blocks are identical.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_lin = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_lin = Vec3::ZERO;
        joint.penalty_ang = Vec3::ZERO;

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);
        let (lhs_lin_a, rhs_lin_a) = (lhs_lin, rhs_lin);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 1, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(lhs_lin_a, 1e-9), "Kll must be equal for both bodies");
        assert!(rhs_lin_a.abs_diff_eq(-rhs_lin, 1e-6), "rhs_a = {:?}, rhs_b = {:?}", rhs_lin_a, rhs_lin);
    }

    #[test]
    fn t17_joint_update_primal_angular_constraint_rotated_body() {
        // Body B rotated +90 deg about Z, rB = 0: C0Ang = (I - q) * torqueArm =
        // (0, 0, -sqrt(2)) * 12 = (0, 0, -12*sqrt(2)). Stabilization (infinite
        // stiffness) leaves C = C0Ang * (1 - alpha) = (0, 0, -12*sqrt(2)) * 0.01.
        // F = K * C = (0, 0, -1.2*sqrt(2)), jAng = -12*I for body B.
        // lhs_ang = 144 * K = diag(1440, 1440, 1440), rhs_ang = -12 * F = (0, 0, 14.4*sqrt(2)).
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), q, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_ang = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_ang = Vec3::ZERO;

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 1, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_ang.abs_diff_eq(Mat3::from_diagonal(Vec3::new(1440.0, 1440.0, 1440.0)), 1e-3), "lhs_ang = {:?}", lhs_ang);
        let expected = 14.4 * 2.0f32.sqrt();
        assert!((rhs_ang - Vec3::new(0.0, 0.0, expected)).length() < 1e-3, "rhs_ang = {:?}", rhs_ang);

        // Body A gets the opposite sign on the right-hand side.
        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang_a = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang_a);
        assert!((rhs_ang_a - Vec3::new(0.0, 0.0, -expected)).length() < 1e-3, "rhs_ang_a = {:?}", rhs_ang_a);
    }

    #[test]
    fn t17_joint_update_primal_geometric_stiffness() {
        // Body A at (0,0,0) with rA = (1,0,0), body B at (1,0,0) with rB = 0:
        // the attachment points coincide, C = 0. With lambda = (0, 5, 0) and
        // penalty = (10, 10, 10), F = (0, 5, 0). For body A: jLin = I,
        // jAng = skew(-(1,0,0)), r = (1,0,0).
        //
        // jAngT * K * jAng = diag(0, 10, 10); H = 5 * geometricStiffnessBallSocket(1, (1,0,0))
        // has columns (0,0,0), (5,0,0), (0,0,0) so diagonalize(H) = diag(0, 5, 0);
        // total lhs_ang = diag(0, 15, 10). Also
        // lhs_cross = jAngT * K = from_cols((0,0,0), (0,0,10), (0,-10,0)) and
        // rhs_ang = jAngT * F = (0, 0, 5).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_lin = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_lin = Vec3::new(0.0, 5.0, 0.0);
        joint.penalty_ang = Vec3::ZERO;

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(10.0, 10.0, 10.0)), 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::from_diagonal(Vec3::new(0.0, 15.0, 10.0)), 1e-6), "lhs_ang = {:?}", lhs_ang);
        assert!(
            lhs_cross.abs_diff_eq(
                Mat3::from_cols(Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, -10.0, 0.0)),
                1e-6,
            ),
            "lhs_cross = {:?}", lhs_cross
        );
        assert!(rhs_lin.abs_diff_eq(Vec3::new(0.0, 5.0, 0.0), 1e-6), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::new(0.0, 0.0, 5.0), 1e-6), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t17_joint_update_primal_skips_unrelated_bodies() {
        // A force must not modify the LHS/RHS for bodies it does not act on.
        let bodies = (0..3)
            .map(|i| body(Vec3::new(i as f32, 0.0, 0.0), Quat::IDENTITY, 1.0))
            .collect::<Vec<_>>();
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_lin = Vec3::new(10.0, 10.0, 10.0);
        joint.penalty_ang = Vec3::new(10.0, 10.0, 10.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 2, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t17_joint_update_primal_skips_zero_penalties() {
        // With zero penalties (before the first dual ramp) both constraint
        // blocks are inactive, so nothing is stamped.
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t17_joint_update_dual_updates_lambda_and_ramps_penalty() {
        // Body A at (0,0,0), body B at (1,0,0): C = (-1, 0, 0), C0Lin = (-1, 0, 0).
        // With infinite stiffness: C -= C0Lin * alpha -> (-0.01, 0, 0);
        // F = K * C + lambda = (-0.01, 0, 0) (penalty = (1,1,1), lambda = 0).
        // penalty = min((1,1,1) + |C| * 10000, 1e10) = (101, 1, 1).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 10.0);
        joint.initialize(&params(), &bodies);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(1.0, 1.0, 1.0), 1e-9));

        joint.update_dual(&params(), &bodies);

        assert!(joint.lambda_lin.abs_diff_eq(Vec3::new(-0.01, 0.0, 0.0), 1e-6), "lambda_lin = {:?}", joint.lambda_lin);
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(101.0, 1.0, 1.0), 1e-3), "penalty_lin = {:?}", joint.penalty_lin);
        // Angular constraint is satisfied (both orientations identity): the
        // angular dual stays zero and the angular penalty is unchanged.
        assert!(joint.lambda_ang.abs_diff_eq(Vec3::ZERO, 1e-6), "lambda_ang = {:?}", joint.lambda_ang);
        assert!(joint.penalty_ang.abs_diff_eq(Vec3::new(1.0, 1.0, 1.0), 1e-9), "penalty_ang = {:?}", joint.penalty_ang);
        assert!(!joint.broken, "no fracture expected");
    }

    #[test]
    fn t17_joint_update_dual_ramps_penalty_to_stiffness_cap() {
        // With finite stiffness 5 and a large constraint violation, the ramped
        // penalty must be capped at the material stiffness (not at PENALTY_MAX).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 5.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_lin = Vec3::new(1.0, 1.0, 1.0);

        joint.update_dual(&params(), &bodies);

        // |C| * beta = 10000 >> 5, so the penalty is capped at the stiffness.
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::new(5.0, 1.0, 1.0), 1e-6), "penalty_lin = {:?}", joint.penalty_lin);
    }

    #[test]
    fn t17_joint_fracture_breaks_on_torque_exceeding_limit() {
        // Body B rotated +90 deg about Z: the angular constraint force is
        // F = K * C0Ang * (1 - alpha) = (-12*sqrt(2) * 0.01 * 10, 0, 0) =
        // (-1.2*sqrt(2), 0, 0), whose squared length (~2.88) exceeds
        // fracture^2 = 1. The joint must break: all duals/penalties zeroed and
        // initialize() must report the force inactive.
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), q, 1.0),
        ];
        let mut joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, f32::INFINITY, f32::INFINITY, 1.0);
        joint.initialize(&params(), &bodies);
        joint.penalty_ang = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_ang = Vec3::ZERO;

        joint.update_dual(&params(), &bodies);

        assert!(joint.broken, "joint must break when torque exceeds the fracture threshold");
        assert!(joint.penalty_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "penalty_lin = {:?}", joint.penalty_lin);
        assert!(joint.penalty_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "penalty_ang = {:?}", joint.penalty_ang);
        assert!(joint.lambda_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_lin = {:?}", joint.lambda_lin);
        assert!(joint.lambda_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "lambda_ang = {:?}", joint.lambda_ang);
        // A broken joint is inactive: the solver will remove it.
        assert!(!joint.initialize(&params(), &bodies), "broken joint must return false from initialize");
    }

    #[test]
    fn t17_joint_world_anchored_update_primal() {
        // World-anchored joint (body_a = None): body B at (1,0,0) with rB = 0,
        // anchored at the world position rA = (1, 0, 0). C = 0, F = 0.
        // Body B gets jLin = -I and jAng = skew(0) = 0, so the linear Hessian
        // is K and the RHS is zero.
        let bodies = vec![body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0)];
        let mut joint = Joint::new(&bodies, None, 0, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 100.0, 100.0, 10.0);
        joint.initialize(&params(), &bodies);
        assert!(joint.c0_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "c0_lin = {:?}", joint.c0_lin);
        assert!(joint.c0_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "c0_ang = {:?}", joint.c0_ang);
        joint.penalty_lin = Vec3::new(10.0, 10.0, 10.0);
        joint.lambda_lin = Vec3::ZERO;
        joint.penalty_ang = Vec3::ZERO;

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        joint.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(10.0, 10.0, 10.0)), 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t17_joint_world_anchored_holds_body_at_anchor() {
        // A free unit cube below the world anchor (1, 0, 0) joined to it with
        // rB = 0 must be pulled to the anchor and stay there under gravity (the
        // joint reaction balances the weight). The center of mass is at the
        // attachment point, so gravity produces no torque about the joint.
        let body = body(Vec3::new(1.0, -0.1, 0.0), Quat::IDENTITY, 1.0);
        let bodies = vec![body];
        let joint = Joint::new(&bodies, None, 0, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, f32::INFINITY, f32::INFINITY, 1000.0);
        let mut solver = Solver::new(bodies, vec![Box::new(joint)]);

        for _ in 0..500 {
            solver.step();
        }

        let b = &solver.bodies[0];
        assert!(b.position.is_finite(), "position not finite: {:?}", b.position);
        assert!((b.position - Vec3::new(1.0, 0.0, 0.0)).length() < 0.05, "position = {:?}", b.position);
        assert!((b.orientation - Quat::IDENTITY).length() < 0.01, "orientation = {:?}", b.orientation);
        assert!(b.velocity.length() < 0.01, "velocity = {:?}", b.velocity);
    }

    #[test]
    fn t17_joint_world_anchored_holds_offset_body_at_anchor() {
        // World-anchored joint with a non-zero attachment offset rB = (0, 1, 0):
        // the body's center of mass is offset from the attachment point. The
        // joint must hold the attachment point at the world anchor (1, 0, 0) and
        // the orientation at the world identity — so the body center settles at
        // anchor - rB = (1, -1, 0). The body starts rotated +90 deg about Z and
        // away from equilibrium; the joint must correct both position and
        // orientation. The center of mass hangs directly below the pivot, so
        // gravity produces no torque about the attachment point and the
        // equilibrium is stable.
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let body = body(Vec3::new(1.0, -1.0, 0.0), q, 1.0);
        let bodies = vec![body];
        let joint = Joint::new(
            &bodies,
            None,
            0,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            f32::INFINITY,
            f32::INFINITY,
            1000.0,
        );
        let mut solver = Solver::new(bodies, vec![Box::new(joint)]);

        for _ in 0..500 {
            solver.step();
        }

        let b = &solver.bodies[0];
        assert!(b.position.is_finite(), "position not finite: {:?}", b.position);
        // The attachment point (center + rB at identity orientation) is at the anchor.
        assert!(b.position.abs_diff_eq(Vec3::new(1.0, -1.0, 0.0), 1e-2), "position = {:?}", b.position);
        // The orientation is held at the world identity.
        assert!((b.orientation - Quat::IDENTITY).length() < 0.01, "orientation = {:?}", b.orientation);
        assert!(b.velocity.length() < 0.01, "velocity = {:?}", b.velocity);
    }

    #[test]
    fn t17_joint_solver_holds_connection_between_bodies() {
        // A fixed body A at the origin with a free body B hanging 2 units below
        // it (along gravity) connected by a ball-socket joint (rA = (0,0,0),
        // rB = (0,2,0)): the joint must hold the attachment points together, so
        // the center-to-center distance stays 2, and B's orientation stays at
        // the identity (the center of mass is directly below the pivot, so
        // gravity produces no torque).
        let a = body(Vec3::ZERO, Quat::IDENTITY, 0.0); // fixed (mass 0)
        let b = body(Vec3::new(0.0, -2.0, 0.0), Quat::IDENTITY, 1.0);
        let bodies = vec![a, b];
        let joint = Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0), f32::INFINITY, f32::INFINITY, 1000.0);
        let mut solver = Solver::new(bodies, vec![Box::new(joint)]);

        for _ in 0..500 {
            solver.step();
        }

        let b0 = &solver.bodies[0];
        let b1 = &solver.bodies[1];

        // The fixed body never moves.
        assert!(b0.position.abs_diff_eq(Vec3::ZERO, 1e-9), "fixed body moved: {:?}", b0.position);
        // The attachment points stay together: |b1.pos + (0,2,0) - b0.pos| ~ 0.
        let c = (b1.position + Vec3::new(0.0, 2.0, 0.0)) - b0.position;
        assert!(c.length() < 0.05, "attachment points separated: {:?}", c);
        // B hangs 2 units below A.
        assert!((b1.position - Vec3::new(0.0, -2.0, 0.0)).length() < 0.05, "block1 = {:?}", b1.position);
        // Orientation is held at the identity.
        assert!((b1.orientation - Quat::IDENTITY).length() < 0.01, "orientation = {:?}", b1.orientation);
        // The body is in equilibrium.
        assert!(b1.velocity.length() < 0.01, "velocity = {:?}", b1.velocity);
    }

    #[test]
    fn t17_joint_is_object_safe() {
        // The force must work behind Box<dyn Force> (the solver stores forces
        // polymorphically).
        let bodies = vec![
            body(Vec3::ZERO, Quat::IDENTITY, 1.0),
            body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, 1.0),
        ];
        let mut force: Box<dyn Force> = Box::new(Joint::new(&bodies, Some(0), 1, Vec3::ZERO, Vec3::ZERO, 100.0, 100.0, 10.0));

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
        // After one initialize the penalty is 1, so K = I. With finite stiffness
        // there is no stabilization, so F = K * C and rhs_lin = C = (-1, 0, 0).
        assert!(lhs_lin.abs_diff_eq(Mat3::IDENTITY, 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!((rhs_lin - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-6, "rhs_lin = {:?}", rhs_lin);
        force.update_dual(&params(), &bodies);
    }

    /// US-004: headless pendulum chain.
    ///
    /// Builds a 50-body pendulum of ball-socket joints. Body 0 is fixed
    /// (mass 0) to anchor the chain; the final body (index 49) carries 50,000x
    /// the mass of the other 48 bodies (unit-density unit cubes). The chain is
    /// released from a 30-degree tilt and stepped headlessly. We assert that the
    /// hard-constraint joints keep every segment within a tolerance of its rest
    /// length (no excessive stretching), that the heavy end ball actually swings,
    /// and that all positions and velocities stay finite (no NaN/Inf).
    ///
    /// The joints are linear-only (`stiffness_ang = 0.0`) so the links rotate
    /// freely and swing, matching the C++ `sceneRope` / `sceneHeavyRope` setup;
    /// the `r_a` / `r_b` offsets keep the centres 1 unit apart while the
    /// attachment points coincide.
    #[test]
    fn t18_pendulum_heavy_end_50000_to_1_holds_and_swings() {
        const N: usize = 50;
        const TILT: f32 = 30.0 * std::f32::consts::PI / 180.0;
        const MASS_RATIO: f32 = 50_000.0;
        const REST: f32 = 1.0;
        /// A segment may not stretch or compress by more than 10% of rest length.
        const SEG_TOL: f32 = 0.1;
        /// The heavy ball must move by more than this to count as swinging.
        const SWING_EPS: f32 = 1.0;
        const STEPS: usize = 100;
        const ITERATIONS: usize = 500;

        let tilt = Quat::from_axis_angle(Vec3::Z, TILT);
        let mut bodies = Vec::with_capacity(N);
        for i in 0..N {
            let density = if i == 0 {
                0.0 // fixed anchor
            } else if i == N - 1 {
                MASS_RATIO // heavy end ball
            } else {
                1.0
            };
            // Tilt the whole chain about Z so the ball swings on release.
            let pos = Vec3::new((i as f32) * TILT.sin(), -(i as f32) * TILT.cos(), 0.0);
            bodies.push(body(pos, tilt, density));
        }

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

        let mut solver = Solver::new(bodies, forces);
        solver.iterations = ITERATIONS;

        let ball_start = solver.bodies[N - 1].position;
        let mut max_seg_dev = 0.0f32;
        let mut max_displacement = 0.0f32;
        for _ in 0..STEPS {
            solver.step();
            for i in 0..N - 1 {
                let d = (solver.bodies[i].position - solver.bodies[i + 1].position).length();
                max_seg_dev = max_seg_dev.max((d - REST).abs());
            }
            let d = (solver.bodies[N - 1].position - ball_start).length();
            max_displacement = max_displacement.max(d);
        }

        // 1. No excessive stretching: every segment stays within tolerance of rest.
        assert!(
            max_seg_dev < SEG_TOL,
            "a segment stretched by more than the tolerance: max deviation = {} (tol = {})",
            max_seg_dev,
            SEG_TOL
        );

        // 2. The heavy end ball swings (its position varies over time).
        assert!(
            max_displacement > SWING_EPS,
            "heavy end ball did not swing: max displacement = {} (expected > {})",
            max_displacement,
            SWING_EPS
        );

        // 3. All positions and velocities remain finite (no NaN/Inf).
        for body in &solver.bodies {
            assert!(body.position.is_finite(), "body position not finite: {:?}", body.position);
            assert!(body.velocity.is_finite(), "body velocity not finite: {:?}", body.velocity);
            assert!(body.orientation.is_finite(), "body orientation not finite: {:?}", body.orientation);
        }
    }
}
