//! `Spring` force — a finite-stiffness distance constraint.
//!
//! Ported from the C++ `Spring` struct in `spring.cpp`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles):
//!
//! ```cpp
//! struct Spring : Force
//! {
//!     float3 rA, rB;
//!     float rest;
//!     float stiffness;
//!
//!     Spring(Solver *solver, Rigid *bodyA, Rigid *bodyB, float3 rA, float3 rB, float stiffness, float rest = -1);
//!
//!     bool initialize() override { return true; }
//!     void updatePrimal(Rigid *body, float alpha, float3x3 &lhsLin, float3x3 &lhsAng,
//!         float3x3 &lhsCross, float3 &rhsLin, float3 &rhsAng) override;
//!     void updateDual(float alpha) override;
//! };
//! ```
//!
//! The spring constrains the distance between two attachment points (local
//! offsets `r_a` on body A and `r_b` on body B) to `rest`. Unlike the
//! augmented-Lagrangian joints/contacts, it has *finite* stiffness: the force
//! is `F = stiffness * (dLen - rest)` and the Hessian blocks are rank-1 outer
//! products scaled by the stiffness — there is no penalty ramping and no dual
//! update. The solver's primal loop consumes the stamped force with the sign
//! `H dx = -rhs` (see `Solver::step`), so the force drives the bodies back
//! toward the rest length.
//!
//! Type mapping: C++ `float3` -> [`Vec3`], `float` -> `f32`.

use crate::body::RigidBody;
use crate::force::{Force, SolverParams};
use crate::maths::{self, Mat3, Vec3};

/// A finite-stiffness distance constraint between two rigid bodies —
/// C++ `Spring`.
pub struct Spring {
    /// Index of the first body — C++ `bodyA`.
    body_a: usize,
    /// Index of the second body — C++ `bodyB`.
    body_b: usize,
    /// Local attachment offset on body A — C++ `rA`.
    r_a: Vec3,
    /// Local attachment offset on body B — C++ `rB`.
    r_b: Vec3,
    /// Rest length of the spring.
    rest: f32,
    /// Stiffness.
    stiffness: f32,
}

impl Spring {
    /// Create a spring between bodies `body_a` and `body_b` with local
    /// attachment offsets `r_a` / `r_b`.
    ///
    /// If `rest` is negative, the rest length is computed from the bodies'
    /// current transformed attachment positions (mirrors the C++ `rest = -1`
    /// sentinel).
    pub fn new(
        bodies: &[RigidBody],
        body_a: usize,
        body_b: usize,
        r_a: Vec3,
        r_b: Vec3,
        stiffness: f32,
        rest: f32,
    ) -> Self {
        let mut rest = rest;
        if rest < 0.0 {
            let p_a = maths::transform(
                bodies[body_a].position,
                bodies[body_a].orientation,
                r_a,
            );
            let p_b = maths::transform(
                bodies[body_b].position,
                bodies[body_b].orientation,
                r_b,
            );
            rest = (p_a - p_b).length();
        }
        Self {
            body_a,
            body_b,
            r_a,
            r_b,
            rest,
            stiffness,
        }
    }
}

impl Force for Spring {
    fn initialize(&mut self, _params: &SolverParams, _bodies: &[RigidBody]) -> bool {
        // A spring is always active (C++: `bool initialize() override { return true; }`).
        true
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
        _params: &SolverParams,
        lhs_lin: &mut Mat3,
        lhs_ang: &mut Mat3,
        lhs_cross: &mut Mat3,
        rhs_lin: &mut Vec3,
        rhs_ang: &mut Vec3,
    ) {
        // Only act on the bodies this spring connects (per the trait contract;
        // the C++ code implicitly falls through to bodyB for any other body).
        if body_idx != self.body_a && body_idx != self.body_b {
            return;
        }

        let body_a = &bodies[self.body_a];
        let body_b = &bodies[self.body_b];

        let p_a = maths::transform(body_a.position, body_a.orientation, self.r_a);
        let p_b = maths::transform(body_b.position, body_b.orientation, self.r_b);
        let d = p_a - p_b;
        let d_len = d.length();
        if d_len <= 1.0e-6 {
            return;
        }

        let n = d / d_len;
        let c = d_len - self.rest;
        let f = self.stiffness * c;

        let r_world;
        let j_lin;
        let j_ang;
        if body_idx == self.body_a {
            r_world = maths::rotate(body_a.orientation, self.r_a);
            j_lin = n;
            j_ang = r_world.cross(n);
        } else {
            r_world = maths::rotate(body_b.orientation, self.r_b);
            j_lin = -n;
            j_ang = -r_world.cross(n);
        }

        let f_ = j_lin * f;
        let tau = j_ang * f;
        let k_ll = maths::outer(j_lin, j_lin) * self.stiffness;
        let k_la = maths::outer(j_ang, j_lin) * self.stiffness;
        let k_aa = maths::outer(j_ang, j_ang) * self.stiffness;

        *lhs_lin += k_ll;
        *lhs_ang += k_aa;
        *lhs_cross += k_la;
        *rhs_lin += f_;
        *rhs_ang += tau;
    }

    fn update_dual(&mut self, _params: &SolverParams, _bodies: &[RigidBody]) {
        // A spring is a pure finite-stiffness force: no augmented-Lagrangian
        // duals to update (C++: `void updateDual(float alpha) override { (void)alpha; }`).
    }

    fn constraint_error(&self, bodies: &[RigidBody]) -> f32 {
        // Absolute distance from rest length — the spring constraint violation.
        let p_a = maths::transform(
            bodies[self.body_a].position,
            bodies[self.body_a].orientation,
            self.r_a,
        );
        let p_b = maths::transform(
            bodies[self.body_b].position,
            bodies[self.body_b].orientation,
            self.r_b,
        );
        ((p_a - p_b).length() - self.rest).abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::maths::{Quat, Vec3};

    fn body(position: Vec3, orientation: Quat) -> RigidBody {
        let mut b = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, position, Vec3::ZERO);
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
    fn t13_spring_new_rest_default_from_distance() {
        // rest = -1 sentinel: rest length is the distance between the
        // transformed attachment points.
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY), body(Vec3::new(3.0, 4.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, -1.0);
        assert!((spring.rest - 5.0).abs() < 1e-6, "rest = {}", spring.rest);

        // With local offsets the distance is taken between the offset points.
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY), body(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, 100.0, -1.0);
        assert!((spring.rest - 4.0).abs() < 1e-6, "rest = {}", spring.rest);

        // With a rotated body the offset is rotated into world space first.
        // +90 deg about Z maps (1, 1, 0) to (-1, 1, 0); distance to (0, 2, 0)
        // is |(-1, -1, 0)| = sqrt(2).
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), q), body(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::new(1.0, 1.0, 0.0), Vec3::ZERO, 100.0, -1.0);
        assert!((spring.rest - 2.0f32.sqrt()).abs() < 1e-6, "rest = {}", spring.rest);
    }

    #[test]
    fn t13_spring_new_explicit_rest_preserved() {
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY), body(Vec3::new(3.0, 4.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 2.5);
        assert!((spring.rest - 2.5).abs() < 1e-9, "rest = {}", spring.rest);
        assert!((spring.stiffness - 100.0).abs() < 1e-9, "stiffness = {}", spring.stiffness);
    }

    #[test]
    fn t13_spring_initialize_returns_true() {
        // A spring is always active; the solver never removes it.
        let bodies = vec![body(Vec3::ZERO, Quat::IDENTITY), body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY)];
        let mut spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);
        assert!(spring.initialize(&params(), &bodies));
        assert!(spring.initialize(&params(), &bodies));
    }

    #[test]
    fn t13_spring_update_primal_stamps_hessian_and_force() {
        // Bodies at (0,0,0) and (2,0,0), rest 1, stiffness 100: the spring is
        // stretched by 1, so f = 100. For body A: n = (-1,0,0), jLin = n,
        // jAng = 0 (central anchor), F = (-100,0,0), Kll = diag(100,0,0).
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY), body(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        spring.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(100.0, 0.0, 0.0)), 1e-6), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!((rhs_lin - Vec3::new(-100.0, 0.0, 0.0)).length() < 1e-6, "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t13_spring_update_primal_opposite_signs_for_bodies() {
        // Newton's third law: body B gets the negative of body A's force while
        // the Hessian blocks are identical.
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY), body(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        spring.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);
        let (lhs_lin_a, rhs_lin_a) = (lhs_lin, rhs_lin);

        let mut lhs_lin = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        spring.update_primal(&bodies, 1, &params(), &mut lhs_lin, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);

        assert!(lhs_lin.abs_diff_eq(lhs_lin_a, 1e-9), "Kll must be equal for both bodies");
        assert!(rhs_lin_a.abs_diff_eq(-rhs_lin, 1e-6), "rhs_a = {:?}, rhs_b = {:?}", rhs_lin_a, rhs_lin);
    }

    #[test]
    fn t13_spring_update_primal_rotated_body_uses_world_offset() {
        // Body A rotated +90 deg about Z with offset (1,1,0) -> world offset
        // (-1,1,0). Body B at (0,2,0) with a central anchor. d = (-1,-1,0),
        // dLen = sqrt(2), n = (-1,-1,0)/sqrt(2), C = sqrt(2) - 1, f = 100*C.
        // For A: rWorld = (-1,1,0), jLin = n, jAng = cross(rWorld, n) = (0,0,sqrt(2)).
        let q = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);
        let bodies = vec![body(Vec3::new(0.0, 0.0, 0.0), q), body(Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::new(1.0, 1.0, 0.0), Vec3::ZERO, 100.0, 1.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        spring.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        // Hand-derived components: Kll = outer(n,n)*100 = [[50,50,0],[50,50,0],[0,0,0]]
        assert!((lhs_lin.col(0)[0] - 50.0).abs() < 1e-5, "lhs_lin(0,0) = {}", lhs_lin.col(0)[0]);
        assert!((lhs_lin.col(1)[0] - 50.0).abs() < 1e-5, "lhs_lin(0,1) = {}", lhs_lin.col(1)[0]);
        assert!((lhs_lin.col(1)[1] - 50.0).abs() < 1e-5, "lhs_lin(1,1) = {}", lhs_lin.col(1)[1]);
        assert!((lhs_lin.col(2)[2] - 0.0).abs() < 1e-9, "lhs_lin(2,2) = {}", lhs_lin.col(2)[2]);
        // Kaa = outer(jAng,jAng)*100 with |jAng| = sqrt(2) -> (2,2) = 200
        // (tolerance accounts for f32 rounding of sqrt(2)^2)
        assert!((lhs_ang.col(2)[2] - 200.0).abs() < 1e-3, "lhs_ang(2,2) = {}", lhs_ang.col(2)[2]);
        // Kla = outer(jAng,jLin)*100 -> (2,0) = (2,1) = -100
        assert!((lhs_cross.col(0)[2] - -100.0).abs() < 1e-5, "lhs_cross(2,0) = {}", lhs_cross.col(0)[2]);
        assert!((lhs_cross.col(1)[2] - -100.0).abs() < 1e-5, "lhs_cross(2,1) = {}", lhs_cross.col(1)[2]);
        // F = n * f -> (-100*(1 - 1/sqrt(2)), -100*(1 - 1/sqrt(2)), 0).
        // Tolerance 1e-4: the code computes n * f while this expected value is
        // f / sqrt(2), so the two differ by a few f32 ULPs.
        let f = 100.0 * (2.0f32.sqrt() - 1.0);
        let expected_rhs_lin = Vec3::new(-f / 2.0f32.sqrt(), -f / 2.0f32.sqrt(), 0.0);
        assert!((rhs_lin - expected_rhs_lin).length() < 1e-4, "rhs_lin = {:?}", rhs_lin);
        // Tau = jAng * f -> (0, 0, 100*(2 - sqrt(2)))
        assert!((rhs_ang - Vec3::new(0.0, 0.0, 100.0 * (2.0 - 2.0f32.sqrt()))).length() < 1e-4, "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t13_spring_update_primal_skips_unrelated_bodies() {
        // A force must not modify the LHS/RHS for bodies it does not act on.
        let bodies = (0..3)
            .map(|i| body(Vec3::new(i as f32, 0.0, 0.0), Quat::IDENTITY))
            .collect::<Vec<_>>();
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut lhs_ang = Mat3::ZERO;
        let mut lhs_cross = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        let mut rhs_ang = Vec3::ZERO;
        spring.update_primal(&bodies, 2, &params(), &mut lhs_lin, &mut lhs_ang, &mut lhs_cross, &mut rhs_lin, &mut rhs_ang);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin = {:?}", lhs_lin);
        assert!(lhs_ang.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_ang = {:?}", lhs_ang);
        assert!(lhs_cross.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_cross = {:?}", lhs_cross);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
        assert!(rhs_ang.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_ang = {:?}", rhs_ang);
    }

    #[test]
    fn t13_spring_update_primal_degenerate_distance_noop() {
        // dLen <= 1e-6: the spring is inactive (avoids division by zero).
        let bodies = vec![body(Vec3::new(1.0, 1.0, 1.0), Quat::IDENTITY), body(Vec3::new(1.0, 1.0, 1.0), Quat::IDENTITY)];
        let spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);

        let mut lhs_lin = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        spring.update_primal(&bodies, 0, &params(), &mut lhs_lin, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);
        spring.update_primal(&bodies, 1, &params(), &mut lhs_lin, &mut Mat3::ZERO, &mut Mat3::ZERO, &mut rhs_lin, &mut Vec3::ZERO);

        assert!(lhs_lin.abs_diff_eq(Mat3::ZERO, 1e-9), "lhs_lin = {:?}", lhs_lin);
        assert!(rhs_lin.abs_diff_eq(Vec3::ZERO, 1e-9), "rhs_lin = {:?}", rhs_lin);
    }

    #[test]
    fn t13_spring_update_dual_is_noop() {
        // No augmented-Lagrangian duals: updating the duals leaves the force
        // state untouched.
        let bodies = vec![body(Vec3::ZERO, Quat::IDENTITY), body(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY)];
        let mut spring = Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0);
        let rest = spring.rest;
        let stiffness = spring.stiffness;
        spring.update_dual(&params(), &bodies);
        assert!((spring.rest - rest).abs() < 1e-9, "rest changed");
        assert!((spring.stiffness - stiffness).abs() < 1e-9, "stiffness changed");
    }

    #[test]
    fn t13_spring_is_object_safe() {
        // The force must work behind Box<dyn Force> (the solver stores forces
        // polymorphically).
        let bodies = vec![body(Vec3::ZERO, Quat::IDENTITY), body(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)];
        let mut force: Box<dyn Force> = Box::new(Spring::new(&bodies, 0, 1, Vec3::ZERO, Vec3::ZERO, 100.0, 1.0));

        assert!(force.initialize(&params(), &bodies));

        let mut lhs_lin = Mat3::ZERO;
        let mut rhs_lin = Vec3::ZERO;
        force.update_primal(
            &bodies,
            0,
            &params(),
            &mut lhs_lin,
            &mut Mat3::ZERO,
            &mut Mat3::ZERO,
            &mut rhs_lin,
            &mut Vec3::ZERO,
        );
        assert!(lhs_lin.abs_diff_eq(Mat3::from_diagonal(Vec3::new(100.0, 0.0, 0.0)), 1e-6));
        assert!((rhs_lin - Vec3::new(-100.0, 0.0, 0.0)).length() < 1e-6, "rhs_lin = {:?}", rhs_lin);
        force.update_dual(&params(), &bodies);
    }

}
