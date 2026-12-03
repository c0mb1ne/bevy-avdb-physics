//! glam-based linear-algebra helpers ported from `maths.h`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles).
//!
//! Type mapping: C++ `float3` -> [`Vec3`], `quat` -> [`Quat`], `float3x3` -> [`Mat3`].
//!
//! Convention note: the C++ reference stores `float3x3` **row-major** while glam
//! stores `Mat3` **column-major**; the constructors below assemble columns so
//! that `M * v` matches the reference result exactly.

pub use glam::{Mat3, Quat, Vec3};

/// Rotate vector `v` by quaternion `q` — maths.h `rotate(quat, float3)`.
///
/// Uses the two-cross-product identity `v + 2*w*(u x v) + u x (u x v)*2`
/// with `u = q.xyz`; does not require `q` to be normalized (same as reference).
#[inline]
pub fn rotate(q: Quat, v: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    let t = u.cross(v) * 2.0;
    v + t * q.w + u.cross(t)
}

/// Full rigid transform `rotate(q_ang, v) + q_lin` — maths.h `transform`.
#[inline]
pub fn transform(q_lin: Vec3, q_ang: Quat, v: Vec3) -> Vec3 {
    rotate(q_ang, v) + q_lin
}

/// Skew-symmetric cross-product matrix `[r]x` with `skew(r) * v == r.cross(v)`
/// — maths.h `skew(float3)`.
#[inline]
pub fn skew(r: Vec3) -> Mat3 {
    // Reference row-major:
    //   [  0   -rz   ry ]
    //   [  rz   0   -rx ]
    //   [ -ry   rx    0 ]
    Mat3::from_cols(
        Vec3::new(0.0, r.z, -r.y),
        Vec3::new(-r.z, 0.0, r.x),
        Vec3::new(r.y, -r.x, 0.0),
    )
}

/// Outer product `a (x) b` with `(outer(a, b))[i][j] == a[i] * b[j]`
/// — maths.h `outer(float3, float3)`.
#[inline]
pub fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Keep only the diagonal, set to the **column lengths** of `m`
/// — maths.h `diagonalize(float3x3)`: `diag(|col0|, |col1|, |col2|)`.
///
/// (Used for the SPD `G ~ diag(|columns of G|)` geometric-stiffness
/// approximation in the AVBD quasi-Newton solve.)
#[inline]
pub fn diagonalize(m: Mat3) -> Mat3 {
    Mat3::from_diagonal(Vec3::new(
        m.x_axis.length(),
        m.y_axis.length(),
        m.z_axis.length(),
    ))
}

/// Rotation matrix from quaternion `q` — maths.h `rotation(quat)`.
///
/// Same closed form as the reference; no normalization is applied
/// (pass a unit quaternion).
#[inline]
pub fn rotation(q: Quat) -> Mat3 {
    let (x, y, z, w) = (q.x, q.y, q.z, q.w);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    // Column-major assembly of the row-major reference matrix:
    //   [ 1-2(yy+zz)   2(xy-wz)    2(xz+wy)  ]
    //   [ 2(xy+wz)     1-2(xx+zz)  2(yz-wx)  ]
    //   [ 2(xz-wy)     2(yz+wx)    1-2(xx+yy)]
    Mat3::from_cols(
        Vec3::new(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        Vec3::new(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        Vec3::new(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    )
}

/// Diagonal matrix `diag(m00, m11, m22)` — maths.h `diagonal(float, float, float)`.
#[inline]
pub fn diagonal(m00: f32, m11: f32, m22: f32) -> Mat3 {
    Mat3::from_diagonal(Vec3::new(m00, m11, m22))
}

/// Matrix transpose — maths.h `transpose(float3x3)`.
#[inline]
pub fn transpose(m: Mat3) -> Mat3 {
    m.transpose()
}

/// Orthonormal basis with `normal` as the **first row** (reference layout)
/// — maths.h `orthonormal(float3)`.
#[inline]
pub fn orthonormal(normal: Vec3) -> Mat3 {
    let mut t1 = if normal.x.abs() > normal.z.abs() {
        Vec3::new(-normal.y, normal.x, 0.0)
    } else {
        Vec3::new(0.0, -normal.z, normal.y)
    };
    t1 = t1.normalize();
    let t2 = normal.cross(t1);
    // Reference builds rows {normal, t1, t2}; transpose into column-major.
    transpose(Mat3::from_cols(normal, t1, t2))
}

/// Solve the coupled 6x6 linear + angular system `A x = b` with a
/// factorized **LDL^T** decomposition — maths.h `solve`.
///
/// The symmetric 6x6 Hessian `A` (linear + angular DOF, with a cross block)
/// is stored in three blocks using the reference's **lower-triangle**
/// convention:
///
/// - `a_lin`   : 3x3 linear-linear block; only the lower triangle is read
///   (`a_lin[i][j] == A[lin_i, lin_j]` for `j <= i`).
/// - `a_ang`   : 3x3 angular-angular block; only the lower triangle is read
///   (`a_ang[i][j] == A[ang_i, ang_j]` for `j <= i`).
/// - `a_cross` : 3x3 angular x linear block
///   (`a_cross[i][j] == A[ang_i, lin_j]`).
///
/// The right-hand side is split into `b_lin` (linear DOF) and `b_ang` (angular
/// DOF). Returns `(x_lin, x_ang)`, the solution.
///
/// `A` must be symmetric positive definite (all leading principal minors
/// positive) so the LDL^T factorization is well-defined without pivoting.
#[inline]
pub fn solve(
    a_lin: Mat3,
    a_ang: Mat3,
    a_cross: Mat3,
    b_lin: Vec3,
    b_ang: Vec3,
) -> (Vec3, Vec3) {
    // Extract elements from lower triangle storage
    let a11 = a_lin.row(0)[0];
    let a21 = a_lin.row(1)[0];
    let a22 = a_lin.row(1)[1];
    let a31 = a_lin.row(2)[0];
    let a32 = a_lin.row(2)[1];
    let a33 = a_lin.row(2)[2];
    let a41 = a_cross.row(0)[0];
    let a42 = a_cross.row(0)[1];
    let a43 = a_cross.row(0)[2];
    let a44 = a_ang.row(0)[0];
    let a51 = a_cross.row(1)[0];
    let a52 = a_cross.row(1)[1];
    let a53 = a_cross.row(1)[2];
    let a54 = a_ang.row(1)[0];
    let a55 = a_ang.row(1)[1];
    let a61 = a_cross.row(2)[0];
    let a62 = a_cross.row(2)[1];
    let a63 = a_cross.row(2)[2];
    let a64 = a_ang.row(2)[0];
    let a65 = a_ang.row(2)[1];
    let a66 = a_ang.row(2)[2];

    // Step 1: LDL^T decomposition
    let l21 = a21 / a11;
    let l31 = a31 / a11;
    let l41 = a41 / a11;
    let l51 = a51 / a11;
    let l61 = a61 / a11;

    let d1 = a11;

    let d2 = a22 - l21 * l21 * d1;

    let l32 = (a32 - l21 * l31 * d1) / d2;
    let l42 = (a42 - l21 * l41 * d1) / d2;
    let l52 = (a52 - l21 * l51 * d1) / d2;
    let l62 = (a62 - l21 * l61 * d1) / d2;

    let d3 = a33 - (l31 * l31 * d1 + l32 * l32 * d2);

    let l43 = (a43 - l31 * l41 * d1 - l32 * l42 * d2) / d3;
    let l53 = (a53 - l31 * l51 * d1 - l32 * l52 * d2) / d3;
    let l63 = (a63 - l31 * l61 * d1 - l32 * l62 * d2) / d3;

    let d4 = a44 - (l41 * l41 * d1 + l42 * l42 * d2 + l43 * l43 * d3);

    let l54 = (a54 - l41 * l51 * d1 - l42 * l52 * d2 - l43 * l53 * d3) / d4;
    let l64 = (a64 - l41 * l61 * d1 - l42 * l62 * d2 - l43 * l63 * d3) / d4;

    let d5 = a55 - (l51 * l51 * d1 + l52 * l52 * d2 + l53 * l53 * d3 + l54 * l54 * d4);

    let l65 = (a65 - l51 * l61 * d1 - l52 * l62 * d2 - l53 * l63 * d3 - l54 * l64 * d4) / d5;

    let d6 = a66 - (l61 * l61 * d1 + l62 * l62 * d2 + l63 * l63 * d3 + l64 * l64 * d4 + l65 * l65 * d5);

    // Step 2: Forward substitution: Solve L y = b
    let y1 = b_lin[0];
    let y2 = b_lin[1] - l21 * y1;
    let y3 = b_lin[2] - l31 * y1 - l32 * y2;
    let y4 = b_ang[0] - l41 * y1 - l42 * y2 - l43 * y3;
    let y5 = b_ang[1] - l51 * y1 - l52 * y2 - l53 * y3 - l54 * y4;
    let y6 = b_ang[2] - l61 * y1 - l62 * y2 - l63 * y3 - l64 * y4 - l65 * y5;

    // Step 3: Diagonal solve: Solve D z = y
    let z1 = y1 / d1;
    let z2 = y2 / d2;
    let z3 = y3 / d3;
    let z4 = y4 / d4;
    let z5 = y5 / d5;
    let z6 = y6 / d6;

    // Step 4: Backward substitution: Solve L^T x = z
    let x_ang_2 = z6;
    let x_ang_1 = z5 - l65 * x_ang_2;
    let x_ang_0 = z4 - l54 * x_ang_1 - l64 * x_ang_2;
    let x_lin_2 = z3 - l43 * x_ang_0 - l53 * x_ang_1 - l63 * x_ang_2;
    let x_lin_1 = z2 - l32 * x_lin_2 - l42 * x_ang_0 - l52 * x_ang_1 - l62 * x_ang_2;
    let x_lin_0 = z1 - l21 * x_lin_1 - l31 * x_lin_2 - l41 * x_ang_0 - l51 * x_ang_1 - l61 * x_ang_2;

    (Vec3::new(x_lin_0, x_lin_1, x_lin_2), Vec3::new(x_ang_0, x_ang_1, x_ang_2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn approx_vec(a: Vec3, b: Vec3) {
        assert!((a - b).length() < 1e-5, "{a:?} != {b:?}");
    }

    fn approx_mat(a: Mat3, b: Mat3) {
        assert!((a - b).abs_diff_eq(Mat3::ZERO, 1e-5), "{a:?} != {b:?}");
    }

    #[test]
    fn skew_matches_cross() {
        let r = Vec3::new(1.0, -2.0, 3.0);
        let v = Vec3::new(-0.5, 4.0, 0.25);
        approx_vec(skew(r) * v, r.cross(v));
        approx_vec(skew(r).transpose() * v, v.cross(r));
        // skew-symmetric: S^T == -S
        approx_mat(skew(r).transpose(), -skew(r));
    }

    #[test]
    fn outer_layout() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        let m = outer(a, b);
        for i in 0..3 {
            for j in 0..3 {
                assert!((m.col(j)[i] - a[i] * b[j]).abs() < 1e-6);
            }
        }
        // (a x) (b x)^T identity used by the solver: outer(a, b) applied to v
        approx_vec(m * b, a * b.dot(b));
    }

    #[test]
    fn rotate_matches_glam_for_unit_quat() {
        let q = Quat::from_axis_angle(Vec3::new(0.3, -0.7, 0.9).normalize(), 1.234);
        let v = Vec3::new(1.0, -2.0, 0.5);
        approx_vec(rotate(q, v), q.mul_vec3(v));
        approx_vec(rotate(q, v), q * v);
        // rotate by identity / conjugate inverts
        approx_vec(rotate(Quat::IDENTITY, v), v);
        approx_vec(rotate(q.conjugate(), rotate(q, v)), v);
    }

    #[test]
    fn rotate_known_axis() {
        let q = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2);
        approx_vec(rotate(q, Vec3::X), -Vec3::Z);
        approx_vec(rotate(q, Vec3::Z), Vec3::X);
    }

    #[test]
    fn rotation_matrix_matches_glam() {
        let q = Quat::from_axis_angle(Vec3::new(-0.2, 0.5, 0.83).normalize(), -0.987);
        let v = Vec3::new(0.4, 1.1, -2.3);
        approx_mat(rotation(q), Mat3::from_quat(q));
        approx_vec(rotation(q) * v, rotate(q, v));
        approx_mat(rotation(q).transpose() * rotation(q), Mat3::IDENTITY);
    }

    #[test]
    fn diagonalize_uses_column_lengths() {
        let m = Mat3::from_cols(
            Vec3::new(3.0, 4.0, 0.0),   // |col0| = 5
            Vec3::new(0.0, 0.0, -2.0),  // |col1| = 2
            Vec3::new(1.0, 1.0, 1.0),   // |col2| = sqrt(3)
        );
        let d = diagonalize(m);
        approx_mat(d, diagonal(5.0, 2.0, 3.0f32.sqrt()));
        // off-diagonal entries are dropped; diagonal matrix is unchanged
        approx_mat(diagonalize(d), d);
    }

    #[test]
    fn diagonal_and_transpose() {
        let m = Mat3::from_cols(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0), Vec3::new(7.0, 8.0, 9.0));
        approx_mat(diagonal(1.0, 5.0, 9.0), Mat3::from_diagonal(Vec3::new(1.0, 5.0, 9.0)));
        approx_mat(transpose(m).transpose(), m);
        // transpose swaps row/column access
        assert!((transpose(m).col(0) - Vec3::new(m.col(0).x, m.col(1).x, m.col(2).x)).length() < 1e-6);
    }

    #[test]
    fn orthonormal_builds_basis() {
        let n = Vec3::new(0.0, 0.0, 1.0);
        let b = orthonormal(n);
        // rows of returned matrix are (normal, t1, t2); check via transpose columns
        let t = b.transpose();
        approx_vec(t.x_axis, n);
        assert!(t.y_axis.dot(n).abs() < 1e-6);
        assert!(t.z_axis.dot(n).abs() < 1e-6);
        assert!(t.y_axis.dot(t.z_axis).abs() < 1e-6);
        assert!((t.y_axis.length() - 1.0).abs() < 1e-6);
        assert!((t.z_axis.length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transform_applies_rotation_then_translation() {
        let q = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2);
        let p = Vec3::new(10.0, 0.0, 0.0);
        approx_vec(transform(p, q, Vec3::X), p + Vec3::Y);
    }

    // ---- t06 suite: faithful port checks against maths.h (C++ reference) ----

    #[test]
    fn t06_rotate_matches_reference_formula() {
        // C++ `rotate`: v + 2*w*(u x v) + u x (2 u x v), u = q.xyz (no normalization).
        // Concrete check: +90 deg about Y maps X -> -Z, Z -> X, Y -> Y.
        let q = Quat::from_axis_angle(Vec3::Y, FRAC_PI_2);
        approx_vec(rotate(q, Vec3::X), -Vec3::Z);
        approx_vec(rotate(q, Vec3::Z), Vec3::X);
        approx_vec(rotate(q, Vec3::Y), Vec3::Y);
        // cross-check the general form against glam for a unit quat
        let q2 = Quat::from_axis_angle(Vec3::new(0.3, -0.7, 0.9).normalize(), 1.234);
        let v = Vec3::new(1.0, -2.0, 0.5);
        approx_vec(rotate(q2, v), q2.mul_vec3(v));
    }

    #[test]
    fn t06_skew_cross_product_identity() {
        let r = Vec3::new(1.0, -2.0, 3.0);
        let v = Vec3::new(-0.5, 4.0, 0.25);
        // skew(r) * v == r x v (reference layout)
        approx_vec(skew(r) * v, r.cross(v));
        // skew(r)^T * v == v x r
        approx_vec(skew(r).transpose() * v, v.cross(r));
        // skew-symmetric: S^T == -S
        approx_mat(skew(r).transpose(), -skew(r));
    }

    #[test]
    fn t06_outer_product_layout() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        let m = outer(a, b);
        // (outer(a,b))[i][j] == a[i] * b[j]
        for i in 0..3 {
            for j in 0..3 {
                assert!((m.col(j)[i] - a[i] * b[j]).abs() < 1e-6);
            }
        }
        // outer(a,b) * b == a * (b.b)
        approx_vec(m * b, a * b.dot(b));
    }

    #[test]
    fn t06_diagonalize_column_lengths() {
        let m = Mat3::from_cols(
            Vec3::new(3.0, 4.0, 0.0),   // |col0| = 5
            Vec3::new(0.0, 0.0, -2.0),  // |col1| = 2
            Vec3::new(1.0, 1.0, 1.0),   // |col2| = sqrt(3)
        );
        let d = diagonalize(m);
        approx_mat(d, diagonal(5.0, 2.0, 3.0f32.sqrt()));
        // idempotent on an already-diagonal matrix
        approx_mat(diagonalize(d), d);
    }

    #[test]
    fn t06_transform_rotate_then_translate() {
        let q = Quat::from_axis_angle(Vec3::Z, FRAC_PI_2);
        let p = Vec3::new(10.0, 0.0, 0.0);
        // transform(p, q, v) == rotate(q, v) + p
        approx_vec(transform(p, q, Vec3::X), p + Vec3::Y);
    }

    // ---- t07 suite: coupled 6x6 LDL^T solve (maths.h::solve) ----

    /// Tiny deterministic LCG so test matrices are reproducible (no RNG dep).
    struct Lcg(u32);
    impl Lcg {
        #[inline]
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((self.0 >> 8) as f32 / 16_777_215.0) * 2.0 - 1.0
        }
    }

    /// Build a symmetric positive-definite 6x6 matrix `A = M^T M + I`.
    /// `A = M^T M + I` is SPD, so the LDL^T factorization is stable (no pivot).
    fn spd6(m: [[f32; 6]; 6]) -> [[f32; 6]; 6] {
        let mut a = [[0.0f32; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut s = 0.0f32;
                for k in 0..6 {
                    s += m[i][k] * m[j][k];
                }
                a[i][j] = s;
            }
            a[i][i] += 1.0;
        }
        a
    }

    /// Split the dense 6x6 `A` (rows/cols 0..3 linear, 3..6 angular) into the
    /// three lower-triangle blocks that `solve` consumes.
    fn blocks_of(a: [[f32; 6]; 6]) -> (Mat3, Mat3, Mat3) {
        let a_lin = Mat3::from_cols(
            Vec3::new(a[0][0], a[1][0], a[2][0]),
            Vec3::new(0.0, a[1][1], a[2][1]),
            Vec3::new(0.0, 0.0, a[2][2]),
        );
        let a_ang = Mat3::from_cols(
            Vec3::new(a[3][3], a[4][3], a[5][3]),
            Vec3::new(0.0, a[4][4], a[5][4]),
            Vec3::new(0.0, 0.0, a[5][5]),
        );
        let a_cross = Mat3::from_cols(
            Vec3::new(a[3][0], a[4][0], a[5][0]),
            Vec3::new(a[3][1], a[4][1], a[5][1]),
            Vec3::new(a[3][2], a[4][2], a[5][2]),
        );
        (a_lin, a_ang, a_cross)
    }

    /// Naive Gaussian elimination with partial pivoting for a 6x6 system.
    fn naive_solve(mut a: [[f32; 6]; 6], mut b: [f32; 6]) -> [f32; 6] {
        for col in 0..6 {
            let mut pivot = col;
            for r in (col + 1)..6 {
                if a[r][col].abs() > a[pivot][col].abs() {
                    pivot = r;
                }
            }
            a.swap(col, pivot);
            b.swap(col, pivot);
            let piv = a[col][col];
            for r in (col + 1)..6 {
                let factor = a[r][col] / piv;
                for c in col..6 {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
        let mut x = [0.0f32; 6];
        for r in (0..6).rev() {
            let mut sum = b[r];
            for c in (r + 1)..6 {
                sum -= a[r][c] * x[c];
            }
            x[r] = sum / a[r][r];
        }
        x
    }

    #[test]
    fn t07_ldl_solve_matches_naive_solve() {
        // Random SPD 6x6 systems: the LDL^T port must match a naive
        // Gaussian-elimination solve of the same system (cross block included).
        let mut rng = Lcg(0x241C_6953);
        for it in 0..64 {
            let mut m = [[0.0f32; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    m[r][c] = rng.next_f32();
                }
            }
            let a = spd6(m);
            let b = [rng.next_f32(); 6];
            let (a_lin, a_ang, a_cross) = blocks_of(a);
            let b_lin = Vec3::new(b[0], b[1], b[2]);
            let b_ang = Vec3::new(b[3], b[4], b[5]);

            let (x_lin, x_ang) = solve(a_lin, a_ang, a_cross, b_lin, b_ang);
            let x = [x_lin[0], x_lin[1], x_lin[2], x_ang[0], x_ang[1], x_ang[2]];
            let x_ref = naive_solve(a, b);

            for i in 0..6 {
                let xi = x[i];
                let xri = x_ref[i];
                assert!(
                    (xi - xri).abs() < 1e-3,
                    "iteration {it}: index {i}: x={xi} ref={xri}",
                );
            }
        }
    }

    #[test]
    fn t07_ldl_solve_identity() {
        // A = I => x = b (cross block zero).
        let (x_lin, x_ang) = solve(
            Mat3::IDENTITY,
            Mat3::IDENTITY,
            Mat3::ZERO,
            Vec3::new(1.5, -2.0, 3.0),
            Vec3::new(0.5, -1.0, 2.0),
        );
        assert!((x_lin - Vec3::new(1.5, -2.0, 3.0)).length() < 1e-5);
        assert!((x_ang - Vec3::new(0.5, -1.0, 2.0)).length() < 1e-5);
    }

    #[test]
    fn t07_ldl_solve_cross_term_is_coupled() {
        // With a nonzero cross block the linear and angular DOF must be
        // coupled: the coupled solution must match the full naive solve,
        // while the decoupled (zero-cross) solution must differ.
        let mut rng = Lcg(0x9E37_79B9);
        let mut m = [[0.0f32; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                m[r][c] = rng.next_f32();
            }
        }
        let a = spd6(m);
        // Guarantee the cross block is actually present.
        let cross_mag = (0..3)
            .flat_map(|_i| 0..3)
            .map(|k| a[3 + k / 3][k % 3].abs())
            .sum::<f32>();
        assert!(cross_mag > 1.0, "test requires a nonzero cross block");

        let b = [rng.next_f32(); 6];
        let (a_lin, a_ang, a_cross) = blocks_of(a);
        let b_lin = Vec3::new(b[0], b[1], b[2]);
        let b_ang = Vec3::new(b[3], b[4], b[5]);

        let (x_lin, x_ang) = solve(a_lin, a_ang, a_cross, b_lin, b_ang);
        let x = [x_lin[0], x_lin[1], x_lin[2], x_ang[0], x_ang[1], x_ang[2]];

        // Coupled solution matches the full naive solve (cross included).
        let x_ref = naive_solve(a, b);
        for i in 0..6 {
            let xi = x[i];
            let xri = x_ref[i];
            assert!((xi - xri).abs() < 1e-3, "index {i}: {xi} vs {xri}");
        }

        // Decoupled (cross zeroed) solution differs => cross term is used.
        let (x_lin_dec, x_ang_dec) = solve(a_lin, a_ang, Mat3::ZERO, b_lin, b_ang);
        let x_dec = [x_lin_dec[0], x_lin_dec[1], x_lin_dec[2], x_ang_dec[0], x_ang_dec[1], x_ang_dec[2]];
        let diff: f32 = (0..6).map(|i| (x[i] - x_dec[i]).abs()).sum();
        assert!(diff > 1e-3, "cross term should couple the solution (diff={diff:?})");
    }

    #[test]
    fn t07_ldl_solve_residual_is_small() {
        // Independent check: A * x should be close to b (no reliance on a
        // second solver implementation).
        let mut rng = Lcg(0xDEADBEEF);
        for _ in 0..32 {
            let mut m = [[0.0f32; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    m[r][c] = rng.next_f32();
                }
            }
            let a = spd6(m);
            let b = [rng.next_f32(); 6];
            let (a_lin, a_ang, a_cross) = blocks_of(a);
            let b_lin = Vec3::new(b[0], b[1], b[2]);
            let b_ang = Vec3::new(b[3], b[4], b[5]);
            let (x_lin, x_ang) = solve(a_lin, a_ang, a_cross, b_lin, b_ang);
            let x = [x_lin[0], x_lin[1], x_lin[2], x_ang[0], x_ang[1], x_ang[2]];

            // residual r = A x - b
            let mut r = [0.0f32; 6];
            for i in 0..6 {
                let mut s = 0.0f32;
                for j in 0..6 {
                    s += a[i][j] * x[j];
                }
                r[i] = s - b[i];
            }
            for i in 0..6 {
                let ri = r[i];
                assert!(ri.abs() < 1e-2, "index {i}: residual {ri}");
            }
        }
    }

    // ---- t08 suite: LDL solve matches naive solve on random SPD 6x6 systems ----

    #[test]
    fn t08_ldl_solve_matches_naive_solve_random_spd() {
        // Random SPD 6x6 systems (different seed and iteration count than the
        // t07 suite): the LDL^T port must agree with a naive
        // Gaussian-elimination solve of the same system.
        let mut rng = Lcg(0xA515_2C5A);
        for it in 0..128 {
            let mut m = [[0.0f32; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    m[r][c] = rng.next_f32();
                }
            }
            let a = spd6(m);
            let b = [rng.next_f32(); 6];
            let (a_lin, a_ang, a_cross) = blocks_of(a);
            let b_lin = Vec3::new(b[0], b[1], b[2]);
            let b_ang = Vec3::new(b[3], b[4], b[5]);

            let (x_lin, x_ang) = solve(a_lin, a_ang, a_cross, b_lin, b_ang);
            let x = [x_lin[0], x_lin[1], x_lin[2], x_ang[0], x_ang[1], x_ang[2]];
            let x_ref = naive_solve(a, b);

            for i in 0..6 {
                let xi = x[i];
                let xri = x_ref[i];
                assert!(
                    (xi - xri).abs() < 1e-3,
                    "iteration {it}: index {i}: x={xi} ref={xri}",
                );
            }
        }
    }

    #[test]
    fn t08_ldl_solve_matches_naive_solve_conditioned_spd() {
        // SPD systems with varying diagonal scale A = M^T M + c*I (c in
        // [0.25, 4.0]) so the comparison also covers different condition
        // numbers, not just c = 1.
        let mut rng = Lcg(0xBEEF_0C1D);
        for it in 0..64 {
            let mut m = [[0.0f32; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    m[r][c] = rng.next_f32();
                }
            }
            let c = 0.25 + rng.next_f32() * 3.75;
            let mut a = spd6(m);
            for i in 0..6 {
                a[i][i] += c - 1.0;
            }
            let b = [rng.next_f32(); 6];
            let (a_lin, a_ang, a_cross) = blocks_of(a);
            let b_lin = Vec3::new(b[0], b[1], b[2]);
            let b_ang = Vec3::new(b[3], b[4], b[5]);

            let (x_lin, x_ang) = solve(a_lin, a_ang, a_cross, b_lin, b_ang);
            let x = [x_lin[0], x_lin[1], x_lin[2], x_ang[0], x_ang[1], x_ang[2]];
            let x_ref = naive_solve(a, b);

            for i in 0..6 {
                let xi = x[i];
                let xri = x_ref[i];
                assert!(
                    (xi - xri).abs() < 1e-3,
                    "iteration {it}: index {i}: x={xi} ref={xri}",
                );
            }
        }
    }

    // ---- t09 suite: quaternion math (rotate, conjugate, normalize) matches glam ----

    #[test]
    fn t09_rotate_matches_glam() {
        // The ported two-cross-product `rotate` must agree with glam's own
        // quaternion-vec3 multiplication (`mul_vec3` / `q * v`) for unit quats.
        let mut rng = Lcg(0x5EED_4F21);
        for it in 0..64 {
            let axis = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()).normalize();
            let q = Quat::from_axis_angle(axis, rng.next_f32() * 6.2831853);
            let v = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
            assert!(
                (rotate(q, v) - q.mul_vec3(v)).length() < 1e-5,
                "iteration {it}: rotate vs mul_vec3: {} vs {}",
                rotate(q, v),
                q.mul_vec3(v)
            );
            assert!((rotate(q, v) - q * v).length() < 1e-5, "iteration {it}: rotate vs q * v");
        }
        // identity quaternion is a no-op
        let v = Vec3::new(0.5, -1.0, 2.5);
        approx_vec(rotate(Quat::IDENTITY, v), v);
    }

    #[test]
    fn t09_conjugate_matches_glam() {
        // conjugate() flips the vector part and keeps w (glam semantics);
        // for unit quats it is the inverse: q * q.conjugate() == IDENTITY and
        // rotating by the conjugate inverts the rotation.
        let mut rng = Lcg(0x9F37_79B9);
        for it in 0..32 {
            let q = Quat::from_axis_angle(
                Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()).normalize(),
                rng.next_f32() * 3.14159265,
            );
            let c = q.conjugate();
            assert!((c.w - q.w).abs() < 1e-6, "iteration {it}: w");
            assert!((c.x + q.x).abs() < 1e-6, "iteration {it}: x");
            assert!((c.y + q.y).abs() < 1e-6, "iteration {it}: y");
            assert!((c.z + q.z).abs() < 1e-6, "iteration {it}: z");
            // inverse of a unit quaternion
            assert!((q * c - Quat::IDENTITY).length() < 1e-6, "iteration {it}: q * q.conjugate()");
            // rotating by the conjugate inverts the rotation
            let v = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
            approx_vec(rotate(c, rotate(q, v)), v);
        }
    }

    #[test]
    fn t09_normalize_matches_glam() {
        // normalize() returns a unit-length quaternion matching the manual
        // per-component normalization; rotating with the normalized quat
        // matches glam's multiplication on that same normalized quat, and is
        // independent of the original scale (rotation is homogeneous in q).
        let mut rng = Lcg(0x4F21_5EED);
        for it in 0..32 {
            let q = Quat::from_axis_angle(
                Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()).normalize(),
                rng.next_f32() * 6.2831853,
            ) * Quat::from_axis_angle(Vec3::Z, rng.next_f32());
            let scale = 0.1 + rng.next_f32() * 5.0;
            let q_scaled = Quat::from_xyzw(q.x * scale, q.y * scale, q.z * scale, q.w * scale);
            let n = q_scaled.normalize();
            assert!((n.length() - 1.0).abs() < 1e-5, "iteration {it}: length");
            // same result as the manual per-component normalization
            let l = q_scaled.length();
            let manual = Quat::from_xyzw(q_scaled.x / l, q_scaled.y / l, q_scaled.z / l, q_scaled.w / l);
            assert!((n - manual).length() < 1e-5, "iteration {it}: vs manual normalization");
            // normalizing a scaled unit quat gives the unit quat itself, or its
            // antipode -q (which encodes the same rotation) when scale is negative
            assert!(
                (n - q).length() < 1e-5 || (n + q).length() < 1e-5,
                "iteration {it}: scaled then normalized"
            );
            // rotating with the normalized quat matches glam
            let v = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
            approx_vec(rotate(n, v), n.mul_vec3(v));
            // rotation is independent of the original scale
            approx_vec(rotate(n, v), rotate(q, v));
        }
    }

    #[test]
    fn t09_conjugate_double_inverts() {
        // Conjugating twice returns the original quaternion (glam semantics:
        // only the vector part is sign-flipped, so it is an involution).
        let mut rng = Lcg(0xC0FF_E515);
        for it in 0..32 {
            let q = Quat::from_axis_angle(
                Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()).normalize(),
                rng.next_f32() * 6.2831853,
            );
            assert!(
                (q.conjugate().conjugate() - q).length() < 1e-6,
                "iteration {it}: double conjugate"
            );
        }
    }

    #[test]
    fn t09_rotate_unit_quat_preserves_length() {
        // Rotating by a unit quaternion is an orthogonal map: the length of
        // the vector is preserved. Both our ported `rotate` and glam's
        // `mul_vec3` must share this invariant for random unit quats.
        let mut rng = Lcg(0x7A93_C1D2);
        for it in 0..64 {
            let q = Quat::from_axis_angle(
                Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()).normalize(),
                rng.next_f32() * 6.2831853,
            );
            let v = Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32());
            assert!(
                (rotate(q, v).length() - v.length()).abs() < 1e-5,
                "iteration {it}: length"
            );
            assert!(
                (q.mul_vec3(v).length() - v.length()).abs() < 1e-5,
                "iteration {it}: glam length"
            );
        }
    }
}
