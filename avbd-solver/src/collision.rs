//! OBB-OBB SAT narrow phase, ported from `collide.cpp`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles).
//!
//! Detects contacts between two oriented boxes (OBBs) using the separating
//! axis theorem (SAT), producing up to 8 contact points for intersecting
//! OBBs. All configurations are handled through the best separating axis:
//!
//! * **face-face** — the best axis is a face axis of A (`AXIS_FACE_A`) or B
//!   (`AXIS_FACE_B`); the incident face is clipped against the reference
//!   face's four planes, yielding up to 4 contact points.
//! * **edge-edge** — the best axis is the cross product of an A axis and a B
//!   axis (`AXIS_EDGE`); the two incident edges' closest points yield 1
//!   contact.
//!
//! Every contact is assigned a stable **feature key** encoding which features
//! (face/edge axes) produced it, so contacts can be matched across frames for
//! persistence and merging (see the `Manifold` force).
//!
//! **Type mapping:** C++ `float3` -> [`Vec3`], `float3x3` -> [`Mat3`],
//! `float` -> `f32`.

use crate::body::RigidBody;
use crate::maths::{orthonormal, rotate, Mat3, Vec3};

/// Maximum number of contacts produced by the narrow phase — C++ `MAX_CONTACTS`.
pub const MAX_CONTACTS: usize = 8;

/// Internal constants from `collide.cpp`.
const MAX_POLY_VERTS: usize = 16;
const SAT_AXIS_EPSILON: f32 = 1.0e-6;
const PLANE_EPSILON: f32 = 1.0e-5;
const CONTACT_MERGE_DIST_SQ: f32 = 1.0e-6;

/// Axis-type tag for feature keys — C++ `AXIS_FACE_A` / `AXIS_FACE_B` / `AXIS_EDGE`.
const AXIS_FACE_A: i32 = 0;
const AXIS_FACE_B: i32 = 1;
const AXIS_EDGE: i32 = 2;

/// The kind of separating axis that produced the best axis — C++ `AxisType`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AxisType {
    FaceA,
    FaceB,
    Edge,
}

/// A single contact point between two bodies, produced by the narrow phase.
///
/// This is exactly what the SAT narrow phase computes. The remaining contact
/// state (`C0`, `penalty`, `lambda`, `stick`) is computed by the `Manifold`
/// force during `initialize` and kept with the manifold, not here.
pub struct Contact {
    /// Stable feature key used to match contacts across frames (persistence).
    ///
    /// Layout (mirrors the C++ `FeaturePair::key`):
    /// * bits 31..24 — axis type: 0 = face of A, 1 = face of B, 2 = edge-edge
    /// * bits 23..16 — reference face axis (face cases) / 0 (edge cases)
    /// * bits 15..8 — incident face axis (face cases) or A's edge axis (edge cases)
    /// * bits 7..0 — face cases: contact index within the clipped polygon
    ///   (0..3); edge cases: B's edge axis
    pub feature_key: i32,
    /// Contact offset in A's local space (relative to A's center) — C++ `rA`.
    pub r_a: Vec3,
    /// Contact offset in B's local space (relative to B's center) — C++ `rB`.
    pub r_b: Vec3,
}

/// The result of the OBB-OBB SAT narrow phase between two bodies.
///
/// `contacts` is empty when the OBBs do not intersect (no false positives);
/// in that case `basis` is `Mat3::ZERO` and must not be read. When non-empty,
/// `basis` is the orthonormal frame with the contact normal in the first row
/// (pointing from B to A) and two tangents in the second and third rows.
pub struct CollisionResult {
    /// The generated contacts (up to [`MAX_CONTACTS`]).
    pub contacts: Vec<Contact>,
    /// Orthonormal basis (valid only when `contacts` is non-empty).
    pub basis: Mat3,
}

/// Naive O(n²) broad phase — the broadphase loop of C++ `Solver::step`
/// (`solver.cpp`).
///
/// Returns the candidate contact pairs: every pair `(a, b)` of bodies with
/// `a < b` whose bounding spheres overlap, i.e. where `dot(dp, dp) <= r * r`
/// with `dp = position_a - position_b` and `r = radius_a + radius_b`. Each
/// body's `radius` is half the space diagonal of its box (C++ `Rigid::radius`),
/// so this is a loose, cheap spatial test: it is a *necessary* but not
/// *sufficient* condition for contact — the narrow phase ([`collide`]) decides
/// whether the OBBs actually intersect.
///
/// Pairs are returned in the C++ loop order (ascending `a`, then `b`), with
/// `a < b` in every pair.
pub fn broad_phase(bodies: &[RigidBody]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for a in 0..bodies.len() {
        for b in (a + 1)..bodies.len() {
            let dp = bodies[a].position - bodies[b].position;
            let r = bodies[a].radius + bodies[b].radius;
            if dp.dot(dp) <= r * r {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// OBB-OBB SAT narrow phase — C++ `Manifold::collide`.
///
/// Returns the contacts between the two bodies, or an empty contact list when
/// the oriented boxes do not intersect.
pub fn collide(body_a: &RigidBody, body_b: &RigidBody) -> CollisionResult {
    let box_a = make_obbs(body_a);
    let box_b = make_obbs(body_b);
    let delta = box_b.center - box_a.center;

    let mut best_face = SatAxis {
        type_: AxisType::FaceA,
        index_a: -1,
        index_b: -1,
        separation: f32::NEG_INFINITY,
        normal_ab: Vec3::ZERO,
        valid: false,
    };
    let mut best_edge = SatAxis {
        type_: AxisType::Edge,
        index_a: -1,
        index_b: -1,
        separation: f32::NEG_INFINITY,
        normal_ab: Vec3::ZERO,
        valid: false,
    };

    for i in 0..3 {
        if !test_axis(&box_a, &box_b, delta, box_a.axis[i], AxisType::FaceA, i as isize, -1, &mut best_face) {
            return no_collision();
        }
    }
    for i in 0..3 {
        if !test_axis(&box_a, &box_b, delta, box_b.axis[i], AxisType::FaceB, -1, i as isize, &mut best_face) {
            return no_collision();
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let axis = box_a.axis[i].cross(box_b.axis[j]);
            if !test_axis(&box_a, &box_b, delta, axis, AxisType::Edge, i as isize, j as isize, &mut best_edge) {
                return no_collision();
            }
        }
    }

    if !best_face.valid {
        return no_collision();
    }

    let mut best = best_face;
    if best_edge.valid {
        const EDGE_REL_TOL: f32 = 0.95;
        const EDGE_ABS_TOL: f32 = 0.01;
        if EDGE_REL_TOL * best_edge.separation > best_face.separation + EDGE_ABS_TOL {
            best = best_edge;
        }
    }

    let basis = orthonormal(-best.normal_ab);

    let mut contacts = Vec::new();
    let mut midpoints = Vec::new();

    match best.type_ {
        AxisType::Edge => {
            build_edge_contact(
                body_a,
                body_b,
                &box_a,
                &box_b,
                best.index_a as usize,
                best.index_b as usize,
                best.normal_ab,
                &mut contacts,
                &mut midpoints,
            );
        }
        AxisType::FaceA => {
            build_face_manifold(
                body_a,
                body_b,
                &box_a,
                &box_b,
                true,
                best.index_a as usize,
                best.normal_ab,
                &mut contacts,
                &mut midpoints,
            );
        }
        AxisType::FaceB => {
            build_face_manifold(
                body_a,
                body_b,
                &box_a,
                &box_b,
                false,
                best.index_b as usize,
                best.normal_ab,
                &mut contacts,
                &mut midpoints,
            );
        }
    }

    CollisionResult { contacts, basis }
}

/// An empty result: the OBBs do not intersect.
fn no_collision() -> CollisionResult {
    CollisionResult {
        contacts: Vec::new(),
        basis: Mat3::ZERO,
    }
}

/// Build the OBB representation of a body — C++ `makeOBB`.
///
/// Uses the body's current position/orientation (`position` / `orientation`),
/// matching the C++ reference which reads `positionLin` / `positionAng`.
fn make_obbs(body: &RigidBody) -> OBB {
    OBB {
        center: body.position,
        half: body.size * 0.5,
        axis: [
            rotate(body.orientation, Vec3::X),
            rotate(body.orientation, Vec3::Y),
            rotate(body.orientation, Vec3::Z),
        ],
    }
}

/// A candidate SAT axis and its separation — C++ `SatAxis`.
#[derive(Clone, Copy)]
struct SatAxis {
    type_: AxisType,
    index_a: isize,
    index_b: isize,
    separation: f32,
    normal_ab: Vec3,
    valid: bool,
}

/// A face of an OBB in local face coordinates — C++ `FaceFrame`.
struct FaceFrame {
    axis_index: usize,
    normal: Vec3,
    center: Vec3,
    u: Vec3,
    v: Vec3,
    extent_u: f32,
    extent_v: f32,
}

/// The OBB of a body: center, half-extents, and world-space principal axes —
/// C++ `OBB`.
struct OBB {
    center: Vec3,
    half: Vec3,
    axis: [Vec3; 3],
}

#[inline]
fn abs_dot(a: Vec3, b: Vec3) -> f32 {
    a.dot(b).abs()
}

/// The OBB vertex farthest in direction `dir` — C++ `supportPoint`.
#[inline]
fn support_point(obb: &OBB, dir: Vec3) -> Vec3 {
    let sx = if dir.dot(obb.axis[0]) >= 0.0 { 1.0 } else { -1.0 };
    let sy = if dir.dot(obb.axis[1]) >= 0.0 { 1.0 } else { -1.0 };
    let sz = if dir.dot(obb.axis[2]) >= 0.0 { 1.0 } else { -1.0 };
    obb.center
        + obb.axis[0] * (obb.half.x * sx)
        + obb.axis[1] * (obb.half.y * sy)
        + obb.axis[2] * (obb.half.z * sz)
}

/// Get the in-plane axes (u, v) and extents of the face whose normal is
/// `axis_index` — C++ `getFaceAxes`.
fn get_face_axes(
    obb: &OBB,
    axis_index: usize,
    u: &mut Vec3,
    v: &mut Vec3,
    extent_u: &mut f32,
    extent_v: &mut f32,
) {
    if axis_index == 0 {
        *u = obb.axis[1];
        *v = obb.axis[2];
        *extent_u = obb.half.y;
        *extent_v = obb.half.z;
    } else if axis_index == 1 {
        *u = obb.axis[0];
        *v = obb.axis[2];
        *extent_u = obb.half.x;
        *extent_v = obb.half.z;
    } else {
        *u = obb.axis[0];
        *v = obb.axis[1];
        *extent_u = obb.half.x;
        *extent_v = obb.half.y;
    }
}

/// Build the frame of a face given its outward normal — C++ `buildFaceFrame`.
fn build_face_frame(obb: &OBB, axis_index: usize, outward_normal: Vec3, frame: &mut FaceFrame) {
    let sign = if outward_normal.dot(obb.axis[axis_index]) >= 0.0 { 1.0 } else { -1.0 };
    frame.axis_index = axis_index;
    frame.normal = obb.axis[axis_index] * sign;
    frame.center = obb.center + frame.normal * obb.half[axis_index];
    get_face_axes(obb, axis_index, &mut frame.u, &mut frame.v, &mut frame.extent_u, &mut frame.extent_v);
}

/// Pick the incident face axis: the face of `obb` whose normal best aligns
/// with `reference_normal` — C++ `chooseIncidentFaceAxis`.
fn choose_incident_face_axis(obb: &OBB, reference_normal: Vec3) -> usize {
    let mut axis = 0;
    let mut best = f32::NEG_INFINITY;
    for i in 0..3 {
        let d = abs_dot(obb.axis[i], reference_normal);
        if d > best {
            best = d;
            axis = i;
        }
    }
    axis
}

/// Build the four vertices of the face whose normal best aligns with
/// `reference_normal` — C++ `buildIncidentFace`.
///
/// Writes the four face vertices into the first four slots of `out_verts`
/// (matching the C++ reference, which passes a `MAX_POLY_VERTS` buffer).
fn build_incident_face(obb: &OBB, axis_index: usize, reference_normal: Vec3, out_verts: &mut [Vec3]) {
    let sign = if obb.axis[axis_index].dot(reference_normal) > 0.0 { -1.0 } else { 1.0 };
    let face_normal = obb.axis[axis_index] * sign;
    let face_center = obb.center + face_normal * obb.half[axis_index];

    let mut u = Vec3::ZERO;
    let mut v = Vec3::ZERO;
    let mut extent_u = 0.0;
    let mut extent_v = 0.0;
    get_face_axes(obb, axis_index, &mut u, &mut v, &mut extent_u, &mut extent_v);

    out_verts[0] = face_center + u * extent_u + v * extent_v;
    out_verts[1] = face_center - u * extent_u + v * extent_v;
    out_verts[2] = face_center - u * extent_u - v * extent_v;
    out_verts[3] = face_center + u * extent_u - v * extent_v;
}

/// Sutherland–Hodgman clip of the polygon against the half-space
/// `dot(plane_normal, p) <= plane_offset` — C++ `clipPolygonAgainstPlane`.
fn clip_polygon_against_plane(
    in_verts: &[Vec3],
    in_count: usize,
    plane_normal: Vec3,
    plane_offset: f32,
    out_verts: &mut [Vec3],
) -> usize {
    if in_count <= 0 {
        return 0;
    }

    let mut out_count = 0;
    let mut a = in_verts[in_count - 1];
    let mut da = plane_normal.dot(a) - plane_offset;

    for i in 0..in_count {
        let b = in_verts[i];
        let db = plane_normal.dot(b) - plane_offset;

        let a_inside = da <= PLANE_EPSILON;
        let b_inside = db <= PLANE_EPSILON;

        if a_inside != b_inside {
            let mut t = 0.0;
            let denom = da - db;
            if denom.abs() > SAT_AXIS_EPSILON {
                t = (da / denom).clamp(0.0, 1.0);
            }

            if out_count < MAX_POLY_VERTS {
                out_verts[out_count] = a + (b - a) * t;
                out_count += 1;
            }
        }

        if b_inside && out_count < MAX_POLY_VERTS {
            out_verts[out_count] = b;
            out_count += 1;
        }

        a = b;
        da = db;
    }

    out_count
}

/// Add a contact at world points `x_a` / `x_b`, merging with existing
/// contacts whose midpoints are closer than `CONTACT_MERGE_DIST_SQ` —
/// C++ `addContact`.
fn add_contact(
    body_a: &RigidBody,
    body_b: &RigidBody,
    contacts: &mut Vec<Contact>,
    midpoints: &mut Vec<Vec3>,
    x_a: Vec3,
    x_b: Vec3,
    feature_key: i32,
) -> bool {
    let midpoint = (x_a + x_b) * 0.5;

    for d in midpoints.iter() {
        if (midpoint - *d).length_squared() < CONTACT_MERGE_DIST_SQ {
            return false;
        }
    }

    if contacts.len() >= MAX_CONTACTS {
        return false;
    }

    let r_a = rotate(body_a.orientation.conjugate(), x_a - body_a.position);
    let r_b = rotate(body_b.orientation.conjugate(), x_b - body_b.position);
    contacts.push(Contact { feature_key, r_a, r_b });
    midpoints.push(midpoint);

    true
}

/// Build the face-face manifold: clip the incident face against the reference
/// face's four planes, yielding up to 4 contacts — C++ `buildFaceManifold`.
fn build_face_manifold(
    body_a: &RigidBody,
    body_b: &RigidBody,
    box_a: &OBB,
    box_b: &OBB,
    reference_is_a: bool,
    reference_axis: usize,
    normal_ab: Vec3,
    contacts: &mut Vec<Contact>,
    midpoints: &mut Vec<Vec3>,
) -> usize {
    let (reference_box, incident_box) = if reference_is_a { (box_a, box_b) } else { (box_b, box_a) };
    let reference_outward = if reference_is_a { normal_ab } else { -normal_ab };

    let mut reference_face = FaceFrame {
        axis_index: reference_axis,
        normal: Vec3::ZERO,
        center: Vec3::ZERO,
        u: Vec3::ZERO,
        v: Vec3::ZERO,
        extent_u: 0.0,
        extent_v: 0.0,
    };
    build_face_frame(reference_box, reference_axis, reference_outward, &mut reference_face);

    let incident_axis = choose_incident_face_axis(incident_box, reference_face.normal);

    let mut clip0 = [Vec3::ZERO; MAX_POLY_VERTS];
    let mut clip1 = [Vec3::ZERO; MAX_POLY_VERTS];
    build_incident_face(incident_box, incident_axis, reference_face.normal, &mut clip0);
    let mut count = 4;

    let n0 = reference_face.u;
    let o0 = n0.dot(reference_face.center) + reference_face.extent_u;
    count = clip_polygon_against_plane(&clip0, count, n0, o0, &mut clip1);
    if count == 0 {
        return 0;
    }

    let n1 = -reference_face.u;
    let o1 = n1.dot(reference_face.center) + reference_face.extent_u;
    count = clip_polygon_against_plane(&clip1, count, n1, o1, &mut clip0);
    if count == 0 {
        return 0;
    }

    let n2 = reference_face.v;
    let o2 = n2.dot(reference_face.center) + reference_face.extent_v;
    count = clip_polygon_against_plane(&clip0, count, n2, o2, &mut clip1);
    if count == 0 {
        return 0;
    }

    let n3 = -reference_face.v;
    let o3 = n3.dot(reference_face.center) + reference_face.extent_v;
    count = clip_polygon_against_plane(&clip1, count, n3, o3, &mut clip0);
    if count == 0 {
        return 0;
    }

    let contact_count = contacts.len();
    let feature_prefix = (if reference_is_a { AXIS_FACE_A } else { AXIS_FACE_B }) << 24
        | (reference_axis as i32 & 0xFF) << 16
        | (incident_axis as i32 & 0xFF) << 8;

    for i in 0..count {
        let p_incident = clip0[i];
        let distance = (p_incident - reference_face.center).dot(reference_face.normal);
        if distance > PLANE_EPSILON {
            continue;
        }

        let p_reference = p_incident - reference_face.normal * distance;
        let (x_a, x_b) = if reference_is_a { (p_reference, p_incident) } else { (p_incident, p_reference) };

        add_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_prefix | (i as i32 & 0xFF));
    }

    if contacts.len() == contact_count {
        let x_a = support_point(box_a, normal_ab);
        let x_b = support_point(box_b, -normal_ab);
        add_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_prefix);
    }

    contacts.len() - contact_count
}

/// Build the edge-edge contact from the closest points of the two incident
/// edges — C++ `buildEdgeContact`.
fn build_edge_contact(
    body_a: &RigidBody,
    body_b: &RigidBody,
    box_a: &OBB,
    box_b: &OBB,
    axis_a: usize,
    axis_b: usize,
    normal_ab: Vec3,
    contacts: &mut Vec<Contact>,
    midpoints: &mut Vec<Vec3>,
) -> usize {
    let mut a0 = Vec3::ZERO;
    let mut a1 = Vec3::ZERO;
    let mut b0 = Vec3::ZERO;
    let mut b1 = Vec3::ZERO;
    support_edge(box_a, axis_a, normal_ab, &mut a0, &mut a1);
    support_edge(box_b, axis_b, -normal_ab, &mut b0, &mut b1);

    let mut x_a = Vec3::ZERO;
    let mut x_b = Vec3::ZERO;
    closest_points_on_segments(a0, a1, b0, b1, &mut x_a, &mut x_b);

    let contact_count = contacts.len();
    let feature_key = (AXIS_EDGE << 24) | ((axis_a as i32 & 0xFF) << 8) | (axis_b as i32 & 0xFF);
    add_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_key);

    if contacts.len() == contact_count {
        x_a = support_point(box_a, normal_ab);
        x_b = support_point(box_b, -normal_ab);
        add_contact(body_a, body_b, contacts, midpoints, x_a, x_b, feature_key);
    }

    contacts.len() - contact_count
}

/// The two endpoints of the edge of `obb` along `axis_index` that is most
/// aligned with direction `dir` — C++ `supportEdge`.
fn support_edge(obb: &OBB, axis_index: usize, dir: Vec3, edge_a: &mut Vec3, edge_b: &mut Vec3) {
    let axis1 = (axis_index + 1) % 3;
    let axis2 = (axis_index + 2) % 3;

    let sign1 = if dir.dot(obb.axis[axis1]) >= 0.0 { 1.0 } else { -1.0 };
    let sign2 = if dir.dot(obb.axis[axis2]) >= 0.0 { 1.0 } else { -1.0 };

    let edge_center = obb.center
        + obb.axis[axis1] * (obb.half[axis1] * sign1)
        + obb.axis[axis2] * (obb.half[axis2] * sign2);

    *edge_a = edge_center - obb.axis[axis_index] * obb.half[axis_index];
    *edge_b = edge_center + obb.axis[axis_index] * obb.half[axis_index];
}

/// Closest points on two segments (p0-p1, q0-q1) — C++ `closestPointsOnSegments`.
fn closest_points_on_segments(
    p0: Vec3,
    p1: Vec3,
    q0: Vec3,
    q1: Vec3,
    c0: &mut Vec3,
    c1: &mut Vec3,
) {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let mut s = 0.0f32;
    let mut t = 0.0f32;

    if a <= SAT_AXIS_EPSILON && e <= SAT_AXIS_EPSILON {
        *c0 = p0;
        *c1 = q0;
        return;
    }

    if a <= SAT_AXIS_EPSILON {
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= SAT_AXIS_EPSILON {
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;

            if denom.abs() > SAT_AXIS_EPSILON {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            }

            t = (b * s + f) / e;

            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }

    *c0 = p0 + d1 * s;
    *c1 = q0 + d2 * t;
}

/// Test one SAT axis: returns `false` if `axis` separates the two OBBs,
/// otherwise updates `best` with the axis of greatest separation (most
/// penetrated) — C++ `testAxis`.
fn test_axis(
    box_a: &OBB,
    box_b: &OBB,
    delta: Vec3,
    axis: Vec3,
    type_: AxisType,
    index_a: isize,
    index_b: isize,
    best: &mut SatAxis,
) -> bool {
    let len_sq = axis.length_squared();
    if len_sq < SAT_AXIS_EPSILON {
        return true;
    }

    let inv_len = 1.0 / len_sq.sqrt();
    let mut n = axis * inv_len;
    if n.dot(delta) < 0.0 {
        n = -n;
    }

    let distance = delta.dot(n).abs();

    let r_a = box_a.half.x * abs_dot(n, box_a.axis[0])
        + box_a.half.y * abs_dot(n, box_a.axis[1])
        + box_a.half.z * abs_dot(n, box_a.axis[2]);
    let r_b = box_b.half.x * abs_dot(n, box_b.axis[0])
        + box_b.half.y * abs_dot(n, box_b.axis[1])
        + box_b.half.z * abs_dot(n, box_b.axis[2]);

    let separation = distance - (r_a + r_b);
    if separation > 0.0 {
        return false;
    }

    if !best.valid || separation > best.separation {
        best.valid = true;
        best.type_ = type_;
        best.index_a = index_a;
        best.index_b = index_b;
        best.separation = separation;
        best.normal_ab = n;
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::maths::{Quat, Vec3};

    /// Build a box body with a given size, position and orientation.
    fn make_box(size: Vec3, position: Vec3, orientation: Quat) -> RigidBody {
        let mut body = RigidBody::new(size, 1.0, 0.5, position, Vec3::ZERO);
        body.orientation = orientation;
        body
    }

    /// Assert that the rows of `basis` are orthonormal.
    fn assert_orthonormal(basis: Mat3) {
        for i in 0..3 {
            for j in 0..3 {
                let d = basis.row(i).dot(basis.row(j));
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((d - expected).abs() < 1e-5, "row {} x row {} = {}", i, j, d);
            }
        }
    }

    /// A unit cube at the given position (radius = sqrt(3)/2 ≈ 0.866).
    fn cube(position: Vec3) -> RigidBody {
        RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, position, Vec3::ZERO)
    }

    #[test]
    fn t18_broad_phase_returns_overlapping_pair() {
        // Two unit cubes with a 0.1 penetration (centers 0.9 apart): well
        // inside the sum of their bounding radii (sqrt(3) ≈ 1.732), so they
        // are a candidate pair.
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(0.0, 0.9, 0.0))];
        assert_eq!(broad_phase(&bodies), vec![(0, 1)]);
    }

    #[test]
    fn t18_broad_phase_ignores_non_overlapping_pair() {
        // Two unit cubes 5 units apart: far outside the sum of their bounding
        // radii (sqrt(3) ≈ 1.732), so they are not a candidate pair.
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(5.0, 0.0, 0.0))];
        assert!(broad_phase(&bodies).is_empty());
    }

    #[test]
    fn t18_broad_phase_mixed_configuration_returns_only_overlapping_pairs() {
        // Cube 0 at the origin, cube 1 at x = 0.5 (0.5 < sqrt(3), overlapping),
        // cube 2 at x = 5.0 (far from both). Only (0, 1) is a candidate.
        let bodies = vec![
            cube(Vec3::ZERO),
            cube(Vec3::new(0.5, 0.0, 0.0)),
            cube(Vec3::new(5.0, 0.0, 0.0)),
        ];
        assert_eq!(broad_phase(&bodies), vec![(0, 1)]);
    }

    #[test]
    fn t18_broad_phase_all_pairs_close_together() {
        // Three unit cubes in a tight triangle: every pair is within sqrt(3)
        // of each other (the largest center distance here is sqrt(2) ≈ 1.414),
        // so all three pairs are candidates, in loop order.
        let bodies = vec![
            cube(Vec3::ZERO),
            cube(Vec3::new(1.0, 0.0, 0.0)),
            cube(Vec3::new(1.0, 1.0, 0.0)),
        ];
        assert_eq!(broad_phase(&bodies), vec![(0, 1), (0, 2), (1, 2)]);
    }

    #[test]
    fn t18_broad_phase_touching_spheres_are_candidates() {
        // Bounding spheres exactly touching (center distance == sum of the
        // radii): the C++ `dot(dp, dp) <= r * r` test includes the pair.
        let a = cube(Vec3::ZERO);
        let r = a.radius + cube(Vec3::ZERO).radius;
        let bodies = vec![a, cube(Vec3::new(r, 0.0, 0.0))];
        assert_eq!(broad_phase(&bodies), vec![(0, 1)]);
    }

    #[test]
    fn t18_broad_phase_just_outside_radii_is_not_a_candidate() {
        // Center distance just beyond the sum of the radii: no candidate pair.
        let a = cube(Vec3::ZERO);
        let r = a.radius + cube(Vec3::ZERO).radius;
        let bodies = vec![a, cube(Vec3::new(r + 0.1, 0.0, 0.0))];
        assert!(broad_phase(&bodies).is_empty());
    }

    #[test]
    fn t18_broad_phase_uses_each_body_radius() {
        // A 10x1x1 box (radius sqrt(25.5) ≈ 5.05) and a unit cube (radius
        // sqrt(3)/2 ≈ 0.866): the sum of the radii is ≈ 5.916, so a center
        // distance of 5.0 is a candidate while 6.0 is not.
        let big = RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let r = big.radius + cube(Vec3::ZERO).radius;
        assert!(5.0 < r && r < 6.0, "sum of radii = {}", r);

        let bodies = vec![
            RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
            cube(Vec3::new(5.0, 0.0, 0.0)),
        ];
        assert_eq!(broad_phase(&bodies), vec![(0, 1)]);

        let bodies = vec![
            RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
            cube(Vec3::new(6.0, 0.0, 0.0)),
        ];
        assert!(broad_phase(&bodies).is_empty());
    }

    #[test]
    fn t18_broad_phase_empty_and_single_body_have_no_pairs() {
        assert!(broad_phase(&[]).is_empty());
        assert!(broad_phase(&[cube(Vec3::ZERO)]).is_empty());
    }

    #[test]
    fn t20_face_face_unit_cubes_offset_y() {
        // Two unit cubes with a shallow 0.1 penetration (B at y = 0.9): the
        // best axis is A's +Y face (FACE_A), so the incident face clips to all
        // four corners and we get 4 face-face contacts. (A deeper offset, e.g.
        // y = 0.5, instead selects an edge axis — see `t20_edge_deep_penetration`.)
        let a = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 4);

        // All contacts lie on A's +Y face (y = 0.5) and B's -Y face (local y = -0.5).
        for c in &result.contacts {
            assert!((c.r_a.y - 0.5).abs() < 1e-5, "r_a.y = {}", c.r_a.y);
            assert!((c.r_b.y + 0.5).abs() < 1e-5, "r_b.y = {}", c.r_b.y);
            assert!(c.r_a.x.abs() <= 0.5 + 1e-5, "r_a.x = {}", c.r_a.x);
            assert!(c.r_a.z.abs() <= 0.5 + 1e-5, "r_a.z = {}", c.r_a.z);
        }

        // Reference face is A's Y face (axis 1), incident is B's Y face (axis 1):
        // key = (AXIS_FACE_A << 24) | (1 << 16) | (1 << 8) | i.
        let keys: Vec<i32> = result.contacts.iter().map(|c| c.feature_key).collect();
        assert_eq!(keys, vec![65792, 65793, 65794, 65795]);

        // Expected contact corners (clip order), matching the C++ reference.
        let ra = [
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, 0.5),
            Vec3::new(-0.5, 0.5, -0.5),
            Vec3::new(0.5, 0.5, -0.5),
        ];
        let rb = [
            Vec3::new(0.5, -0.5, 0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
        ];
        for i in 0..4 {
            assert!((result.contacts[i].r_a - ra[i]).length() < 1e-4, "contact {i} r_a");
            assert!((result.contacts[i].r_b - rb[i]).length() < 1e-4, "contact {i} r_b");
        }

        // Basis normal points from B to A: (0, -1, 0).
        assert!((result.basis.row(0) - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }

    #[test]
    fn t20_face_face_uneven_boxes() {
        // A: box (1, 2, 2) at origin; B: unit cube against A's +X face with a
        // shallow 0.1 penetration (B at x = 0.9), so the reference face is A's
        // +X face and the incident face (B's -X) fully fits inside it, giving
        // 4 face-face contacts.
        let a = make_box(Vec3::new(1.0, 2.0, 2.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(0.9, 0.5, 0.0), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 4);

        // Reference face is A's +X face (x = 0.5); incident is B's -X face (local x = -0.5).
        for c in &result.contacts {
            assert!((c.r_a.x - 0.5).abs() < 1e-5, "r_a.x = {}", c.r_a.x);
            assert!((c.r_b.x + 0.5).abs() < 1e-5, "r_b.x = {}", c.r_b.x);
        }

        // Expected contact corners (clip order), matching the C++ reference.
        let ra = [
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(0.5, 0.0, -0.5),
            Vec3::new(0.5, 1.0, -0.5),
        ];
        let rb = [
            Vec3::new(-0.5, 0.5, 0.5),
            Vec3::new(-0.5, -0.5, 0.5),
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(-0.5, 0.5, -0.5),
        ];
        for i in 0..4 {
            assert!((result.contacts[i].r_a - ra[i]).length() < 1e-4, "contact {i} r_a");
            assert!((result.contacts[i].r_b - rb[i]).length() < 1e-4, "contact {i} r_b");
        }

        // Keys: reference axis 0, incident axis 0, face A: key = i.
        let keys: Vec<i32> = result.contacts.iter().map(|c| c.feature_key).collect();
        assert_eq!(keys, vec![0, 1, 2, 3]);

        assert!((result.basis.row(0) - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }

    #[test]
    fn t20_edge_edge_crossing_boxes() {
        // Two long thin boxes crossing at right angles (A along X, B along Z):
        // the minimum-penetration axis is an edge axis (A's X edge vs B's Z
        // edge), giving a single contact with a +Y normal.
        let a = make_box(Vec3::new(10.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 10.0), Vec3::ZERO, Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 1);
        assert!((result.contacts[0].r_a - Vec3::new(0.5, -0.5, 0.5)).length() < 1e-4);
        assert!((result.contacts[0].r_b - Vec3::new(0.5, 0.5, 0.5)).length() < 1e-4);

        // Edge feature key: (AXIS_EDGE << 24) | (axisA << 8) | axisB.
        assert_eq!(result.contacts[0].feature_key, (2 << 24) | (0 << 8) | 2);

        // Basis normal points from B to A: (0, 1, 0).
        assert!((result.basis.row(0) - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }

    #[test]
    fn t20_edge_deep_penetration() {
        // Two unit cubes stacked with a deep 0.5 penetration (B at y = 0.5):
        // the overlap is deep enough that an edge axis beats the face axis, so
        // a single edge contact is reported (unlike the shallow 0.1
        // penetration in `t20_face_face_unit_cubes_offset_y`, which yields 4
        // face contacts).
        let a = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 1);
        assert!((result.contacts[0].r_a - Vec3::new(0.5, 0.5, 0.5)).length() < 1e-4);
        assert!((result.contacts[0].r_b - Vec3::new(0.5, -0.5, 0.5)).length() < 1e-4);

        // Edge feature key: (AXIS_EDGE << 24) | (axisA << 8) | axisB.
        assert_eq!(result.contacts[0].feature_key, (2 << 24) | (0 << 8) | 2);

        // Basis normal points from B to A: (0, -1, 0).
        assert!((result.basis.row(0) - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }

    #[test]
    fn t20_corner_face() {
        // B's corner pokes into A's top face: A is a 2x2x2 cube, B is a unit
        // cube positioned so only part of it overlaps A's +Y face. The
        // minimum-penetration axis is an edge axis, producing a single contact
        // at A's corner (1, 1, 1) / B's corner (0.5, -0.5, 0.5).
        let a = make_box(Vec3::new(2.0, 2.0, 2.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(0.5, 1.2, 0.5), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 1);
        assert!((result.contacts[0].r_a - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-4);
        assert!((result.contacts[0].r_b - Vec3::new(0.5, -0.5, 0.5)).length() < 1e-4);

        // Edge feature key: (AXIS_EDGE << 24) | (axisA << 8) | axisB.
        assert_eq!(result.contacts[0].feature_key, (2 << 24) | (0 << 8) | 2);

        // Basis normal points from B to A: (0, -1, 0).
        assert!((result.basis.row(0) - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }

    #[test]
    fn t20_no_collision_gap() {
        // B is separated from A by a 2-unit gap along X: no contacts.
        let a = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 0.0, 0.0), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 0);
    }

    #[test]
    fn t20_no_collision_diagonal() {
        // B is offset diagonally (1.1 on each axis): the boxes do not overlap
        // and no contacts are reported (no false positives).
        let a = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(1.1, 1.1, 1.1), Quat::IDENTITY);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 0);
    }

    #[test]
    fn t20_face_b_reference() {
        // B is rotated about X (15°) and positioned below A so the
        // minimum-penetration axis is B's face — the `reference_is_a = false`
        // (FACE_B) path. Two contacts land on B's reference face, with
        // coordinates expressed in each body's local frame.
        let a = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Quat::IDENTITY);
        let angle = 15.0f32 * std::f32::consts::PI / 180.0;
        let q = Quat::from_xyzw(angle.sin(), 0.0, 0.0, angle.cos());
        let b = make_box(Vec3::new(1.0, 1.0, 1.0), Vec3::new(-0.5, -1.0, -0.5), q);

        let result = collide(&a, &b);

        assert_eq!(result.contacts.len(), 2);
        assert!((result.contacts[0].r_a - Vec3::new(-0.5, -0.5, -0.5)).length() < 1e-4);
        assert!((result.contacts[0].r_b - Vec3::new(0.0, 0.5, -0.25)).length() < 1e-4);
        assert!((result.contacts[1].r_a - Vec3::new(0.0, -0.5, -0.5)).length() < 1e-4);
        assert!((result.contacts[1].r_b - Vec3::new(0.5, 0.5, -0.25)).length() < 1e-4);

        // Face B feature key: (AXIS_FACE_B << 24) | (refAxis << 16) | (incAxis << 8) | i.
        // Reference is B's Y face (axis 1), incident is A's Y face (axis 1).
        assert_eq!(result.contacts[0].feature_key, (1 << 24) | (1 << 16) | (1 << 8) | 2);
        assert_eq!(result.contacts[1].feature_key, (1 << 24) | (1 << 16) | (1 << 8) | 3);

        // Basis normal points from B to A: (0, cos30°, sin30°).
        assert!((result.basis.row(0) - Vec3::new(0.0, 0.8660254, 0.5)).length() < 1e-5);
        assert_orthonormal(result.basis);
    }
}
