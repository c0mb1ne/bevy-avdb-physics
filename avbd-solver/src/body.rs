//! `RigidBody` state ported from `rigid.h` / `rigid.cpp`
//! (savant117/avbd-demo3d, MIT — Copyright (c) 2026 Chris Giles).
//!
//! Type mapping: C++ `float3` -> [`Vec3`], `quat` -> [`Quat`], `float` -> `f32`.
//!
//! The C++ `Rigid` struct holds the full 6-DOF state of a rigid body plus its
//! mass properties. The C++ pointer fields `solver`, `forces` and `next` are
//! deliberately omitted: the C++ solver keeps bodies in a pointer-based linked
//! list, whereas the Rust solver owns bodies in a `Vec` and tracks forces by
//! reference/index.

use crate::maths::{Quat, Vec3};

/// A rigid body carrying the full 6-DOF state needed by AVBD, ported from the
/// C++ `Rigid` struct.
pub struct RigidBody {
    /// Linear position (center of mass) — C++ `positionLin`.
    pub position: Vec3,
    /// Orientation as a unit quaternion — C++ `positionAng`.
    pub orientation: Quat,
    /// Initial linear position (reference state) — C++ `initialLin`.
    pub initial_lin: Vec3,
    /// Initial orientation (reference state) — C++ `initialAng`.
    pub initial_ang: Quat,
    /// Inertial position (position used by the AVBD loop) — C++ `inertialLin`.
    pub inertial_lin: Vec3,
    /// Inertial orientation — C++ `inertialAng`.
    pub inertial_ang: Quat,
    /// Linear velocity — C++ `velocityLin`.
    pub velocity: Vec3,
    /// Angular velocity — C++ `velocityAng`.
    pub angular_velocity: Vec3,
    /// Previous linear velocity (used by the BDF1 velocity update) —
    /// C++ `prevVelocityLin`.
    pub prev_velocity_lin: Vec3,
    /// Full widths in each dimension — C++ `size`.
    pub size: Vec3,
    /// Mass — C++ `mass`.
    pub mass: f32,
    /// Moment of inertia about each principal axis — C++ `moment`.
    pub moment: Vec3,
    /// Friction coefficient — C++ `friction`.
    pub friction: f32,
    /// Bounding radius (half the space diagonal of the box) — C++ `radius`.
    pub radius: f32,
}

/// Moment of inertia of a solid box about its three principal axes —
/// `rigid.cpp` (`moment[0] = (y*y + z*z)/12*mass`, etc.).
///
/// Ix = (y^2 + z^2) / 12 * m, Iy = (x^2 + z^2) / 12 * m, Iz = (x^2 + y^2) / 12 * m
pub fn box_moment_of_inertia(size: Vec3, mass: f32) -> Vec3 {
    Vec3::new(
        (size.y * size.y + size.z * size.z) / 12.0 * mass,
        (size.x * size.x + size.z * size.z) / 12.0 * mass,
        (size.x * size.x + size.y * size.y) / 12.0 * mass,
    )
}

impl RigidBody {
    /// Construct a box body from `size`, `density`, `friction` and a starting
    /// `position`/`velocity` — C++ `Rigid::Rigid`.
    ///
    /// Computes the mass, the moment of inertia about the three principal
    /// axes, and the bounding radius (half the space diagonal) exactly as the
    /// C++ constructor does. The orientation starts at the identity and the
    /// angular velocity starts at zero.
    pub fn new(size: Vec3, density: f32, friction: f32, position: Vec3, velocity: Vec3) -> Self {
        // Compute mass properties and bounding radius (verbatim from rigid.cpp)
        let mass = size.x * size.y * size.z * density;
        let moment = box_moment_of_inertia(size, mass);
        let radius = (size * 0.5).length();

        Self {
            position: position,
            orientation: Quat::IDENTITY, // { 0, 0, 0, 1 }
            initial_lin: position,
            initial_ang: Quat::IDENTITY,
            inertial_lin: position,
            inertial_ang: Quat::IDENTITY,
            velocity: velocity,
            angular_velocity: Vec3::ZERO, // { 0, 0, 0 }
            prev_velocity_lin: velocity,
            size: size,
            mass: mass,
            moment: moment,
            friction: friction,
            radius: radius,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maths::{Quat, Vec3};

    #[test]
    fn t10_rigidbody_new_computes_mass() {
        // mass = volume * density.
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((body.mass - 48.0).abs() < 1e-5, "mass = {}", body.mass);

        // unit cube, unit density -> mass 1
        let unit = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((unit.mass - 1.0).abs() < 1e-5, "mass = {}", unit.mass);

        // scaling the size scales the mass by the volume ratio
        let doubled = RigidBody::new(Vec3::new(2.0, 2.0, 2.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((doubled.mass - 8.0).abs() < 1e-5, "mass = {}", doubled.mass);
    }

    #[test]
    fn t10_rigidbody_new_moment_of_inertia() {
        // For a box, Ixx = (y^2 + z^2)/12 * m, Iyy = (x^2 + z^2)/12 * m,
        // Izz = (x^2 + y^2)/12 * m.
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((body.moment.x - 100.0).abs() < 1e-5, "Ix = {}", body.moment.x);
        assert!((body.moment.y - 80.0).abs() < 1e-5, "Iy = {}", body.moment.y);
        assert!((body.moment.z - 52.0).abs() < 1e-5, "Iz = {}", body.moment.z);

        // unit cube: every principal moment is (1 + 1)/12 = 1/6 of the mass.
        let unit = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((unit.moment.x - 1.0 / 6.0).abs() < 1e-6, "Ix = {}", unit.moment.x);
        assert!((unit.moment.y - 1.0 / 6.0).abs() < 1e-6, "Iy = {}", unit.moment.y);
        assert!((unit.moment.z - 1.0 / 6.0).abs() < 1e-6, "Iz = {}", unit.moment.z);
    }

    #[test]
    fn t10_rigidbody_new_radius_is_half_space_diagonal() {
        // radius = |size * 0.5| = 0.5 * sqrt(x^2 + y^2 + z^2).
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let expected = (2.0f32 * 2.0 + 3.0 * 3.0 + 4.0 * 4.0).sqrt() * 0.5;
        assert!((body.radius - expected).abs() < 1e-5, "radius = {} expected {}", body.radius, expected);

        // unit cube: radius = sqrt(3)/2
        let unit = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((unit.radius - 3.0f32.sqrt() / 2.0).abs() < 1e-5, "radius = {}", unit.radius);
    }

    #[test]
    fn t10_rigidbody_new_initializes_state() {
        // The constructor seeds the full initial state the way the C++ one does.
        let position = Vec3::new(1.0, 2.0, 3.0);
        let velocity = Vec3::new(0.5, -0.5, 1.0);
        let body = RigidBody::new(Vec3::new(1.0, 2.0, 3.0), 1.0, 0.4, position, velocity);

        // position / orientation / velocities
        assert!((body.position - position).length() < 1e-6, "position = {:?}", body.position);
        assert!(body.orientation == Quat::IDENTITY, "orientation = {:?}", body.orientation);
        assert!((body.velocity - velocity).length() < 1e-6, "velocity = {:?}", body.velocity);
        assert!((body.angular_velocity - Vec3::ZERO).length() < 1e-6, "angular_velocity = {:?}", body.angular_velocity);

        // previous linear velocity is seeded from the current velocity
        assert!((body.prev_velocity_lin - velocity).length() < 1e-6, "prev_velocity_lin = {:?}", body.prev_velocity_lin);

        // size and friction are stored verbatim
        assert!((body.size - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-6, "size = {:?}", body.size);
        assert!((body.friction - 0.4).abs() < 1e-6, "friction = {}", body.friction);

        // initial / inertial reference state starts at the body's state
        assert!((body.initial_lin - position).length() < 1e-6, "initial_lin = {:?}", body.initial_lin);
        assert!(body.initial_ang == Quat::IDENTITY, "initial_ang = {:?}", body.initial_ang);
        assert!((body.inertial_lin - position).length() < 1e-6, "inertial_lin = {:?}", body.inertial_lin);
        assert!(body.inertial_ang == Quat::IDENTITY, "inertial_ang = {:?}", body.inertial_ang);
    }

    #[test]
    fn t10_rigidbody_zero_velocity_default() {
        // With a zero velocity the body starts at rest (no angular velocity,
        // previous velocity also zero).
        let body = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((body.velocity - Vec3::ZERO).length() < 1e-6, "velocity = {:?}", body.velocity);
        assert!((body.angular_velocity - Vec3::ZERO).length() < 1e-6, "angular_velocity = {:?}", body.angular_velocity);
        assert!((body.prev_velocity_lin - Vec3::ZERO).length() < 1e-6, "prev_velocity_lin = {:?}", body.prev_velocity_lin);
    }

    #[test]
    fn t11_box_moment_of_inertia_ix() {
        // Ix = (y^2 + z^2) / 12 * m
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let expected = (3.0 * 3.0 + 4.0 * 4.0) / 12.0 * body.mass;
        assert!((body.moment.x - expected).abs() < 1e-5, "Ix = {} expected {}", body.moment.x, expected);
    }

    #[test]
    fn t11_box_moment_of_inertia_iy() {
        // Iy = (x^2 + z^2) / 12 * m
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let expected = (2.0 * 2.0 + 4.0 * 4.0) / 12.0 * body.mass;
        assert!((body.moment.y - expected).abs() < 1e-5, "Iy = {} expected {}", body.moment.y, expected);
    }

    #[test]
    fn t11_box_moment_of_inertia_iz() {
        // Iz = (x^2 + y^2) / 12 * m
        let body = RigidBody::new(Vec3::new(2.0, 3.0, 4.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let expected = (2.0 * 2.0 + 3.0 * 3.0) / 12.0 * body.mass;
        assert!((body.moment.z - expected).abs() < 1e-5, "Iz = {} expected {}", body.moment.z, expected);
    }

    #[test]
    fn t11_box_moment_of_inertia_unit_cube() {
        // Unit cube, unit density: each principal moment is (1 + 1) / 12 = 1/6.
        let body = RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((body.moment.x - 1.0 / 6.0).abs() < 1e-6, "Ix = {}", body.moment.x);
        assert!((body.moment.y - 1.0 / 6.0).abs() < 1e-6, "Iy = {}", body.moment.y);
        assert!((body.moment.z - 1.0 / 6.0).abs() < 1e-6, "Iz = {}", body.moment.z);
    }

    #[test]
    fn t11_box_moment_of_inertia_scales_with_density() {
        // Same shape, twice the density -> twice the mass -> twice each moment.
        let body = RigidBody::new(Vec3::new(1.0, 2.0, 3.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        let double = RigidBody::new(Vec3::new(1.0, 2.0, 3.0), 2.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((double.mass - 2.0 * body.mass).abs() < 1e-6, "mass = {}", double.mass);
        assert!((double.moment.x - 2.0 * body.moment.x).abs() < 1e-6, "Ix = {}", double.moment.x);
        assert!((double.moment.y - 2.0 * body.moment.y).abs() < 1e-6, "Iy = {}", double.moment.y);
        assert!((double.moment.z - 2.0 * body.moment.z).abs() < 1e-6, "Iz = {}", double.moment.z);
    }

    #[test]
    fn t11_box_moment_of_inertia_axis_assignment() {
        // Elongated box (10, 1, 1), unit density: the moment about the long
        // axis is the smallest. This pins the axis mapping (no transposition):
        // Ix = (1+1)/12*m, Iy = Iz = (100+1)/12*m with m = 10.
        let body = RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO);
        assert!((body.mass - 10.0).abs() < 1e-6, "mass = {}", body.mass);
        assert!((body.moment.x - 2.0 / 12.0 * 10.0).abs() < 1e-5, "Ix = {}", body.moment.x);
        assert!((body.moment.y - 101.0 / 12.0 * 10.0).abs() < 1e-5, "Iy = {}", body.moment.y);
        assert!((body.moment.z - 101.0 / 12.0 * 10.0).abs() < 1e-5, "Iz = {}", body.moment.z);
        assert!(body.moment.x < body.moment.y, "Ix should be smallest");
        assert!((body.moment.y - body.moment.z).abs() < 1e-6, "Iy should equal Iz");
    }

    #[test]
    fn t11_box_moment_of_inertia_helper_matches_constructor() {
        // The helper used by RigidBody::new must agree with the constructor's
        // stored `moment` for arbitrary sizes and densities.
        for (size, density) in [
            (Vec3::new(0.5, 1.5, 2.5), 0.1),
            (Vec3::new(1.0, 1.0, 1.0), 1.0),
            (Vec3::new(2.0, 3.0, 4.0), 2.0),
            (Vec3::new(5.0, 0.25, 8.0), 0.75),
        ] {
            let body = RigidBody::new(size, density, 0.5, Vec3::ZERO, Vec3::ZERO);
            let expected = box_moment_of_inertia(size, body.mass);
            assert!((body.moment - expected).length() < 1e-6,
                "size = {:?}, density = {}: moment = {:?} expected {:?}", size, density, body.moment, expected);
        }
    }
}
