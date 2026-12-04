//! 50-link pendulum scene (US-005).
//!
//! A fixed anchor, 48 unit-cube links, and a heavy end ball (50,000× density)
//! joined by linear-only infinite-stiffness joints — the same setup as the
//! C++ demo's heavy-rope scene and the t18 solver tests. The pendulum swings
//! without excessive chain stretching: the solver runs enough Gauss-Seidel
//! iterations per step (see `PENDULUM_ITERATIONS` in `scenes.rs`) to keep
//! every segment within 10% of its rest length.
//!
//! The solver is stepped exactly once per frame — mirroring the C++ demo's
//! main loop (`solver->step()` per frame). There is no time accumulator: when
//! a step takes longer than a frame, the simulation slows down instead of
//! spiralling.

use bevy::prelude::*;

use crate::physics::{update_transforms, to_bevy_vec3, JointHandle, SolverResource};

/// Step the solver exactly once per frame.
///
/// Mirrors the C++ demo's main loop (`if (!paused) solver->step();`). Without
/// an accumulator, an expensive step (the 50,000:1 mass-ratio pendulum is
/// stiff) simply makes the simulation run slower than real time — it cannot
/// trigger a death spiral of steps.
pub fn step_pendulum_physics(mut solver: ResMut<SolverResource>) {
    solver.solver.step();
}

/// Reposition each joint's line segment between the connected bodies.
///
/// The line mesh is a unit segment along local +Y (from (0,0,0) to (0,1,0));
/// the entity's transform aligns and scales it so it runs from body A's
/// position to body B's position. The mesh data itself is never mutated: once
/// the render world extracts an asset, in-place attribute updates are no
/// longer possible, so the line is driven purely through its `Transform`.
pub fn update_joint_lines(
    solver: Res<SolverResource>,
    mut lines: Query<(&JointHandle, &mut Transform)>,
) {
    let bodies = &solver.solver.bodies;
    for (handle, mut transform) in &mut lines {
        let p_a = to_bevy_vec3(bodies[handle.body_a].position);
        let p_b = to_bevy_vec3(bodies[handle.body_b].position);
        let dir = p_b - p_a;
        let length = dir.length();
        // The unit segment spans (0,0,0)->(0,1,0) in local space; translating
        // to p_a and scaling local +Y by `length` makes it run p_a -> p_b.
        transform.translation = p_a;
        transform.scale = Vec3::new(1.0, length.max(1e-4), 1.0);
        if length > 1e-4 {
            transform.rotation = Quat::from_rotation_arc(Vec3::Y, dir / length);
        }
    }
}

/// Frame the camera for the pendulum: the chain hangs 50 units below the
/// anchor and the heavy ball swings on a ~50-unit arc, so the scene occupies
/// roughly x ∈ [-25, 25], y ∈ [-50, 0]. The camera looks straight at the
/// middle of the swing plane from (0, -25, 70).
fn frame_camera(world: &mut World) {
    // The camera is spawned by `CorePlugin` (registered before this plugin in
    // `main.rs`), so its Startup system runs first. Headless apps without a
    // camera simply skip this.
    let mut cameras = world.query::<(&Camera3d, &mut Transform)>();
    for (_camera, mut transform) in cameras.iter_mut(world) {
        transform.translation = Vec3::new(0.0, -25.0, 70.0);
        transform.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 1.0);
    }
}

/// Plugin that builds the 50-link pendulum scene and runs the physics
/// systems. Registered alongside [`crate::core_plugin::CorePlugin`] in
/// `main.rs`.
pub struct PendulumPlugin;

impl Plugin for PendulumPlugin {
    fn build(&self, app: &mut App) {
        // Ensure the asset stores exist even when the render plugins are absent
        // (headless tests).
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.add_systems(Startup, crate::scenes::build_pendulum);
        app.add_systems(Startup, frame_camera);
        // Physics steps first, then the visual systems read the fresh solver
        // state and write it to the entity transforms.
        app.add_systems(Update, step_pendulum_physics);
        app.add_systems(Update, update_transforms.after(step_pendulum_physics));
        app.add_systems(Update, update_joint_lines.after(step_pendulum_physics));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use avbd_solver::maths::Vec3 as SolverVec3;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    use crate::physics::{to_bevy_quat, BodyHandle};

    /// t19: the pendulum plugin builds the scene in a headless app and the
    /// solver behaves like the t18 solver tests: segments stay within 10% of
    /// rest length over the whole run, the heavy end ball swings, and all
    /// state stays finite.
    #[test]
    fn t19_pendulum_headless_holds_and_swings() {
        const N: usize = 50;
        const TILT: f32 = 30.0 * std::f32::consts::PI / 180.0;
        const REST: f32 = 1.0;
        /// A segment may not stretch or compress by more than 10% of rest length.
        const SEG_TOL: f32 = 0.1;
        /// The heavy ball must move by more than this to count as swinging.
        const SWING_EPS: f32 = 1.0;
        /// Same step count as the t18 solver test (the transient stretch
        /// peaks around step 360, so this window only covers the settling
        /// phase with 500 iterations).
        const STEPS: usize = 100;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(PendulumPlugin);
        // Deterministic time: every `app.update()` after the first advances
        // exactly 1/60 s (the pendulum steps once per frame regardless).
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        app.update(); // Startup (scene build) + first Update (one solver step)

        // Scene was built in lockstep with the solver: 50 boxes + 49 lines.
        {
            let world = app.world_mut();
            let mut query = world.query::<&BodyHandle>();
            assert_eq!(query.iter(world).count(), N, "one body handle per body");
            let mut query = world.query::<&JointHandle>();
            assert_eq!(query.iter(world).count(), N - 1, "one line per joint");
            let mut query = world.query::<&Mesh3d>();
            assert_eq!(
                query.iter(world).count(),
                2 * N - 1,
                "50 boxes + 49 lines"
            );
        }

        // The ball started at the tilted position of body N-1 (same formula
        // used by the scene builder).
        let ball_start = SolverVec3::new(
            (N - 1) as f32 * TILT.sin(),
            -((N - 1) as f32) * TILT.cos(),
            0.0,
        );
        // Run enough frames for the solver to enter the swinging regime,
        // tracking the max segment deviation and ball displacement over the
        // whole run (as t18 does).
        let mut max_seg_dev = 0.0f32;
        let mut max_displacement = 0.0f32;
        for _ in 0..STEPS {
            app.update();
            let b = &app.world().resource::<SolverResource>().solver.bodies;
            for i in 0..N - 1 {
                let d = (b[i].position - b[i + 1].position).length();
                max_seg_dev = max_seg_dev.max((d - REST).abs());
            }
            let d = (b[N - 1].position - ball_start).length();
            max_displacement = max_displacement.max(d);
        }

        // All positions, velocities and orientations stay finite.
        {
            let solver = app.world().resource::<SolverResource>();
            let b = &solver.solver.bodies;
            for body in b.iter() {
                assert!(
                    body.position.is_finite(),
                    "position not finite: {:?}",
                    body.position
                );
                assert!(
                    body.velocity.is_finite(),
                    "velocity not finite: {:?}",
                    body.velocity
                );
                assert!(
                    body.orientation.is_finite(),
                    "orientation not finite: {:?}",
                    body.orientation
                );
            }
            // 1. No excessive stretching: every segment stayed within
            //    tolerance over the whole run (same tolerance as t18).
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
            // 3. The fixed anchor never moves.
            assert!(
                (b[0].position - SolverVec3::ZERO).length() < 1e-9,
                "anchor moved: {:?}",
                b[0].position
            );

            // Copy the body state into Bevy (glam 0.33) types so the world can
            // be borrowed mutably below to read back the entity transforms.
            let expected: Vec<(Vec3, Quat)> = b
                .iter()
                .map(|body| {
                    (
                        to_bevy_vec3(body.position),
                        to_bevy_quat(body.orientation),
                    )
                })
                .collect();

            // The entity transforms mirror the solver state after the last frame.
            let world = app.world_mut();
            let mut query = world.query::<(&BodyHandle, &Transform)>();
            for (handle, transform) in query.iter(world) {
                let (position, orientation) = &expected[handle.solver_id];
                assert!(
                    (transform.translation - *position).length() < 1e-6,
                    "body {} transform = {:?} expected {:?}",
                    handle.solver_id,
                    transform.translation,
                    position
                );
                assert!(
                    (transform.rotation - *orientation).length() < 1e-6,
                    "body {} rotation = {:?} expected {:?}",
                    handle.solver_id,
                    transform.rotation,
                    orientation
                );
            }
        }
    }
}
