//! Bevy systems that drive the AVBD solver and mirror body state to entities.
//!
//! The solver (`avbd-solver`) is the single source of truth for body state.
//! These systems:
//! 1. [`step_physics`] — steps the solver on a fixed timestep, accumulating
//!    frame time (clamped to avoid a death spiral after long stalls).
//! 2. [`update_transforms`] — writes each body's position/orientation to the
//!    matching entity's `Transform` (entities are mapped via [`BodyHandle`]).
//! 3. [`update_spring_lines`] — repositions each spring's line segment between
//!    the bodies it connects (via [`SpringHandle`]).
//!
//! The solver is `Send + Sync` (the `Force` trait requires it), so it can be
//! held in a Bevy resource and stepped by a system.
//!
//! ## glam version bridge
//!
//! `avbd-solver` depends on glam 0.34 while Bevy 0.20 depends on glam 0.33, so
//! the two crates use *different* glam type versions. The solver crate is left
//! untouched; the two glam versions are converted at this boundary (see
//! [`to_bevy_vec3`], [`to_bevy_quat`], [`to_solver_vec3`], [`to_solver_quat`])
//! so body state can cross between the solver and Bevy entities.
//!
//! ## Note on mutable queries
//!
//! A mutable query item is `Mut<T>` (which derefs mutably to `T`). Iterating
//! with `for (a, b) in &mut query` yields the full `D::Item` (with `Mut<T>`);
//! calling `query.iter()` instead yields `D::ReadOnly` (plain shared
//! references), so mutable access must go through `&mut query`.

use avbd_solver::maths::{Quat as SolverQuat, Vec3 as SolverVec3};
use avbd_solver::solver::Solver;
use bevy::prelude::*;

/// Maps a Bevy entity to a body in the AVBD solver.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyHandle {
    /// Index of the body in `Solver::bodies`.
    pub solver_id: usize,
}

/// Maps a Bevy entity (a spring's line segment) to the two bodies it connects.
///
/// Only used by the spring chain scene (t16 test); the app's live scene is
/// the pendulum.
#[allow(dead_code)]
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpringHandle {
    /// Index of the first body in `Solver::bodies`.
    pub body_a: usize,
    /// Index of the second body in `Solver::bodies`.
    pub body_b: usize,
}

/// Maps a Bevy entity (a joint's line segment) to the two bodies it connects.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointHandle {
    /// Index of the first body in `Solver::bodies`.
    pub body_a: usize,
    /// Index of the second body in `Solver::bodies`.
    pub body_b: usize,
}

/// Resource owning the solver plus the fixed-timestep accumulator.
#[derive(Resource)]
pub struct SolverResource {
    /// The AVBD solver — single source of truth for body state.
    pub solver: Solver,
    /// Accumulated frame time (seconds) waiting to be stepped. Used by the
    /// fixed-timestep [`step_physics`] system, which steps the solver a fixed
    /// number of substeps per frame based on this accumulated time, so the
    /// simulation is frame-rate independent.
    pub accumulator: f32,
}

/// Build the spring chain scene (see [`crate::scenes::build_spring_chain`]).
///
/// Only used by the spring chain scene (t16 test); the app's live scene is
/// the pendulum.
#[allow(dead_code)]
fn build_chain_scene(world: &mut World) {
    crate::scenes::build_spring_chain(world);
}

// --- glam version bridge (solver glam 0.34 <-> bevy glam 0.33) --------------

/// Convert a solver (glam 0.34) `Vec3` to a Bevy (glam 0.33) `Vec3`.
pub fn to_bevy_vec3(v: SolverVec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// Convert a solver (glam 0.34) `Quat` to a Bevy (glam 0.33) `Quat`.
pub fn to_bevy_quat(q: SolverQuat) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w)
}

/// Convert a Bevy (glam 0.33) `Vec3` to a solver (glam 0.34) `Vec3`.
pub fn to_solver_vec3(v: Vec3) -> SolverVec3 {
    SolverVec3::new(v.x, v.y, v.z)
}

/// Convert a Bevy (glam 0.33) `Quat` to a solver (glam 0.34) `Quat`.
///
/// Kept for the symmetric bridge: this scene never writes an orientation into
/// the solver (bodies start unrotated and the springs attach at centers, so the
/// blocks never rotate), but the conversion is part of the boundary API.
#[allow(dead_code)]
pub fn to_solver_quat(q: Quat) -> SolverQuat {
    SolverQuat::from_xyzw(q.x, q.y, q.z, q.w)
}

/// Step the solver on a fixed timestep, accumulating the frame delta.
///
/// The frame delta is clamped so a long stall (debugger pause, focus loss)
/// cannot trigger a death spiral of steps. The solver is stepped a fixed
/// number of substeps per frame based on the accumulated time (each substep
/// is exactly `solver.dt`), so the simulation is frame-rate independent: the
/// number of solver steps per second is always `1 / dt`, regardless of the
/// display refresh rate.
pub fn step_physics(time: ResMut<Time>, mut solver: ResMut<SolverResource>) {
    let frame_delta = time.delta_secs().min(0.1);
    solver.accumulator += frame_delta;
    let dt = solver.solver.dt;
    // The epsilon avoids dropping a step when the frame delta only differs
    // from `dt` by floating-point rounding (e.g. a 1/60 s frame at 1/60 s dt).
    while solver.accumulator >= dt - 1e-6 {
        solver.accumulator -= dt;
        solver.solver.step();
    }
}

/// Write each body's position/orientation to the entity's `Transform`.
pub fn update_transforms(
    solver: Res<SolverResource>,
    mut transforms: Query<(&BodyHandle, &mut Transform)>,
) {
    let bodies = &solver.solver.bodies;
    for (handle, mut transform) in &mut transforms {
        let body = &bodies[handle.solver_id];
        transform.translation = to_bevy_vec3(body.position);
        transform.rotation = to_bevy_quat(body.orientation);
    }
}

/// Reposition each spring's line segment between the connected bodies.
///
/// The line mesh is a unit segment along local +Y (from (0,0,0) to (0,1,0));
/// the entity's transform aligns and scales it so it runs from body A's
/// position to body B's position. The mesh data itself is never mutated: once
/// the render world extracts an asset, in-place attribute updates are no longer
/// possible, so the line is driven purely through its `Transform`.
/// Only used by the spring chain scene (t16 test); the pendulum uses
/// [`update_joint_lines`]-style updating in `pendulum.rs`.
#[allow(dead_code)]
pub fn update_spring_lines(
    solver: Res<SolverResource>,
    mut lines: Query<(&SpringHandle, &mut Transform)>,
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

/// Plugin that builds the 3-block spring chain scene and runs the physics
/// systems. Kept for the t16 headless test; the app's live scene is the
/// pendulum (`PendulumPlugin`).
#[allow(dead_code)]
pub struct SpringChainPlugin;

impl Plugin for SpringChainPlugin {
    fn build(&self, app: &mut App) {
        // Ensure the asset stores exist even when the render plugins are absent
        // (headless tests).
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.add_systems(Startup, build_chain_scene);
        // Physics steps first, then the visual systems read the fresh solver
        // state and write it to the entity transforms.
        app.add_systems(Update, step_physics);
        app.add_systems(Update, update_transforms.after(step_physics));
        app.add_systems(Update, update_spring_lines.after(step_physics));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use avbd_solver::maths::Vec3 as SolverVec3;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    /// t16: the spring chain plugin builds the scene in a headless app and the
    /// solver converges to the expected rest positions (same setup as the t15
    /// solver tests).
    #[test]
    fn t16_spring_chain_headless_converges() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(SpringChainPlugin);
        // Deterministic time: every `app.update()` after the first advances
        // exactly 1/60 s, so one solver step runs per frame.
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Scene was built in lockstep with the solver: 3 boxes + 2 lines.
        {
            let world = app.world_mut();
            let mut query = world.query::<&BodyHandle>();
            assert_eq!(query.iter(world).count(), 3, "one body handle per block");
            let mut query = world.query::<&SpringHandle>();
            assert_eq!(query.iter(world).count(), 2, "one line per spring");
            let mut query = world.query::<&Mesh3d>();
            assert_eq!(query.iter(world).count(), 5, "3 boxes + 2 lines");
        }

        // Run enough frames for the solver to reach the converged regime
        // (t15 converges within 1e-2 by step 1500; we run well past that).
        for _ in 0..1600 {
            app.update();
        }

        // The solver settles at the expected equilibrium positions, and we copy
        // the body state into Bevy (glam 0.33) types so the world can be borrowed
        // mutably below to read back the entity transforms.
        let expected: Vec<(Vec3, Quat)>;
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
            }
            // The fixed top block never moves (mass 0 is skipped by the solver).
            assert!(
                (b[0].position - SolverVec3::ZERO).length() < 1e-9,
                "fixed block moved: {:?}",
                b[0].position
            );
            // Spring lengths converge to the stretched equilibrium.
            let d1 = (b[0].position - b[1].position).length();
            let d2 = (b[1].position - b[2].position).length();
            assert!((d1 - 2.2).abs() < 1e-2, "d1 = {} expected 2.2", d1);
            assert!((d2 - 2.1).abs() < 1e-2, "d2 = {} expected 2.1", d2);
            // The blocks settle at their expected rest positions.
            assert!(
                (b[1].position - SolverVec3::new(0.0, -2.2, 0.0)).length() < 1e-2,
                "block1 = {:?} expected (0, -2.2, 0)",
                b[1].position
            );
            assert!(
                (b[2].position - SolverVec3::new(0.0, -4.3, 0.0)).length() < 1e-2,
                "block2 = {:?} expected (0, -4.3, 0)",
                b[2].position
            );
            // The free blocks come to rest.
            assert!(b[1].velocity.length() < 1e-2, "block1 velocity = {:?}", b[1].velocity);
            assert!(b[2].velocity.length() < 1e-2, "block2 velocity = {:?}", b[2].velocity);

            expected = b
                .iter()
                .map(|body| (to_bevy_vec3(body.position), to_bevy_quat(body.orientation)))
                .collect();
        }

        // The entity transforms mirror the solver state after the last frame.
        let world = app.world_mut();
        let mut query = world.query::<(&BodyHandle, &Transform)>();
        for (handle, transform) in query.iter(world) {
            let (position, orientation) = &expected[handle.solver_id];
            assert!(
                (transform.translation - *position).length() < 1e-6,
                "block {} transform = {:?} expected {:?}",
                handle.solver_id,
                transform.translation,
                position
            );
            assert!(
                (transform.rotation - *orientation).length() < 1e-6,
                "block {} rotation = {:?} expected {:?}",
                handle.solver_id,
                transform.rotation,
                orientation
            );
        }
    }

    /// t20: fixed timestep + accumulation — the solver steps at a constant rate
    /// of `1 / dt` regardless of the frame rate. With a 30 Hz frame time
    /// (`1/30` s per frame) and the solver's fixed `dt = 1/60` s, each frame
    /// accumulates exactly two substeps, so 30 frames advance exactly 1.0 s of
    /// simulation time and run exactly 60 solver steps (60 steps/s = 1/dt).
    #[test]
    fn t20_fixed_timestep_steps_match_timestep_rate() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(SpringChainPlugin);
        // Frame time = 1/30 s (30 Hz). The solver steps at dt = 1/60 s, so each
        // frame accumulates two dt-sized substeps.
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 30.0),
        ));
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // 30 frames of 1/30 s each = 1.0 s of simulation time.
        for _ in 0..30 {
            app.update();
        }

        let steps = app.world().resource::<SolverResource>().solver.steps;
        // 1.0 s of simulation time at dt = 1/60 s is exactly 60 steps.
        assert_eq!(
            steps, 60,
            "expected 60 solver steps in 1.0 s (1/dt), got {}",
            steps
        );
    }
}
