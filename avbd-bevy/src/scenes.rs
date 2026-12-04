//! Scene builders for the AVBD app.
//!
//! Scene construction calls the solver API and creates Bevy entities/meshes in
//! lockstep: each solver body gets a `Mesh3d` unit box (with a
//! [`BodyHandle`]), and each spring gets a line segment between its anchor
//! points (with a [`SpringHandle`]).
//!
//! The solver works in glam 0.34 while Bevy uses glam 0.33; positions passed
//! into the solver are converted with [`crate::physics::to_solver_vec3`].

use avbd_solver::body::RigidBody;
use avbd_solver::force::Force;
use avbd_solver::forces::joint::Joint;
use avbd_solver::forces::spring::Spring;
use avbd_solver::maths::Quat as SolverQuat;
use avbd_solver::solver::Solver;
use bevy::prelude::*;

use crate::physics::{
    BodyHandle, JointHandle, SolverResource, SpringHandle, to_bevy_vec3, to_solver_vec3,
};

/// Build the 3-block spring chain (same setup as the t15 solver tests):
///
/// ```text
///   block 0 — fixed (mass 0) at (0, 0, 0)
///   block 1 — free (mass 1) at (0, -2, 0)
///   block 2 — free (mass 1) at (0, -4, 0)
/// ```
///
/// with springs 0-1 and 1-2 (rest length 2, stiffness 100). Spawns one unit
/// box per body and one line segment per spring, and registers the solver as
/// the [`SolverResource`].
/// Build the 3-block spring chain scene. Kept for the t16 headless test; the
/// app's live scene is the pendulum ([`build_pendulum`]).
#[allow(dead_code)]
pub fn build_spring_chain(world: &mut World) {
    // --- solver setup (mirrors the t15 `build_3block_chain` test helper) ---
    let block = |position: Vec3, density: f32| -> RigidBody {
        RigidBody::new(
            to_solver_vec3(Vec3::new(1.0, 1.0, 1.0)),
            density,
            0.5,
            to_solver_vec3(position),
            to_solver_vec3(Vec3::ZERO),
        )
    };
    let block0 = block(Vec3::new(0.0, 0.0, 0.0), 0.0); // fixed (mass 0)
    let block1 = block(Vec3::new(0.0, -2.0, 0.0), 1.0);
    let block2 = block(Vec3::new(0.0, -4.0, 0.0), 1.0);
    let bodies = vec![block0, block1, block2];
    let spring1 = Spring::new(
        &bodies,
        0,
        1,
        to_solver_vec3(Vec3::ZERO),
        to_solver_vec3(Vec3::ZERO),
        100.0,
        2.0,
    );
    let spring2 = Spring::new(
        &bodies,
        1,
        2,
        to_solver_vec3(Vec3::ZERO),
        to_solver_vec3(Vec3::ZERO),
        100.0,
        2.0,
    );
    let solver = Solver::new(bodies, vec![Box::new(spring1), Box::new(spring2)]);
    // Capture each body's initial position (in Bevy glam) before moving the
    // solver into the resource — the resource owns the solver from here on.
    let initial_positions: Vec<Vec3> =
        solver.bodies.iter().map(|b| to_bevy_vec3(b.position)).collect();
    world.insert_resource(SolverResource {
        solver,
        accumulator: 0.0,
    });

    // --- one unit box per body, in lockstep with the solver's body list ---
    let box_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))
    };
    // Distinct colors per block so the chain is easy to read on screen.
    let block_colors = [
        Color::srgb(0.8, 0.2, 0.2),
        Color::srgb(0.2, 0.6, 0.9),
        Color::srgb(0.3, 0.8, 0.4),
    ];
    for (idx, position) in initial_positions.iter().enumerate() {
        let material = {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            materials.add(StandardMaterial {
                base_color: block_colors[idx],
                ..Default::default()
            })
        };
        world.spawn((
            Mesh3d(box_mesh.clone()),
            MeshMaterial3d(material),
            BodyHandle { solver_id: idx },
            Transform::from_translation(*position),
        ));
    }

    // --- one line segment per spring ---
    // The line mesh is a unit segment along local +Y (from (0,0,0) to
    // (0,1,0)); the `update_spring_lines` system aligns and scales it to the
    // current spring length each frame. A fixed normal attribute is required:
    // without it the PBR pipeline sees world_normal = (0, 0, 0) and
    // `normalize` produces NaN lighting.
    let line_mesh = {
        let mut mesh = Mesh::from(Segment3d::new(Vec3::ZERO, Vec3::Y));
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![Vec3::Z, Vec3::Z]);
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(mesh)
    };
    let line_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.9, 0.2),
            ..Default::default()
        })
    };
    for (body_a, body_b) in [(0usize, 1), (1, 2)] {
        world.spawn((
            Mesh3d(line_mesh.clone()),
            MeshMaterial3d(line_material.clone()),
            SpringHandle { body_a, body_b },
            Transform::default(),
        ));
    }
}

/// Number of Gauss-Seidel iterations per solver step for the pendulum.
///
/// The 50,000:1 mass ratio is an extreme constraint case: with too few
/// iterations the segments visibly stretch (measured up to ~40% deviation at
/// 100 iterations); at 500 iterations every segment stays within 10% of its
/// rest length over a 50 s simulation (same tolerance as the t18 solver test).
const PENDULUM_ITERATIONS: usize = 500;

/// Build the 50-link pendulum (same setup as the t18 solver tests):
///
/// ```text
///   body 0    — fixed anchor (mass 0)
///   body 1-48 — links (mass 1), unit cubes
///   body 49   — heavy end ball (mass 50,000), rendered as a larger sphere
/// ```
///
/// The whole chain is tilted 30° about Z, so the ball swings on release.
/// Adjacent bodies are joined by linear-only infinite-stiffness joints
/// (`stiffness_ang = 0.0`, so the links rotate and swing freely). Spawns one
/// mesh per body and one line segment per joint, and registers the solver as
/// the [`SolverResource`].
pub fn build_pendulum(world: &mut World) {
    const N: usize = 50;
    const TILT: f32 = 30.0 * std::f32::consts::PI / 180.0;
    const MASS_RATIO: f32 = 50_000.0;

    // --- solver setup (mirrors the t18 pendulum construction) ---
    let tilt = SolverQuat::from_axis_angle(to_solver_vec3(Vec3::Z), TILT);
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
        let mut body = RigidBody::new(
            to_solver_vec3(Vec3::new(1.0, 1.0, 1.0)),
            density,
            0.5,
            to_solver_vec3(pos),
            to_solver_vec3(Vec3::ZERO),
        );
        body.orientation = tilt;
        bodies.push(body);
    }

    // Linear-only infinite-stiffness joint: the centers stay 1 unit apart
    // while the links rotate freely (no angular stiffness, no fracture).
    let r_a = to_solver_vec3(Vec3::new(0.0, -0.5, 0.0));
    let r_b = to_solver_vec3(Vec3::new(0.0, 0.5, 0.0));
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
    solver.iterations = PENDULUM_ITERATIONS;
    // Capture each body's initial position (in Bevy glam) before moving the
    // solver into the resource — the resource owns the solver from here on.
    let initial_positions: Vec<Vec3> =
        solver.bodies.iter().map(|b| to_bevy_vec3(b.position)).collect();
    world.insert_resource(SolverResource {
        solver,
        accumulator: 0.0,
    });

    // --- one mesh per body, in lockstep with the solver's body list ---
    let box_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))
    };
    // The heavy end ball is rendered as a larger sphere so it reads as
    // visibly heavier than the unit-cube links (visual only — the solver
    // body stays a unit cube).
    let ball_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Sphere { radius: 0.75 }))
    };
    // Distinct colors per part so the chain is easy to read on screen.
    let body_color = |idx: usize| -> Color {
        if idx == 0 {
            // Fixed anchor.
            Color::srgb(0.35, 0.35, 0.4)
        } else if idx == N - 1 {
            // Heavy end ball: dark bronze.
            Color::srgb(0.55, 0.35, 0.15)
        } else {
            // Links — same color as the C++ demo bodies.
            Color::srgb(0.8, 0.84, 0.9)
        }
    };
    for (idx, position) in initial_positions.iter().enumerate() {
        let mesh = if idx == N - 1 {
            ball_mesh.clone()
        } else {
            box_mesh.clone()
        };
        let material = {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            materials.add(StandardMaterial {
                base_color: body_color(idx),
                ..Default::default()
            })
        };
        world.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            BodyHandle { solver_id: idx },
            Transform::from_translation(*position),
        ));
    }

    // --- one line segment per joint ---
    // The line mesh is a unit segment along local +Y (from (0,0,0) to
    // (0,1,0)); the `update_joint_lines` system aligns and scales it between
    // the connected bodies each frame. A fixed normal attribute is required:
    // without it the PBR pipeline sees world_normal = (0, 0, 0) and
    // `normalize` produces NaN lighting.
    let line_mesh = {
        let mut mesh = Mesh::from(Segment3d::new(Vec3::ZERO, Vec3::Y));
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![Vec3::Z, Vec3::Z]);
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(mesh)
    };
    let line_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.75, 0.0, 0.0),
            ..Default::default()
        })
    };
    for i in 0..N - 1 {
        world.spawn((
            Mesh3d(line_mesh.clone()),
            MeshMaterial3d(line_material.clone()),
            JointHandle { body_a: i, body_b: i + 1 },
            Transform::default(),
        ));
    }
}
