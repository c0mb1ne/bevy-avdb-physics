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
use avbd_solver::forces::spring::Spring;
use avbd_solver::solver::Solver;
use bevy::prelude::*;

use crate::physics::{
    BodyHandle, SolverResource, SpringHandle, to_bevy_vec3, to_solver_vec3,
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
