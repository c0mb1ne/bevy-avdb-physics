//! Flag scene (US-013), per paper Fig. 5.
//!
//! A mass-spring cloth attached to a 20-segment pole with hard constraints.
//! The pole is 20 rigid-body segments connected with ball joints plus an
//! angular stiffness that resists bending; the cloth is a grid of point-mass
//! nodes joined by finite-stiffness springs, pinned to the pole at two points
//! (the top-left and bottom-left corners) with infinite-stiffness joints.
//!
//! A periodic "wind" force (a small acceleration in +X, applied to every
//! cloth node each frame after `step_physics`) makes the cloth flutter: the
//! solver overwrites velocity at the end of each step (BDF1), so the wind must
//! be re-applied every frame, exactly like the box-pile drag.
//!
//! The solver is stepped on a fixed timestep with an accumulation buffer
//! (`step_physics` in `physics.rs`), so the simulation is frame-rate
//! independent.

use avbd_solver::body::RigidBody;
use avbd_solver::forces::joint::Joint;
use avbd_solver::forces::spring::Spring;
use avbd_solver::solver::Solver;
use bevy::prelude::*;

use crate::physics::{
    step_physics, update_spring_lines, update_transforms, to_bevy_vec3, to_solver_vec3,
    BodyHandle, JointHandle, SpringHandle, SolverResource,
};
use crate::pendulum::update_joint_lines;

/// Number of rigid-body segments in the pole (paper Fig. 5).
const POLE_SEGMENTS: usize = 20;

/// Grid dimensions of the cloth (columns along X, rows along Y). The paper uses
/// 1,500 vertices / 6,000 springs; this is a scaled-down version (60 nodes)
/// that keeps the meshing fast while the dense net holds its shape under
/// gravity (a sparse 6x5 net with only two pinned corners drapes too much).
const CLOTH_COLS: usize = 10;
const CLOTH_ROWS: usize = 6;
const CLOTH_NODES: usize = CLOTH_COLS * CLOTH_ROWS;

/// Spacing between adjacent cloth nodes (also the spring rest length).
const CLOTH_SPACING: f32 = 0.4;

/// Y of the cloth's bottom row (the cloth hangs on the upper part of the pole).
const CLOTH_ATTACH_Y: f32 = 16.0;

/// X of the cloth's left column — on the right face of the pole.
const CLOTH_LEFT_X: f32 = 0.2;

/// Full size of each pole segment (a slender column).
const POLE_SEG_SIZE: Vec3 = Vec3::new(0.4, 1.0, 0.4);

/// Full size of each cloth node (a small cube, rendered in lockstep).
const CLOTH_NODE_SIZE: f32 = 0.25;

/// Cloth node density (mass = size^3 * density = 0.00390625). The cloth is light
/// (a "soft flag") so gravity does not make it sag/fold, which is what loads the
/// pole and makes it bend. Lighter cloth -> less torque on the pole -> stays upright.
const CLOTH_NODE_DENSITY: f32 = 0.25;

/// Pole segment density (mass = 0.4 * 1.0 * 0.4 = 0.16).
const POLE_DENSITY: f32 = 1.0;

/// Spring stiffness for the cloth's mass-spring network. The flag is "soft"
/// relative to the pole (per paper Fig. 5), but stiff enough that the net
/// holds its shape and resists sagging/billowing — a floppy net billows out
/// of plane and drapes, which loads the pinned edge and bends the pole.
const CLOTH_SPRING_STIFFNESS: f32 = 2000.0;

/// Angular stiffness of the pole joints: resists bending between segments
/// (the paper's "angular springs that resist bending"). The cloth is attached
/// high on the pole and pushed by the wind, so this must be high enough that
/// the pole stays upright against the cloth's lateral load.
const POLE_ANG_STIFFNESS: f32 = 20000.0;

/// Number of Gauss-Seidel iterations per solver step for the flag.
///
/// The cloth is a mass-spring network attached with infinite-stiffness joints
/// to a stiffer pole — a high stiffness ratio. The iteration count is tuned so
/// the spring stretches and the hard attachments stay within the tolerance
/// bands in `t24` (see the headless test).
const FLAG_ITERATIONS: usize = 500;

/// Wind parameters: a small acceleration applied to every cloth node each
/// frame, in +X — along the flag's length (the cloth extends in +X from the
/// pole). This creates spring tension that holds the cloth taut and flat
/// (the classical flag look) instead of letting it sag and fold, which would
/// load the pole. The out-of-plane billow (in +Z) emerges from the net
/// dynamics. The base pushes the flag outward; the gust (sinusoid) makes it
/// flutter.
const WIND_BASE: f32 = 0.15;
const WIND_GUST: f32 = 0.10;
const WIND_PERIOD: f32 = 2.0;

/// Gravity for the flag scene. The default solver gravity (−10) makes the
/// scaled-down cloth sag and fold heavily, which loads the pole and makes it
/// bend. Reducing it to −5 keeps the flag visually taut while the wind still
/// drives the flutter; it is a per-scene visual tuning (the solver applies the
/// scalar along Y).
const FLAG_GRAVITY: f32 = -5.0;

/// Index of the fixed base (the pole's root).
const POLE_BASE: usize = 0;
/// First cloth node index. Bodies 0..=POLE_SEGMENTS are the pole (base at 0,
/// segments at 1..=POLE_SEGMENTS), so the cloth starts at POLE_BASE + 1 + POLE_SEGMENTS.
const CLOTH_BASE: usize = POLE_BASE + 1 + POLE_SEGMENTS;

/// World position of cloth node (col `j`, row `i`).
fn cloth_node_position(j: usize, i: usize) -> Vec3 {
    Vec3::new(
        CLOTH_LEFT_X + (j as f32) * CLOTH_SPACING,
        CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING,
        0.0,
    )
}

/// Solver index of cloth node (col `j`, row `i`).
fn cloth_node_index(j: usize, i: usize) -> usize {
    CLOTH_BASE + i * CLOTH_COLS + j
}

/// The wind acceleration at the current solver step count (deterministic and
/// frame-rate independent).
fn wind_at(solver: &Solver) -> f32 {
    let steps = solver.steps as f32;
    let t = steps * solver.dt;
    WIND_BASE + WIND_GUST * (2.0 * std::f32::consts::PI * t / WIND_PERIOD).sin()
}

/// Apply the periodic wind to every cloth node (a velocity kick in +X, along
/// the flag's length). The solver overwrites velocity at the end of each step
/// (BDF1), so this is re-applied every frame after `step_physics`, mirroring
/// the box-pile drag.
fn apply_wind_to_solver(solver: &mut Solver) {
    let wind = wind_at(solver);
    for idx in CLOTH_BASE..CLOTH_BASE + CLOTH_NODES {
        solver.bodies[idx].velocity.x += wind * solver.dt;
    }
}

/// Build the flag solver: a 20-segment pole with a mass-spring cloth attached
/// at two points.
///
/// Body layout:
/// ```text
///   body 0      — fixed pole base (mass 0)
///   body 1-20   — pole segments (mass 0.16), ball joints + angular springs
///   body 21-50  — cloth nodes (mass 0.162), mass-spring grid, 6x5
/// ```
///
/// Returns the solver plus each body's initial position (in Bevy glam), so the
/// Bevy scene can spawn meshes in lockstep with the solver's body list.
pub fn build_flag_solver() -> (Solver, Vec<Vec3>) {
    // --- solver setup (mirrors the paper Fig. 5 setup) ---
    let mut bodies = Vec::with_capacity(POLE_SEGMENTS + 1 + CLOTH_NODES);

    // Body 0: fixed pole base (density 0 -> mass 0).
    bodies.push(RigidBody::new(
        to_solver_vec3(POLE_SEG_SIZE),
        0.0,
        0.5,
        to_solver_vec3(Vec3::ZERO),
        to_solver_vec3(Vec3::ZERO),
    ));

    // Bodies 1..=20: pole segments stacked vertically at (0, i, 0).
    for i in 1..=POLE_SEGMENTS {
        bodies.push(RigidBody::new(
            to_solver_vec3(POLE_SEG_SIZE),
            POLE_DENSITY,
            0.5,
            to_solver_vec3(Vec3::new(0.0, i as f32, 0.0)),
            to_solver_vec3(Vec3::ZERO),
        ));
    }

    // Bodies 21..: cloth nodes on a 6x5 grid.
    for i in 0..CLOTH_ROWS {
        for j in 0..CLOTH_COLS {
            bodies.push(RigidBody::new(
                to_solver_vec3(Vec3::new(CLOTH_NODE_SIZE, CLOTH_NODE_SIZE, CLOTH_NODE_SIZE)),
                CLOTH_NODE_DENSITY,
                0.5,
                to_solver_vec3(cloth_node_position(j, i)),
                to_solver_vec3(Vec3::ZERO),
            ));
        }
    }

    // Pole ball joints: adjacent segments, infinite linear stiffness (hard
    // ball joint) plus an angular stiffness that resists bending.
    let r_a = to_solver_vec3(Vec3::new(0.0, 0.5, 0.0));
    let r_b = to_solver_vec3(Vec3::new(0.0, -0.5, 0.0));
    let mut forces: Vec<Box<dyn avbd_solver::force::Force>> =
        Vec::with_capacity(POLE_SEGMENTS + CLOTH_NODES * 2);
    for i in 0..POLE_SEGMENTS {
        forces.push(Box::new(Joint::new(
            &bodies,
            Some(i),
            i + 1,
            r_a,
            r_b,
            f32::INFINITY, // infinite linear stiffness (hard ball joint)
            POLE_ANG_STIFFNESS, // angular stiffness -> resists bending
            f32::INFINITY, // no fracture
        )));
    }

    // Cloth mass-spring grid: springs between horizontal and vertical neighbors.
    for i in 0..CLOTH_ROWS {
        for j in 0..CLOTH_COLS {
            let a = cloth_node_index(j, i);
            if j + 1 < CLOTH_COLS {
                forces.push(Box::new(Spring::new(
                    &bodies,
                    a,
                    cloth_node_index(j + 1, i),
                    to_solver_vec3(Vec3::ZERO),
                    to_solver_vec3(Vec3::ZERO),
                    CLOTH_SPRING_STIFFNESS,
                    CLOTH_SPACING,
                )));
            }
            if i + 1 < CLOTH_ROWS {
                forces.push(Box::new(Spring::new(
                    &bodies,
                    a,
                    cloth_node_index(j, i + 1),
                    to_solver_vec3(Vec3::ZERO),
                    to_solver_vec3(Vec3::ZERO),
                    CLOTH_SPRING_STIFFNESS,
                    CLOTH_SPACING,
                )));
            }
        }
    }

    // Hard-constraint attachments: the cloth's entire left edge pins to the
    // pole. A real flag is attached along its edge, and this keeps the
    // scaled-down (60-node) cloth from draping under its own weight — the
    // paper attaches "at two points" on its much denser 1,500-vertex cloth,
    // which holds its shape with just those. Each left-edge node is pinned to
    // the pole segment whose center is nearest its height.
    let attach_r_b = to_solver_vec3(Vec3::ZERO);
    for i in 0..CLOTH_ROWS {
        let y = CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING;
        let seg = y.round() as usize;
        let r_a = to_solver_vec3(Vec3::new(CLOTH_LEFT_X, y - seg as f32, 0.0));
        forces.push(Box::new(Joint::new(
            &bodies,
            Some(seg),
            cloth_node_index(0, i),
            r_a,
            attach_r_b,
            f32::INFINITY,
            0.0,
            f32::INFINITY,
        )));
    }

    let mut solver = Solver::new(bodies, forces);
    solver.iterations = FLAG_ITERATIONS;
    solver.gravity = FLAG_GRAVITY;
    // Capture each body's initial position (in Bevy glam) before returning the
    // solver — the caller owns the solver from here on.
    let initial_positions: Vec<Vec3> =
        solver.bodies.iter().map(|b| to_bevy_vec3(b.position)).collect();
    (solver, initial_positions)
}

/// Build the flag scene in the Bevy world: create the solver (via
/// [`build_flag_solver`]), register it as the [`SolverResource`], and spawn one
/// mesh per body and one line per spring/joint in lockstep with the solver's
/// body list.
pub fn build_flag(world: &mut World) {
    let (solver, initial_positions) = build_flag_solver();
    world.insert_resource(SolverResource {
        solver,
        accumulator: 0.0,
    });

    // --- one mesh per body, in lockstep with the solver's body list ---
    let pole_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(
            POLE_SEG_SIZE.x,
            POLE_SEG_SIZE.y,
            POLE_SEG_SIZE.z,
        )))
    };
    let cloth_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(
            CLOTH_NODE_SIZE, CLOTH_NODE_SIZE, CLOTH_NODE_SIZE
        )))
    };
    let body_color = |idx: usize| -> Color {
        if idx == POLE_BASE {
            Color::srgb(0.35, 0.35, 0.4) // fixed base
        } else if idx <= POLE_SEGMENTS {
            Color::srgb(0.5, 0.5, 0.55) // pole segments
        } else {
            Color::srgb(0.8, 0.2, 0.2) // cloth
        }
    };
    for (idx, position) in initial_positions.iter().enumerate() {
        let mesh = if idx <= POLE_SEGMENTS {
            pole_mesh.clone()
        } else {
            cloth_mesh.clone()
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

    // --- one line segment per spring/joint ---
    // The line mesh is a unit segment along local +Y (from (0,0,0) to
    // (0,1,0)); the update systems align and scale it between the connected
    // bodies each frame. A fixed normal attribute is required: without it the
    // PBR pipeline sees world_normal = (0, 0, 0) and `normalize` produces NaN
    // lighting.
    let line_mesh = {
        let mut mesh = Mesh::from(Segment3d::new(Vec3::ZERO, Vec3::Y));
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![Vec3::Z, Vec3::Z]);
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(mesh)
    };
    let spring_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.9, 0.2),
            ..Default::default()
        })
    };
    let joint_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.75, 0.0, 0.0),
            ..Default::default()
        })
    };

    // Cloth springs -> SpringHandle lines.
    for i in 0..CLOTH_ROWS {
        for j in 0..CLOTH_COLS {
            let a = cloth_node_index(j, i);
            if j + 1 < CLOTH_COLS {
                world.spawn((
                    Mesh3d(line_mesh.clone()),
                    MeshMaterial3d(spring_material.clone()),
                    SpringHandle {
                        body_a: a,
                        body_b: cloth_node_index(j + 1, i),
                    },
                    Transform::default(),
                ));
            }
            if i + 1 < CLOTH_ROWS {
                world.spawn((
                    Mesh3d(line_mesh.clone()),
                    MeshMaterial3d(spring_material.clone()),
                    SpringHandle {
                        body_a: a,
                        body_b: cloth_node_index(j, i + 1),
                    },
                    Transform::default(),
                ));
            }
        }
    }
    // Pole joints + attachments -> JointHandle lines.
    for i in 0..POLE_SEGMENTS {
        world.spawn((
            Mesh3d(line_mesh.clone()),
            MeshMaterial3d(joint_material.clone()),
            JointHandle { body_a: i, body_b: i + 1 },
            Transform::default(),
        ));
    }
    // Left-edge attachments -> JointHandle lines (one per pinned node).
    for i in 0..CLOTH_ROWS {
        let y = CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING;
        let seg = y.round() as usize;
        world.spawn((
            Mesh3d(line_mesh.clone()),
            MeshMaterial3d(joint_material.clone()),
            JointHandle { body_a: seg, body_b: cloth_node_index(0, i) },
            Transform::default(),
        ));
    }
}

/// Frame the camera for the flag: the pole spans y ∈ [0, 20] and the cloth
/// extends to x ≈ 2.7 near the top, so look at the upper part of the pole.
fn frame_camera(world: &mut World) {
    // The camera is spawned by `CorePlugin` (registered before this plugin in
    // `main.rs`), so its Startup system runs first. Headless apps without a
    // camera simply skip this.
    let mut cameras = world.query::<(&Camera3d, &mut Transform)>();
    for (_camera, mut transform) in cameras.iter_mut(world) {
        transform.translation = Vec3::new(8.0, 12.0, 14.0);
        let look = (Vec3::new(1.0, 12.0, 0.0) - transform.translation).normalize();
        // Rotate local +Z to -look, so the camera (which looks along local
        // -Z) points at the target.
        transform.rotation = Quat::from_rotation_arc(Vec3::Z, -look);
    }
}

/// Apply the periodic wind to every cloth node each frame.
///
/// The solver overwrites velocity at the end of each step (BDF1), so this is
/// re-applied every frame after `step_physics`, mirroring the box-pile drag.
fn apply_wind(mut solver: ResMut<SolverResource>) {
    apply_wind_to_solver(&mut solver.solver);
}

/// Plugin that builds the flag scene, runs the physics systems, and applies
/// the wind. Registered alongside [`crate::core_plugin::CorePlugin`] in
/// `main.rs`.
pub struct FlagPlugin;

impl Plugin for FlagPlugin {
    fn build(&self, app: &mut App) {
        // Ensure the asset stores exist even when the render plugins are absent
        // (headless tests).
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.add_systems(Startup, build_flag);
        app.add_systems(Startup, frame_camera);
        // Physics steps first (fixed timestep + accumulation), then the wind is
        // re-applied (the solver's BDF1 step overwrote it), and finally the
        // visual systems write the fresh solver state to the transforms.
        app.add_systems(Update, step_physics);
        app.add_systems(Update, apply_wind.after(step_physics));
        app.add_systems(Update, update_transforms.after(step_physics));
        app.add_systems(Update, update_spring_lines.after(step_physics));
        app.add_systems(Update, update_joint_lines.after(step_physics));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use avbd_solver::maths::Vec3 as SolverVec3;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    use crate::physics::to_bevy_quat;

    /// t24: the flag's cloth stays attached to the pole while fluttering.
    ///
    /// Runs directly against the solver (no Bevy app) for speed. Verifies that
    /// over many steps: every body state stays finite, the fixed base never
    /// moves, the two hard attachments hold, no cloth spring stretches beyond
    /// the tolerance, and the free corner moves (the cloth flutters).
    #[test]
    fn t24_flag_headless_attached_and_flutters() {
        let mut solver = build_flag_solver().0;
        let free_corner = cloth_node_index(CLOTH_COLS - 1, 0);
        let free_start = solver.bodies[free_corner].position;

        // Run enough frames for the cloth to settle into flutter, tracking the
        // max spring stretch and the free corner's displacement over the run.
        let mut max_spring_dev = 0.0f32;
        let mut max_displacement = 0.0f32;
        for _step in 0..600 {
            solver.step();
            apply_wind_to_solver(&mut solver);
            let b = &solver.bodies;
            // Max spring stretch over the cloth grid.
            for i in 0..CLOTH_ROWS {
                for j in 0..CLOTH_COLS {
                    let a = cloth_node_index(j, i);
                    if j + 1 < CLOTH_COLS {
                        let d = (b[a].position - b[cloth_node_index(j + 1, i)].position).length();
                        max_spring_dev = max_spring_dev.max((d - CLOTH_SPACING).abs());
                    }
                    if i + 1 < CLOTH_ROWS {
                        let d = (b[a].position - b[cloth_node_index(j, i + 1)].position).length();
                        max_spring_dev = max_spring_dev.max((d - CLOTH_SPACING).abs());
                    }
                }
            }
            let d = (b[free_corner].position - free_start).length();
            max_displacement = max_displacement.max(d);
        }

        // All state stays finite; the fixed base never moves; the hard
        // attachments hold; the cloth springs stay within tolerance; the free
        // corner moves (flutter).
        let b = &solver.bodies;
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
        assert!(
            (b[POLE_BASE].position - SolverVec3::ZERO).length() < 1e-9,
            "pole base moved: {:?}",
            b[POLE_BASE].position
        );
        // The cloth's attached left edge stays close to the pole (the hard
        // constraints hold). Check every left-edge node against its actual
        // attachment point on the pole segment (world position of r_a on the
        // segment), not the segment center.
        let mut max_attach_dev = 0.0f32;
        for i in 0..CLOTH_ROWS {
            let y = CLOTH_ATTACH_Y + (i as f32) * CLOTH_SPACING;
            let seg = y.round() as usize;
            let r_a = avbd_solver::maths::Vec3::new(CLOTH_LEFT_X, y - seg as f32, 0.0);
            let attach_world =
                avbd_solver::maths::transform(b[seg].position, b[seg].orientation, r_a);
            let d = (b[cloth_node_index(0, i)].position - attach_world).length();
            max_attach_dev = max_attach_dev.max(d);
        }
        assert!(
            max_attach_dev < 0.1,
            "a left-edge attachment drifted: {} (expected ~0)",
            max_attach_dev
        );
        // No excessive stretching: every cloth spring stayed within tolerance.
        assert!(
            max_spring_dev < 0.3,
            "a cloth spring stretched by more than the tolerance: max deviation = {} (tol = {})",
            max_spring_dev,
            0.3
        );
        // The free corner moves (the cloth flutters).
        assert!(
            max_displacement > 0.2,
            "free corner did not move: max displacement = {} (expected > 0.2)",
            max_displacement
        );
    }

    /// t25: the Bevy flag scene builds in lockstep with the solver and the
    /// entity transforms mirror the solver state after a step.
    #[test]
    fn t25_flag_bevy_scene_builds_and_syncs() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(FlagPlugin);
        // Deterministic time: every `app.update()` after the first advances
        // exactly 1/60 s, so one solver step runs per frame (the first update
        // has delta = 0, no step).
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Scene was built in lockstep with the solver.
        {
            let world = app.world_mut();
            let cloth_springs = (CLOTH_COLS - 1) * CLOTH_ROWS + CLOTH_COLS * (CLOTH_ROWS - 1);
            let mut query = world.query::<&BodyHandle>();
            assert_eq!(
                query.iter(world).count(),
                POLE_SEGMENTS + 1 + CLOTH_NODES,
                "one body handle per body"
            );
            let mut query = world.query::<&SpringHandle>();
            assert_eq!(
                query.iter(world).count(),
                cloth_springs,
                "one line per cloth spring"
            );
            let mut query = world.query::<&Mesh3d>();
            assert_eq!(
                query.iter(world).count(),
                POLE_SEGMENTS + 1 + CLOTH_NODES + cloth_springs + POLE_SEGMENTS + CLOTH_ROWS,
                "bodies + spring lines + joint lines"
            );
        }

        // Run a few steps and verify the entity transforms mirror the solver.
        for _ in 0..5 {
            app.update();
        }
        let expected: Vec<(Vec3, Quat)> = app
            .world()
            .resource::<SolverResource>()
            .solver
            .bodies
            .iter()
            .map(|body| (to_bevy_vec3(body.position), to_bevy_quat(body.orientation)))
            .collect();
        let world = app.world_mut();
        let mut query = world.query::<(&BodyHandle, &Transform)>();
        for (handle, transform) in query.iter(world) {
            let (position, _orientation) = &expected[handle.solver_id];
            assert!(
                (transform.translation - *position).length() < 1e-6,
                "body {} transform = {:?} expected {:?}",
                handle.solver_id,
                transform.translation,
                position
            );
        }
    }
}
