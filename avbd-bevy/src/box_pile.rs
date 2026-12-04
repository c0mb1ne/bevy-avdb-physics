//! Box pile scene + drag interaction (US-027).
//!
//! A fixed ground slab, a pyramid of 14 unit-cube boxes (3×3 / 2×2 / 1×1
//! layers), and a ball dropped from rest at (0, 4, 0). The ball visibly
//! collides with the pile and settles on top of it.
//!
//! Mouse-drag interaction:
//! - Left mouse button down on a body: the cursor ray is ray-cast against
//!   every dynamic body's OBB with [`Solver::pick`]; the first hit body starts
//!   being dragged.
//! - While the button is held: the body's velocity is driven toward the
//!   intersection of the cursor ray with the plane through the body's center
//!   (perpendicular to the ray), so the body follows the cursor.
//! - Left mouse button up: the drag ends.
//!
//! The solver overwrites velocity at the end of each step (BDF1), so the drag
//! velocity must be re-applied every frame: [`apply_drag_velocity`] runs after
//! `step_physics` and before `update_transforms`.

use avbd_solver::body::RigidBody;
use avbd_solver::solver::Solver;
use bevy::input::{mouse::MouseButtonInput, ButtonState};
use bevy::prelude::*;

use crate::physics::{
    step_physics, update_transforms, to_bevy_vec3, to_solver_vec3, BodyHandle, SolverResource,
};

/// Index of the ball body (the last body in the pile).
const BALL_BODY: usize = 15;

/// Proportional gain of the drag: velocity = (target - position) * K.
/// With K = 10 the body covers roughly one-sixth of the remaining distance per
/// solver step, so it follows the cursor snappily and eases to rest on it.
const DRAG_GAIN: f32 = 10.0;

/// Build the box pile scene:
///
/// ```text
///   body 0     — fixed ground (mass 0), top face at y = 0
///   body 1-9    — 3×3 cube layer at y = 0.5 (x, z ∈ {-1, 0, 1})
///   body 10-13  — 2×2 cube layer at y = 1.5 (x, z ∈ {-0.5, 0.5})
///   body 14     — top cube at (0, 2.5, 0)
///   body 15     — ball (unit-cube body, rendered as a sphere), dropped from
///                 rest at (0, 4.0, 0) directly above the top cube
/// ```
///
/// Spawns one mesh per body in lockstep with the solver's body list and
/// registers the solver as the [`SolverResource`].
pub fn build_box_pile(world: &mut World) {
    // --- solver setup ---
    let cube_size = to_solver_vec3(Vec3::new(1.0, 1.0, 1.0));
    let mut bodies: Vec<RigidBody> = Vec::with_capacity(BALL_BODY + 1);

    // Body 0: fixed ground (density 0 -> mass 0), top face at y = 0.
    bodies.push(RigidBody::new(
        to_solver_vec3(Vec3::new(20.0, 0.5, 20.0)),
        0.0,
        0.5,
        to_solver_vec3(Vec3::new(0.0, -0.25, 0.0)),
        to_solver_vec3(Vec3::ZERO),
    ));

    // Bodies 1..15: pyramid of unit cubes (density 1). Each layer of `n`
    // cubes spans x, z = -(n-1)/2 .. (n-1)/2, so the layers rest face to
    // face (y = 0.5 / 1.5 / 2.5).
    for (n, y) in [(3, 0.5), (2, 1.5), (1, 2.5)] {
        for i in 0..n {
            for j in 0..n {
                let x = i as f32 - (n - 1) as f32 / 2.0;
                let z = j as f32 - (n - 1) as f32 / 2.0;
                bodies.push(RigidBody::new(
                    cube_size,
                    1.0,
                    0.5,
                    to_solver_vec3(Vec3::new(x, y, z)),
                    to_solver_vec3(Vec3::ZERO),
                ));
            }
        }
    }

    // Body 15: the ball — a unit-cube body (rendered as a sphere), dropped
    // from rest at (0, 4.0, 0) directly above the top cube.
    bodies.push(RigidBody::new(
        cube_size,
        1.0,
        0.5,
        to_solver_vec3(Vec3::new(0.0, 4.0, 0.0)),
        to_solver_vec3(Vec3::ZERO),
    ));

    let solver = Solver::new(bodies, vec![]);
    // Capture each body's initial position (in Bevy glam) before moving the
    // solver into the resource — the resource owns the solver from here on.
    let initial_positions: Vec<Vec3> =
        solver.bodies.iter().map(|b| to_bevy_vec3(b.position)).collect();
    world.insert_resource(SolverResource {
        solver,
        accumulator: 0.0,
    });

    // --- one mesh per body, in lockstep with the solver's body list ---
    let cube_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))
    };
    let ground_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(20.0, 0.5, 20.0)))
    };
    // The ball is rendered as a sphere so it reads as a ball (the solver
    // body stays a unit cube).
    let ball_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Sphere { radius: 0.5 }))
    };
    // Distinct colors per part so the pile is easy to read on screen.
    let body_color = |idx: usize| -> Color {
        match idx {
            0 => Color::srgb(0.45, 0.45, 0.5), // ground
            BALL_BODY => Color::srgb(0.9, 0.5, 0.2), // ball: orange
            _ => {
                // Layer index: 1-9 bottom, 10-13 middle, 14 top.
                let layer = if idx <= 9 { 0 } else if idx <= 13 { 1 } else { 2 };
                match layer {
                    0 => Color::srgb(0.8, 0.84, 0.9),
                    1 => Color::srgb(0.55, 0.7, 0.9),
                    _ => Color::srgb(0.35, 0.55, 0.9),
                }
            }
        }
    };
    for (idx, position) in initial_positions.iter().enumerate() {
        let mesh = if idx == 0 {
            ground_mesh.clone()
        } else if idx == BALL_BODY {
            ball_mesh.clone()
        } else {
            cube_mesh.clone()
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
}

/// Frame the camera for the box pile: the pile spans x, z ∈ [-1.5, 1.5] and
/// the ball drops from y = 4, so look at (0, 1.5, 0) from (0, 4, 10) with the
/// 45° fov set by `CorePlugin`.
fn frame_camera(world: &mut World) {
    // The camera is spawned by `CorePlugin` (registered before this plugin in
    // `main.rs`), so its Startup system runs first. Headless apps without a
    // camera simply skip this.
    let mut cameras = world.query::<(&Camera3d, &mut Transform)>();
    for (_camera, mut transform) in cameras.iter_mut(world) {
        transform.translation = Vec3::new(0.0, 4.0, 10.0);
        let look = (Vec3::new(0.0, 1.5, 0.0) - transform.translation).normalize();
        // Rotate local +Z to -look, so the camera (which looks along local
        // -Z) points at the target.
        transform.rotation = Quat::from_rotation_arc(Vec3::Z, -look);
    }
}

/// Tracks an in-progress drag: the body being dragged and the world-space
/// target for its center.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct DragState {
    /// Index of the body currently being dragged (`None` when idle).
    pub body: Option<usize>,
    /// World-space target for the dragged body's center.
    pub target: Vec3,
}

/// The last known cursor position in window logical pixels (`None` until the
/// first cursor-moved event).
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct MousePosition(Option<Vec2>);

/// The app's single camera: fov, aspect ratio, and world-space transform. The
/// data is copied out so the query's borrow of the world ends before the
/// caller uses the query again.
fn camera_data(camera: &mut Query<(&Camera3d, &Projection, &Transform)>) -> (f32, f32, Quat, Vec3) {
    let (_camera, projection, transform) = camera
        .iter()
        .next()
        .expect("picking requires exactly one camera");
    let (fov, aspect) = match projection {
        Projection::Perspective(p) => (p.fov, p.aspect_ratio),
        _ => panic!("picking requires a perspective projection"),
    };
    (fov, aspect, transform.rotation, transform.translation)
}

/// The window's logical pixel size, copied out so the query's borrow of the
/// world ends before the caller uses the query again.
fn window_size(window: &mut Query<&Window>) -> (f32, f32) {
    let window = window.iter().next().expect("picking requires exactly one window");
    (window.width(), window.height())
}

/// Compute the world-space pick ray for a screen position: the origin is the
/// camera position and the direction is the camera rotation applied to the
/// view-space ray through that pixel.
///
/// Bevy 0.20 projects with the Y-up, reverse-Z convention
/// (`perspective_infinite_reverse`), so a pixel (px, py) in a w×h window
/// (py measured from the top) maps to NDC:
///
/// ```text
/// ndc.x =  2 * px / w - 1
/// ndc.y = 1 - 2 * py / h
/// ```
///
/// and the view-space ray direction is `(ndc.x * aspect / cot, ndc.y / cot,
/// -1)` normalized, where `cot = 1 / tan(fov / 2)`.
fn pick_ray(
    camera: &mut Query<(&Camera3d, &Projection, &Transform)>,
    window: &mut Query<&Window>,
    position: Vec2,
) -> (Vec3, Vec3) {
    let (fov, aspect, rotation, translation) = camera_data(camera);
    let (w, h) = window_size(window);
    let cot = 1.0 / (fov / 2.0).tan();
    let ndc_x = 2.0 * position.x / w - 1.0;
    let ndc_y = 1.0 - 2.0 * position.y / h;
    let view_dir = Vec3::new(ndc_x * aspect / cot, ndc_y / cot, -1.0).normalize();
    (translation, rotation * view_dir)
}

/// Project a world-space point to screen pixels for the app's single camera,
/// using the same convention as the render pipeline (Y-up NDC, reverse Z), so
/// a ray built from these pixels by [`pick_ray`] passes through the point.
///
/// Test-only: it runs the camera/window queries against a `&mut World`
/// directly. Systems use the `Query` parameters instead, since a system
/// cannot mix `&mut World` with other world-access parameters.
#[allow(dead_code)]
fn world_to_screen(world: &mut World, point: Vec3) -> Vec2 {
    let (fov, aspect, rotation, translation) = {
        let (_camera, projection, transform) = world
            .query::<(&Camera3d, &Projection, &Transform)>()
            .single(world)
            .expect("picking requires exactly one camera");
        let (fov, aspect) = match projection {
            Projection::Perspective(p) => (p.fov, p.aspect_ratio),
            _ => panic!("picking requires a perspective projection"),
        };
        (fov, aspect, transform.rotation, transform.translation)
    };
    let (w, h) = {
        let window = world
            .query::<&Window>()
            .single(world)
            .expect("picking requires exactly one window");
        (window.width(), window.height())
    };
    let cot = 1.0 / (fov / 2.0).tan();
    let view = rotation.conjugate() * (point - translation);
    let ndc_x = (view.x / -view.z) * cot / aspect;
    let ndc_y = (view.y / -view.z) * cot;
    Vec2::new(
        (ndc_x + 1.0) / 2.0 * w,
        (1.0 - ndc_y) / 2.0 * h,
    )
}

/// Record the last cursor position (logical pixels).
fn update_mouse_position(mut mouse: ResMut<MousePosition>, mut events: MessageReader<CursorMoved>) {
    for event in events.read() {
        mouse.0 = Some(event.position);
    }
}

/// Start dragging the body under the cursor (left mouse button down).
///
/// The ray is built from the last cursor position (or the window center if the
/// cursor has not moved yet) and ray-cast against every dynamic body's OBB
/// with [`Solver::pick`]. The drag target is the ray's intersection with the
/// plane through the hit body's center, perpendicular to the ray.
fn on_mouse_down(
    mut drag: ResMut<DragState>,
    mouse: Res<MousePosition>,
    solver: Res<SolverResource>,
    mut events: MessageReader<MouseButtonInput>,
    mut camera: Query<(&Camera3d, &Projection, &Transform)>,
    mut window: Query<&Window>,
) {
    for event in events.read() {
        if event.button != MouseButton::Left || event.state != ButtonState::Pressed {
            continue;
        }
        let position = mouse.0.unwrap_or_else(|| {
            let (w, h) = window_size(&mut window);
            Vec2::new(w / 2.0, h / 2.0)
        });
        let (origin, dir) = pick_ray(&mut camera, &mut window, position);
        if let Some(hit) = solver.solver.pick(to_solver_vec3(origin), to_solver_vec3(dir)) {
            drag.body = Some(hit.body);
            drag.target = ray_plane_target(origin, dir, &solver.solver.bodies[hit.body]);
        }
    }
}

/// While dragging, recompute the drag target from the current cursor
/// position: the ray's intersection with the plane through the body's center.
fn update_drag_target(
    mut drag: ResMut<DragState>,
    solver: Res<SolverResource>,
    mut events: MessageReader<CursorMoved>,
    mut camera: Query<(&Camera3d, &Projection, &Transform)>,
    mut window: Query<&Window>,
) {
    if drag.body.is_none() {
        return;
    }
    for event in events.read() {
        let (origin, dir) = pick_ray(&mut camera, &mut window, event.position);
        let body = &solver.solver.bodies[drag.body.unwrap()];
        drag.target = ray_plane_target(origin, dir, body);
    }
}

/// End the drag (left mouse button up).
fn on_mouse_up(mut drag: ResMut<DragState>, mut events: MessageReader<MouseButtonInput>) {
    for event in events.read() {
        if event.button == MouseButton::Left && event.state == ButtonState::Released {
            drag.body = None;
        }
    }
}

/// While a body is being dragged, drive its velocity toward the drag target so
/// it follows the cursor. The solver overwrites velocity at the end of each
/// step (BDF1), so this is re-applied every frame.
fn apply_drag_velocity(mut solver: ResMut<SolverResource>, drag: Res<DragState>) {
    if let Some(body_id) = drag.body {
        let body = &mut solver.solver.bodies[body_id];
        let center = to_bevy_vec3(body.position);
        body.velocity = to_solver_vec3((drag.target - center) * DRAG_GAIN);
    }
}

/// Intersection of `ray` (origin, unit direction) with the plane through the
/// body's center, perpendicular to the ray — the drag target.
fn ray_plane_target(origin: Vec3, dir: Vec3, body: &RigidBody) -> Vec3 {
    let center = to_bevy_vec3(body.position);
    let t = (center - origin).dot(dir);
    origin + dir * t
}

/// Plugin that builds the box pile scene, runs the physics systems, and wires
/// mouse-drag interaction. Registered alongside [`crate::core_plugin::CorePlugin`]
/// in `main.rs`.
pub struct BoxPilePlugin;

impl Plugin for BoxPilePlugin {
    fn build(&self, app: &mut App) {
        // Ensure the asset stores exist even when the render plugins are absent
        // (headless tests).
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        // Drag state (headless tests build their own app; the resources must
        // exist for the systems that read them).
        app.init_resource::<DragState>();
        app.init_resource::<MousePosition>();
        // The drag systems read cursor/mouse messages. In the real app these
        // are registered by WindowPlugin/InputPlugin; `add_message` is
        // idempotent, and headless tests need them too.
        app.add_message::<CursorMoved>();
        app.add_message::<MouseButtonInput>();
        app.add_systems(Startup, build_box_pile);
        app.add_systems(Startup, frame_camera);
        // Mouse input systems: the position is recorded before the button
        // handlers read it, so a click in the same frame as a move uses the
        // fresh position.
        app.add_systems(Update, update_mouse_position);
        app.add_systems(Update, on_mouse_down.after(update_mouse_position));
        app.add_systems(Update, on_mouse_up.after(update_mouse_position));
        app.add_systems(Update, update_drag_target.after(update_mouse_position));
        // Physics steps first (fixed timestep + accumulation), then the drag
        // velocity is re-applied (the solver's BDF1 step overwrote it), and
        // finally the visual systems write the fresh solver state to the
        // transforms.
        app.add_systems(Update, step_physics);
        app.add_systems(Update, apply_drag_velocity.after(step_physics).after(update_drag_target));
        app.add_systems(Update, update_transforms.after(step_physics));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use avbd_solver::maths::Vec3 as SolverVec3;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    use crate::physics::{to_bevy_vec3, BodyHandle, SolverResource};

    /// t21: the box pile plugin builds the scene in a headless app and the
    /// dropped ball collides with the pile and settles on top of it.
    #[test]
    fn t21_box_pile_headless_ball_settles_on_pile() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(crate::core_plugin::CorePlugin);
        app.add_plugins(BoxPilePlugin);
        // Deterministic time: every `app.update()` after the first advances
        // exactly 1/60 s, so one solver step runs per frame (the first update
        // has delta = 0, no step).
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Scene was built in lockstep with the solver: 16 bodies (ground +
        // 14 cubes + ball), plus the core plugin's static box.
        {
            let world = app.world_mut();
            let mut query = world.query::<&BodyHandle>();
            assert_eq!(query.iter(world).count(), 16, "one body handle per body");
            let mut query = world.query::<&Mesh3d>();
            assert_eq!(
                query.iter(world).count(),
                17,
                "16 pile meshes + 1 core static box"
            );
        }

        // Run enough frames for the ball to hit the pile and settle.
        for _ in 0..300 {
            app.update();
        }

        // All state stays finite; the fixed ground never moves; the ball
        // settles on top of the pile with the pile intact.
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
        assert!(
            (b[0].position - SolverVec3::new(0.0, -0.25, 0.0)).length() < 1e-9,
            "ground moved: {:?}",
            b[0].position
        );
        // The ball rests on the top cube: the top cube's top face is at
        // y = 3.0, so the ball's center is at ~3.5 (a hair lower with the
        // collision margin).
        assert!(
            b[15].position.y > 3.2 && b[15].position.y < 3.55,
            "ball y = {} expected ~3.5",
            b[15].position.y
        );
        // The ball comes to rest on the pile.
        assert!(
            b[15].velocity.length() < 0.1,
            "ball velocity = {:?}",
            b[15].velocity
        );
        // The pile is intact: the top cube and the base layer stayed put.
        assert!(
            (b[14].position - SolverVec3::new(0.0, 2.5, 0.0)).length() < 0.3,
            "top cube moved: {:?}",
            b[14].position
        );
        for idx in 1..=9 {
            assert!(
                (b[idx].position.y - 0.5).abs() < 0.3,
                "base cube {} y = {}",
                idx,
                b[idx].position.y
            );
        }
    }

    /// t22: dragging a body via `Solver::pick` moves it — clicking on the ball,
    /// moving the cursor to the right, and releasing drags the ball to the
    /// right.
    #[test]
    fn t22_box_pile_drag_moves_picked_body() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(crate::core_plugin::CorePlugin);
        app.add_plugins(BoxPilePlugin);
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        // The drag systems query the window entity for the resolution.
        let window_entity = app.world_mut().spawn(Window::default()).id();
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Let the pile settle so the ball rests on top of the pile.
        for _ in 0..300 {
            app.update();
        }

        // Project the ball's center to screen pixels (same convention as the
        // render pipeline), so the pick ray passes through the ball.
        let (ball_start, screen) = {
            let ball_start =
                app.world().resource::<SolverResource>().solver.bodies[BALL_BODY].position.clone();
            let world = app.world_mut();
            let screen = world_to_screen(world, to_bevy_vec3(ball_start));
            (ball_start, screen)
        };

        // Move the cursor onto the ball and press the left button.
        app.world_mut().write_message(CursorMoved {
            window: window_entity,
            position: screen,
            delta: None,
        });
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.update();

        // Drag: move the cursor 300px to the right and let the solver chase
        // the new target.
        app.world_mut().write_message(CursorMoved {
            window: window_entity,
            position: Vec2::new(screen.x + 300.0, screen.y),
            delta: None,
        });
        for _ in 0..60 {
            app.update();
        }

        // Release the button.
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();

        let ball_end = app.world().resource::<SolverResource>().solver.bodies[BALL_BODY].position;
        assert!(
            ball_end.x > ball_start.x + 0.1,
            "ball did not move to the right: start {:?}, end {:?}",
            ball_start,
            ball_end
        );
    }
}
