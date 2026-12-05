//! Debug draw (US-015): render the solver's contact points, constraint
//! normals, and body velocity arrows as live Bevy entities.
//!
//! The solver (`avbd-solver`) is the single source of truth; this module only
//! mirrors a slice of its state into the scene. Three visual layers are
//! driven purely through the entity's [`Transform`] (the meshes are never
//! mutated after extraction, see `scenes.rs`):
//!
//! - **Contact markers** — a small sphere at each contact point.
//! - **Constraint normals** — a line segment at each contact point, oriented
//!   along the contact normal (the line length encodes the contact force
//!   magnitude).
//! - **Velocity arrows** — a line segment per body, from the body's center
//!   along its velocity (length = velocity magnitude).
//!
//! All three layers share a single [`DebugDrawEntity`] component so one
//! `&mut Transform` query can update every debug entity without the query
//! params of the system conflicting with each other. A keyboard toggle (the
//! `G` key) enables/disables the draw. When disabled, all debug entities are
//! despawned; when enabled, the entity pools are rebuilt to match the current
//! solver state. The draw is updated each frame after `step_physics` because
//! the solver overwrites velocity at the end of each step (BDF1) and finalizes
//! the contact duals during the step.

use avbd_solver::force::DebugContact;
use bevy::input::keyboard::{KeyboardInput, KeyCode};
use bevy::input::ButtonState;
use bevy::prelude::*;

use crate::physics::{step_physics, to_bevy_vec3, SolverResource};

/// Radius of the contact marker sphere (world units).
const MARKER_RADIUS: f32 = 0.05;

/// Base length of the constraint-normal line (world units).
const NORMAL_LINE_BASE: f32 = 0.25;

/// How much the normal line length grows per unit of contact force magnitude.
const NORMAL_LINE_FORCE_SCALE: f32 = 0.05;

/// Maximum length of the constraint-normal line (world units).
const NORMAL_LINE_MAX: f32 = 1.0;

/// Minimum arrow length so a near-zero velocity still renders a tiny stub
/// instead of a degenerate (zero-scale) transform.
const ARROW_MIN_LENGTH: f32 = 1e-4;

/// A debug-draw entity. All three visual layers (contact markers, constraint
/// normals, velocity arrows) share this single component so one
/// `Query<(&DebugDrawEntity, &mut Transform)>` can update every debug entity
/// in a single pass. The variant carries the index the entity maps to in the
/// current frame's solver state.
#[derive(Component, Clone, Copy, Debug)]
pub enum DebugDrawEntity {
    /// A small sphere at a contact point. `index` is the position of this
    /// contact in the current frame's flattened contact list.
    Marker { index: usize },
    /// A line segment at a contact point, oriented along the contact normal.
    /// `index` is the position of this contact in the current frame's
    /// flattened contact list.
    Normal { index: usize },
    /// A line segment from a body's center along its velocity. `solver_id` is
    /// the body's index in `Solver::bodies`.
    Arrow { solver_id: usize },
}

/// Toggle for the debug draw.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct DebugDraw {
    /// Whether the debug draw (contact markers, normals, velocity arrows) is
    /// enabled.
    pub enabled: bool,
}

/// The spawned debug-draw entities, kept in pool order.
///
/// Each pool is a prefix of the current contact/body list: entities are
/// spawned with sequential indices and trimmed from the end when the count
/// shrinks, so the excess entities are always at the back of the pool.
#[derive(Resource, Clone, Debug, Default)]
pub struct DebugDrawEntities {
    /// Contact markers.
    pub markers: Vec<Entity>,
    /// Constraint-normal lines.
    pub normals: Vec<Entity>,
    /// Velocity arrows.
    pub arrows: Vec<Entity>,
}

/// Meshes and materials for the debug draw, created once at startup.
#[derive(Resource, Clone, Debug)]
pub struct DebugDrawAssets {
    pub marker_mesh: Handle<Mesh>,
    pub marker_material: Handle<StandardMaterial>,
    pub line_mesh: Handle<Mesh>,
    pub line_material: Handle<StandardMaterial>,
    pub arrow_material: Handle<StandardMaterial>,
}

/// Create the debug-draw meshes and materials and store them as a resource.
///
/// The line mesh is a unit segment along local +Y (from (0,0,0) to (0,1,0));
/// the update system aligns and scales it each frame. A fixed normal
/// attribute is required: without it the PBR pipeline sees
/// `world_normal = (0, 0, 0)` and `normalize` produces NaN lighting.
fn build_debug_draw_assets(world: &mut World) {
    let marker_mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Sphere { radius: MARKER_RADIUS }))
    };
    let marker_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.0, 0.0),
            ..Default::default()
        })
    };
    let line_mesh = {
        let mut mesh = Mesh::from(Segment3d::new(Vec3::ZERO, Vec3::Y));
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![Vec3::Z, Vec3::Z]);
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(mesh)
    };
    let line_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.0, 1.0, 0.0),
            ..Default::default()
        })
    };
    let arrow_material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.0, 1.0, 1.0),
            ..Default::default()
        })
    };
    world.insert_resource(DebugDrawAssets {
        marker_mesh,
        marker_material,
        line_mesh,
        line_material,
        arrow_material,
    });
}

/// Toggle the debug draw on the `G` key.
fn toggle_debug_draw(mut draw: ResMut<DebugDraw>, mut events: MessageReader<KeyboardInput>) {
    for event in events.read() {
        if event.key_code == KeyCode::KeyG && event.state == ButtonState::Pressed {
            draw.enabled = !draw.enabled;
        }
    }
}

/// Update the debug draw from the current solver state.
///
/// Runs after `step_physics` because the solver overwrites velocity at the
/// end of each step (BDF1), and because the contact list and duals are
/// finalized during the step. The contact count changes as bodies separate,
/// so the marker/normal pools are grown and trimmed each frame to match the
/// current contact list. All entity transforms are updated in one pass over a
/// single query (the three visual layers share the [`DebugDrawEntity`]
/// component, so there is only one `&mut Transform` query).
pub fn update_debug_draw(
    draw: Res<DebugDraw>,
    assets: Res<DebugDrawAssets>,
    solver: Res<SolverResource>,
    mut entities: ResMut<DebugDrawEntities>,
    mut commands: Commands,
    mut debug_entities: Query<(&DebugDrawEntity, &mut Transform)>,
) {
    if !draw.enabled {
        // Despawn all debug entities so the world is clean when disabled.
        for &entity in entities.markers.iter() {
            commands.entity(entity).despawn();
        }
        for &entity in entities.normals.iter() {
            commands.entity(entity).despawn();
        }
        for &entity in entities.arrows.iter() {
            commands.entity(entity).despawn();
        }
        entities.markers.clear();
        entities.normals.clear();
        entities.arrows.clear();
        return;
    }

    // Gather all contacts in world space from every force (only the
    // `Manifold` reports contacts; every other force returns an empty list).
    let contacts: Vec<DebugContact> = solver
        .solver
        .forces
        .iter()
        .flat_map(|force| force.debug_contacts(&solver.solver.bodies))
        .collect();
    let body_count = solver.solver.bodies.len();

    // --- contact markers: one small sphere per contact ---
    while entities.markers.len() < contacts.len() {
        let index = entities.markers.len();
        let entity = commands.spawn((
            DebugDrawEntity::Marker { index },
            Mesh3d(assets.marker_mesh.clone()),
            MeshMaterial3d(assets.marker_material.clone()),
            Transform::default(),
        ))
        .id();
        entities.markers.push(entity);
    }
    while entities.markers.len() > contacts.len() {
        commands.entity(entities.markers.pop().unwrap()).despawn();
    }

    // --- constraint normals: one line per contact, oriented along the normal ---
    while entities.normals.len() < contacts.len() {
        let index = entities.normals.len();
        let entity = commands.spawn((
            DebugDrawEntity::Normal { index },
            Mesh3d(assets.line_mesh.clone()),
            MeshMaterial3d(assets.line_material.clone()),
            Transform::default(),
        ))
        .id();
        entities.normals.push(entity);
    }
    while entities.normals.len() > contacts.len() {
        commands.entity(entities.normals.pop().unwrap()).despawn();
    }

    // --- velocity arrows: one per body, along the body's velocity ---
    while entities.arrows.len() < body_count {
        let solver_id = entities.arrows.len();
        let entity = commands.spawn((
            DebugDrawEntity::Arrow { solver_id },
            Mesh3d(assets.line_mesh.clone()),
            MeshMaterial3d(assets.arrow_material.clone()),
            Transform::default(),
        ))
        .id();
        entities.arrows.push(entity);
    }
    while entities.arrows.len() > body_count {
        commands.entity(entities.arrows.pop().unwrap()).despawn();
    }

    // --- update every debug entity's transform in a single pass ---
    for (entity, mut transform) in &mut debug_entities {
        match entity {
            DebugDrawEntity::Marker { index } => {
                if *index >= contacts.len() {
                    continue; // being despawned this frame
                }
                let contact = &contacts[*index];
                transform.translation = to_bevy_vec3(contact.position);
                transform.rotation = Quat::IDENTITY;
                transform.scale = Vec3::ONE;
            }
            DebugDrawEntity::Normal { index } => {
                if *index >= contacts.len() {
                    continue; // being despawned this frame
                }
                let contact = &contacts[*index];
                // The line is a unit segment along local +Y; orient local +Y
                // along the normal and scale its length by the contact force
                // magnitude (clamped so it stays readable).
                let length = (NORMAL_LINE_BASE + contact.force.length() * NORMAL_LINE_FORCE_SCALE)
                    .min(NORMAL_LINE_MAX);
                transform.translation = to_bevy_vec3(contact.position);
                transform.rotation = Quat::from_rotation_arc(Vec3::Y, to_bevy_vec3(contact.normal));
                transform.scale = Vec3::new(1.0, length, 1.0);
            }
            DebugDrawEntity::Arrow { solver_id } => {
                let body = &solver.solver.bodies[*solver_id];
                let position = to_bevy_vec3(body.position);
                let velocity = to_bevy_vec3(body.velocity);
                let length = velocity.length().max(ARROW_MIN_LENGTH);
                transform.translation = position;
                if velocity.length() > ARROW_MIN_LENGTH {
                    transform.rotation = Quat::from_rotation_arc(Vec3::Y, velocity / velocity.length());
                } else {
                    transform.rotation = Quat::IDENTITY;
                }
                transform.scale = Vec3::new(1.0, length, 1.0);
            }
        }
    }
}

/// Plugin that enables the debug draw (contact markers, constraint normals,
/// velocity arrows). Registered alongside the scene plugins in `main.rs`.
pub struct DebugDrawPlugin;

impl Plugin for DebugDrawPlugin {
    fn build(&self, app: &mut App) {
        // Ensure the asset stores exist even when the render plugins are absent
        // (headless tests).
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<DebugDraw>();
        app.init_resource::<DebugDrawEntities>();
        // The KeyboardInput message is registered by InputPlugin in the real
        // app; `add_message` is idempotent, and headless tests need it too.
        app.add_message::<KeyboardInput>();
        app.add_systems(Startup, build_debug_draw_assets);
        // The toggle is applied before the draw update, so a key press in a
        // frame takes effect in that same frame's visuals.
        app.add_systems(Update, toggle_debug_draw);
        // The draw reads the solver after the step (BDF1 velocity overwrite,
        // contact duals finalized during the step).
        app.add_systems(Update, update_debug_draw.after(step_physics).after(toggle_debug_draw));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::keyboard::Key;
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    use crate::box_pile::BoxPilePlugin;
    use crate::physics::{to_bevy_vec3, SolverResource};

    /// Build the box pile app with the debug draw plugin and deterministic
    /// time (one solver step per frame after the first).
    fn build_debug_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(crate::core_plugin::CorePlugin);
        app.add_plugins(BoxPilePlugin);
        app.add_plugins(DebugDrawPlugin);
        // Deterministic time: every `app.update()` after the first advances
        // exactly 1/60 s, so one solver step runs per frame (the first update
        // has delta = 0, no step).
        app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(1.0 / 60.0),
        ));
        app
    }

    /// Toggle the debug draw by writing a `G` keypress to the window.
    fn press_g(world: &mut World, window: Entity) {
        world.write_message(KeyboardInput {
            key_code: KeyCode::KeyG,
            logical_key: Key::Character("g".into()),
            state: ButtonState::Pressed,
            text: Some("g".into()),
            repeat: false,
            window,
        });
    }

    /// The solver's contacts (via the public `Force::debug_contacts` API).
    fn solver_contacts(world: &World) -> Vec<DebugContact> {
        let solver = world.resource::<SolverResource>();
        solver
            .solver
            .forces
            .iter()
            .flat_map(|force| force.debug_contacts(&solver.solver.bodies))
            .collect()
    }

    /// All debug entities and their current transforms.
    fn collect_debug_entities(world: &mut World) -> Vec<(DebugDrawEntity, Vec3, Quat, Vec3)> {
        let mut q = world.query::<(&DebugDrawEntity, &Transform)>();
        q.iter(world)
            .map(|(e, t)| (e.clone(), t.translation, t.rotation, t.scale))
            .collect()
    }

    /// t26: the debug-draw contact markers and normals match the solver's
    /// contacts after a step, and update each frame as the solver state
    /// changes.
    #[test]
    fn t26_debug_draw_markers_and_normals_match_contacts() {
        let mut app = build_debug_app();
        let window_entity = app.world_mut().spawn(Window::default()).id();
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Let the ball fall onto the pile so there are active contacts.
        for _ in 0..150 {
            app.update();
        }

        // Enable the debug draw.
        press_g(&mut app.world_mut(), window_entity);
        app.update(); // spawns the debug entities (queued, flushed at end of frame)
        app.update(); // the update loop now sees the spawned entities and sets their transforms

        let contacts = solver_contacts(app.world());
        assert!(!contacts.is_empty(), "expected active contacts after the ball settled");

        let entities = collect_debug_entities(app.world_mut());
        assert_eq!(
            entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Marker { .. })).count(),
            contacts.len(),
            "one marker per contact"
        );
        assert_eq!(
            entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Normal { .. })).count(),
            contacts.len(),
            "one normal per contact"
        );

        // Each marker sits at its contact point; each normal is oriented
        // along the contact normal with a length that encodes the force.
        for (i, contact) in contacts.iter().enumerate() {
            let marker = entities
                .iter()
                .find(|(e, _, _, _)| matches!(e, DebugDrawEntity::Marker { index } if *index == i))
                .expect("marker for this contact index");
            assert!(
                (marker.1 - to_bevy_vec3(contact.position)).length() < 1e-6,
                "marker {} = {:?} expected {:?}",
                i,
                marker.1,
                to_bevy_vec3(contact.position)
            );

            let normal = entities
                .iter()
                .find(|(e, _, _, _)| matches!(e, DebugDrawEntity::Normal { index } if *index == i))
                .expect("normal for this contact index");
            assert!(
                (normal.1 - to_bevy_vec3(contact.position)).length() < 1e-6,
                "normal {} = {:?} expected {:?}",
                i,
                normal.1,
                to_bevy_vec3(contact.position)
            );
            // The line is a unit segment along local +Y; rotating local +Y by
            // the transform's rotation should point along the contact normal.
            let dir = normal.2 * Vec3::Y;
            assert!(
                dir.dot(to_bevy_vec3(contact.normal)) > 0.999,
                "normal direction {} expected {}",
                dir,
                to_bevy_vec3(contact.normal)
            );
            let expected_len =
                (NORMAL_LINE_BASE + contact.force.length() * NORMAL_LINE_FORCE_SCALE)
                    .min(NORMAL_LINE_MAX);
            assert!(
                (normal.3.y - expected_len).abs() < 1e-6,
                "normal {} length = {} expected {}",
                i,
                normal.3.y,
                expected_len
            );
        }

        // Run more frames: the bodies keep settling, so the contact count and
        // positions drift. The draw must follow the *current* solver state each
        // frame — the marker/normal pools must be resized to the fresh contact
        // list, and every marker must sit at its fresh contact point.
        for _ in 0..30 {
            app.update();
        }
        let fresh = solver_contacts(app.world());
        let entities = collect_debug_entities(app.world_mut());
        assert_eq!(
            entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Marker { .. })).count(),
            fresh.len(),
            "marker pool must track the current contact count"
        );
        assert_eq!(
            entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Normal { .. })).count(),
            fresh.len(),
            "normal pool must track the current contact count"
        );
        for (i, contact) in fresh.iter().enumerate() {
            let marker = entities
                .iter()
                .find(|(e, _, _, _)| matches!(e, DebugDrawEntity::Marker { index } if *index == i))
                .expect("marker for this contact index");
            assert!(
                (marker.1 - to_bevy_vec3(contact.position)).length() < 1e-6,
                "marker {} = {:?} expected {:?} (after more steps)",
                i,
                marker.1,
                to_bevy_vec3(contact.position)
            );
        }
    }

    /// t27: the debug-draw velocity arrows match each body's velocity.
    #[test]
    fn t27_debug_draw_velocity_arrows_match_bodies() {
        let mut app = build_debug_app();
        let window_entity = app.world_mut().spawn(Window::default()).id();
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Run a few frames so the falling ball has a non-zero velocity.
        for _ in 0..30 {
            app.update();
        }

        // Enable the debug draw.
        press_g(&mut app.world_mut(), window_entity);
        app.update(); // spawns the debug entities (queued, flushed at end of frame)
        app.update(); // the update loop now sees the spawned entities and sets their transforms

        // Capture the body state (converted to Bevy glam) before querying.
        let body_data: Vec<(Vec3, Vec3)> = app
            .world()
            .resource::<SolverResource>()
            .solver
            .bodies
            .iter()
            .map(|body| (to_bevy_vec3(body.position), to_bevy_vec3(body.velocity)))
            .collect();

        let entities = collect_debug_entities(app.world_mut());
        assert_eq!(
            entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Arrow { .. })).count(),
            body_data.len(),
            "one arrow per body"
        );

        // Each arrow starts at the body's center and points along its
        // velocity, with a length equal to the velocity magnitude.
        for (solver_id, (position, velocity)) in body_data.iter().enumerate() {
            let arrow = entities
                .iter()
                .find(|(e, _, _, _)| matches!(e, DebugDrawEntity::Arrow { solver_id: id } if *id == solver_id))
                .expect("arrow for this body");
            assert!(
                (arrow.1 - *position).length() < 1e-6,
                "body {} arrow position = {:?} expected {:?}",
                solver_id,
                arrow.1,
                position
            );
            let vlen = velocity.length();
            if vlen > ARROW_MIN_LENGTH {
                let dir = arrow.2 * Vec3::Y;
                assert!(
                    dir.dot(velocity / vlen) > 0.999,
                    "body {} arrow direction = {:?} expected {:?}",
                    solver_id,
                    dir,
                    velocity / vlen
                );
                assert!(
                    (arrow.3.y - vlen).abs() < 1e-6,
                    "body {} arrow length = {} expected {}",
                    solver_id,
                    arrow.3.y,
                    vlen
                );
            } else {
                assert!(
                    (arrow.3.y - ARROW_MIN_LENGTH).abs() < 1e-6,
                    "body {} at rest should get the minimum arrow length",
                    solver_id
                );
            }
        }
    }

    /// t28: the `G` key toggles the debug draw on and off.
    #[test]
    fn t28_debug_draw_toggle_hides_and_shows() {
        let mut app = build_debug_app();
        let window_entity = app.world_mut().spawn(Window::default()).id();
        app.update(); // Startup (scene build) + first Update (delta = 0, no step)

        // Let the ball fall onto the pile so there are active contacts.
        for _ in 0..150 {
            app.update();
        }

        // Disabled by default: no debug entities.
        {
            let entities = collect_debug_entities(app.world_mut());
            assert!(
                entities.is_empty(),
                "disabled by default: no debug entities"
            );
        }

        // Enable: the markers, normals, and arrows are spawned.
        press_g(&mut app.world_mut(), window_entity);
        app.update();
        {
            let contacts = solver_contacts(app.world());
            let entities = collect_debug_entities(app.world_mut());
            assert_eq!(
                entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Marker { .. })).count(),
                contacts.len(),
                "enabled: one marker per contact"
            );
            assert_eq!(
                entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Normal { .. })).count(),
                contacts.len(),
                "enabled: one normal per contact"
            );
            assert!(
                entities.iter().filter(|(e, _, _, _)| matches!(e, DebugDrawEntity::Arrow { .. })).count()
                    > 0,
                "enabled: one arrow per body"
            );
        }

        // Disable: all debug entities are despawned.
        press_g(&mut app.world_mut(), window_entity);
        app.update();
        {
            let entities = collect_debug_entities(app.world_mut());
            assert!(
                entities.is_empty(),
                "disabled: all debug entities despawned"
            );
        }
    }
}
