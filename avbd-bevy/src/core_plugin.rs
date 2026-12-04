//! Core Bevy plugin for the AVBD app (t05).
//!
//! The app wiring is factored into a real `bevy::app::Plugin` so it can be
//! assembled headlessly (no window/renderer) and verified to build and run
//! cleanly in tests. Rendering stays separate; physics stays in `avbd-solver`.

use bevy::prelude::*;

/// Core plugin: register asset stores and spawn the default scene.
///
/// Asset stores are normally provided by Bevy's render plugins; `init_resource`
/// creates empty ones when absent so `setup` also runs in a headless app.
pub struct CorePlugin;

impl Plugin for CorePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.add_systems(Startup, setup);
    }
}

/// Scene setup: perspective camera, one static box, directional light.
fn setup(world: &mut World) {
    // Bevy 0.20 has no `App::title()`; the title is a field of the `Window`
    // component on the primary window entity (spawned by WindowPlugin).
    if let Ok(mut window) = world.query::<Mut<Window>>().single_mut(world) {
        window.title = "AVBD".to_string();
    }

    // Directional light. The light shines along the entity's local -Z axis,
    // so rotate it to point down and towards the origin.
    world.spawn((
        DirectionalLight {
            illuminance: 1000.0,
            ..Default::default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::ZYX, 2.0, 1.0, 0.0)),
    ));

    // Perspective camera at (0, 3, 5) looking at the origin.
    world.spawn((
        Camera::default(),
        Camera3d::default(),
        Transform::from_translation(Vec3::new(0.0, 3.0, 5.0)),
        Projection::Perspective(PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            ..Default::default()
        }),
    ));

    // Static unit box. Placed off to the side rather than at the origin so it
    // does not sit on top of the box pile, which occupies the origin in the
    // US-027 scene.
    // (Mesh and StandardMaterial are assets in 0.20, so add them to the asset
    // registry first; the handles are then stored on the entity.)
    let mesh = {
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        meshes.add(Mesh::from(Cuboid::new(1.0, 1.0, 1.0)))
    };
    let material = {
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.0, 0.0),
            ..Default::default()
        })
    };
    world.spawn((
        Mesh3d(mesh),
        Transform::from_translation(Vec3::new(6.0, 0.5, 6.0)),
        MeshMaterial3d(material),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Output};

    /// Workspace root: parent of `avbd-bevy` (`CARGO_MANIFEST_DIR`).
    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("avbd-bevy lives under the workspace root")
            .to_path_buf()
    }

    /// Cargo binary: `$CARGO` under `cargo test`, else `cargo` from `PATH`.
    fn cargo_bin() -> String {
        std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string())
    }

    /// Run `cargo` with `args` at the workspace root; panic with output on failure.
    fn run_cargo(args: &[&str]) -> Output {
        let output = Command::new(cargo_bin())
            .args(args)
            .current_dir(workspace_root())
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn `cargo {args:?}`: {e}"));
        assert!(
            output.status.success(),
            "`cargo {args:?}` failed (status {:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        output
    }

    /// t05: `cargo build` on the whole workspace succeeds.
    #[test]
    fn t05_workspace_cargo_build_succeeds() {
        run_cargo(&["build", "--workspace"]);
    }

    /// t05: `cargo test` on the whole workspace builds and passes.
    ///
    /// `--skip t05_` skips this t05 suite in the child run so it can't recurse.
    #[test]
    fn t05_workspace_cargo_test_succeeds() {
        run_cargo(&["test", "--workspace", "--", "--skip", "t05_"]);
    }

    /// t05: the core plugin can be added to a headless app and runs a frame,
    /// spawning the default scene without a window or renderer.
    #[test]
    fn t05_core_plugin_builds_headless_app() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(CorePlugin);
        app.update(); // run Startup (incl. `setup`) + first Update

        let world = app.world_mut();
        let mut query = world.query::<&Mesh3d>();
        assert_eq!(
            query.iter(world).count(),
            1,
            "core plugin should spawn exactly one static box"
        );
    }
}
