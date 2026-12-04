//! Bevy 0.20 application rendering scenes driven by the AVBD solver.
//!
//! The solver (`avbd-solver`) is the single source of truth for body state;
//! this crate only renders the result and wires user input. Bevy must not be
//! used as a physics plugin (no bevy_rapier).
//!
//! t04: trivial app — window, camera, 1 static box, directional light.
//! t05: app wiring factored into `CorePlugin`; workspace build verified by tests.
//! t16: 3-block spring chain rendered from the AVBD solver (`SpringChainPlugin`);
//!      the solver steps in a fixed-timestep `Update` system and writes each
//!      body's transform; springs render as line segments between anchors.
//! t19: 50-link pendulum scene (`PendulumPlugin`): fixed anchor, 48 unit links,
//!      heavy end ball (50,000× density), linear-only infinite-stiffness joints;
//!      the solver steps on a fixed timestep with an accumulation buffer
//!      (frame-rate independent), and joints render as line segments between
//!      body centers. Kept as a reference scene and verified headlessly (t19).
//! US-027: box pile scene + drag interaction is the app's scene
//! (`BoxPilePlugin`): a fixed ground, a 14-cube pyramid, and a ball dropped from
//!      rest that collides with and settles on the pile. Left mouse drag picks a
//!      body via `Solver::pick` and drives its velocity so the body follows the
//!      cursor.
//!
//! Note: Bevy 0.20 API differences vs. 0.19 handled in `core_plugin.rs`:
//! - Systems no longer take `&mut App`; use `&mut World` / `Commands` params.
//! - `App::title` is gone; the title is a field of the `Window` component.
//! - The `Rotation` enum is gone; use `glam::Quat` (via `EulerRot`).
//! - `Color::RED` and friends are gone; use `Color::srgb(r, g, b)`.
//! - `Mesh` is an asset now; entities use `Mesh3d(Handle<Mesh>)` together
//!   with `MeshMaterial3d(Handle<StandardMaterial>)`.
//! - Meshes cannot be mutated after the render world extracts them
//!   (`Mesh::insert_attribute` panics with `MESH_EXTRACTED_ERROR`); update
//!   dynamic lines via the entity `Transform` instead.

mod box_pile;
mod core_plugin;
mod physics;
#[allow(dead_code)]
mod pendulum;
mod scenes;

use bevy::prelude::*;
use box_pile::BoxPilePlugin;
use core_plugin::CorePlugin;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(CorePlugin)
        .add_plugins(BoxPilePlugin)
        .run();
}
