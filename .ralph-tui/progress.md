# Ralph Progress Log

This file tracks progress across iterations. Agents update this file
after each iteration and it's included in prompts for context.

## Codebase Patterns (Study These First)

*Add reusable patterns discovered during development here.*

### Bevy 0.20: mutable component writes in systems (US-001)
`Query` is a system param, not a `QueryState`. A mutable query item is
`Mut<T>` (deref-mut), and you only get it by iterating with `&mut query`:
```rust
pub fn update_transforms(solver: Res<SolverResource>,
                          mut transforms: Query<(&BodyHandle, &mut Transform)>) {
    for (handle, mut transform) in &mut transforms {
        // ...
    }
}
```
`transforms.iter()` yields `D::ReadOnly` (plain shared refs) → E0594.
`iter_mut()` works too. The binding must be `mut` (`for (handle, mut transform) in ...`).

### Bevy 0.20: read-only verification in tests (US-001)
`world.query::<D>()` returns `QueryState<D, ()>` (holds a `WorldId`, no
borrow of the world) — methods take the world as an arg:
```rust
let world = app.world_mut();
let mut query = world.query::<(&BodyHandle, &Transform)>();
for (handle, transform) in query.iter(world) { ... }
```
Because `QueryState` doesn't hold a borrow, `world.query()` may be called
multiple times and the world stays usable afterward.

### Bevy 0.20: never mutate mesh data after extraction (US-001)
`Mesh::insert_attribute` panics once the render world extracts the asset
(`MESH_EXTRACTED_ERROR`). Drive per-frame visuals through the entity's
`Transform` instead: make a unit-geometry mesh (e.g. a unit segment along
local +Y via `Mesh::from(Segment3d::new(a, b))`) and translate/rotate/scale
the entity each frame.

### Bevy 0.20: PBR line segments need a normal attribute (US-001)
The PBR fragment does `normalize(world_normal)` unconditionally. A
position-only LineList mesh yields NaN normals → invisible lines. Add a
constant normal attribute (e.g. `(0, 0, 1)`) to line meshes.

### Bevy 0.20: no `Transform::identity()`, no `App::title()`, no `Color::RED`
`Transform` only implements `Default`. The window title is the `Window`
component's `title` field. Colors use `Color::srgb(r, g, b)`.

### Bevy 0.20: deterministic headless stepping (US-001)
`app.world_mut().insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(1.0/60.0)))`
makes every `app.update()` after the first advance exactly 1/60 s (first
update has delta = 0, no physics step). One solver step per frame →
deterministic tests.

### Solver/Bevy glam version bridge (US-001)
`avbd-solver` uses glam 0.34, Bevy 0.20 uses glam 0.33 — they are *different*
types and can't mix. Leave the solver untouched; convert at the boundary
with field-wise copies (all x/y/z/w public):
`Vec3::new(v.x, v.y, v.z)` / `Quat::from_xyzw(q.x, q.y, q.z, q.w)`.
There is no `Quat::new` in either version.

### Bevy 0.20: solver in a resource (US-001)
`Solver` is `Send + Sync` (the `Force` trait requires it) but NOT `Debug`,
so wrap it in a `#[derive(Resource)]` struct that doesn't derive `Debug`.
A system can `Res<SolverResource>` and step it.

### Bevy 0.20: `Handle<T>` is Clone, not Copy (US-001)
Clone handles before reuse in spawn loops.

### t05 nested-cargo test constraint (US-001)
`t05_workspace_cargo_test_succeeds` runs `cargo test --workspace -- --skip t05_`
as a child process, so new tests run under that invocation: keep them fast
and never spawn cargo recursively.

---

## 2026-12-04 - US-001

What was implemented:
- Render the 3-block spring chain in the avbd-bevy app: unit boxes connected by line segments between spring anchors.
- Added `SpringChainPlugin` (scene build in `Startup`, physics systems in `Update`) registered alongside `CorePlugin` in `main.rs` — NOT in `CorePlugin::setup`, because t05 asserts exactly 1 `Mesh3d` in the core scene and tests must not be weakened.
- Added `src/physics.rs`: `BodyHandle`/`SpringHandle` components mapping Bevy entities to solver bodies/springs, `SolverResource` (solver + fixed-timestep accumulator), `step_physics` (clamped accumulation, 1e-6 epsilon to avoid dropped steps), `update_transforms`, and `update_spring_lines`.
- Added `src/scenes.rs`: `build_spring_chain` — same setup as the t15 solver test (block 0 fixed at origin, blocks 1-2 free, springs 0-1 and 1-2, rest 2, stiffness 100), spawning one box per body and one line segment per spring in lockstep with the solver.
- Added the glam 0.33 (bevy) ↔ 0.34 (solver) bridge: `to_bevy_vec3`/`to_bevy_quat`/`to_solver_vec3`/`to_solver_quat`.
- Line segments are unit segments along local +Y, repositioned/scaled/rotated via `Transform` each frame (mesh data never mutated); they carry a constant normal (0,0,1) so PBR renders them.

Files changed:
- `avbd-bevy/src/physics.rs` (new)
- `avbd-bevy/src/scenes.rs` (new)
- `avbd-bevy/src/main.rs` (registered `SpringChainPlugin`)
- `.ralph-tui/progress.md` (this entry + patterns)

**Learnings:**
- Bevy 0.20 has two query types: the system `Query` param (`iter`/`iter_mut`,
  `&mut query` iteration for `Mut<T>`) and `QueryState` from `World::query`
  (test-side, `iter(world)`). Mixing them up causes E0594.
- The PBR fragment normalizes `world_normal` unconditionally, so position-only
  line meshes render as NaN; give them a constant normal attribute.
- `Mesh::insert_attribute` panics after the render world extracts the asset;
  drive line motion through `Transform` instead.
- The solver is `Send + Sync` but not `Debug`; keep `SolverResource` without
  `Debug`.
- The fixed-timestep loop needs an epsilon (`accumulator >= dt - 1e-6`) or a
  1/60 s frame at 1/60 s dt drops a step due to FP rounding.
- The chain converges to d1 = 2.2, d2 = 2.1, block1 (0, -2.2, 0), block2
  (0, -4.3, 0) within ~1500 steps and settles — matching the C++/t15 reference.

Verification:
- `cargo build --workspace` — clean (only pre-existing `rayon` manifest warning in the untouched solver crate).
- `cargo test --workspace` — all pass (avbd-bevy 4/4, avbd-solver 63/63; t16 passes in isolation).
- `timeout 30 cargo run -p avbd-bevy` — exit code 124 (timeout kill, not a crash), no panics, no NaNs, renders on Vulkan (RTX 3080).

---

