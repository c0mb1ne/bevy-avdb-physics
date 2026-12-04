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

### glam 0.34: `Vec3::clamp` takes `Vec3` bounds, not scalars (US-002)
`Vec3::clamp(min, max)` expects two `Vec3`s, so clamp to a scalar range with
`v.clamp(Vec3::new(m, m, m), Vec3::new(M, M, M))` (error: "expected `Vec3`, found `f32`").

### glam 0.34: `Mat3` has no `NEGATIVE_IDENTITY` or `columns` (US-002)
Use `Mat3::IDENTITY * -1.0` for `-I`. There is no `columns` field (only public
`m00..m22`); build/update columns with `Mat3::from_cols(c0, c1, c2)` or the fields.

### Solver: world-anchored joint via `Option<usize>` body index (US-003)
`Joint` stores `body_a: Option<usize>`; `None` = anchored to the world: the
linear constraint uses the world position `r_a` and the angular constraint uses
`Quat::IDENTITY` (the C++ null-`bodyA` case). All three trait methods
(`initialize` / `update_primal` / `update_dual`) must handle the `None` branch;
`Joint::new` computes `torque_arm` with size A = 0. A world-anchored ball-socket
joint pins the body fully (position + orientation), so for an equilibrium at
identity orientation the body center rests at `anchor - r_b` and the center of
mass should hang directly below the pivot to avoid gravitational torque.

### Solver: `update_primal` accumulates the Hessian/RHS (US-002)
`Force::update_primal` *adds* into the `&mut lhs_*`/`rhs_*` accumulators; it does
not overwrite. In tests, use a fresh zeroed accumulator per call (redeclare the
locals), otherwise a second body's contribution doubles the first.

### Solver: gravity is applied along Y, not Z (US-002)
`Solver` applies gravity as `Vec3::new(0, gravity, 0)` (Bevy Y-up), unlike the
C++ reference (Z-up). Hanging/anchor tests must place bodies along −Y.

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

## 2026-12-04 - US-002

What was implemented:
- Ported the C++ ball-socket `Joint` force to `avbd-solver`: a `Joint` struct implementing the `Force` trait with the linear + angular constraint, infinite stiffness, augmented-Lagrangian penalty ramp, dual `lambda`, geometric stiffness, and fracture threshold — matching `joint.cpp` (savant117/avbd-demo3d) line-by-line.
- Added `pub mod joint;` to `avbd-solver/src/forces/mod.rs`.
- Added 19 `t17_` unit tests: torque-arm computation, world-anchored (no body A) case, `initialize` (constraint storage, penalty warmstart/clamp, lambda warmstart), `update_primal` (linear/angular Hessian + force stamps, geometric stiffness, opposite-sign bodies, skipping unrelated/zero-penalty bodies), `update_dual` (lambda + penalty ramp), fracture, object safety, and two full-solver integration tests (world-anchored hold under gravity + two-body connection).

Files changed:
- `avbd-solver/src/forces/joint.rs` (new)
- `avbd-solver/src/forces/mod.rs` (added `pub mod joint;`)
- `.ralph-tui/progress.md` (this entry + patterns)

**Learnings:**
- C++ `updateDual`/`updatePrimal` mutate `C` in place when stiffness is infinite, and the penalty ramp uses that *stabilized* C. In Rust I hoisted `let c = if is_infinite { c - c0 * alpha } else { c };` so both the lambda update and the ramp use the same value — matching C++.
- The `quat - quat` reference convention is `(a * b.inverse()).xyz() * 2.0`; inlined as the `orientation_sub` free fn (solver.rs already has an identical one).
- `geometricStiffnessBallSocket(k, v)` gives column `k` = `v` with its k-th component zeroed and the other columns = `-v[k]` on the diagonal; `diagonalize` uses the column *lengths* (`|col|`), not the diagonal entries — matters when hand-computing Hessian expectations.
- Glam 0.34 gotchas: `Vec3::clamp` takes `Vec3` bounds (not scalars); `Mat3` has no `NEGATIVE_IDENTITY` (use `IDENTITY * -1.0`) and no `columns` field (use `from_cols`/public fields).
- `update_primal` accumulates rather than overwrites, so tests need a fresh accumulator per call or values double-count.

Verification:
- `cargo build --workspace` — clean (only pre-existing `rayon` manifest warning in the untouched solver crate).
- `cargo test --workspace` — all pass (avbd-bevy 4/4, avbd-solver 82/82 including the 19 new t17 tests).

---

## 2026-12-04 - US-003

What was implemented:
- Verified that world-anchored joint support (acceptance criteria 1–4) was already implemented during the US-002 C++ port: `Joint` stores `body_a: Option<usize>` and `None` anchors body B to the fixed world position `r_a` with world identity orientation, in `initialize`, `update_primal` and `update_dual`.
- Added `t17_joint_world_anchored_holds_offset_body_at_anchor`: a world-anchored joint with non-zero `rB` offset (0, 1, 0) and a body starting rotated +90° about Z and away from equilibrium; after 500 solver steps under gravity the body center settles at `anchor - rB = (1, -1, 0)`, orientation is held at the world identity, velocity is ~0, and all state stays finite.
- Pre-existing world-anchored tests (`t17_joint_new_world_anchored_uses_body_b_size_only`, `t17_joint_world_anchored_update_primal`, `t17_joint_world_anchored_holds_body_at_anchor`) still pass unchanged.

Files changed:
- `avbd-solver/src/forces/joint.rs` (added `t17_joint_world_anchored_holds_offset_body_at_anchor`)
- `.ralph-tui/progress.md` (this entry + pattern)

**Learnings:**
- US-003's world anchoring shipped as part of the US-002 port (the C++ reference itself has a null-`bodyA` case), so the story's acceptance criteria were already met — always verify prior-story implementation against the current story's criteria before writing new code (the stop condition applies).
- All pre-existing world-anchored tests used `rB = 0`, leaving the non-zero-`rB` transform path (center of mass offset from the anchor) untested; the equilibrium transform is `anchor - r_b` at identity orientation.
- A world-anchored ball-socket joint pins position and orientation fully, so gravity only exerts torque about the pivot when the center of mass is off the pivot axis — place the COM directly below the anchor (rB along -Y) for a stable rest equilibrium.

Verification:
- `cargo build --workspace` — clean (only pre-existing `rayon` manifest warning in the untouched solver crate).
- `cargo test --workspace` — all pass (avbd-bevy 4/4, avbd-solver 83/83 including the new t17 test).

---

