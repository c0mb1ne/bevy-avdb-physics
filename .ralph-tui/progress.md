# Ralph Progress Log

This file tracks progress across iterations. Agents update this file
after each iteration and it's included in prompts for context.

## Codebase Patterns (Study These First)

*Add reusable patterns discovered during development here.*

- **Spatial hash grid broad phase (`avbd-solver/src/broad_phase.rs`)** — a spatial hash is only *complete* when the cell size is at least the largest possible sum of two body radii: `cell_size = 2 * max(radius)`. Then any two bodies whose bounding spheres overlap (center distance `<= r_a + r_b`) differ by at most one cell along every axis, so a 27-cell (3×3×3) neighborhood scan never misses a candidate pair. Reuse the **exact same** overlap predicate as the naive O(n²) test (`dot(dp, dp) <= r * r`, same operand order) so the returned pair set is bit-identical to the naive one (including the `<=` touching-boundary semantics); sort pairs so the order matches the naive loop order (ascending `a`, then `b`). The `b > a` filter during the scan guarantees each unordered pair is considered exactly once (no duplicates). Cell indices use `floor` division (not Rust's truncating `/`), so negative coordinates hash into the cell that actually contains them. The naive `broad_phase` in `collision.rs` is kept as the reference for regression tests — the spatial hash is a drop-in replacement for it.
- **OBB-OBB SAT collision (`avbd-solver/src/collision.rs`)** — faithful port of the C++ reference (`savant117/avbd-demo3d/source/collide.cpp`), verified against a standalone C++ harness. Key invariants: (1) best axis = max separation `distance - (r_a + r_b)` (the minimum-penetration axis); (2) face-vs-edge selection is `0.95 * edgeSep > faceSep + 0.01` — deep penetration (e.g. 0.5) yields a single *edge* contact, shallow (0.1) yields 4 *face* contacts; (3) feature keys: face = `(AXIS_FACE_A|B << 24)|(refAxis << 16)|(incAxis << 8)|i`, edge = `(AXIS_EDGE << 24)|(axisA << 8)|axisB` (AXIS_FACE_A=0, AXIS_FACE_B=1, AXIS_EDGE=2); (4) `r_a`/`r_b` are in each body's **local** frame, basis row 0 = normal B→A. When porting, assert expected values against the C++ harness — the SAT classification can differ from visual geometry (a corner-into-face config can produce an edge key).
- **Row-major → column-major matrix conversion (`avbd-solver/src/forces/manifold.rs`)** — C++ `float3x3` is row-major but glam `Mat3` is column-major. To make `M * v` match the reference, build matrices with `Mat3::from_rows(row0, row1, row2)` where each row is the C++ row (e.g. the angular Jacobian rows are `cross(rWorld, basis.row(i))`). A naive column-wise construction transposes the result and silently corrupts the Hessian stamp.
- **Angular-delta helper (`orientation_sub`)** — C++ `quat - quat` is `(a * inverse(b)).vec() * 2.0`. Reuse the shared `orientation_sub(a, b) = (a * b.inverse()).xyz() * 2.0` helper (from `joint.rs`) in every force for the angular displacement from the start-of-step orientation; do not derive a new formula.
- **Per-contact manifold state lives in the force, not the contact (`avbd-solver/src/forces/manifold.rs`)** — `Contact` (from `collide.rs`) holds only narrow-phase data (`feature_key`, `r_a`, `r_b`). The augmented-Lagrangian state (`c0`, `penalty`, `lambda`, `stick`) is computed during `initialize` and kept in the force's own `ManifoldContact`. Contacts are matched across frames by `feature_key`: carry over old state, but only refresh `r_a`/`r_b` when the contact was **not** sticking.
- **Friction-cone + stick update (`avbd-solver/src/forces/manifold.rs`)** — clamp normal force `F[0] = min(F[0], 0)`; scale tangents to the cone `|t| ≤ μ·|n|` with `μ = sqrt(fA·fB)`. Critically, `stick` and the friction penalty ramp (`penalty[1..2]`) are updated **only inside** the `friction_scale ≤ bounds` block — while sliding they keep their previous values (port this exactly, don't hoist it out).
- **Broad-phase persistence via `Force::constrained_to` (`avbd-solver/src/solver.rs`)** — the naive O(n²) broad phase creates a `Manifold` for every bounding-sphere-overlapping pair *unless* the pair already has a force: `!self.forces.iter().any(|f| f.constrained_to(a, b))`. A surviving manifold is itself a force, so this single check both reuses the existing manifold (its per-contact state persists via the feature-key merge in `initialize`) and avoids duplicates. `constrained_to` must check both body orders (`(a == x && b == y) || (a == y && b == x)`) because pairs are created with `a < b` but queried in arbitrary order.
- **No `Box<dyn Force + Any>` — verify state via public API** — `Any` is not an auto trait, so `dyn Force + Any` is rejected (E0225); the solver's `Vec<Box<dyn Force>>` cannot be downcast. To test persistence at the solver level, count forces connecting a pair through the public `constrained_to` (count stays 1 across frames, never 2); to assert on internal per-contact state (penalty/lambda/stick), test the concrete type directly in its own `mod tests` where private fields are accessible.
- **Broad phase as a pure spatial-test function (`avbd-solver/src/collision.rs`)** — `broad_phase(bodies: &[RigidBody]) -> Vec<(usize, usize)>` is a pure function of body positions/radii (no solver state), so the spatial test is unit-testable against exact candidate-pair sets; the solver keeps only the *force-management* part in `step()` (create a `Manifold` per candidate pair not already `constrained_to`). The C++ does both in one loop (`solver.cpp` 138–147) — splitting it makes the spatial test directly verifiable while the solver-level tests (t18_solver_broad_phase_*) keep verifying the force-creation behavior. Pair order is (a, b) with `a < b`, matching the C++ loop order.
- **Card-tower scene comes from the C++ `sceneStack` (`scenes.h`)** — fixed ground `{100, 100, 1}` (density 0), 10 unit cubes (density 1, friction 0.5) at `(0, 0, i * 1.5 + 1.0)` in Z-up — note the **0.5 gap between blocks**. Ported to Y-up: ground size `(100, 1, 100)`, block i at `(0, i * 1.5 + 1.0, 0)`. A stack with gaps *settles* — each block falls by exactly the total gap below it (0.5·i) — so "stays near initial positions" must be asserted as a per-block band (`[initial_y − 0.5·i − 0.5, initial_y + 0.5]`), not a small absolute tolerance.
- **Stack stability assertions** — for a settled block stack: (1) vertical order preserved (`y[i] > y[i−1]` — no pass-through); (2) bounded penetration = adjacent gap > 0.9 for unit cubes (penetration < 0.1, consistent with the 0.01 COLLISION_MARGIN dead zone where the contact force only acts past the margin); (3) bottom block above the ground top face minus the penetration tolerance; (4) no sideways drift (`|x|`, `|z| < 0.1`); (5) top block bounded both above (no fly-away) and below (no collapse). All verified empirically before asserting — the measured equilibrium gap is ~0.988, i.e. right at the margin.
- **Friction-slide verification (`avbd-solver/src/solver.rs`)** — a block sliding on a ground under Coulomb friction decelerates at μ·g and stops at d = v0²/(2·μ·g) (paper Fig. 11). The solver's effective friction is `sqrt(mu_a * mu_b)`, so set both bodies' friction to μ to make the effective coefficient exactly μ. Measured (unit cube, v0 = 5, g = 10): stopping distances match the analytic value to within 0.3%–2.9% for μ ≤ 0.8, but at μ = 1.0 the friction torque at the contact face tips the block (it lifts off the ground and lands short — 20% off), so model-consistency checks must restrict to the flat-slide regime (μ ≤ 0.8) and use a ~5% relative tolerance. The resting block sits at y = 1.0 − 0.01 (penetration exactly at COLLISION_MARGIN), with final velocity ~1e-5.
- **Chain-mail lattice scene (`avbd-solver/src/solver.rs`)** — the C++ reference has *no* chain-mail scene (its `scenes.h` only has Empty, Ground, Friction, Pyramid, Rope, Heavy Rope, Spring, Spring Ratio, Stack, Stack Ratio, Soft Body, Bridge, Breakable), so design the scene from the acceptance criteria. A 5×5 grid of unit cubes (density 1, friction 0.5) at 1.1 spacing (0.1 gaps) on y = 1.0 over a fixed ground; the "ball" is a 1.2 cube (no sphere body exists — `RigidBody` is box-only) dropped from rest at (0.55, 4.0, 0.55), which straddles the four central boxes symmetrically (0.55 overlap per box) — a good multi-contact stress test. Measured equilibrium: ball rest centre (0.550, 2.080, 0.550) ≈ lattice top (1.5) + half-height (0.6) − COLLISION_MARGIN (0.01) = 2.09; all 25 boxes stay within ~1e-4 of their lattice positions with orientation ~identity; final ball velocity ~1e-5. Use band assertions (~0.05), not tight tolerances.
- **OBB raycast via local-space slab test (`Solver::pick`, `avbd-solver/src/solver.rs`)** — port of C++ `Solver::pick`: transform the ray into body local space with `rotate(orientation.conjugate(), origin - position)` and `rotate(orientation.conjugate(), dir)`, then the standard slab test (`t0`/`t1` per axis, `tEnter = max(tEnter, t0)`, `tExit = min(tExit, t1)`, miss if `tEnter > tExit`); axes with `|d[i]| < 1e-6` are only origin-in-slab checks. Gotchas: (1) `tEnter` starts at 0 and is only ever raised, so `tHit = tEnter >= 0 ? tEnter : tExit` is *always* `tEnter` — a ray starting **inside** the OBB returns `tHit = 0` and hit point = ray origin (not the exit face); (2) the C++ writes the hit point into the body-**local** `local` parameter (world = `position + orientation * local`); (3) parallel axes never set `tEnter`/`tExit`, so the struck-face normal must fall back to the exit-face axis when no axis set `tEnter` (ray started inside/on the box); (4) static bodies (`mass <= 0`) are skipped, matching C++.
- **Bevy 0.20 pixel→world pick ray (`avbd-bevy/src/box_pile.rs`)** — Bevy 0.20 projects with the Y-up reverse-Z convention (`perspective_infinite_reverse`): a pixel (px, py) in a w×h window (py from the top) maps to NDC `ndc.x = 2*px/w - 1`, `ndc.y = 1 - 2*py/h`; the view-space ray direction is `(ndc.x * aspect / cot, ndc.y / cot, -1).normalize()` with `cot = 1 / tan(fov/2)`; world direction = camera rotation * view direction, origin = camera position. `Camera::viewport_to_world` does not work headless (it needs `computed.clip_from_view`, set only by the camera system). `PerspectiveProjection::aspect_ratio` is set at construction and never updated by any system (`update()` is only called in test helpers), so the manual ray always matches the real projection matrix. Verified against Bevy's actual projection matrix in a scratch project (round-trip ≈ 5e-7).
- **Systems cannot mix `&mut World` with other world-access params (B0002, Bevy 0.20)** — a system parameter `&mut World` conflicts with any other world-access parameter (`Query`, `Res`, `ResMut`, other queries). Use `Query<...>` system params and iterate via `.iter()`/`.iter_mut()` (the repo's established pattern); `&mut World` works only as the sole world-access parameter (e.g. in a free function called from a test).
- **`World::query` borrow rule (Bevy 0.20)** — `world.query::<T>()` takes `&mut self`; `.single(world)`/`.iter(world)` take `&World`; the returned references keep the world borrowed, so the world cannot be used as `&mut` while they are alive — extract owned data (fov, aspect, rotation, translation, window width/height) in a block before reusing the world.
- **`MessageReader` is not an Iterator in Bevy 0.20** — read messages via `events.read()` (the param must be `mut`), not `for e in &events`; also available: `is_empty()`/`clear()`.
- **`World::spawn` returns `EntityWorldMut` in Bevy 0.20** — call `.id()` to get an `Entity` (e.g. `app.world_mut().spawn(Window::default()).id()`).
- **Headless input-event tests (Bevy 0.20)** — `MinimalPlugins` does not register input messages; register them yourself with `app.add_message::<CursorMoved>()` / `app.add_message::<MouseButtonInput>()` (idempotent — the real app's WindowPlugin/InputPlugin register the same), spawn a `Window::default()` entity for the resolution, and inject events with `world.write_message(...)`.
- **Camera aim with `Quat::from_rotation_arc` (Bevy 0.20)** — `from_rotation_arc(from, to)` rotates `from` → `to`, so `Quat::from_rotation_arc(Vec3::Z, -look)` makes a camera (which looks along local −Z) point at the target.
- **Drag velocity must be re-applied every frame (BDF1)** — the solver overwrites `body.velocity` at the end of each step (BDF1), so any external velocity driving (e.g. drag: `velocity = (target − position) * K`) must be re-applied each frame, ordered after `step_physics` and before `update_transforms` (which copies solver state into transforms).
- **Hard constraints are infinite-stiffness `Joint`s (`avbd-bevy/src/flag.rs`)** — `Joint::new(&bodies, Some(a), b, r_a, r_b, f32::INFINITY, stiffness_ang, f32::INFINITY)`: `stiffness_lin = infinity` pins the relative position (hard ball joint, used to attach cloth nodes to the pole); `stiffness_ang = 0.0` gives free rotation; a large `stiffness_ang` makes the joint resist bending (used between pole segments). The angular penalty starts at `PENALTY_MIN` (1.0) after the clamp in `initialize()` and ramps by `|C|·beta_ang` per Gauss-Seidel iteration, capping at `stiffness_ang` — so the *effective* angular stiffness is the cap, and the iteration count determines how fast it is reached within a step. `r_a`/`r_b` are in each body's local frame (e.g. pin a cloth node at height `y` to segment `seg = y.round()` with `r_a = (left_x, y − seg, 0)`).
- **Per-scene gravity tuning** — `Solver::gravity` is a public scalar (default −10, applied along Y in this Y-up port) and can be set per scene (e.g. `solver.gravity = -5.0` for the flag) to tune how heavily the cloth sags without touching solver code.
- **Periodic wind is a velocity kick re-applied each frame** — since BDF1 overwrites velocity at the end of each step, wind must be re-applied every frame after `step_physics` (like drag): `velocity += wind * dt` (a kick, not a force), with `wind = base + gust * sin(2π·steps·dt/T)` computed from `solver.steps * solver.dt` so it is deterministic and frame-rate independent. A +X wind along the flag's length creates spring tension that holds the cloth taut (the classic flag look); a perpendicular (+Z) wind billows the cloth out of plane, which loads the pinned edge and bends the pole.
- **Entity-driven debug draw, not gizmos (`avbd-bevy/src/debug_draw.rs`)** — `GizmoStorage` fields are `pub(crate)`, so gizmo contents can't be inspected or asserted from tests; mesh attributes can't be mutated after extraction (`MESH_EXTRACTED_ERROR`). Drive every debug visual purely through the entity's `Transform` (translation for position, rotation + scale for direction/length), reusing the existing unit-segment-mesh + scale/rotation pattern from `update_spring_lines`. This keeps the draw verifiable in headless tests and consistent with the rest of the crate.
- **Expose per-force debug data through the `Force` trait (`avbd-solver/src/force.rs`)** — `Solver::forces` is `Vec<Box<dyn Force>>` and cannot be downcast (no `Box<dyn Force + Any>`), so the only way for the app to read contact data generically is a public trait method. Add `debug_contacts(&self, _bodies) -> Vec<DebugContact>` with a **default implementation returning an empty vec** so existing implementors (Spring, Joint, MockForce) are unaffected; only `Manifold` overrides it. `DebugContact` fields are in solver space (glam 0.34): `position` = `maths::transform(body_a.position, body_a.orientation, contact.r_a)`, `normal` = `basis.row(0)` (points B→A), `force` = `contact.lambda` (the clamped world-space force).
- **One enum component + one `&mut Transform` query avoids B0001 (Bevy 0.20)** — two `Query<(..., &mut Transform)>` params in the *same* system conflict (Bevy treats two `&mut Transform` writes as conflicting, B0001). Give every debug entity a single enum component (`DebugDrawEntity::Marker { index }` / `Normal { index }` / `Arrow { solver_id }`) and update them all with one `Query<(&DebugDrawEntity, &mut Transform)>` in a single loop. `Commands::get_mut` does not exist in 0.20 — use `Query` params.
- **`Commands::spawn` is deferred — new entities are invisible within the same system** — spawns/destroys are queued and flushed at the end of the system, so the system's own `Query` does not see entities it just spawned (their transforms stay at the origin). In tests, run one extra `app.update()` after enabling the draw so the update loop sees the spawned entities and applies their transforms before asserting.
- **Entity pools are prefixes with embedded indices (grow/trim from the back)** — because query iteration order is not guaranteed, embed the index in each component (not in the position in the pool) and keep the pool as a prefix of the current contact/body list: spawn with the next index when it grows, despawn the last element when it shrinks. The extra (back) entities are always the ones to remove, and the index always maps to the current frame's list.
- **Use the box pile scene to verify contact-driven draw (`avbd-bevy/src/box_pile.rs`)** — the box pile builds the solver with *empty* forces, so the solver's `step()` creates `Manifold` forces dynamically via broad phase; after the ball settles (~150–300 frames at 1/60 s) real contact manifolds exist. The flag scene has only joints/springs (no contacts), so it cannot exercise contact draw.
- **Contact count is not stable while settling — assert tracking, not equality** — a ball resting on a pile jitters, so the contact count drifts between frames (e.g. 130 → 131 over 30 frames). The "draw updates each frame" assertion should check that the marker/normal pool count equals the *current* contact count and that each marker sits at its *current* contact point, rather than asserting the count is unchanged from an earlier frame.
- **Velocity-driven visuals must update after `step_physics` (BDF1)** — the solver overwrites `velocity` at the end of each step, so velocity arrows (and any velocity-based visual) must run after `step_physics`. The update system is ordered `update_debug_draw.after(step_physics).after(toggle_debug_draw)`.
- **Bevy 0.20 gotchas (debug draw)** — `KeyboardInput` is **not** in `bevy::prelude`; import `bevy::input::keyboard::{KeyboardInput, Key, KeyCode}` and `bevy::input::ButtonState` (`KeyCode` *is* in the prelude). `Key` is `#[non_exhaustive]` but `Key::Character("g".into())` still constructs. `Handle` is not `Copy`, so a resource holding handles must not derive `Copy` — clone handles when reading from `Res`. `World::spawn` returns `EntityWorldMut` (call `.id()`).
- **Fixed timestep + accumulation (`avbd-bevy/src/physics.rs`)** — `step_physics` accumulates the frame delta into `SolverResource::accumulator` (clamped to 0.1 s to avoid a death spiral after a long stall) and then steps while `accumulator >= dt - 1e-6`: `accumulator -= dt; solver.step();`. The **1e-6 epsilon is essential**: an f32 frame delta that should equal `dt` (1/60 s) can round to just below `dt`, and a strict `>=` comparison would drop a step. Because every frame advances simulation by an integer number of fixed `dt` steps, the solver runs the same step sequence at any refresh rate — that is the frame-rate independence. Verify headlessly with `TimeUpdateStrategy::ManualDuration`: N frames at 1/30 s → exactly 60 solver steps (rate = 1/dt). Note the first update has delta = 0, so the first frame steps nothing.
- **Vertex coloring for a parallel primal (`avbd-solver/src/coloring.rs`)** — the body graph has one vertex per body and an undirected edge between two bodies whenever a force connects them (adjacent bodies must not be updated concurrently in the primal step, since each body's update reads the current state of already-processed bodies). `color_bodies(bodies, forces)` builds the adjacency list via the `Force::body_indices() -> Option<(usize, usize)>` trait method — **default `None`**, following the default-empty `debug_contacts` precedent so existing implementors are unaffected — then greedily assigns each body (in body-index order) the smallest non-negative color not used by its already-colored neighbors. This always yields a valid coloring (adjacent ⇒ different color) using at most `degree + 1` colors, in O(V·degree). A world-anchored joint (`body_a = None`) returns `None`, adding no body–body edge. The solver stores the result in `Solver::body_colors` and recomputes it each step after the force set is finalized (post broad phase + force init), so the graph exactly matches the forces stamped in the primal loop.
- **Rayon parallel primal — per-color-class two-phase (`avbd-solver/src/solver.rs`)** — the parallel primal (`primal_iteration_parallel`) runs one phase pair per color class. Phase 1 (parallel): `indices.par_iter().map(|body_idx| compute_body_delta(bodies, forces, params, body_idx, dt2)).collect()` computes every body's displacement concurrently — this is race-free because the whole phase is read-only (forces' `update_primal` takes `&self`, bodies are read into `Copy` locals). Phase 2 (write-back): apply the collected deltas sequentially; each write targets a distinct body (no two same-color bodies share a force), so it is also race-free. This two-phase split is **required** because the write-back needs `&mut self.bodies[i]` while the force stamping needs `&self.bodies` — they cannot overlap. The shared `compute_body_delta` helper (read state → stamp forces → `maths::solve` → return `(dx_lin, dx_ang)`) is used by *both* the sequential and parallel loops; the only difference is which neighbors' mid-iteration state each body reads. `Force` must be `Send + Sync` (a rayon `par_iter().map` closure must be `Send + Sync`, so `dyn Force` needs `Send`); import via `use rayon::prelude::*` (`par_iter` is not at `rayon::par_iter`). The parallel step is exposed as `step_parallel()` while `step()` stays sequential (default), because the existing tight-tolerance tests are tuned to sequential numerics.
- **Comparing parallel vs. sequential solver steps** — a color-grouped (block) Gauss-Seidel primal does not reproduce the sequential ordering, so the per-step trajectory differs and the difference is *not* zero: on the card-tower scene the max per-body position difference peaks at ~0.23 in the early transient and decays to ~1e-3 at the shared equilibrium. A comparison test should therefore (1) assert finiteness every step (catches data-race blowups), (2) bound the transient with a loose tolerance (measured peak ~0.23 → assert `< 0.5`), and (3) assert the *final* equilibrium tightly (`< 1e-2`), rather than demanding exact equality.
- **Timing a broad phase against the naive O(n²) reference (`avbd-solver/src/broad_phase.rs`)** — to verify the spatial hash beats the naive sweep on a large scene: build the scene once (5,000 boxes), time each method over 3 runs keeping the *best* run, and assert `hash < naive` plus a 2× margin (measured ~4.6×: ~250 ms naive vs ~53 ms hash in debug) — the margin, not the absolute ms, makes the test stable across machines and CI load. Track the best value with `let mut best = f64::INFINITY; best = best.min(ms);` — `Iterator::min()` can't be used because `f64` is not `Ord`. Note rustc 1.100.1 changed `Duration::as_millis()` to return `u128` (was `f64`); use `as_secs_f64() * 1000.0` for float milliseconds that compile on all toolchains.
- **`constrained_to` scan → O(1) `HashSet` over `body_indices()` (`avbd-solver/src/solver.rs`)** — the broad phase's "already constrained" check `self.forces.iter().any(|f| f.constrained_to(a, b))` is O(n_forces) per candidate pair, i.e. O(n_pairs × n_forces). On the 5,000-box scene (31,704 candidate pairs, ~5,000 forces) it was ~1,050 ms — the entire step (~1,000 ms/step, ~60× over the 16.67 ms budget), while the spatial hash itself was only ~4 ms. For every force type `constrained_to(a, b)` is exactly equivalent to the normalized `body_indices()` pair, so build `HashSet<(usize, usize)>` once from `forces.iter().filter_map(|f| f.body_indices()).map(|(a, b)| (a.min(b), a.max(b)))` and do an O(1) `contains` per candidate pair (insert after pushing a new manifold as a guard). This is behavior-identical (all existing tests pass) and drops the step to ~11 ms. General lesson: any "is there an existing force for this pair" membership test over `Vec<Box<dyn Force>>` should go through the trait's `body_indices()` into a hash set, never a linear `constrained_to` scan.
- **wgpu 30.0.2 + naga 30.0.2 WGSL dialect (not the spec's WGSL) (`avbd-solver/src/gpu/mod.rs`)** — the WGSL that naga 30.0.2 accepts deviates from the spec in ways that only surface at shader-compile time, so iterate with a small probe binary against the real device: (1) storage access is `read`/`write`/`read_write` — **not** the spec's `read_only` ("unknown access: `read_only`"); (2) builtins are function parameters with the `@builtin(...)` attribute (`fn main(@builtin(global_invocation_id) id: vec3<u32>)`), not the spec's `built-in.global_invocation_id`; (3) assigning to a swizzle (`out[i].xyz = v`) is rejected ("WGSL does not support assignments to swizzles") — write whole `vec4` elements instead. API notes: `create_bind_group_layout`/`create_pipeline_layout`/`create_compute_pipeline` take `&Descriptor` (a reference); buffer sizes/offsets are `u64` (`BufferAddress`); `queue.write_buffer` requires `COPY_DST` on the source buffer. Sync: `device.poll(PollType::wait_indefinitely())` is the blocking primitive — `on_submitted_work_done` callbacks only fire after a poll, and readback needs a staging buffer → `map_async` → poll → `get_mapped_range`.
- **GPU-vs-CPU verification of the primal solve (`avbd-solver/src/gpu/mod.rs`)** — the GPU step is a pure function of the stamped per-body systems, so verify it by comparing on the *same* stamped systems rather than stepping the whole solver: build the scene via public API, `force.initialize`, `solver.stamp_body_systems()`, run `gpu.primal_step(&systems)`, and compare against the per-body CPU reference (`maths::solve(lhs_lin, lhs_ang, lhs_cross, -rhs_lin, -rhs_ang)` + inline `quat_add_vec3`) at 1e-5. Also assert (a) outputs are finite (catches GPU blowups), (b) the delta is non-zero (guards against the test passing vacuously on zero systems), and (c) static bodies (`mass <= 0`) are returned exactly unchanged. The GPU test skips gracefully (early return) if no Vulkan adapter is available.
- **Headless C++ reference harness for the AVBD demo (`savant117/avbd-demo3d`)** — the interactive demo needs a display (no Xvfb in this environment), so for reference metrics compile the solver sources directly with a custom `main` (`g++ -O2 -std=c++17 harness.cpp source/{solver,manifold,collide,force,joint,spring,rigid}.cpp -I source -I <mesa-dev>/usr/include -o harness`; the physics sources use no GL symbols, so no `-lGL` is needed). Key gotchas: (1) CMake 4.5.1 does **not** honor `CMAKE_PREFIX_PATH` in `find_library`/`find_path` — satisfy `find_package(OpenGL)` with explicit cache vars (`-DOPENGL_INCLUDE_DIR=... -DOPENGL_opengl_LIBRARY=...` etc.); (2) the C++ `Rigid` constructor **prepends** to `solver->bodies`, so body list order is the reverse of creation order — capture body pointers at creation time in the harness instead of indexing the list; (3) manifolds with zero contacts are deleted after their step, so `solver->forces` always holds only *active* contacts — the contact count at rest is a meaningful metric, not zero; (4) verify the vtable-based type check works as expected (verified: `vtable[2]` is `initialize` for all three force types).
- **C++ vs Rust coordinate conventions for AVBD** — the C++ reference is Z-up (gravity `-10` along Z), the Rust port is Y-up. Scene parameters are identical after the Z↔Y axis swap, so C++ z-coordinates correspond to Rust y-coordinates in comparisons. Energy comparisons must use the same gravity axis (PE = m·|g|·z in C++ / m·|g|·y in Rust).
- **Headless metric-recording tests for cross-language comparison (US-033)** — to compare the Rust solver against the C++ reference, add `#[test]`s that build the *identical* scene with *identical* parameters (Z↔Y axis swap), step a fixed number of steps (600), and `println!` the metrics (initial/final energy, contact counts at steps 1/30/100/300/599, max height, final per-body position/velocity/angular-velocity/rotErr table). **Do not assert the values** — contact counts and positions jitter while settling; assert only finiteness and robust sanity checks (ground never moves, stack order preserved, final velocity ~0). Run the test binary directly with `--nocapture` to capture stdout into a `logs/` markdown file. For energy to be directly comparable, accumulate in **f64 with the same operand order as the C++ harness** (`moment * angVel * angVel` per axis, `mass * (-gravity) * pos`); any residual difference is then purely solver-state divergence (measured: card tower final energy Δ 0.024 of 543.78, chain mail Δ 0.026 of 283.41, positions within ~1e-3 — i.e. f32 operation-order divergence accumulating over 600 steps, not a porting bug). Contact counts come from the force list (active manifolds only) plus `Force::debug_contacts(&bodies)` lengths — the `Manifold::contacts` field is private and `Vec<Box<dyn Force>>` cannot be downcast.
- **AVBD vs VBD comparison via `SolverParams::vbd_mode` (US-022)** — to compare the augmented-Lagrangian method against its non-augmented baseline (VBD), add a `vbd_mode: bool` to `SolverParams` (the only channel from the solver to forces) and gate the *dual* update in `Joint::update_dual` and `Manifold::update_dual` behind `if !params.vbd_mode` — skipping both the penalty ramp (`penalty += |C|·beta`, clamped to the material stiffness) and the lambda update. The primal block descent and the spring forces are identical in both modes, so the only difference is the augmented dual update; in VBD mode the penalty stays at its initial clamped value (1.0 after `initialize`), which is exactly the fixed-penalty baseline. To measure the outcome on the heterogeneous force list, add a `constraint_error(&self, bodies) -> f32` trait method with a **default of `0.0`** (Spring: `|length − rest|`; Joint: distance between the two world-space attachment points, 0 when satisfied) so the test can sum violations without downcasting. The sweep (1/5/20/100 iterations, fresh solver per config, 60 steps so the dynamics develop) is clearly shown by the joint-dominated flag scene (AVBD constraint error 0.069 vs VBD 2.33 at 100 iterations — 34×); a spring-dominated scene (paper Fig. 4) shows the two methods essentially tied, confirming the augmented-Lagrangian advantage only manifests through penalty-based forces (joints/manifolds), not springs.
- **Mass-ratio sweep of the 50-link pendulum (US-023, `avbd-solver/src/solver.rs`)** — the pendulum is 50 unit cubes (1×1×1, friction 0.5) joined by 49 ball-socket joints with `stiffness_lin = f32::INFINITY`, `stiffness_ang = 0.0` (free rotation — the links swing) and no fracture; body 0 is a fixed anchor (density 0), bodies 1–48 have density 1, body 49 (the end ball) has density = the mass ratio. Tilt the whole chain 30° about Z (position `(i·sin θ, −i·cos θ, 0)`, orientation `Quat::from_axis_angle(Vec3::Z, θ)`) and release from rest. Key numbers: 100 steps × 500 iterations per ratio takes ~10 s per ratio in debug (60 s for all 6 ratios); the stretching transient peaks around step 50 (max segment deviation 0.0335 = 3.35% of rest length) and settles — so a 100-step window comfortably captures both the transient and the swing. Reuse the t18 tolerances: `SEG_TOL = 0.1` (10% of rest length, the "no excessive stretching" check) and `SWING_EPS = 1.0` (the ball must move more than this). For the mass ratio, assert finiteness of position/velocity/orientation/angular velocity at *every* step (not just the final step), plus: max segment deviation < SEG_TOL, max ball displacement > SWING_EPS, finite energy/constraint error, and the anchor staying at the origin. The summed joint constraint error grows with the mass ratio (0.012 → 0.616 over 1:1 → 50,000:1) — expected residual for an extreme ratio, not a failure.
- **Point-contact sequential-impulse tipping artifact (US-034, `avbd-solver/src/sequential_impulse.rs`)** — when comparing AVBD against a from-scratch Box2D-style sequential-impulse solver on the friction-slide scene (paper Fig. 11), the SI solver's friction impulses applied at the four bottom corners produce a net torque about the axis perpendicular to the slide. A point-contact solver cannot redistribute the normal force across the contact face to balance that torque (a real block's normal force shifts toward the leading edge and stays flat), so the block tilts (up to ~0.24 rad at μ=0.1), lifts its back edge, slides on only two contacts, and the effective friction drops below μ·N — the stopping distance overshoots the analytic value by +7.5% to +13.8%, and the overshoot grows with μ (the friction torque scales with μ·N). AVBD's augmented-Lagrangian manifold distributes the normal force across all four contacts and balances the torque, so the block stays flat (tilt 0.0 rad) and comes fully to rest (|v| ≈ 1e-5). A point-contact SI solver is therefore a *legitimate* reference that behaves differently — document the discrepancy rather than treating it as a bug; do not "fix" it by removing the tipping.
- **Cross-solver comparison tests (US-034)** — build the identical scene with a shared helper (`friction_slide_scene(mu)` — ground `(100,1,100)` mass 0 friction μ at origin; unit cube mass 1 friction μ at `(0,1,0)` with v0 `(5,0,0)`), run both solvers for the same step count (600 × dt=1/60) and print the metrics (stopping distance + deviation from the analytic `d = v0²/(2·μ·g)`), so they can be pasted into the `logs/` doc. Assert only invariants that hold for *both* solvers (finiteness every step, ground never moves, stopping distance decreases with μ); leave solver-specific behavior (residual velocity, tilt, sideways drift) as printed output with relaxed bounds. This follows the US-033 pattern (assert finiteness + robust sanity checks, never the exact values). Note the methodological difference: the SI solver applies full gravity every step and cancels it via normal impulses, while AVBD applies gravity × `accel_weight` (zero when supported by the ground) — state this in any comparison doc.
- **Documented defaults must be verified against the code, not the paper (US-024)** — the paper's Table 2 lists "used" values β = 10, α = 0.95, γ = 0.99, but the C++ `Solver::defaultParams` uses βLin = 10000, βAng = 100, α = 0.99, γ = 0.999; the C++ comment explains the demo's larger β "depends on the length, mass, and constraint function scales (ie units) of your simulation". The Rust `Solver::new()` mirrors the C++ demo exactly, so README defaults come from `Solver::new()` (guarded by the `t14_solver_new_uses_cpp_default_params` test) plus the `const`s in `manifold.rs`/`joint.rs` — and the README should explicitly note the paper deviation rather than silently picking one source.
- **Performance measurements via a scratch crate with a path dependency (US-025)** — to measure step cost at arbitrary body counts/iteration counts without touching the repo (the Criterion bench is fixed at 5,000 boxes / 4 iterations), create a throwaway crate in `/tmp` with `avbd-solver = { path = "/home/combine/agent/physics/avbd-solver" }`, build with `CARGO_TARGET_DIR=/home/combine/agent/physics/target cargo build --release --offline` (reuses the workspace's compiled deps), and time `Solver::step()` with 60 warmup steps + a best-of-3 measurement (matching the best-of-3 convention in `broad_phase.rs` tests). The public API surface needed is just `Solver::new(bodies, vec![])`, `solver.iterations`, `solver.step()`, `solver.forces.len()`, and `RigidBody::new(size, density, friction, position, velocity)`. Reuse the benchmark's exact scene builder (50×50×2 grid, 1.1 spacing, unit cubes) truncated to N bodies so the numbers are comparable with the Criterion benchmark.
- **The canonical 5,000-box grid has no active contacts — the layers fall *together*, not through each other (US-025)** — both layers have identical mass and gravity, so they accelerate identically and the 1.1 center spacing is preserved forever; the boxes never overlap and `forces` stays 0 for the entire run. The README previously said the layers "fall through each other" — inaccurate; the measured `forces = 0` confirms the correct story. Performance numbers for the canonical grid therefore exclude contact-solve cost entirely (that cost is covered by the "with a ground" stress-test note: ~430 ms/step sequential).
- **README FPS columns are a physics-only ceiling, not measured app FPS (US-025)** — compute `FPS = 1000 / step_time_ms` (the maximum frame rate physics alone can sustain) and label it as such; the actual app FPS also depends on Bevy rendering, which was not measured.

---

## 2026-12-04 — OBB-OBB SAT narrow-phase port (`avbd-solver/src/collision.rs`)

### What was done
- Confirmed `collision.rs` is a faithful, near-verbatim port of the C++ reference (`savant117/avbd-demo3d/source/collide.cpp`) — axis test order (A faces → B faces → edges), face-vs-edge tolerance, feature-key bit layout, `addContact` midpoint-merge, and `MAX_CONTACTS` guard all match.
- Built a standalone C++ harness (`/tmp/opencode/obbdemo/`: `collide.cpp`, `maths.h`, `main.cpp`, `search.cpp`) to capture ground truth for 12 configurations; the Rust runtime output matches the C++ output exactly.
- Fixed 3 unit tests whose **expected values were wrong** (written against wrong assumptions about which contact path a config triggers) to match C++ ground truth:
  - `t20_face_face_unit_cubes_offset_y`: y=0.5 (deep) actually selects the edge axis → changed to y=0.9 (shallow) for a true 4-contact face-face case, with exact corner assertions.
  - `t20_face_face_uneven_boxes`: x=0.75 → x=0.9 (true face path), with exact corner assertions.
  - `t20_edge_edge_crossing_boxes`: corrected rA/rB, feature key, and basis normal to C++ values.
- Added 5 new tests: `t20_edge_deep_penetration` (edge path), `t20_corner_face`, `t20_no_collision_gap`, `t20_no_collision_diagonal` (no false positives), `t20_face_b_reference` (reference_is_a=false path with a rotated body).

### Learnings
- **The C++ reference is the source of truth for expected values.** The 3 failing tests were failing because their expectations were wrong, not the implementation. When in doubt, capture ground truth from the C++ harness instead of reasoning from geometry.
- **Face-vs-edge selection is tolerance-driven, not purely geometric.** `0.95 * edgeSep > faceSep + 0.01` means two unit cubes stacked at offset 0.5 give a single edge contact, while at offset 0.9 they give 4 face contacts. Do not assume a "face" configuration produces face contacts.
- **Feature-key classification can differ from visual geometry.** A corner-into-face configuration produced an EDGE key (axisA=0, axisB=2), not a face key. SAT classifies by the minimum-penetration axis, not the visual contact type.
- **`r_a`/`r_b` are in each body's local frame** (not world), and basis row 0 is the normal from B to A.
- **Quaternion convention matches C++ and Rust.** `rotate` = `v + 2w(u×v) + u×(u×v)` with `(x,y,z,w)`; C++ `sinf`/`cosf` (float) and Rust `f32` sin/cos are close enough that the rotated FaceB test passes with 1e-4 tolerance.

### Validation
- `cargo build`: passes (avbd-solver + avbd-bevy).
- `cargo test`: all green — 92 solver tests + 6 bevy tests, 0 failed. All 8 collision tests pass.
- No git commits made (engine commits automatically).

## 2026-12-05 - US-007

### What was implemented
- `Manifold` (contact) force in `avbd-solver/src/forces/manifold.rs`, ported from the C++ `Manifold` (`savant117/avbd-demo3d/source/manifold.cpp`). Implements the `Force` trait with:
  - `initialize` — computes friction `sqrt(fA·fB)`, runs the narrow-phase `collide`, merges old contacts into new ones by feature key (carrying over `c0`/`penalty`/`lambda`/`stick`; refreshing `r_a`/`r_b` only when not sticking), computes `C0 = basis*(xA−xB) + (COLLISION_MARGIN, 0, 0)`, warmstarts `lambda *= alpha*gamma` and ramps `penalty = clamp(penalty*gamma, PENALTY_MIN, PENALTY_MAX)`; returns `!contacts.is_empty()`.
  - `update_primal` — per-contact Taylor approximation `C = C0*(1−alpha) + jALin*dqALin + jBLin*dqBLin + jAAng*dqAAng + jBAng*dqBAng`; force `F = K*C + lambda`; clamps normal (`F[0] = min(F[0], 0)`) and friction cone (`|t| ≤ μ·n`); stamps Hessian (`jLinT*K*jLin`, `jAngT*K*jAng`, `jAngT*K*jLin`) and RHS (`jLinT*F`, `jAngT*F`), selecting the Jacobian of the body being processed.
  - `update_dual` — recomputes `C` and `F`, stores `lambda = F`, ramps `penalty[0]` when `F[0] < 0`, and ramps `penalty[1..2]` + sets `stick = |C[1..2]| < STICK_THRESH` only while within the friction cone (exactly matching the C++ branch structure).
  - Contact merging by feature key and `COLLISION_MARGIN` (0.01) as specified.
- Reused the `orientation_sub` angular-delta helper (matches C++ `quat - quat`) and the row-major→column-major `Mat3::from_rows` convention for the angular Jacobian.
- Added 13 unit tests (`t16_manifold_*`) covering: fresh state, inactive-when-no-contact, contact storage + warmstart, feature-key merging, primal Hessian/force stamping, opposite signs per body, skipping unrelated bodies, normal+friction clamping, dual lambda/penalty ramping, friction-cone clamping (with/without normal), object safety, and a 200-step box-on-ground integration test (finite state, ground fixed, box supported).
- Registered `pub mod manifold;` in `forces/mod.rs`.

### Files changed
- `avbd-solver/src/forces/manifold.rs` — **new** (the `Manifold` force + `ManifoldContact` + 13 tests).
- `avbd-solver/src/forces/mod.rs` — added `pub mod manifold;`.

### Learnings:
- **The C++ reference is the source of truth for component layout.** My first `c0` assertion failed because I assumed the penetration lands in `c0.y`; in fact `C0.x` is the normal component (basis row 0) and the margin is added to `C0.x`. Always verify which axis holds the normal by tracing the basis rows, not by assuming world axes.
- **`box` is a Rust reserved keyword** — cannot be used as a bare identifier in test code; use `cube` or `r#box`.
- **The bevy test `t05_workspace_cargo_test_succeeds` shells out to `cargo test` at the workspace root**, so any solver test failure surfaces as a bevy test failure. The full `cargo test` (105 solver + 6 bevy) is the real gate.

## 2026-12-05 - US-026

### What was implemented
- Wired the `Manifold` contact force into `Solver::step()` with a naive O(n²) broad phase (matching C++ `solver.cpp` lines 134–147): for every pair of bodies whose bounding spheres overlap (`dp·dp <= r_a·r_a` with each radius = half the space diagonal) and that has no existing force between them, a `Manifold` is created and pushed onto the force list.
- Persistence: a surviving manifold is itself a force, so `constrained_to(a, b)` (order-insensitive, added to the `Force` trait) makes the broad phase reuse the existing manifold — no duplicates — while the feature-key merge in `Manifold::initialize` carries the per-contact state (`c0`, `penalty`, `lambda`, `stick`) across frames. When the pair separates, the manifold's `initialize` returns false and the solver drops it; it is recreated fresh on re-contact.
- Added `constrained_to` to the `Force` trait and all implementors: `Manifold`, `Spring`, `Joint` (order-insensitive, handles the `Option<usize>` body_a), `MockForce`, and `MockActiveFlag` (returns `false`).
- Added 6 unit tests:
  - `t18_solver_broad_phase_creates_manifold_for_overlapping_pair` — overlapping pair gets exactly one force (the manifold) after one step.
  - `t18_solver_broad_phase_ignores_non_overlapping_pairs` — 5-unit separation → no manifold.
  - `t18_solver_broad_phase_skips_constrained_pairs` — a spring between the pair suppresses manifold creation.
  - `t18_solver_manifold_persists_across_frames` — cube on fixed ground: the pair's force count stays exactly 1 over 10 steps (no duplicates, not dropped) and the cube remains supported.
  - `t18_solver_manifold_removed_when_bodies_separate` — pulling the bodies apart drops the manifold.
  - `t16_manifold_contact_state_persists_across_steps` — direct `Manifold` test: a sentinel penalty (500) injected between two `initialize` calls decays to 499.5 (500·γ) instead of resetting to PENALTY_MIN (1.0), proving the per-contact state is merged by feature key across frames.

### Files changed
- `avbd-solver/src/solver.rs` — broad phase in `step()` (replaced the TODO placeholder); `use crate::forces::manifold::Manifold`; updated module doc; new `t18_solver_*` tests + `force_count_for_pair` helper.
- `avbd-solver/src/force.rs` — `constrained_to(body_a, body_b) -> bool` added to the `Force` trait (order-insensitive); `MockForce` implements it.
- `avbd-solver/src/forces/manifold.rs` — `Manifold::constrained_to`; new `t16_manifold_contact_state_persists_across_steps` test.
- `avbd-solver/src/forces/spring.rs`, `avbd-solver/src/forces/joint.rs` — `constrained_to` implementations.
- `.ralph-tui/progress.md` — this section + two new codebase patterns.

### Learnings
- **`dyn Force + Any` is invalid** — `Any` is not an auto trait (E0225), so the solver's `Vec<Box<dyn Force>>` cannot be downcast to concrete types. Persistence is verified through the public API: count forces connecting a pair via `constrained_to` (must stay 1, never 2); internal state assertions belong in the concrete type's own test module.
- **`RigidBody::new(size, density, friction, position, velocity)`** — the third argument is friction, not radius; the bounding radius is computed as half the space diagonal (`(size*0.5).length()`), so a unit cube has radius ≈ 0.866, not 0.5. Broad-phase overlap thresholds in tests must use this value (two unit cubes overlap up to ~1.732 center distance).
- **The narrow phase has no margin** — `collide` returns contacts only for actual intersection (SAT `separation > 0.0` rejects); `COLLISION_MARGIN` (0.01) is applied only in `Manifold::initialize` via `C0 = basis*(xA−xB) + (margin, 0, 0)`, making the contact force a dead zone: force applies only when penetration exceeds the margin.
- **Broad phase runs before initialization** — a manifold created by the broad phase in the same step is initialized immediately (the drain loop), so a fresh manifold can be created *and* dropped in one step if the bodies are within bounding-sphere distance but not actually intersecting.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 111 solver + 6 bevy = 117 passing, 0 failed (baseline was 105 + 6 = 111; the 6 new tests all pass).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-008

### What was implemented
- Extracted the broad phase out of `Solver::step()` (which US-026 had inlined) into a pure, standalone function `broad_phase(bodies: &[RigidBody]) -> Vec<(usize, usize)>` in `avbd-solver/src/collision.rs` (per PLAN.md / lib.rs, collision.rs is where broad + narrow phase live).
- The function returns every pair `(a, b)` with `a < b` whose bounding spheres overlap, using exactly the C++ spatial test: `dot(dp, dp) <= r * r` with `dp = position_a - position_b` and `r = radius_a + radius_b` (each radius is half the space diagonal of the box — C++ `Rigid::radius`). Pairs come back in the C++ loop order (ascending `a`, then `b`).
- `Solver::step()` now calls `broad_phase(&self.bodies)` first (step 1) and creates a `Manifold` for each candidate pair that has no existing force (`constrained_to` check unchanged), before the force-initialization/drain loop that runs the narrow phase (`Manifold::initialize` -> `collide`). Behavior is unchanged from US-026 — only the spatial test moved into its own testable function.
- Added 8 unit tests in `collision.rs` (`t18_broad_phase_*`) verifying the candidate-pair set for known configurations:
  - `t18_broad_phase_returns_overlapping_pair` — two unit cubes 0.9 apart (inside sum of radii sqrt(3) ≈ 1.732) → `[(0, 1)]`.
  - `t18_broad_phase_ignores_non_overlapping_pair` — cubes 5 apart → empty.
  - `t18_broad_phase_mixed_configuration_returns_only_overlapping_pairs` — 3 cubes, only (0, 1) overlapping → `[(0, 1)]`.
  - `t18_broad_phase_all_pairs_close_together` — tight triangle, all 3 pairs candidates in loop order → `[(0, 1), (0, 2), (1, 2)]`.
  - `t18_broad_phase_touching_spheres_are_candidates` — center distance exactly equal to the radius sum is included (the `<=` semantics of the C++ test).
  - `t18_broad_phase_just_outside_radii_is_not_a_candidate` — radius sum + 0.1 → empty.
  - `t18_broad_phase_uses_each_body_radius` — mixed sizes (10x1x1 box + unit cube): 5.0 apart is a candidate, 6.0 is not (sum ≈ 5.916).
  - `t18_broad_phase_empty_and_single_body_have_no_pairs` — 0 and 1 bodies → empty.

### Files changed
- `avbd-solver/src/collision.rs` — new `pub fn broad_phase` (before `collide`) + 8 `t18_broad_phase_*` tests + `cube` test helper.
- `avbd-solver/src/solver.rs` — `step()` broad-phase loop replaced with `for (a, b) in broad_phase(&self.bodies) { ... }`; added `use crate::collision::broad_phase;`; updated the step comment.
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings
- **The C++ broad phase does spatial test and force management in one loop** (`solver.cpp` 138–147); splitting it into a pure spatial-test function (`broad_phase`) keeps the solver's logic identical while making the spatial test independently unit-testable with exact pair-set assertions.
- **Boundary semantics matter**: the C++ test is `<=` (touching bounding spheres are candidates). The exact-boundary test works because `dp.dot(dp)` computes the identical `r * r` product, so the comparison is exactly equal — no floating-point drift.
- **`RigidBody` is not `Copy`/`Clone`** — in tests, a body moved into one `vec![...]` cannot be reused in a second one; construct it fresh per scenario.
- **Test prefix is topic-based, not module-based**: the `t18_*` series covers broad-phase/pendulum work and lives in both `solver.rs` and `joint.rs`. The new function-level tests use `t18_broad_phase_*` (no `solver` qualifier) to group with the existing solver-level `t18_solver_broad_phase_*` tests, and were inserted before the `t20_*` tests in `collision.rs` to keep numeric order.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 119 solver + 6 bevy = 125 passing, 0 failed (baseline was 111 + 6 = 117; the 8 new tests all pass). The 24 lib-test warnings are pre-existing (verified by stashing changes and rebuilding the pristine tree — same 24).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-009

### What was implemented
- Added `t19_solver_card_tower_10_blocks_stable_at_5_iterations` to `avbd-solver/src/solver.rs`: a headless stability test of a 10-block stack (boxes stacked vertically) built exactly from the C++ reference `sceneStack` (fixed 100×1×100 ground, 10 unit cubes with density 1 / friction 0.5 at `(0, i·1.5 + 1.0, 0)` — 0.5 gap between blocks). The solver runs with `iterations = 5` (default is 10) for 600 steps.
- Assertions cover all acceptance criteria:
  - **Finite state**: every body's position, velocity, orientation and angular velocity asserted finite at every step.
  - **No collapse**: vertical order preserved (`y[i] > y[i−1]`), bottom block supported by the ground (`y > 0.4`, ground top face at 0.5), top block stays in (9.5, 15.0).
  - **Bounded penetration**: adjacent-block gap stays > 0.9 (penetration < 0.1) and the bottom block doesn't fall through the ground.
  - **Near initial positions**: no sideways drift (`|x|`, `|z| < 0.1`) and each block falls at most the total initial gap below it (per-block band `[initial_y − 0.5·i − 0.5, initial_y + 0.5]`), with nothing pushed above its initial height.
- Measured behavior: the stack settles into a compact pile — the top block falls ~4.61 (the total initial gap of 4.5 plus the ~0.011 margin penetration per interface), final gap between blocks ~0.988, all velocities < 0.003 by step 600.

### Files changed
- `avbd-solver/src/solver.rs` — new `t19_solver_card_tower_10_blocks_stable_at_5_iterations` test (+85 lines, appended to the existing `mod tests`; no other changes).
- `.ralph-tui/progress.md` — this section + two new codebase patterns.

### Learnings:
- **The C++ `sceneStack` intentionally starts blocks with 0.5 gaps** — the stack *settles* into a compact pile, so "stays near initial positions" needs a per-block band (fall bounded by the gaps below), not a small absolute tolerance. A naive `|Δy| < 0.1` assertion fails for the top block (Δy ≈ 4.6).
- **Equilibrium penetration sits right at the COLLISION_MARGIN** — the contact force only acts past the 0.01 margin, so the settled gap between unit cubes is ~0.988, not 1.0. Bounded-penetration assertions must allow ~0.1 of penetration (gap > 0.9), and the ground-support check must allow the same (bottom block y > 0.4, not 0.5).
- **5 iterations is plenty for this stack** — the test confirms the C++ demo's 10-iteration default isn't needed for a 10-block stack: the run is finite and stable over 600 steps, and the positions barely move between steps 500 and 600.
- **Test prefix `t19` was free** — the t-prefix numbering follows module/topic order (t10–t11 body, t12 force trait, t13 spring, t14 solver, t15 chain, t16 manifold, t17 joint, t18 broad phase/pendulum, t20 SAT); US-009's solver-level integration test uses `t19_solver_*` in solver.rs's test module.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 120 solver + 6 bevy = 126 passing, 0 failed (baseline was 119 + 6 = 125; the 1 new test passes).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-010

### What was implemented
- Added `t21_solver_friction_slide_stops_at_expected_distance` to `avbd-solver/src/solver.rs`: a headless test of a block with initial velocity sliding on a ground plane at several friction coefficients, verifying the friction model (paper Fig. 11).
- Scenario: fixed (mass 0) 100×1×100 ground at the origin and a unit cube (density 1) with initial velocity (5, 0, 0), both given friction μ so the solver's effective friction `sqrt(μA·μB)` is exactly μ. The solver runs 600 steps (10 s at 60 Hz — the slowest slide, μ = 0.1, stops after v0/(μ·g) = 5 s).
- Assertions cover all acceptance criteria:
  - **Consistent stopping distance**: final x-position vs the analytic d = v0²/(2·μ·g) within a 5% relative tolerance (measured deviation 0.33%–2.93% for μ ∈ {0.1, 0.3, 0.5, 0.8}).
  - **Comes to rest**: final velocity and angular velocity < 1e-3 (measured ~1e-5).
  - **Decreasing with μ**: the stopping distances are strictly decreasing across the μ values (12.46 > 4.11 > 2.44 > 1.52).
  - **Sanity**: ground never moves, all state finite, no lift-off (max y < 1.05), no tipping (orientation within 0.01 of identity), no sideways drift (|z| < 0.01), block not fallen through the ground (y > 0.95).

### Files changed
- `avbd-solver/src/solver.rs` — new `t21_solver_friction_slide_stops_at_expected_distance` test (appended to the existing `mod tests`; no other changes).
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings:
- **The friction torque matters at high μ** — friction at the bottom face exerts a torque about the center of mass, so a unit cube sliding with μ = 1.0 and v0 = 5 visibly tips: it lifts off the ground (y reaches 1.11) and lands short of the analytic distance (0.996 vs 1.25, −20%). The flat-slide regime (block stays on the ground, no tipping) holds for μ ≤ 0.8, where the stopping distance agrees with v0²/(2μg) within ~3%. Model-consistency assertions must therefore restrict to the flat-slide regime.
- **The implicit solver is dissipative** — the measured stopping distances are always slightly *shorter* than the analytic value (0.33%–2.93% under), consistent with energy loss in the iterative contact solve. A relative tolerance (~5%) is the right form here: the absolute error grows with the distance itself (12.5 units at μ = 0.1, 1.56 at μ = 0.8).
- **Resting penetration sits exactly at the COLLISION_MARGIN again** — after sliding, the block rests at y = 0.990 (bottom face 0.01 below the ground top face), the same equilibrium as the card tower. Resting-state assertions should expect this.
- **Test prefix `t21`** — t20 is taken by the SAT collision tests (`t20_*` in collision.rs), so the next free number is t21; the friction-slide test is a solver-level integration test, hence the `t21_solver_*` name mirroring `t19_solver_card_tower_*`.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 121 solver + 6 bevy = 127 passing, 0 failed (baseline was 120 + 6 = 126; the 1 new test passes).
- No git commits made (engine commits automatically).


## 2026-12-05 - US-011

### What was implemented
- Added `t22_solver_ball_on_chain_mail_stays_intact` to `avbd-solver/src/solver.rs`: a headless test of a ball dropped onto a chain-mail lattice of boxes, verifying the lattice stays intact while the ball comes to rest on top (paper Fig. 12).
- Scenario: fixed (mass 0) 100×1×100 ground at the origin (top face y = 0.5); a 5×5 grid of unit cubes (density 1, friction 0.5) at 1.1 spacing (0.1 gaps between boxes), centred at y = 1.0 so they rest on the ground; the ball is a 1.2 cube (density 1, friction 0.5 — no sphere body exists in this solver) dropped from rest at (0.55, 4.0, 0.55), straddling the four central boxes.
- Assertions cover all acceptance criteria:
  - **Lattice stays intact**: every box remains within 0.05 of its lattice position in x/z (measured drift ~1e-4), stays at its lattice height y ∈ [0.95, 1.05] (no collapse, no lift-off), and orientation within 0.01 of identity (no tipping).
  - **Ball comes to rest on top**: centre y ∈ (2.0, 2.15) — measured 2.08, which matches lattice top (1.5) + half-height (0.6) − COLLISION_MARGIN (0.01) ≈ 2.09, and excludes both fall-through (ball on the ground, centre ~1.1) and fly-away; x/z within 0.05 of the drop point (no sideways drift); final velocity and angular velocity < 1e-3 (measured ~1e-5).
  - **State stays finite**: all positions and velocities finite at every step (600 steps at 60 Hz); orientations and angular velocities finite at the end; ground never moves.

### Files changed
- `avbd-solver/src/solver.rs` — new `t22_solver_ball_on_chain_mail_stays_intact` test (appended to the existing `mod tests`; no other changes).
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings:
- **The C++ reference has no chain-mail scene** — the main-branch `scenes.h` only contains Empty, Ground, Dynamic Friction, Static Friction, Pyramid, Rope, Heavy Rope, Spring, Spring Ratio, Stack, Stack Ratio, Soft Body, Bridge, Breakable; the paper itself is not on arXiv. The scene was therefore designed from the acceptance criteria, not ported.
- **The "ball" must be a cube** — `RigidBody` only supports box geometry. A 1.2 cube at (0.55, 0.55) over a 1.1-spaced grid straddles the four central boxes symmetrically (0.55 overlap on each), which makes it a genuine multi-contact stress test rather than a simple single-support rest.
- **Measured equilibrium matches the margin-based prediction**: ball rest centre 2.0798 vs expected 1.5 + 0.6 − 0.01 = 2.09; box drift ~1e-4; final ball velocity ~1e-5. Band assertions (~0.05) are comfortably safe; tight tolerances would be brittle.
- **Gotchas hit again**: `box` is a reserved keyword (use `cube` as a variable name), and `abs_diff_eq` is a glam `Vec3`/`Mat3` method — scalar comparisons must be `(a - b).abs() < eps` (the established pattern in this file).

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 122 solver + 6 bevy = 128 passing, 0 failed (baseline was 121 + 6 = 127; the 1 new test passes).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-012

### What was implemented
- `Solver::pick` (OBB raycast) in `avbd-solver/src/solver.rs`, a faithful port of C++ `Solver::pick` (`/tmp/opencode/solver.cpp`): for every body with `mass > 0`, the ray is transformed into body-local space (`rotate(orientation.conjugate(), origin - position)` / `rotate(orientation.conjugate(), dir)`) and the standard OBB slab test runs (per-axis near/far distances, `tEnter = max`, `tExit = min`, miss if `tEnter > tExit`; axes with `|d[i]| < 1e-6` only check the origin is inside the slab). The body with the smallest `tHit` wins; returns `Option<PickHit>` (`body` index, `local` hit point, `normal` of the struck face — both in the body's local frame).
- `PickHit` struct + `pick_face_normal`/`axis_unit` helpers: the hit normal is the outward normal of the entry face when the ray arrives from outside (`-sign(d[i])` along that axis), falling back to the exit face (`+sign(d[i])`) when the ray starts inside/on the box (no axis sets `tEnter`).
- Added 7 unit tests (`t23_solver_pick_*`): unit-cube front face (exact hit point + normal), miss → `None`, rotated (2,1,1) cube 90° about Y (verifies the local-frame transform + normal), ray origin inside the cube (C++ t=0 semantics), static-body skip (ray through only the static ground → `None`; ray through ground + dynamic cube → cube), closest-body-wins (two cubes on the ray), and parallel-axis rays (in-slab origin → hit; out-of-slab origin → miss).

### Files changed
- `avbd-solver/src/solver.rs` — `PickHit` struct, `Solver::pick`, `pick_face_normal`, `axis_unit`, +7 `t23_solver_pick_*` tests; added `rotate` to the `crate::maths` import.
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings:
- **`tHit = tEnter >= 0 ? tEnter : tExit` is always `tEnter`** — `tEnter` is initialised to 0 and only ever raised, so the `tExit` branch (and the `tHit < 0` skip) is dead code in the C++ reference. Consequence: a ray originating *inside* an OBB reports `tHit = 0` with hit point = ray origin, not the exit face. The port keeps the dead branch for faithfulness, but tests must assert the origin, not the face.
- **Parallel axes never set `tEnter`/`tExit`** — they are `continue`d after the in-slab check, so a ray starting inside/on the box has `tEnter_axis == None` and the struck-face normal must be derived from `t_exit_axis` instead. This ambiguity is what the `pick_face_normal` fallback handles.
- **The C++ `local` out-parameter is body-local**, not world — the app must convert with `position + orientation * local` to get the world hit point (and `orientation * normal` for the world normal) for mouse-drag interaction.
- **Test prefix `t23`** — t10–t22 were taken (t20 SAT in collision.rs, t21 friction, t22 chain mail); the pick tests are `t23_solver_pick_*` in solver.rs's test module.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 129 solver + 6 bevy = 135 passing, 0 failed (baseline was 122 + 6 = 128; the 7 new tests all pass).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-027

### What was implemented
- New `avbd-bevy/src/box_pile.rs` — the box pile scene + drag interaction, now the app's live scene (replacing the pendulum, which stays as a reference scene).
  - Scene: fixed ground slab (20×0.5×20, density 0, top face y = 0); a 14-cube pyramid (density 1, friction 0.5) — 3×3 at y = 0.5, 2×2 at y = 1.5, 1×1 at y = 2.5; the ball is a unit-cube body (rendered as an inscribed radius-0.5 sphere) dropped from rest at (0, 4, 0) directly above the top cube. One mesh per body, spawned in lockstep with the solver's body list (16 bodies → 16 meshes).
  - Drag interaction: left mouse button down ray-casts the cursor ray against every dynamic body's OBB with `Solver::pick` (closest hit wins); while held, the body's velocity is driven toward the intersection of the cursor ray with the plane through the body's center, perpendicular to the ray (`ray_plane_target`, gain K = 10), so the body follows the cursor; left mouse button up ends the drag. Since BDF1 overwrites velocity at the end of each step, `apply_drag_velocity` re-applies it every frame (after `step_physics`, before `update_transforms`).
  - The pick ray is computed manually from the camera `Transform` + `PerspectiveProjection` + window resolution (`pick_ray`), because `Camera::viewport_to_world` requires `computed.clip_from_view`, which is only set by the camera system (absent headless). The pixel→NDC convention was verified against Bevy's real projection matrix (round-trip ≈ 5e-7).
  - Camera: position (0, 4, 10), look at (0, 1.5, 0), 45° fov (set by `CorePlugin`).
  - Two headless tests:
    - `t21_box_pile_headless_ball_settles_on_pile` — 300 steps; all state finite, ground immovable, ball centre y ∈ (3.2, 3.55) (top cube's top face at 3.0 + half-height 0.5 − margin ≈ 3.49), ball velocity < 0.1, top cube and base layer stay put (within 0.3 of their initial positions).
    - `t22_box_pile_drag_moves_picked_body` — settle the pile, project the ball centre to screen pixels (`world_to_screen`), inject `CursorMoved` + left-button press at the ball's screen position, move the cursor 300 px right, run 60 steps, release; asserts the ball moved > 0.1 to the right.
- `main.rs`: registered `BoxPilePlugin` as the live scene; `mod pendulum` kept with `#[allow(dead_code)]` (reference scene).
- `CorePlugin`: moved the static red box from (0, 0.5, 0) to (6, 0.5, 6) so it does not overlap the pile base.

### Files changed
- `avbd-bevy/src/box_pile.rs` — **new**: scene builder (`build_box_pile`, `frame_camera`), drag resources (`DragState`, `MousePosition`), pick math (`pick_ray`, `world_to_screen`, `ray_plane_target`), 6 input/drag systems, `BoxPilePlugin`, tests t21/t22.
- `avbd-bevy/src/main.rs` — `mod box_pile;`, `BoxPilePlugin` in `main()`, `#[allow(dead_code)] mod pendulum;`, updated header comment.
- `avbd-bevy/src/core_plugin.rs` — static red box moved to (6, 0.5, 6).
- `.ralph-tui/progress.md` — this section + 9 new codebase patterns.

### Learnings
- **`&mut World` as a system parameter conflicts with every other world-access parameter** (error B0002) — use `Query<...>` parameters and iterate with `.iter()`/`.iter_mut()` (the repo's established pattern). `&mut World` only works as the *sole* world-access parameter (the test-only `world_to_screen` uses it).
- **`World::query` borrows are sticky** — `world.query::<T>()` takes `&mut self`, but `.single(world)`/`.iter(world)` take `&World` and the returned references keep the world borrowed; the world cannot then be used as `&mut` while they live. Extract owned data (fov, aspect, rotation, translation, width, height) in a block.
- **`MessageReader` is not an Iterator in 0.20** — iterate with `events.read()` (param must be `mut`), not `for e in &events`.
- **`World::spawn` returns `EntityWorldMut` in 0.20** — call `.id()` for the `Entity`.
- **`add_message` is idempotent** — the plugin registers `CursorMoved`/`MouseButtonInput` itself; the real app's WindowPlugin/InputPlugin register the same messages, and headless tests (MinimalPlugins) rely on the plugin doing it.
- **`PerspectiveProjection::aspect_ratio` is never updated after construction** — no system calls `update(width, height)` on resize (only test helpers do), so the pick ray always matches the actual projection matrix; the tradeoff is that picking would be wrong if the window resized, which is acceptable here.
- **BDF1 overwrites velocity at the end of each step** — drag must re-apply velocity every frame; system order is `apply_drag_velocity.after(step_physics).after(update_drag_target)`, before `update_transforms`.
- **Camera aim**: `Quat::from_rotation_arc(Vec3::Z, -look)` rotates local +Z to `−look`, so a camera looking along local −Z points at the target.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 129 solver + 8 bevy = 137 passing, 0 failed (baseline was 135; t21 and t22 both pass).
- `timeout 30 cargo run --package avbd-bevy`: ran the full 30 s without panicking, exit code 124 (timeout).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-013

### What was implemented
- New `avbd-bevy/src/flag.rs` — the flag scene (paper Fig. 5), now the app's live scene:
  - **Pole**: 20 rigid-body segments (0.4×1.0×0.4, density 1.0) stacked at (0, i, 0), joined by ball joints with infinite linear stiffness plus angular stiffness 20000 that resists bending (the paper's "angular springs that resist bending").
  - **Cloth**: 10×6 grid of point-mass nodes (size 0.25, density 0.25) at 0.4 spacing, connected by springs (stiffness 2000, rest length 0.4), attached along its entire left edge to the pole with one hard-constraint joint per left-edge node (infinite linear stiffness, zero angular) — each node pinned to the pole segment whose center is nearest its height. A scaled-down version of the paper's 1,500-vertex cloth: the dense 60-node net with a full-edge pin holds its shape where a 2-corner-pinned net would drape and fold.
  - **Wind**: periodic +X velocity kick applied to every cloth node each frame (base 0.15, gust 0.10, period 2 s, computed from `solver.steps * solver.dt` so it is deterministic and frame-rate independent), applied after `step_physics` because BDF1 overwrites velocity.
  - `build_flag_solver() -> (Solver, Vec<Vec3>)` builds the solver and returns each body's initial position (Bevy glam), so the scene spawns meshes in lockstep with the solver's body list; `build_flag(world)` spawns one mesh per body and one line per spring/joint, registers the `SolverResource`.
  - `FlagPlugin`: Startup (scene build + camera frame); Update: `step_physics` → `apply_wind` → `update_transforms` → `update_spring_lines` → `update_joint_lines`.
- `main.rs`: registered `FlagPlugin` as the live scene; `mod box_pile` and `mod pendulum` marked `#[allow(dead_code)]` (reference scenes).
- Headless tests:
  - `t24_flag_headless_attached_and_flutters` — 600 steps (10 s) against the solver directly: every body's position/velocity/orientation finite, fixed base immovable, all 6 left-edge attachments hold within 0.1 of their actual world attachment points, max cloth spring deviation < 0.3 (measured ~0.02), free corner displacement > 0.2 (flutter).
  - `t25_flag_bevy_scene_builds_and_syncs` — builds the scene in a headless Bevy app with manual time (1/60 s): 21 body entities, 54 spring lines, 26 joint lines (one per solver force of each kind); after 5 steps, every body entity's transform mirrors the solver state (translation within 1e-6).

### Files changed
- `avbd-bevy/src/flag.rs` — **new**: scene builder (`build_flag_solver`, `build_flag`), wind (`apply_wind_to_solver`), camera framing, `FlagPlugin`, tests t24/t25.
- `avbd-bevy/src/main.rs` — `mod flag;`, `FlagPlugin` in `main()`, `#[allow(dead_code)]` on `mod box_pile;`, updated header comment.
- `.ralph-tui/progress.md` — this section + 4 new codebase patterns.

### Learnings
- **The C++ reference has no flag scene** — `scenes.h` only has Empty, Ground, Friction, Pyramid, Rope, Heavy Rope, Spring, Spring Ratio, Stack, Stack Ratio, Soft Body, Bridge, Breakable; the scene was designed from paper Fig. 5 (flag = mass-spring cloth attached to the pole via hard constraints; pole = 20 segments joined by ball joints + angular springs).
- **Pole bending is driven by the cloth's sag/fold, not the wind directly** — a floppy cloth sags and folds under gravity, which loads the pinned edge and bends the pole (with 2-corner pinning the pole bent ~1.3 units and oscillated; with a soft net the free corner dropped ~3 units below the attach height). The fix required three levers together: stiffer cloth springs (k: 400 → 2000), lighter cloth (density 0.5 → 0.25), and higher angular stiffness (5000 → 20000). With all three, the pole's bend becomes a bounded oscillation (~0.24 amplitude) that recovers each wind cycle.
- **Wind direction matters** — +Z wind (perpendicular to the cloth plane) makes the cloth billow out of plane, which loads the pinned edge and grows a torque on the pole; +X wind (along the flag's length) creates spring tension that holds the cloth taut and flat (the classic flag look) while the out-of-plane billow still emerges from the net dynamics.
- **The effective angular stiffness of a joint is the clamp value** — the angular penalty starts at `PENALTY_MIN` (1.0) after the clamp in `initialize()` and ramps by `|C|·beta_ang` per Gauss-Seidel iteration, capping at `stiffness_ang`; it saturates early in each step, so the iteration count (500) determines how fast the cap is reached, and the cap itself is what the pole actually feels.
- **`Solver::gravity` is a public per-scene knob** (default −10, applied along Y) — the flag uses −5 to cut the cloth's sag without touching solver code.
- **Pinning a grid edge to a segmented pole**: choose the segment by nearest height (`seg = y.round()`), and express `r_a` in the segment's local frame (`(left_x, y − seg, 0)`); `r_b = 0` on the cloth node.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 129 solver + 10 bevy = 139 passing, 0 failed (baseline was 129 + 8 = 137; t24 and t25 both pass; t05's nested `cargo test --workspace -- --skip t05_` child run also passed, exit code 0).
- `timeout 30 cargo run --package avbd-bevy`: ran the full 30 s without panicking or errors in the log, exit code 124 (timeout).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-015

### What was implemented
- New `avbd-bevy/src/debug_draw.rs` — the debug draw (US-015): renders the solver's contact points, constraint normals, and body velocity arrows as live Bevy entities, updated each frame from the solver state, toggled with the `G` key.
  - **Contact markers** — a small sphere (radius 0.05) at each contact point, positioned by the entity's `Transform`.
  - **Constraint normals** — a unit line segment at each contact point, oriented along the contact normal (`Quat::from_rotation_arc(Vec3::Y, normal)`), with length encoding the contact force magnitude (`0.25 + |F|·0.05`, clamped to 1.0).
  - **Velocity arrows** — a unit line segment per body, from the body's center along its velocity (length = velocity magnitude, minimum stub 1e-4 so a zero-velocity body renders a tiny stub instead of a degenerate transform).
  - All three layers share a single `DebugDrawEntity` enum component so one `Query<(&DebugDrawEntity, &mut Transform)>` updates every debug entity in a single pass (avoids the B0001 intra-system `&mut Transform` conflict).
  - **Toggle**: `toggle_debug_draw` reads `KeyboardInput` messages; `G` pressed flips the `DebugDraw.enabled` resource. When disabled, all debug entities are despawned; when enabled, the entity pools are rebuilt to match the current solver state. The draw system runs after `step_physics` and `toggle_debug_draw`.
  - **Assets** (`build_debug_draw_assets`, Startup): a marker sphere mesh, a unit segment mesh (with a fixed normal attribute so the PBR pipeline doesn't produce NaN lighting), and three standard materials (red markers, green normals, cyan arrows), stored in a `DebugDrawAssets` resource.
  - **Entity pools** (`DebugDrawEntities` resource): `markers`/`normals`/`arrows` are `Vec<Entity>` kept as prefixes of the current contact/body list — grown (spawn with the next index) and trimmed (despawn the last element) each frame to track the live solver state.
- Exposed contact debug data through the public `Force` trait so the app can read it from the `Vec<Box<dyn Force>>`:
  - `avbd-solver/src/force.rs` — new `DebugContact` struct (solver-space `position`, `normal`, `force`) and `debug_contacts(&self, _bodies) -> Vec<DebugContact>` with a **default empty implementation** (Spring, Joint, MockForce unaffected).
  - `avbd-solver/src/forces/manifold.rs` — `Manifold::debug_contacts` override: `position = maths::transform(body_a.position, body_a.orientation, contact.r_a)`, `normal = basis.row(0)` (B→A), `force = contact.lambda`.
- `main.rs`: `mod debug_draw;` and `DebugDrawPlugin` registered in `main()`; updated the header doc comment.
- Three headless tests (using the box pile scene, which creates manifolds via broad phase):
  - `t26_debug_draw_markers_and_normals_match_contacts` — after the ball settles, one marker and one normal per contact; each marker sits at its contact point, each normal is oriented along the contact normal with length encoding the force; after more frames the pools track the *current* contact count and each marker matches the fresh contact point.
  - `t27_debug_draw_velocity_arrows_match_bodies` — one arrow per body; each arrow starts at the body's center, points along its velocity, and has length = velocity magnitude (or the minimum stub if at rest).
  - `t28_debug_draw_toggle_hides_and_shows` — disabled by default (no debug entities); `G` enables (markers/normals/arrows spawn); a second `G` despawns all.

### Files changed
- `avbd-bevy/src/debug_draw.rs` — **new**: `DebugDrawEntity` enum, `DebugDraw`/`DebugDrawEntities`/`DebugDrawAssets` resources, `build_debug_draw_assets`, `toggle_debug_draw`, `update_debug_draw`, `DebugDrawPlugin`, tests t26/t27/t28.
- `avbd-solver/src/force.rs` — `DebugContact` struct + `debug_contacts` default trait method.
- `avbd-solver/src/forces/manifold.rs` — `Manifold::debug_contacts` override.
- `avbd-bevy/src/main.rs` — `mod debug_draw;`, `DebugDrawPlugin` in `main()`, updated header comment.
- `.ralph-tui/progress.md` — this section + 10 new codebase patterns.

### Learnings
- **The solver's contact data is not reachable by downcasting** — `Vec<Box<dyn Force>>` cannot be downcast (no `Box<dyn Force + Any>`), so contact debug data must be exposed through the public `Force` trait with a default-empty `debug_contacts` so existing implementors are unaffected. This is the established pattern for inspecting force state from the app.
- **Two `&mut Transform` queries in one system conflict (B0001)** — the fix is a single enum component + a single `Query<(&DebugDrawEntity, &mut Transform)>`, not two separate queries (and not `Commands::get_mut`, which doesn't exist in 0.20).
- **Deferred spawns are invisible to the same system's query** — `Commands::spawn`/`despawn` are flushed at the end of the system, so the newly spawned entities aren't seen by the system's own query (their transforms stay at the origin). Tests need one extra `app.update()` after enabling the draw.
- **The box pile scene is the right test scene for contact draw** — it builds the solver with empty forces, so the solver creates `Manifold` forces dynamically via broad phase; after the ball settles (~150–300 frames) real contacts exist. The flag scene has only joints/springs (no contacts).
- **Contact count drifts while settling** — a resting ball jitters, so the contact count changes between frames (130 → 131 over 30 frames). Assert that the draw tracks the *current* state (pool count == current contact count, each marker at its current point), not that the count is unchanged.
- **`KeyboardInput` is not in `bevy::prelude`** — import `bevy::input::keyboard::{KeyboardInput, Key, KeyCode}` and `bevy::input::ButtonState`; `KeyCode` is in the prelude. `Key` is `#[non_exhaustive]` but `Key::Character("g".into())` constructs fine.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 129 solver + 13 bevy = 142 passing, 0 failed (baseline was 129 + 10 = 139; the 3 new tests t26/t27/t28 all pass).
- `timeout 30 cargo run --package avbd-bevy`: ran the full 30 s without panicking, exit code 124 (timeout).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-016

### What was implemented
- No new code needed: the fixed timestep + accumulation is already implemented in `avbd-bevy/src/physics.rs` (introduced with the original spring-chain wiring, US-001). `step_physics` accumulates the frame delta — clamped to 0.1 s to avoid a death spiral after long stalls — into `SolverResource::accumulator`, then steps the solver while `accumulator >= dt - 1e-6` (each substep is exactly `solver.dt = 1/60` s). Every scene plugin (flag — the live scene —, box pile, pendulum, spring chain) registers this shared system, so no scene steps the solver directly (the only other `solver.step()` call in the crate is the t24 headless test, which drives the solver directly for speed).
- All acceptance criteria verified against the existing implementation:
  - **Fixed timestep + accumulator** — `step_physics` + `SolverResource.accumulator` (`physics.rs` lines 64–73, 119–129); dt = 1/60 s (solver default).
  - **Fixed number of substeps per frame** — the `while` loop steps exactly as many times as the accumulated time contains `dt`s.
  - **Stable and deterministic regardless of frame rate** — every frame advances simulation by an integer number of fixed `dt` steps, so the solver executes the identical step sequence at any refresh rate; external velocity kicks (wind/drag) are re-applied once per frame after `step_physics` (BDF1 overwrites velocity) with deterministic phase via `solver.steps * solver.dt`.
  - **Step rate verified** — `t20_fixed_timestep_steps_match_timestep_rate`: 30 frames at 1/30 s (30 Hz) → exactly 60 solver steps (60 steps/s = 1/dt). Passes.

### Files changed
- None (the implementation already existed; only this progress log was updated).

### Learnings:
- **The accumulator details are the whole story** — the `1e-6` epsilon in `accumulator >= dt - 1e-6` is what makes a 1/60 s frame at 1/60 s dt actually step (f32 rounding can leave the delta just below `dt`); the 0.1 s clamp on `frame_delta` prevents a death spiral after a debugger pause or focus loss. Verify the rate headlessly with `TimeUpdateStrategy::ManualDuration` and assert an exact step count (30 frames @ 1/30 s → 60 steps). The first `app.update()` has delta = 0, so it steps nothing.
- **All scenes share one `step_physics`** — because every scene plugin registers the same system from `physics.rs`, a single accumulator implementation covers all scenes (flag, box pile, pendulum, spring chain); adding per-scene stepping would have duplicated the logic and broken frame-rate independence for one scene only.
- **Per-frame external velocity kicks are not strictly frame-rate independent** — wind (flag) and drag (box pile) are applied once per frame after `step_physics`, so at a non-60 Hz frame rate the kick frequency per second differs. The solver itself is frame-rate independent (identical step sequence); the external inputs carry a small frame-rate dependence by design (US-013/US-027). The scene tests run at 1/60 s frames, which is the target rate.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 129 solver + 13 bevy = 142 passing, 0 failed (including `t20_fixed_timestep_steps_match_timestep_rate`).
- `timeout 30 cargo run --package avbd-bevy`: ran the full 30 s without panicking, exit code 124 (timeout), no errors in the log.
- No git commits made (engine commits automatically).

## 2026-12-05 - US-017

### What was implemented
- New `avbd-solver/src/coloring.rs` — `color_bodies(bodies: &[RigidBody], forces: &[Box<dyn Force>]) -> Vec<usize>`: builds the body adjacency graph from the forces and greedily vertex-colors it (in body-index order, each body takes the smallest non-negative color not used by its already-colored neighbors). Returns one color per body; adjacent bodies (connected by a force) always get different colors, and isolated bodies get color 0.
- Added `body_indices() -> Option<(usize, usize)>` to the `Force` trait with a **default `None`** (following the default-empty `debug_contacts` precedent, so existing implementors are unaffected). Overrides: `Manifold` → `Some((body_a, body_b))`; `Spring` → `Some((body_a, body_b))`; `Joint` → `body_a.map(|a| (a, body_b))` (a world-anchored joint with `body_a = None` returns `None`, i.e. adds no body–body edge).
- Added a public `Solver::body_colors: Vec<usize>` field, initialized in `Solver::new` and recomputed in `Solver::step()` immediately after the force set is finalized (after the broad phase and the force-init/drain loop), so the coloring exactly matches the forces stamped in the primal loop.
- Added 6 unit tests in `coloring.rs` (`t29_coloring_*`): chain (adjacent differ, non-adjacent share color 0), triangle (needs 3 colors), disjoint bodies (both color 0), empty and single body, world-anchored joint adds no edge (its bodies share a color), and a 5×5 grid (valid for every edge, few colors used).
- Per the acceptance criteria, the *parallel primal step itself* is out of scope for this story: the coloring is computed, stored, and ready, but `primal_iteration` still runs in sequential body-index order. Changing the iteration order (e.g. to parallel Jacobi per color class) would change the numerics of the existing tight-tolerance tests (card tower, friction slide, chain mail) and is deliberately deferred to a follow-up step.

### Files changed
- `avbd-solver/src/coloring.rs` — **new** (`color_bodies` + 6 `t29_coloring_*` tests).
- `avbd-solver/src/force.rs` — `body_indices()` default trait method.
- `avbd-solver/src/forces/manifold.rs`, `avbd-solver/src/forces/spring.rs`, `avbd-solver/src/forces/joint.rs` — `body_indices()` overrides.
- `avbd-solver/src/solver.rs` — `body_colors` field, initialization in `new`, recomputation in `step()`, `use crate::coloring::color_bodies;`.
- `avbd-solver/src/lib.rs` — `pub mod coloring;` + module doc entry.
- `.ralph-tui/progress.md` — this section + 1 new codebase pattern.

### Learnings
- **`body_indices()` with a default `None` is the right shape for the adjacency query** — the solver stores forces as `Vec<Box<dyn Force>>` and cannot downcast (no `Box<dyn Force + Any>`), so body connectivity must be exposed through the trait. A default-`None` method (mirroring `debug_contacts`) keeps every existing implementor (Spring, Joint, Manifold, MockForce, MockActiveFlag) compiling unchanged, and makes coloring O(F) instead of an O(n²·F) `constrained_to` scan.
- **Color after the force set is finalized, not right after the broad phase** — the broad phase may *add* manifolds and force initialization may *drop* inactive forces. Recomputing the coloring after both (at the end of step 2) yields exactly the graph of the forces stamped in the primal loop; computing it earlier would color against a superset of edges — still valid, but potentially using more colors than needed.
- **`Solver::new` ownership** — `bodies`/`forces` are moved into the struct literal, so they cannot be borrowed for `color_bodies` inside the literal (E0382 "value borrowed here after move"). Compute the coloring into a local (`let body_colors = color_bodies(&bodies, &forces);`) *before* the `Self { ... }` literal.
- **Trait-object boxing in tests** — `Box::new(spring(...))` is `Box<Spring>`, not `Box<dyn Force>`; to store it in a `Vec<Box<dyn Force>>` you must coerce (`Box::new(x) as Box<dyn Force>`) or have the helper return `Box<dyn Force>` directly. Same for `Box::new(joint)`.
- **Parallel primal is the natural next step, but it's a separate story** — the coloring is the prerequisite; leaving `primal_iteration` in sequential order keeps the numerics of the existing tight-tolerance tests unchanged.

### Validation
- `cargo build --workspace`: passes (only pre-existing unused-dep warnings: `rayon`, `criterion`).
- `cargo test --workspace`: 135 solver + 13 bevy = 148 passing, 0 failed (baseline was 129 + 13 = 142; the 6 new `t29_coloring_*` tests all pass, no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-031

### What was implemented
- `avbd-solver/src/solver.rs`:
  - New public `Solver::step_parallel(&mut self)` — identical to `step()` except the primal loop uses the parallel color-grouped primal. The existing `step()` keeps the sequential default (it now delegates to `step_impl(false)`), so the existing tight-tolerance tests (card tower, friction slide, chain mail) are untouched.
  - Refactored `step()` into a shared private `step_impl(parallel_primal: bool)`; the iteration loop calls `primal_iteration_parallel()` when `parallel_primal` is true, else `primal_iteration()`.
  - New `Solver::primal_iteration_parallel()` — processes bodies per color class: for each color, gather that color's body indices, compute all their displacements concurrently (rayon `par_iter` over the indices via the shared `compute_body_delta`), then write the deltas back.
  - New free helper `compute_body_delta(bodies, forces, params, body_idx, dt2) -> (Vec3, Vec3)` — the per-body primal work (read state → stamp all forces → LDL^T solve → return the update). Used by **both** the sequential and parallel loops.
  - Added `use rayon::prelude::*;`.
  - New test `t30_parallel_primal_matches_sequential` + helper `build_card_tower_scene()`: builds two identical card-tower solvers (one stepped with `step()`, one with `step_parallel()`), runs them in lockstep for 600 steps, and asserts finiteness every step, a bounded transient (pos/ang diff < 0.5), and a tight final equilibrium (< 1e-2).
- No changes to `avbd-bevy` (it compiles against the unchanged public API).

### Files changed
- `avbd-solver/src/solver.rs` — `step_parallel`, `step_impl`, `primal_iteration_parallel`, `compute_body_delta`, `use rayon::prelude::*`, `t30_parallel_primal_matches_sequential` + `build_card_tower_scene`.
- `.ralph-tui/progress.md` — this section + 2 new codebase patterns (rayon parallel primal; parallel-vs-sequential comparison).

### Learnings
- **The parallel primal is a *block* Gauss-Seidel, not the sequential one** — grouping by color makes each color class a single block updated simultaneously, so the update order differs from the sequential body-index order. Both converge to the same equilibrium, but the transient differs (measured peak ~0.23 position diff). Don't assert exact equality — assert a bounded transient plus a tight final equilibrium.
- **Two phases are mandatory, not optional** — the parallel phase must be read-only (all bodies/forces borrowed as `&`), and the write-back must be separate (it needs `&mut self.bodies[i]`). Interleaving per-body reads and writes inside the parallel closure is impossible (borrow conflict). Write-back order is irrelevant because each body's update depends only on its own read + delta.
- **`Force` needs `Send + Sync` for rayon** — a `par_iter().map` closure capturing `&[Box<dyn Force>>` must be `Send + Sync`, which requires `dyn Force: Send` (and `Sync`). The `Force` trait already declares `Send + Sync` supertraits, so every implementor (Manifold, Spring, Joint, mocks) satisfies it. A future force impl holding non-`Send` state would fail to compile here — a useful early signal.
- **`par_iter` lives in the rayon prelude** — `rayon::par_iter(...)` does not resolve; use `use rayon::prelude::*` then `indices.par_iter()`, or the full path `rayon::iter::par_iter(...)`.
- **Color grouping makes the parallel path non-trivial** — the card tower (10 stacked blocks) yields a non-constant coloring as blocks come into contact via the broad phase, so the parallel and sequential runs genuinely diverge (non-zero difference). A contact-free scene (all bodies isolated) would make the two identical and would not validate the grouping.

### Validation
- `cargo build --workspace`: passes, no new warnings (the pre-existing `rayon` unused-dep warning is gone now that rayon is used; the remaining 25 warnings in the solver test build are pre-existing test-code warnings).
- `cargo test --workspace`: 136 solver + 13 bevy = 149 passing, 0 failed (baseline was 135 + 13 = 148; the new `t30_parallel_primal_matches_sequential` passes, no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-018

### What was implemented
- New module `avbd-solver/src/broad_phase.rs` — a spatial hash grid broad phase:
  - `SpatialHashGrid` struct: cell size = `2 * max(radius)` over all bodies (fallback 1.0 for all-zero radii), bodies hashed by center into `HashMap<(i64, i64, i64), Vec<usize>>` cells via `floor(x / cell_size)` per axis.
  - `SpatialHashGrid::pairs(bodies)` — scans each body's 27 neighboring cells (3×3×3), filters with the exact naive bounding-sphere overlap predicate (`dot(dp, dp) <= r * r`), keeps only `b > a` pairs (no duplicates), and sorts ascending by `(a, b)`. The result is exactly the naive `broad_phase` pair set in the same order — a drop-in replacement.
  - `pub fn broad_phase_hash(bodies: &[RigidBody]) -> Vec<(usize, usize)>` — convenience wrapper (build grid, return pairs).
- Registered `pub mod broad_phase;` in `lib.rs` (and the module list doc comment).
- Added 10 unit tests (`t31_broad_phase_hash_*`), including a 50-trial random-scene equivalence test against the naive O(n²) `broad_phase` (no missed pairs, no spurious pairs) and a 5,000-box dense-grid equivalence test (the motivating large scene).
- **Solver unchanged**: per the PRD, wiring the spatial hash into `Solver::step()` plus the performance verification belongs to US-032 (Broad phase integration + performance verification). The naive `broad_phase` in `collision.rs` remains in place and is the regression reference.

### Files changed
- `avbd-solver/src/broad_phase.rs` — **new** (`SpatialHashGrid`, `broad_phase_hash`, `cell_index`, `bounding_spheres_overlap`, 10 `t31_broad_phase_hash_*` tests).
- `avbd-solver/src/lib.rs` — `pub mod broad_phase;` + doc comment update.
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings
- **Completeness comes from the cell size, not the search.** `cell_size = 2 * max(radius)` (the maximum possible `r_a + r_b`) is what guarantees an overlapping pair is always within one cell per axis; the 27-cell scan alone would miss pairs that straddle two cell boundaries. This invariant is why the fallback cell size for zero-radius bodies must exist (avoids division by zero).
- **Bit-identical predicates guarantee regression safety.** Using the same overlap expression (same operand order) as `collision::broad_phase` means the hash returns exactly the same set — including the `<=` touching-boundary semantics — so it can be swapped into the solver without changing contact behavior. The random equivalence test (50 trials × 30 random-sized bodies) is the empirical guarantee for this.
- **`floor` vs truncation for negative coordinates.** Rust's `f32 /` truncates toward zero; `(x / s).floor()` is required for correct cell mapping of negative positions (cells on the negative side would otherwise be off by one).
- **The 5,000-box equivalence test is cheap to run** — the naive O(n²) reference takes only ~tens of ms in debug for n = 5,000 (12.5M simple comparisons), so the "matches naive" assertion doubles as the large-scene sanity check without any timing (timing assertions would be flaky in CI).
- **Test prefix `t31` was free** — t24–t28 are taken by bevy flag/debug-draw tests, t29 by coloring, t30 by parallel primal; the new spatial-hash tests use `t31_broad_phase_hash_*` in their own module's test block.

### Validation
- `cargo build --workspace`: passes, no new warnings (only the pre-existing unused-dep `criterion` warning).
- `cargo test --workspace`: 146 solver + 13 bevy = 159 passing, 0 failed (baseline was 136 + 13 = 149; the 10 new `t31_broad_phase_hash_*` tests all pass, no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-032

### What was implemented
- Wired the spatial hash broad phase (US-018, `avbd-solver/src/broad_phase.rs`) into the solver: `Solver::step()` now calls `broad_phase_hash(&self.bodies)` instead of the naive O(n²) `broad_phase(&self.bodies)`. The naive function remains in `collision.rs` as the regression reference (still used by the equivalence tests).
- Added `t31_broad_phase_hash_faster_than_naive_on_large_scene` to `avbd-solver/src/broad_phase.rs`: builds the 5,000-box dense 50×50×2 grid, times both the naive sweep and the spatial hash (best of 3 runs each), and asserts the hash is faster — with a 2× margin to prove a substantial speedup. Measured: naive ~248 ms vs hash ~53 ms (~4.6×).
- Refactored the 5,000-box grid construction out of the equivalence test into a shared `build_5000_grid()` helper used by both the equivalence and the performance tests.
- Regression check already covered: the existing `t31_broad_phase_hash_*` equivalence tests (known configs, 50 random trials, boundary semantics, 5,000-box scene) assert the hash returns the exact same pair set (and order) as the naive O(n²) sweep; the solver-level `t18_solver_broad_phase_*` tests now exercise the hash path through `Solver::step()`.

### Files changed
- `avbd-solver/src/solver.rs` — `step_impl` broad phase now uses `broad_phase_hash`; import switched from `crate::collision::broad_phase` to `crate::broad_phase::broad_phase_hash`; doc comments updated (naive O(n²) → spatial hash grid).
- `avbd-solver/src/broad_phase.rs` — new performance test `t31_broad_phase_hash_faster_than_naive_on_large_scene`, shared `build_5000_grid()` helper (the equivalence test now uses it), `use std::time::Instant` in the test module.
- `.ralph-tui/progress.md` — this section + one new codebase pattern.

### Learnings:
- **The solver swap is behavior-preserving by construction** — the hash's overlap predicate is bit-identical to the naive one and pair order matches (ascending `a`, then `b`), so `Solver::step()` sees exactly the same candidate pairs; all existing solver-level tests (manifold creation, persistence, removal, card tower, friction, chain mail, parallel primal) passed unchanged, confirming no contact behavior shift.
- **`Duration::as_millis()` changed to `u128` on rustc 1.100.1** — the toolchain here is 1.100.1 (Nov 2026) and `as_millis()` now returns `u128` instead of `f64`, which broke the timing test (`u128 * 2.0` is invalid). Use `as_secs_f64() * 1000.0` for float milliseconds — portable across toolchains.
- **`Iterator::min()` needs `Ord`** — `f64` is only `PartialOrd`, so a best-of-N float timing must be tracked with `let mut best = f64::INFINITY; best = best.min(ms);` rather than `.map(...).min()`.
- **Best-of-3 timing with a margin threshold is the right shape for this assertion** — a single measured run is sensitive to CPU preemption; keeping the best of 3 and asserting a 2× margin (measured ~4.6×) is stable across machines and CI load, while still proving the O(n²) blowup is gone on 5,000 boxes.

### Validation
- `cargo build --workspace`: passes (only the pre-existing unused-dep `criterion` warning; the 25 solver test warnings are pre-existing, none in the changed code).
- `cargo test --workspace`: 147 solver + 13 bevy = 160 passing, 0 failed (baseline was 146 + 13 = 159; the 1 new performance test passes, no existing tests removed or weakened). Re-ran the timing test 4× — consistently ~248 ms naive vs ~53 ms hash.
- No git commits made (engine commits automatically).

## 2026-12-05 - US-019

### What was implemented
- Added `criterion = "0.6"` as a dev-dependency of `avbd-solver` (matching the version already used by `avbd-bevy`) and a `[[bench]]` target with `harness = false`.
- New benchmark `avbd-solver/benches/solver_step.rs`: builds the canonical 5,000-box scene (50 × 50 × 2 unit cubes at 1.1 spacing, matching `build_5000_grid()` in `broad_phase.rs`) with `iterations = 4`, and benchmarks both `Solver::step()` (sequential) and `Solver::step_parallel()` (rayon) via `b.iter` + `black_box`.
- **Profiling-driven performance fix in `avbd-solver/src/solver.rs`** (discovered while profiling): the broad phase's "already constrained" check was `self.forces.iter().any(|f| f.constrained_to(a, b))` — an O(n_forces) linear scan per candidate pair, i.e. O(n_pairs × n_forces). On the 5,000-box scene (31,704 candidate pairs) it dominated the step (~1,000 ms/step, ~60× over the 16.67 ms budget). Replaced it with an O(1) `HashSet<(usize, usize)>` lookup built once from the forces' normalized `body_indices()` — an exact stand-in for `constrained_to` on every force type, so the change is behavior-preserving (all 160 existing tests still pass). The step dropped to ~11 ms.
- Created `README.md` at the repo root with the performance table and notes.

### Measured numbers
| Benchmark | Median time/step | 60 fps budget | Status |
|-----------|------------------|---------------|--------|
| `Solver::step` (sequential) | ~10.62 ms `[10.571, 10.666]` | 16.67 ms | within budget |
| `Solver::step_parallel` (rayon) | ~10.42 ms `[10.350, 10.502]` | 16.67 ms | within budget |

- With a full ground (5,000 active contact manifolds): `step` ≈ 430 ms/step, `step_parallel` ≈ 104 ms/step (release, manual timing) — over budget; the active-manifold primal solve dominates.

### Files changed
- `avbd-solver/Cargo.toml` — `criterion = "0.6"` dev-dependency + `[[bench]]` target (`harness = false`).
- `avbd-solver/benches/solver_step.rs` — **new** (the Criterion benchmark).
- `avbd-solver/src/solver.rs` — broad-phase "already constrained" check replaced with an O(1) `HashSet` over normalized `body_indices()`; added `use std::collections::HashSet`.
- `README.md` — **new** (performance table + notes).
- `.ralph-tui/progress.md` — this section + 1 new codebase pattern.

### Learnings:
- **The broad-phase `constrained_to` scan is the hidden O(n²) bottleneck.** The spatial hash itself is O(n) (~4 ms), but the "is this pair already constrained" check was a linear scan over all forces — O(n_pairs × n_forces). On the 5,000-box scene it was ~1,050 ms of the ~1,000 ms step. Exposing body connectivity via the existing `body_indices()` trait method and doing a `HashSet` lookup makes it O(n_pairs + n_forces) and is behavior-identical for all force types.
- **The canonical 5,000-box grid has no active contacts.** With no ground, the two layers fall through each other, so the force set stays empty (`forces = 0`) for the whole run — the step measures broad phase + body init + an (empty) primal loop, not the active-manifold solve. A ground variant (5,000 active forces) is the real stress test: ~430 ms/step (seq) / ~104 ms/step (parallel), over budget.
- **`criterion` 0.6.0 API changed from 0.5.** `bench_function` is now called on the result of `c.benchmark_group(...)` (a `BenchmarkGroup`), the group type is `BenchmarkGroup` (not `CriterionGroup`), `criterion::black_box` is deprecated in favor of `std::hint::black_box`, and the benchmark file needs `harness = false` in a `[[bench]]` section.

### Validation
- `cargo build --workspace`: passes, no new warnings in the changed code.
- `cargo test --workspace`: 147 solver + 13 bevy = 160 passing, 0 failed (baseline unchanged — no tests added or weakened by this work).
- `cargo bench --package avbd-solver --bench solver_step`: ran successfully; numbers above.
- No git commits made (engine commits automatically).

## 2026-12-05 - US-020

### What was implemented
- **GPU primal step behind an optional `gpu` feature** (`avbd-solver/src/gpu/mod.rs` — new): a wgpu 30.0.2 compute pipeline that runs the per-body primal solve in parallel — one workgroup per body, each doing the 6x6 LDL^T solve (`maths::solve` ported to WGSL) and the delta application (`position += dx_lin`, `orientation = quat_add_vec3(orientation, dx_ang)`). Static bodies (`mass <= 0`) pass through unchanged.
- **Scope boundary (CPU stays):** force stamping stays on the CPU because forces are heterogeneous `Box<dyn Force>` objects that cannot be expressed in a shader. The GPU consumes the already-stamped per-body systems and runs only the expensive solve + delta-apply.
- **`avbd-solver/src/solver.rs` refactor:** new public `BodySystem` struct (mass, position, orientation, lhs_lin/lhs_ang/lhs_cross, rhs_lin/rhs_ang) and public `Solver::stamp_body_systems() -> Vec<BodySystem>`; stamping extracted into a shared private `stamp_body_system` helper used by both `primal_iteration` (CPU) and the new public API — behavior-identical, all existing solver tests pass.
- **`avbd-solver/Cargo.toml`**: optional `wgpu = { version = "=30.0.2", default-features = false, features = ["std", "vulkan", "wgsl"] }` and `futures = { version = "=0.3.34", features = ["executor"] }` deps, enabled by the new `gpu` feature. Default builds are untouched (no feature = no wgpu).
- **Verification tests** (`gpu::tests`): `gpu_primal_step_matches_cpu` (GPU vs per-body CPU reference on the *same* stamped systems, tolerance 1e-5, plus finiteness and non-zero-delta checks) and `gpu_primal_step_leaves_static_bodies_unchanged` (static bodies returned exactly unchanged). Both skip gracefully if no Vulkan adapter is present.

### Files changed
- `avbd-solver/src/gpu/mod.rs` — **new**: WGSL shader, `Gpu` struct (`new()`, `primal_step()`), readback via staging buffer + `map_async` + `device.poll(PollType::wait_indefinitely())`, and the two feature-gated tests.
- `avbd-solver/src/solver.rs` — `BodySystem` struct, `stamp_body_systems()`, `stamp_body_system` helper; `primal_iteration`/`compute_body_delta` refactored to use the shared helper.
- `avbd-solver/src/lib.rs` — `#[cfg(feature = "gpu")] pub mod gpu;`.
- `avbd-solver/Cargo.toml` — optional `wgpu`/`futures` deps + `gpu` feature.
- `.ralph-tui/progress.md` — this section + 2 new codebase patterns.

### Learnings:
- **naga 30.0.2's WGSL dialect is not spec WGSL** — three divergences found only at shader-compile time, all confirmed against the naga source: (1) storage access tokens are `read`/`write`/`read_write`/`atomic` — the spec's `read_only` is rejected ("unknown access"); (2) builtins are function parameters with the `@builtin(...)` attribute (`fn main(@builtin(global_invocation_id) id: vec3<u32>)`), not `built-in.global_invocation_id`; (3) assignment to swizzles (`out[i].xyz = v`) is rejected — write whole `vec4` elements instead. A small probe binary against the real device (RTX 3080) iterates faster than reading the naga source for each error.
- **wgpu 30.0.2 API specifics:** `create_bind_group_layout`/`create_pipeline_layout`/`create_compute_pipeline` take `&Descriptor` (references, not owned); buffer sizes/offsets are `u64` (`BufferAddress`); `queue.write_buffer` requires `COPY_DST` on the source buffer. Sync primitive is `device.poll(PollType::wait_indefinitely())` — `map_async` callbacks only fire after a poll, so readback is staging buffer → `map_async` → poll → `get_mapped_range`.
- **Verifying a GPU step against the CPU:** compare on the *same* stamped per-body systems rather than stepping the whole solver — `stamp_body_systems()` gives a clean public seam. The CPU reference is `maths::solve(lhs_lin, lhs_ang, lhs_cross, -rhs_lin, -rhs_ang)` + inline `quat_add_vec3` (note the negated RHS, matching the CPU caller). Also assert finiteness, non-zero delta (guards against vacuous pass on zero systems), and exact static-body passthrough.

### Validation
- `cargo build --workspace`: passes (default features, no wgpu in the build graph).
- `cargo build -p avbd-solver --features gpu`: passes, no warnings in the new code.
- `cargo test -p avbd-solver --features gpu --lib`: 149 passing (147 baseline + 2 new GPU tests), 0 failed — both GPU tests execute on the RTX 3080 and match CPU within 1e-5.
- `cargo test --workspace`: 147 solver + 13 bevy = 160 passing, 0 failed (no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-021

### What was implemented
- Built the C++ AVBD demo (`savant117/avbd-demo3d` @ `7701bd4`) from source with CMake (full interactive demo build succeeded; the binary cannot run here — no display/Xvfb).
- Wrote a headless harness (`/tmp/opencode/avbd-demo3d/harness.cpp`) that links the solver sources directly (no GL/SDL needed) and runs the same three test scenes as the Rust headless tests with identical parameters, in the C++ solver's native Z-up coordinates:
  - **US-009 card tower** (Rust `t19`): fixed 100×100×1 ground (d=0, μ=0.5) + 10 unit cubes (d=1, μ=0.5) at (0, 0, i·1.5 + 1.0), `iterations = 5`, 600 steps.
  - **US-010 friction slide** (Rust `t21`): fixed ground + unit cube with v=(5,0,0), μ ∈ {0.1, 0.3, 0.5, 0.8} on both bodies, 10 iterations, 600 steps.
  - **US-011 chain mail** (Rust `t22`): fixed ground + 5×5 unit cubes at 1.1 spacing (z=1.0) + 1.2 cube ball dropped from rest at (0.55, 0.55, 4.0), 10 iterations, 600 steps.
- Recorded key metrics per scene: initial/final energy (KE/PE/total), contact counts (manifolds/contacts, final + peak + at steps 1/30/100/300/599), and final per-body position/velocity/angular velocity/rotation error. Saved the full reference results to `logs/us021-cpp-reference.md` (raw harness output at `/tmp/opencode/avbd-demo3d/harness_output.txt`).
- Cross-checked against the Rust headless tests: all three pass (`cargo test -p avbd-solver --lib`) and the measured values match — friction-slide stopping distances 12.4581 / 4.1140 / 2.4463 / 1.5229 (deviations −0.33% to −2.53% from the analytic v0²/(2μg)); card-tower top block at z = 9.8878 with ~0.988 gaps; chain-mail ball rest centre (0.5498, 0.5498, 2.0799) vs the margin-predicted 2.09, box drift ~1e-4.

### Files changed
- `logs/us021-cpp-reference.md` — **new**: full C++ reference results (scenes, solver params, energy, contact counts, final positions) for later comparison in US-033.
- `.ralph-tui/progress.md` — this section + two new codebase patterns (headless C++ reference harness, C++-vs-Rust coordinate conventions).
- (Scratch, outside the repo: `/tmp/opencode/avbd-demo3d/` — cloned repo, `build/` tree, `harness.cpp`, `harness_output.txt`.)

### Learnings
- **The C++ demo is interactive-only** — it links SDL2 + OpenGL + ImGui, and this environment has no display (no Xvfb). The solver sources themselves use no GL symbols, so a headless harness linking the 7 solver .cpp files with a custom main runs the scenes fine. Same pattern as the SAT-port harness in `/tmp/opencode/obbdemo/`.
- **CMake 4.5.1 ignores `CMAKE_PREFIX_PATH`** for `find_library`/`find_path` (verified with a probe script) — OpenGL headers from the locally extracted mesa-dev package had to be passed as explicit cache vars (`-DOPENGL_INCLUDE_DIR=...`, `-DOPENGL_opengl_LIBRARY=...`, etc.).
- **`Rigid` prepends to `solver->bodies`** — the C++ body list order is the reverse of creation order, unlike the Rust `Vec` (creation order). A harness must capture body pointers at creation time; indexing `solver.bodies` directly would give the wrong body for the metric table.
- **The force list only holds active manifolds** — `Manifold::initialize` returns false for zero-contact pairs and the solver deletes them, so "final contacts" at rest is the true resting contact count (card tower 10/40, friction slide 1/4, chain mail 29/116).
- **The solver is strongly dissipative** — over 600 steps the card tower lost 30% of its potential energy, the friction slide 56%, the chain mail 11%. Energy is not a conservation invariant to compare between implementations; compare final positions/contacts instead (the US-033 baseline is those, not energy equality).

### Validation
- CMake build of the full demo: succeeded (`build/avbd_demo3d`).
- Headless harness compiled and ran to completion (exit 0) for all 3 scenes; all values finite, no blow-up.
- `cargo test -p avbd-solver --lib -- t19_solver_card_tower t21_solver_friction_slide t22_solver_ball_on_chain_mail`: 3 passed, 0 failed.
- No git commits made (engine commits automatically).

## 2026-12-05 - US-033

### What was implemented
- Added three headless metric-recording tests to the `mod tests` in `avbd-solver/src/solver.rs`, each running the corresponding C++ reference scene for 600 steps with identical parameters (Z↔Y axis swap):
  - `t33_us033_card_tower_metrics` — fixed ground + 10 unit cubes (d=1, μ=0.5) at y = i·1.5 + 1.0, `iterations = 5`.
  - `t33_us033_friction_slide_metrics` — fixed ground + unit cube with v=(5,0,0), μ ∈ {0.1, 0.3, 0.5, 0.8} on both bodies, `iterations = 10`.
  - `t33_us033_chain_mail_metrics` — fixed ground + 5×5 unit cubes at 1.1 spacing on y=1.0 + 1.2 cube dropped from rest at (0.55, 4.0, 0.55), `iterations = 10`.
  - Each prints initial/final energy (KE/PE/total), contact counts (final, peak, and at steps 1/30/100/300/599), max block height, and a final per-body table (position, velocity, angular velocity, rotErr vs identity). Assertions are finiteness + robust sanity checks only (ground never moves, stack order preserved, block/ball at rest) so the tests are not flaky.
- Added private test helpers: `energy_of` (f64 accumulation, same operand order as the C++ `totalEnergy`), `contact_counts` (manifold count from the force list + contact count via the public `Force::debug_contacts`), `print_body_table` (matching the C++ harness format).
- Recorded the Rust metrics (raw output `/tmp/opencode/us033-rust-metrics.txt`) and wrote the full comparison against `logs/us021-cpp-reference.md` to `logs/us033-rust-vs-cpp.md`.

### Comparison result (Rust vs C++)
- **All three scenes match within expected f32 tolerance:**
  - **Card tower:** max position Δ 1.1e-3 (top block 9.8889 vs 9.8878), all rotErr identical, contact counts identical at every milestone (10/40 final), final energy 543.802002 vs 543.777879 (Δ 0.024, relative 4.4e-5).
  - **Friction slide:** stopping distances 12.4597 / 4.1135 / 2.4405 / 1.5166 vs C++ 12.4581 / 4.1140 / 2.4463 / 1.5229 (max Δ 6.3e-3, ≤ 0.4% of the analytic distance), final energies within 2.5e-5, contacts identical (1/4), resting height 0.9900 in both.
  - **Chain mail:** ball rest centre (0.5500, 2.0798, 0.5500) vs C++ (0.5498, 0.5498, 2.0799) (Δ ~2e-4), all 25 boxes within ~1e-4 of the lattice (C++ up to ~3e-4), contact counts identical (29/116, all milestones), final energy 283.432587 vs 283.407039 (Δ 0.026, relative 9e-5).
- **Explanation of the small differences:** both implementations are f32 with different floating-point operation orders; per-step differences of ~1e-6 accumulate over 600 steps of the dissipative solver into final-state differences of ~1e-3 in position and ~0.025 in energy. The friction slide is the most sensitive (short slide distance at high μ). Contact counts are exactly identical in every scene — the contact topology is robust to f32 perturbations. No systematic bias between implementations.

### Files changed
- `avbd-solver/src/solver.rs` — three new tests (`t33_us033_*_metrics`) + three private test helpers (`energy_of`, `contact_counts`, `print_body_table`).
- `logs/us033-rust-vs-cpp.md` — **new**: full Rust metrics and the side-by-side comparison against the C++ reference.
- `.ralph-tui/progress.md` — this section + one new codebase pattern (headless metric-recording tests).

### Learnings
- **Metric-recording tests should print, not assert** — contact counts and settled positions jitter, so assert only finiteness and robust sanity checks (ground fixed, order preserved, final velocity ~0); the measured numbers live in the log file and the comparison happens in the doc, not in test assertions.
- **Match the C++ harness's arithmetic order to make energies comparable** — accumulating energy in f64 with the same operand order as the C++ `totalEnergy` helper reduces the harness-to-harness difference to pure solver-state divergence.
- **`debug_contacts` is the only public path to contact counts** — `Manifold::contacts` is private and the solver's `Vec<Box<dyn Force>>` cannot be downcast; counting via the public `Force::debug_contacts(&bodies)` (default empty-vec implementation) is the established way to read contact data at solver level.
- **The friction slide is the most f32-sensitive scene** — the stopping distance is the accumulated friction impulse and is short at high μ, so per-step perturbations have the largest relative effect there (still ≤ 0.4% of the analytic distance at μ=0.8).

### Validation
- `cargo test -p avbd-solver --lib -- t33_us033`: 3 passed, 0 failed.
- `cargo build --workspace`: passes (verified below).
- `cargo test --workspace`: all passing (verified below; no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-022

### What was implemented
- **AVBD vs VBD switch** — added `vbd_mode: bool` to `SolverParams` (`avbd-solver/src/force.rs`). When `true` (VBD), `Joint::update_dual` and `Manifold::update_dual` skip both the augmented-Lagrangian penalty ramp and the lambda (dual) update, leaving the penalty fixed at its initial clamped value (1.0). When `false` (AVBD, the default) the ramp + dual update run as before. The primal block descent and all spring forces are identical in both modes. All 5 `SolverParams` construction sites updated with `vbd_mode: false`.
- **Constraint-error metric** — added `Force::constraint_error(&self, bodies) -> f32` to the `Force` trait with a default `0.0` implementation (so existing implementors are unaffected). `Spring` returns `|length − rest|`; `Joint` returns the distance between its two world-space attachment points.
- **Convergence-sweep tests** (`avbd-solver/src/solver.rs`) — `t34_convergence_sweep_spring_ratio` and `t34_convergence_sweep_flag`. Each builds the scene (paper Fig. 4 spring-ratio case, ported from C++ `sceneSpringsRatio`; paper Fig. 5 flag case, ported from `avbd-bevy/src/flag.rs`), then for each iteration count in {1, 5, 20, 100} and each mode (AVBD/VBD) builds a fresh solver, steps 60 timesteps, and records total constraint error + energy (KE/PE/total). The flag scene (joint-dominated) asserts AVBD constraint error ≤ VBD at every iteration count; the spring-ratio scene (spring-dominated) asserts finiteness only.
- **Documentation** — `logs/us022-convergence-sweep.md` with the full metric tables and the AVBD-vs-VBD verdict.

### Results (final step, after 60 steps)
- **Flag (paper Fig. 5):** AVBD constraint error 1.46 → 0.248 → 0.085 → 0.069 at 1/5/20/100 iterations; VBD 7.98 → 3.57 → 2.55 → 2.33. VBD/AVBD ratio grows 5.5× → 14.4× → 30.1× → 33.7×. AVBD reaches `< 0.1` by 20 iterations; VBD never gets below ~2.3.
- **Spring-ratio (paper Fig. 4):** AVBD and VBD essentially identical (24.57 / 24.02 / 23.69 at 1/20/100), confirming the advantage only manifests through penalty-based forces.

### Files changed
- `avbd-solver/src/force.rs` — `SolverParams.vbd_mode` field; `Force::constraint_error` trait method (default 0.0).
- `avbd-solver/src/forces/joint.rs` — gate penalty ramp + lambda update in `update_dual` behind `!params.vbd_mode`; `Joint::constraint_error`.
- `avbd-solver/src/forces/manifold.rs` — gate penalty ramp in `update_dual` behind `!params.vbd_mode`.
- `avbd-solver/src/forces/spring.rs` — `Spring::constraint_error`.
- `avbd-solver/src/solver.rs` — `vbd_mode: false` in `Solver::new`; `t34_convergence_sweep_*` tests + `sweep_convergence` / `build_spring_ratio_scene` / `build_flag_scene` helpers.
- `logs/us022-convergence-sweep.md` — **new**: metric tables + verdict.
- `.ralph-tui/progress.md` — this section + one new codebase pattern (AVBD vs VBD comparison).

### Learnings
- **The augmented-Lagrangian advantage only shows through penalty-based forces.** Springs are pure finite-stiffness forces with no dual, so a spring-dominated scene gives identical AVBD/VBD results. The flag scene (infinite-stiffness joints vs soft cloth springs) is the decisive high-stiffness-ratio case.
- **A single step can't distinguish the methods** — at N=1 both modes run one identical primal update with the same initial penalty, so results are equal. Running multiple steps lets the augmented penalty ramp and the divergence show up.
- **VBD's fixed penalty (1.0) is far too weak for hard constraints** — the infinite-stiffness joints settle at a constraint error ~30× larger under VBD because the penalty never ramps toward the stiffness.

### Validation
- `cargo build --workspace`: passes (avbd-solver + avbd-bevy), no new warnings in the changed code.
- `cargo test -p avbd-solver --lib -- t34_convergence`: 2 passed, 0 failed.
- `cargo test --workspace`: 152 solver + 13 bevy = 165 passing, 0 failed (baseline 163 + 2 new tests; no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-023

### What was implemented
- **Mass-ratio sweep tests** (`avbd-solver/src/solver.rs`) — `t35_mass_ratio_sweep_pendulum` plus two helpers:
  - `build_pendulum_scene(mass_ratio) -> (Vec<RigidBody>, Vec<Box<dyn Force>>)` — builds the 50-link pendulum (fixed anchor, 48 unit-mass links, heavy end ball at `mass_ratio`; 49 infinite-stiffness linear-only ball-socket joints with zero angular stiffness; chain tilted 30° about Z, released from rest). Mirrors the t18 pendulum scene construction in `forces/joint.rs`.
  - `sweep_mass_ratio(steps, iterations)` — for each mass ratio in {1, 10, 100, 1000, 10000, 50000}, builds a fresh solver, steps for `steps` timesteps with `iterations` block-descent iterations per step, and records: max segment deviation over the whole run (no excessive stretching, tol 10% of rest length), max end-ball displacement (must swing, > 1.0), summed joint constraint error at the final step, and total energy (KE/PE/total via the existing `energy_of` helper). Asserts finiteness of position/velocity/orientation/angular velocity at every step, max segment deviation < 0.1, max displacement > 1.0, finite metrics, and the anchor staying at the origin.
- **Documentation** — `logs/us023-mass-ratio-sweep.md` with the metric table, observations, and verdict.

### Results (final step, after 100 steps, 500 iterations/step)
- **Max segment deviation** (fraction of rest length 1.0): 1:1 → 0.0145; 10:1 → 0.0125; 100:1 → 0.0049; 1000:1 → 0.0048; 10000:1 → 0.0151; 50000:1 → 0.0335. All well under the 10% tolerance.
- **Max end-ball displacement**: 7.07 (1:1) down to 6.60 (50000:1) — the ball swings substantially at every ratio.
- **Constraint error** (summed over 49 joints): grows with the mass ratio, 0.012 → 0.015 → 0.031 → 0.091 → 0.273 → 0.616. Bounded and small (~1.3% per joint on average at 50,000:1).
- All positions, velocities, orientations, and angular velocities finite at every step for all 6 ratios; anchor never moves.

### Files changed
- `avbd-solver/src/solver.rs` — `t35_mass_ratio_sweep_pendulum` test + `build_pendulum_scene` / `sweep_mass_ratio` helpers (in `mod tests`).
- `logs/us023-mass-ratio-sweep.md` — **new**: metric table + observations + verdict.
- `.ralph-tui/progress.md` — this section + one new codebase pattern (mass-ratio sweep of the 50-link pendulum).

### Learnings
- **The stretch transient peaks early and does not accumulate** — a per-step probe on the extreme 50,000:1 ratio showed the max segment deviation peaking at ~0.0335 by step 50 then settling to ~0.01–0.019; the release transient is not cumulative drift, so a 100-step window (matching the t18 pendulum test) captures both the transient and the swing.
- **Constraint error grows with mass ratio but stays small** — 0.012 → 0.616 summed over 49 joints; the residual is the expected limitation of the block-descent method at extreme mass ratios, not a stability failure (no stretching beyond tolerance, all values finite).
- **Energy is PE-dominated at extreme ratios** — the heavy ball's mass dominates the total energy; the KE (1.55×10⁶ at 50,000:1) reflects the heavy ball swinging fast.

### Validation
- `cargo build --workspace`: passes (avbd-solver + avbd-bevy), no new warnings in the changed code.
- `cargo test -p avbd-solver --lib -- t35_mass_ratio_sweep`: 1 passed, 0 failed (~61 s — 6 ratios × 100 steps × 500 iterations).
- `cargo test --workspace`: 153 solver + 13 bevy = 166 passing, 0 failed (baseline 165 + 1 new test; no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-034

### What was implemented
- **Sequential-impulse reference solver** (`avbd-solver/src/sequential_impulse.rs`, new) — a from-scratch Box2D-style velocity solver so the AVBD solver's friction can be compared against a standard reference on the paper Fig. 11 friction-slide scenario. Each step: gravity onto velocity → integrate position/orientation (orientation advanced with the same `quat_add_vec3` helper AVBD uses) → contact detection via the shared OBB-OBB SAT narrow phase (`crate::collision::collide`, so contact geometry is identical) → 10 Gauss-Seidel iterations (per-contact normal impulse, restitution 0, then Coulomb-cone-clamped friction `|Jf| ≤ μ·Jn` with `μ = sqrt(μa·μb)` — the same effective friction AVBD uses) → Box2D-style position correction. Reuses `RigidBody`, `broad_phase`, and `collide`; deliberately does not reuse the AVBD `Force` trait or the augmented-Lagrangian machinery, so the comparison isolates the contact-resolution method. Defaults match AVBD: dt = 1/60, gravity = −10 (Y-up), 10 iterations.
- **Comparison tests** (`avbd-solver/src/sequential_impulse.rs`):
  - `t36_us034_friction_slide_comparison` — runs both solvers on the identical friction-slide scene for μ ∈ {0.1, 0.3, 0.5, 0.8}, 600 steps at dt = 1/60, prints stopping distances plus deviation from the analytic `d = v0²/(2·μ·g)` and each solver's final block state (|vel|, tilt, z-drift); asserts finiteness, static ground, and stopping distance decreases with μ.
  - `t36_sequential_impulse_stays_on_ground` — sanity: finite state every step, ground never moves, block stays on the ground (no lift-off/fall-through), comes nearly to rest. Bounds are relaxed to reflect the SI tipping artifact (see Learnings).
- **Documentation** — `logs/us034-avbd-vs-sequential-impulse.md` with the per-μ tables (AVBD, SI, analytic, C++ reference from US-033), the discrepancy analysis, and the verdict.

### Results (600 steps, dt = 1/60)
| μ | analytic d | C++ (US-033) | AVBD (Rust) | SI (Rust) |
|---|---|---|---|---|
| 0.1 | 12.5000 | 12.4581 | 12.4597 (−0.32%) | 13.4388 (+7.51%) |
| 0.3 | 4.1667 | 4.1140 | 4.1135 (−1.28%) | 4.5124 (+8.30%) |
| 0.5 | 2.5000 | 2.4463 | 2.4405 (−2.38%) | 2.7250 (+9.00%) |
| 0.8 | 1.5625 | 1.5229 | 1.5166 (−2.93%) | 1.7776 (+13.77%) |

- AVBD matches the C++ reference to within ~6e-3 (sub-0.4% of the analytic distance) and is slightly dissipative (under the analytic value), with the deviation growing mildly with μ.
- The SI block slides farther than the analytic distance (+7.5% → +13.8%), never fully rests (residual |vel| ≈ 0.007–0.029), tilts (0.097–0.236 rad), and drifts sideways in z (−0.15 to −0.80).
- AVBD block at rest: |vel| ≈ 1e-5, tilt 0.0000 rad, z = 0.0000.

### Files changed
- `avbd-solver/src/sequential_impulse.rs` — **new**: sequential-impulse solver + `t36_*` tests.
- `avbd-solver/src/lib.rs` — registered `pub mod sequential_impulse;`.
- `logs/us034-avbd-vs-sequential-impulse.md` — **new**: comparison doc.
- `.ralph-tui/progress.md` — this section + two new codebase patterns (SI tipping artifact; cross-solver comparison tests).
- Beads: no US-034 bead existed (only the `physics-ul1` epic), so `physics-us034` was created and closed.

### Learnings
- **The point-contact SI tipping artifact is the dominant discrepancy, not friction modeling.** The friction impulse at the four bottom corners produces a net torque the point-contact model cannot balance (no normal-force redistribution across the face), so the block tilts, lifts its back edge, slides on two contacts with reduced effective friction, and slides farther than the analytic distance. The overshoot grows with μ because the friction torque scales with μ·N. AVBD avoids the artifact because its augmented-Lagrangian manifold distributes the normal force across all four contacts and balances the friction torque.
- **Comparison tests must assert shared invariants, not solver-specific values** — finiteness, static ground, and monotonic stopping distance vs μ; solver-specific behavior (residual velocity, tilt, drift) is printed and documented with relaxed bounds. Do not assert "no tilt / no drift / perfectly at rest" for the SI solver — that is the unphysical ideal for a point-contact model.
- **Methodological difference to document in any cross-solver comparison** — the SI solver applies full gravity every step and cancels it via normal impulses; AVBD applies gravity × `accel_weight` (zero when supported by the ground).

### Validation
- `cargo build --workspace`: passes (avbd-solver + avbd-bevy).
- `cargo test --workspace`: 155 solver + 13 bevy = 168 passing, 0 failed (baseline 166 + 2 new tests; no existing tests removed or weakened).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-024

### What was implemented
- Added a `## Solver parameters` section to `README.md` (between "Building, testing, benchmarking" and "Performance"):
  - A parameter table covering all requested parameters (dt, gravity, iterations, betaLin, betaAng, alpha, gamma, PENALTY_MIN/MAX, COLLISION_MARGIN, STICK_THRESH), each with the code default, what it controls, a recommended range, and symptoms of mis-tuning.
  - A note that the defaults are the C++ reference's `Solver::defaultParams` as mirrored by `Solver::new()`, and that the paper's Table 2 "used" values (β = 10, α = 0.95, γ = 0.99) intentionally differ (C++ comment: the β choice depends on the units/scales of the simulation).
  - A note that `dt`, `gravity`, `iterations`, and `params` (`alpha`/`gamma`/`beta_lin`/`beta_ang`) are public `Solver` fields settable per scene (flag and pendulum scenes are examples), while the penalty/collision constants are module-level `const`s.
- No code changes — documentation only.

### Files changed
- `README.md` — new `## Solver parameters` section.
- `.ralph-tui/progress.md` — this section + 1 new codebase pattern.

### Learnings
- **The paper's Table 2 and the C++ demo defaults diverge** — the paper lists β = 10, α = 0.95, γ = 0.99 as "used", but the C++ `Solver::defaultParams` uses βLin = 10000, βAng = 100, α = 0.99, γ = 0.999. The C++ source comment explains the larger β is due to the simulation's units/scales. The Rust `Solver::new()` mirrors the C++ demo exactly, so the README documents the demo values and flags the deviation from the paper.
- **`t14_solver_new_uses_cpp_default_params` is the guard for the documented defaults** — it asserts `Solver::new` produces exactly dt = 1/60, gravity = −10, iterations = 10, alpha = 0.99, gamma = 0.999, beta_lin = 10000, beta_ang = 100. If any default changes in the future, that test fails and the README must be updated in lockstep.
- **Tuning guidance sources** — the C++ `defaultParams()` comments and the paper's §5.6 "Parameter Tests" already spell out the mis-tuning symptoms for β/α/γ (e.g. α = 0 → explosive error correction; α = 1 → constraint error accumulates; γ = 0 → poor convergence; γ = 1 → invalid because the penalty could never decrease). The remaining parameters (margin, stick threshold, penalty clamps) are documented from their use in `manifold.rs`/`joint.rs` and the measured resting behavior (resting penetration sits exactly at COLLISION_MARGIN).

### Validation
- `cargo build --workspace`: passes (no new warnings; only the pre-existing unused dev-dep `criterion` warning).
- `cargo test --workspace`: 155 solver + 13 bevy = 168 passing, 0 failed (no tests added, removed, or weakened — documentation-only change).
- No git commits made (engine commits automatically).

## 2026-12-05 - US-025

### What was implemented
- README already existed (from US-024) with the workspace table, parameter table, and a basic Performance section; this story completed it:
  - **`## Usage`** section (replacing the bare "Building, testing, benchmarking" heading):
    - *Building, testing, benchmarking* — the existing `cargo build`/`cargo test`/`cargo bench` commands.
    - *Running the app* — `cargo run --package avbd-bevy`; describes the rendered flag scene (paper Fig. 5), the fixed-timestep frame-rate-independent simulation.
    - *User interface* — `G` key toggles the debug draw (contact markers, constraint-normal lines, velocity arrows); notes the fixed camera and that the box pile / pendulum scenes exist as headlessly verified reference scenes (with the box pile's left-mouse drag interaction documented).
  - **`## Performance`** restructured into subsections:
    - *Criterion benchmark* — the pre-existing benchmark table (5,000 boxes, 4 iterations, sequential vs parallel).
    - *Iterations vs. stability* — **new** table (AVBD vs VBD constraint error after 60 steps on the flag scene at 1/5/20/100 iterations) taken from the US-022 sweep, with a link to `logs/us022-convergence-sweep.md`.
    - *Body count vs. FPS* — **new** table (step time + physics-only FPS ceiling at body counts 100/500/1,000/2,500/5,000, sequential and parallel, 4 iterations), measured in release with a throwaway scratch crate (best of 3 runs, 60-step warmup, same canonical-grid layout as the Criterion bench); includes the 10-iteration numbers for the 5,000-box case.
    - *Notes* — the pre-existing notes, with one accuracy fix: the two layers of the canonical grid fall *together* (same mass/gravity, 1.1 spacing preserved, boxes never overlap) rather than "falling through each other".
  - **`## References`** section — paper (DOI 10.1145/3731195), C++ reference implementation (`savant117/avbd-demo3d`), Bevy 0.20.
- No source-code changes — documentation only.

### Files changed
- `README.md` — new `## Usage` (build/run/UI), restructured `## Performance` (added "Iterations vs. stability" and "Body count vs. FPS" tables), new `## References`, corrected the "no active contacts" note.
- `.ralph-tui/progress.md` — this section + 3 new codebase patterns.

### Learnings
- **Measured, not remembered.** The body-count table numbers came from an actual release build of the canonical grid (e.g. 5,000 boxes / 4 iterations: 11.692 ms sequential, 11.495 ms parallel — consistent with the Criterion benchmark's ~10.6 ms), not copied from other logs. The scratch-crate method (path dependency + shared `CARGO_TARGET_DIR`) keeps the repo clean.
- **The "fall through each other" claim in the old Performance note was wrong** — both layers have identical mass/gravity, so they fall together and the 1.1 spacing is preserved; `forces = 0` confirms no contacts ever form. Corrected to "fall together".
- **Label derived metrics precisely.** The "FPS" column is `1000 ms / step time` — a physics-only ceiling, not a measured app FPS (rendering not included). Stated this explicitly in the table note.
- **`bd` CLI is not installed in this environment** (`bd: command not found`); the `.beads` database exists but issue tracking had to be done via the PRD/progress.md files only.

### Validation
- `cargo build --workspace`: passes (no new warnings; only the pre-existing unused dev-dep `criterion` warning).
- `cargo test --workspace`: 155 solver + 13 bevy = 168 passing, 0 failed (no tests added, removed, or weakened — documentation-only change).
- `cargo clippy` / `cargo fmt`: not installed in the toolchain (offline environment) — build + test used as the quality gate, consistent with prior sessions.
- No git commits made (engine commits automatically).
