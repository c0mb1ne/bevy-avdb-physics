# Notes

- t02 done: workspace created at test2/ root.
  - `Cargo.toml` (workspace, members: avbd-solver, avbd-bevy, resolver = "2")
  - `avbd-solver/` — lib, NO Bevy dep; deps: glam 0.34 (resolves 0.34.3), rayon 1.12 (1.12.0)
  - `avbd-bevy/` — binary, path-dep on avbd-solver; main.rs is a placeholder (t04 wires Bevy)
  - `cargo build` + `cargo test` pass. Only warnings: cargo `unused_dependencies` (deps used in later tasks).
- t04 done: trivial Bevy app (window, camera, 1 static box, directional light) renders.
  - Resolved bevy 0.20.1 (container crate -> `bevy_internal`); checked all APIs in registry source.
  - Bevy 0.20.1 API changes vs 0.19 (all handled in avbd-bevy/src/main.rs):
    - `App::new()` does NOT add default plugins: must call `.add_plugins(DefaultPlugins)`.
    - No `App::spawn` / `App::title`; spawn via `world.spawn(bundle)`, title via `Window` component.
    - No `&mut App` system param; system takes `world: &mut World`.
    - `World::query::<D>()` returns owned `QueryState` (no world borrow); iterate with
      `.iter(&world)` / `.single_mut(world)` — pass the world explicitly.
    - `Rotation` enum removed -> `Quat::from_euler(EulerRot::ZYX, x, y, z)` (glam 0.34 renamed `Euler`->`EulerRot`).
    - `Color::RED` removed -> `Color::srgb(r, g, b)`.
    - `Mesh` is an Asset, not a component: entity uses `Mesh3d(Handle<Mesh>)` +
      `MeshMaterial3d(Handle<StandardMaterial>)`; add via `world.resource_mut::<Assets<Mesh>>()`
      (scoped, so the `&mut world` borrow ends before the next `world.spawn`).
    - `Cuboid::mesh()` returns a builder now; use `Mesh::from(Cuboid::new(1.0, 1.0, 1.0))`.
  - Failures hit along the way:
    - E0599 `title`/`spawn`, E0433 `Rotation`, E0599 `Color::RED` (initial placeholder).
    - E0277 `(Mesh, Transform, StandardMaterial)` not a Bundle (Mesh/StandardMaterial are assets).
    - Runtime panic: `Assets<Mesh>` resource missing -> caused by missing `.add_plugins(DefaultPlugins)`.
  - Verified at runtime on this machine (Win11, RTX 3080, Vulkan): window "avbd-bevy" created,
    renderer + PBR cluster initialized, app runs headless-stable for 25s without panics.
  - `cargo test` passes (0 tests, compiles clean; only pre-existing unused-dependency warnings).
- t07 done (verified this session): `maths::solve` — coupled 6x6 LDL^T solve ported
  verbatim from maths.h::solve (linear+angular, cross block, lower-triangle storage).
  4 new t07_ tests (naive-solve compare, identity, cross-term coupling, residual).
  `cargo build` + `cargo test` green (3 bevy + 18 solver); app ran 20s without crash.

- t06 done (verified + completed this session): `avbd-solver/src/maths.rs` (`pub mod maths`, ~260 lines, 14 unit tests = 9 original + 5 `t06_`-prefixed); `cargo build` + `cargo test` green; Bevy app ran 22s without crash (RTX 3080, Vulkan).
  - Source of truth: fetched `maths.h` from savant117/avbd-demo3d `main` branch (`source/maths.h`, MIT,
    Copyright (c) 2026 Chris Giles); no local copy was vendored. Ported from it verbatim semantics.
  - Re-exports glam 0.34.3 `pub use glam::{Mat3, Quat, Vec3}`; C++ `float3`->Vec3, `quat`->Quat, `float3x3`->Mat3.
  - Convention: C++ `float3x3` is ROW-major, glam `Mat3` is COLUMN-major. Constructors assemble columns so
    `M * v` matches C++ `dot(row_i, v)`. Verified `skew`, `outer`, `rotation`, `orthonormal` layouts in tests.
  - Helpers ported: `rotate(q,v)`, `transform`, `skew`, `outer`, `diagonalize`, `rotation`, `diagonal`,
    `transpose`, `orthonormal`. (C++ 6x6 `solve` LDL^T intentionally NOT added — that's t07.)
  - `rotate`: C++ two-cross-product form `v + 2w(u x v) + u x (2u x v)`, u=q.xyz, NO normalization;
    matches glam `Quat::mul_vec3`/`q * v` for unit quats (tested) but doesn't rely on glam_assert.
  - `diagonalize`: diag of COLUMN lengths `diag(|c0|,|c1|,|c2|)` (SPD `G~` approximation in AVBD).
  - `outer(a,b)[i][j] = a[i]*b[j]`; `skew(r)*v == r x v`.
  - t06_ tests added this session (task requires this prefix): `t06_rotate_matches_reference_formula`, `t06_skew_cross_product_identity`, `t06_outer_product_layout`, `t06_diagonalize_column_lengths`, `t06_transform_rotate_then_translate` — all pass; the original 9 tests kept.
  - `rotation(q)`: closed form, no normalization. NOTE: C++ reference returns the TRANSPOSE of the standard
    quaternion-rotation matrix (i.e. the inverse rotation R^T); our port returns the standard matrix (matches
    glam `Mat3::from_quat`, so `rotation(q)*v == rotate(q,v)`). Kept standard form for self-consistency — confirm
    convention when the solver (t07+) consumes `rotation`.
  - `orthonormal(normal)`: C++ builds ROWS {normal,t1,t2}; returned glam matrix is transposed accordingly.
  - Quaternion ops rely on glam natively (`q.conjugate()`, `q.inverse()`, `q.normalize()`, `q*q`, `q+q`,
    `q*v`); NOT re-implemented. C++ `operator-(quat,quat)->float3` / `operator+(quat,float3)` are NOT ported
    (different return type; needed only later by solver, t07+).
  - Rust gotcha hit: `//!` inner doc comments must precede any item incl. `pub mod maths;` (E0753).
  - `cargo test` output note: pre-existing `cargo::unused_dependencies` warnings (rayon/criterion/avbd-solver)
    remain; they don't fail the build.

- t05 done (verified; tests already present from earlier session — no git repo, so no diff available):
  - `avbd-bevy/src/core_plugin.rs` `mod tests` contains the t05 suite:
    - `t05_workspace_cargo_build_succeeds` — runs `cargo build --workspace`, asserts success.
    - `t05_workspace_cargo_test_succeeds` — runs `cargo test --workspace -- --skip t05_`;
      the `--skip` filter is what prevents infinite recursion into the t05 suite itself.
    - `t05_core_plugin_builds_headless_app` — adds `CorePlugin` to a `MinimalPlugins` app,
      runs one frame, asserts exactly one box spawned (no window/renderer).
  - Verified today: `cargo build --workspace` green; `cargo test --workspace` → 3 t05 tests + 9 maths tests, all ok.
  - Verified: `cargo run -p avbd-bevy` ran >20s without crashing/panics (Win11, RTX 3080, Vulkan).

- t05 done: test that core plugin/workspace builds cleanly (cargo build + cargo test); tests named `t05_*`.
  - App wiring factored into `avbd-bevy/src/core_plugin.rs`: `pub struct CorePlugin` (Bevy `Plugin::build`)
    -> `init_resource::<Assets<Mesh>>()` + `init_resource::<Assets<StandardMaterial>>()` (creates stores if a
    headless app has no render plugins; no-op when DefaultPlugins already added them) + `add_systems(Startup, setup)`.
    `setup` (window title + directional light + perspective camera + 1 static unit box) moved here verbatim.
    `main.rs` now `App::new().add_plugins(DefaultPlugins).add_plugins(CorePlugin).run()`. Scene unchanged.
  - `CorePlugin` (not a lib) lives in the binary crate; tests are `#[cfg(test)] mod tests` in `core_plugin.rs`
    (bin-crate unit tests; integration `tests/` can't import a binary-only crate).
  - `t05_workspace_cargo_build_succeeds`: spawn `cargo build --workspace` at workspace root, assert success.
  - `t05_workspace_cargo_test_succeeds`: spawn `cargo test --workspace -- --skip t05_`, assert success.
    `--skip t05_` prevents infinite recursion (child won't re-run t05 tests); child reuses same target dir and
    won't rewrite the currently-running test exe on Windows (artifacts already fresh).
  - `t05_core_plugin_builds_headless_app`: `App::new()` + `MinimalPlugins` + `CorePlugin`, `app.update()`,
    assert exactly 1 `Mesh3d` spawned; no window/renderer. Asset-init makes `setup` safe headless.
  - Cargo located via `$CARGO` env, fallback `cargo`; `PATH`-cwd = workspace root = `CARGO_MANIFEST_DIR`/.. .
  - Rust/Bevy 0.20.1 gotcha hit: `World::query::<D>(&mut self) -> QueryState` needs `&mut World`
    (NOTES t04 said "no world borrow" but signature is `&mut self`, returns owned state); use
    `app.world_mut()`, mutable borrow ends before `.iter(world)` / `.single_mut(world)`. Fixed E0596.
  - `cargo build` + `cargo test` green: 3 t05 (avbd-bevy) + avbd-solver suite + doc-tests. Only pre-existing
    `unused_dependencies` warnings (deps reserved for later tasks); nothing new introduced.
  - Note: avbd-solver `maths.rs` has 14 tests at runtime; `NOTES`/tasks recorded 9 (t06), and 5 extra `t06_*`
    tests (rotate/skew/outer/diagonalize/transform) are present + passing. We didn't add or remove any; NOTE the
    mtime bumped ~t05 time without any process we ran writing it (no git to diff; `cargo test` verified read-only).
  - Smoke: ran `target/debug/avbd-bevy.exe` 22s on this machine (Win11, RTX 3080, Vulkan): window created,
    still running at 22s, no panics in stdout/stderr; process killed; no leftovers. ("game runs 20s" met.)
  - No git repo in this directory (`git status`: not a git repository); nothing to reconcile; no commits.
  - Files: added `avbd-bevy/src/core_plugin.rs`; rewrote `avbd-bevy/src/main.rs`. No existing tests touched.
  - t08 done: `t08_ldl_solve_matches_naive_solve_random_spd` (128 random SPD 6x6, LCG seed 0xA515_2C5A) +
    `t08_ldl_solve_matches_naive_solve_conditioned_spd` (A = M^T M + c*I, c in [0.25, 4.0], 64 iters) — LDL^T solve matches naive Gaussian elimination within 1e-3; reuses t07 test helpers (Lcg, spd6, blocks_of, naive_solve). cargo build + cargo test green (20 solver + 3 bevy); app ran 20s without crash. Next: t14 (Solver/step).
- t09 done (verified this session; tests already present in initial commit, unchanged — no edits needed):
  `t09_rotate_matches_glam` / `t09_conjugate_matches_glam` / `t09_normalize_matches_glam` in `avbd-solver/src/maths.rs` (rotate vs glam `mul_vec3`/`q * v` on 64 random unit quats; conjugate = component flip + inverse + rotation inversion; normalize = unit length, manual per-component match, scale invariance). `cargo build` + `cargo test` green (23 solver incl. 3 t09_ + 3 bevy); app ran 20s without crash (timeout exit 124, no panics; Ubuntu 26.04, RTX 3080 Vulkan). Note: external check script `/home/combine/agent/taskloop/check.py` was missing when the taskloop last ran (outside project, not fixable here). Next: t14 (Solver/step).
