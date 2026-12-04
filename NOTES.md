# Notes

- t02 done: workspace at root (Cargo.toml members: avbd-solver, avbd-bevy).
  avbd-solver: pure Rust, no Bevy; deps glam 0.34 + rayon 1.12. avbd-bevy: binary, path-dep on solver.
- t04 done: trivial Bevy app (window, camera, 1 static box, directional light) renders.
  Bevy 0.20.1 API notes (core_plugin.rs): App::new() needs .add_plugins(DefaultPlugins);
  no App::spawn/title (use world.spawn / Window.title); system takes &mut World;
  World::query::<D>() -> owned QueryState, iterate with .iter(world)/.single_mut(world);
  Rotation enum -> Quat::from_euler(EulerRot::ZYX,..); Color::RED -> Color::srgb;
  Mesh is an asset (Handle<Mesh> + MeshMaterial3d, via world.resource_mut::<Assets<..>>()).
- t05 done: CorePlugin (bevy Plugin) in avbd-bevy/src/core_plugin.rs; tests t05_*
  (workspace build, workspace test with --skip t05_ to avoid recursion, headless app spawn).
  main.rs: App::new().add_plugins(DefaultPlugins).add_plugins(CorePlugin).run().
- t06 done: avbd-solver/src/maths.rs — glam helpers ported from maths.h
  (rotate, transform, skew, outer, diagonalize, rotation, diagonal, transpose, orthonormal).
  C++ float3x3 is row-major, glam Mat3 is column-major; constructors assemble columns so M*v matches.
  NOTE: rotation(q) returns the standard matrix (== glam Mat3::from_quat), i.e. the transpose of the
  C++ reference matrix — kept standard for self-consistency.
- t07 done: maths::solve — coupled 6x6 LDL^T solve ported from maths.h::solve (4 t07_ tests).
- t08 done: t08_ldl_solve_matches_naive_solve_random_spd / _conditioned_spd (LDL^T vs naive).
- t09 done: t09_* in maths.rs (rotate/conjugate/normalize match glam). This session added
  t09_conjugate_double_inverts + t09_rotate_unit_quat_preserves_length and fixed prior t10 body.rs
  build breaks (f32 annotation for E0689 ambiguous literal; unit-cube moment 1/12 -> 1/6 to match
  C++ rigid.cpp). cargo build + cargo test green (30 solver + 3 bevy); app ran 20s without crash (exit 124).
- t10 done: avbd-solver/src/body.rs — `RigidBody` struct + `RigidBody::new`, ported from rigid.h/rigid.cpp.
  Fields: position, orientation, initial_lin/ang, inertial_lin/ang, velocity, angular_velocity,
  prev_velocity_lin, size, mass, moment, friction, radius.
  new(size, density, friction, position, velocity) computes mass=volume*density,
  moment=((y^2+z^2)/12*m, (x^2+z^2)/12*m, (x^2+y^2)/12*m), radius=|size*0.5| (half space diagonal).
  C++ pointer fields (solver/forces/next) omitted — the Rust solver owns bodies in a Vec.
  5 t10_ tests (mass, moment of inertia, radius, initial state, zero-velocity default).
  cargo build + cargo test green (30 solver + 3 bevy); app ran 25s without crash (RTX 3080, Vulkan).
- t11 done: box moment of inertia. Extracted `box_moment_of_inertia(size, mass) -> Vec3`
  from RigidBody::new (Ix=(y^2+z^2)/12*m, Iy=(x^2+z^2)/12*m, Iz=(x^2+y^2)/12*m — C++ rigid.cpp mapping).
  Added 7 t11_ tests: Ix/Iy/Iz formulas, unit cube (1/6), density scaling, axis assignment on elongated
  box, helper-vs-constructor consistency. cargo build + cargo test green (37 solver + 3 bevy);
  app ran 20s without crash (exit 124, RTX 3080 Vulkan). Next: t12 (Force trait).
- t12 done: avbd-solver/src/force.rs — `Force` trait (`initialize`, `update_primal`,
  `update_dual`), ported from the C++ `Force` struct (solver.h). Decisions:
  * Forces store body INDICES (usize), not `&RigidBody` — a force cannot hold a ref into the
    Vec it's stored in (self-referential borrow). So the solver passes the body list to the force.
  * `update_primal` takes `bodies: &[RigidBody]` + `body_idx: usize` (Rust adaptation of the C++
    `Rigid *body` pointer) so a force can resolve both bodies it acts on and pick the sign.
  * Added `SolverParams { alpha, gamma, beta_lin, beta_ang }` (mirrors C++ `Solver` fields) passed
    to `initialize`/`update_primal`/`update_dual` since C++ forces read them via `solver->`.
  * `initialize -> bool` (false => remove force); `update_primal(&self, ...)`; `update_dual(&mut self, ...)`.
  6 t12_ tests (initialize bool, stamp lhs/rhs, sign by body, skip unrelated body, dual receives
  params, object-safe via Box<dyn Force>). cargo build + cargo test green (43 solver + 3 bevy);
  app ran 20s without crash (exit 124, RTX 3080 Vulkan). Next: spring force, then Solver/step.
- t13 done: avbd-solver/src/forces/spring.rs — `Spring` (finite-stiffness distance constraint),
  ported from spring.cpp. Added `pub mod forces;` to lib.rs (forces/mod.rs + forces/spring.rs).
  * `Spring::new(bodies, body_a, body_b, r_a, r_b, stiffness, rest)`: rest < 0 is a sentinel that
    computes rest = |transform(posA,qA,rA) - transform(posB,qB,rB)| (mirrors C++ rest=-1).
  * `update_primal` skips bodies that are neither body_a nor body_b (t12 convention; C++ else
    branch assumes the body is B because C++ iterates per-body force lists). d = pA - pB,
    n = d/dLen, f = stiffness*(dLen - rest); A: jLin = n, jAng = cross(rWorld, n);
    B: jLin = -n, jAng = -cross(rWorld, n). Stamps outer(jLin,jLin)*k, outer(jAng,jAng)*k,
    outer(jAng,jLin)*k and rhs jLin*f / jAng*f. dLen <= 1e-6 is a no-op (avoids div-by-zero).
  * `initialize -> true`; `update_dual` is a no-op (no augmented-Lagrangian duals).
  10 t13_ tests: rest default/explicit, initialize, Hessian+force stamp (central anchors),
  opposite signs (Newton's 3rd law), rotated body uses world offset, skips unrelated body,
  degenerate distance no-op, dual no-op, object-safe via Box<dyn Force>.
  NOTE: dropped two "behavioral" mini-solver tests — without a full VBD step (velocity +
  inertial update) the M/dt^2 inertia term pins bodies near their initial positions, so they
  don't converge to rest length; they test the solver, not the force. Unit tests suffice here.
  cargo build + cargo test green (53 solver + 3 bevy); app ran 20s without crash (exit 124,
  RTX 3080 Vulkan). Next: Solver struct + step loop.

## Gotchas
- Rust: `//!` inner doc comments must precede any item incl. `pub mod` (E0753).
- Bevy 0.20: `World::query::<D>(&mut self)` returns an owned QueryState; use `app.world_mut()`,
  the mutable borrow ends before `.iter(world)` / `.single_mut(world)` (E0596 if misused).
- Pre-existing `cargo::unused_dependencies` warnings (rayon / avbd-solver) are expected; they don't fail the build.
- Taskloop check script `/home/combine/agent/taskloop/check.py` is missing in this env (external, not fixable here); t09 criteria were verified manually: cargo build + cargo test green, t09_ tests present, app ran 20s without crash.
