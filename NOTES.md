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
  C++ rigid.cpp). Re-verified post-restart: cargo build + cargo test green (63 solver + 3 bevy); app ran 20s without crash (exit 124).
- t10 done: avbd-solver/src/body.rs — `RigidBody` struct + `RigidBody::new`, ported from rigid.h/rigid.cpp.
  Fields: position, orientation, initial_lin/ang, inertial_lin/ang, velocity, angular_velocity,
  prev_velocity_lin, size, mass, moment, friction, radius.
  new(size, density, friction, position, velocity) computes mass=volume*density,
  moment=((y^2+z^2)/12*m, (x^2+z^2)/12*m, (x^2+y^2)/12*m), radius=|size*0.5| (half space diagonal).
  C++ pointer fields (solver/forces/next) omitted — the Rust solver owns bodies in a Vec.
  5 t10_ tests (mass, moment of inertia, radius, initial state, zero-velocity default).
  cargo build + cargo test green (30 solver + 3 bevy); app ran 25s without crash (RTX 3080, Vulkan).
- t11 done (re-verified after server restart): box moment of inertia. `box_moment_of_inertia(size, mass) -> Vec3`
  extracted from RigidBody::new (Ix=(y^2+z^2)/12*m, Iy=(x^2+z^2)/12*m, Iz=(x^2+y^2)/12*m — C++ rigid.cpp mapping).
  7 t11_ tests (Ix/Iy/Iz formulas, unit cube 1/6, density scaling, elongated-box axis assignment,
  helper-vs-constructor consistency) all pass. cargo build + cargo test green (63 solver + 3 bevy);
  app ran 20s without crash (exit 124, RTX 3080 Vulkan). Uncommitted in-flight: force.rs `Force: Send + Sync`.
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
- t14 done: `Solver` struct + `step()` in avbd-solver/src/solver.rs (ported from solver.cpp):
  force init (removes inactive), inertial position, adaptive warmstart, N-iteration sequential
  Gauss-Seidel primal loop (6x6 LDL^T solve, `H dx = -rhs`), BDF1 velocity.
  8 t14_ tests: C++ default params, inertial position formula, warmstart weight clamp/partial,
  BDF1 free-fall, static body unchanged, inactive-force removal, spring convergence to rest length.
  Decisions:
  - Inertial position `position + velocity*dt + gravity*dt^2` — no 0.5, exactly as C++ (the task
    description says 0.5*g*dt^2; C++ is the declared source of truth, discrepancy documented).
  - Gravity along Y (Bevy Y-up); C++ uses Z-up. Warmstart: accelWeight = clamp(accel.y*sign(g)/|g|, 0, 1),
    0 if non-finite; initial_lin/ang saved before the warmstarted update.
  - Quat ops from maths.h: `quat + float3` = normalize(a + quat{b} * a * 0.5); `quat - quat` =
    (a * inverse(b)).vec() * 2.0 (not glam component-wise Sub). BDF1 angular velocity uses the latter.
  - Force removal via drain loop (Vec::retain only hands out shared refs; initialize needs &mut).
  - Broadphase collision skipped with TODO (no Manifold force yet).
  Failures: spring convergence test initially asserted d=2.0 after 60 steps, but the undamped
  mass-spring settles slowly (implicit-solve numerical damping): measured d=2.0486 @60, 2.0003 @300,
  2.000001 @600 → test now uses 600 steps, tol 1e-2. Also: my inertial-position y-check omitted p0.y.
  cargo build + cargo test green (61 solver + 3 bevy); app ran 20s without crash (exit 124).
  Next: joint forces (ball-socket), t15.

- t15 done: t15_chain_3block_converges_to_rest_positions + t15_chain_3block_stability_no_nan in
  solver.rs tests (build_3block_chain: block0 fixed/mass0 (0,0,0); blocks 1&2 free mass1 (0,-2,0)/(0,-4,0);
  springs 0-1 & 1-2 rest 2, stiffness 100; gravity -10). Gravity stretches springs to support the weight,
  so equilibrium is NOT rest length: d1=r1+2mg/k1=2.2, d2=r2+mg/k2=2.1; rest positions block1=(0,-2.2,0),
  block2=(0,-4.3,0). Converges ~step 1500 (d1=2.20006, d2=2.10003, v~5.7e-5), at rest ~step 2000 (v=0); stability: 2000 steps, finite pos/vel + bounded; deterministic f32. Next: joint forces (ball-socket).

## Gotchas
- Rust: `//!` inner doc comments must precede any item incl. `pub mod` (E0753).
- Bevy 0.20: `World::query::<D>(&mut self)` returns an owned QueryState; use `app.world_mut()`,
  the mutable borrow ends before `.iter(world)` / `.single_mut(world)` (E0596 if misused).
- Pre-existing `cargo::unused_dependencies` warnings (rayon / avbd-solver) are expected; they don't fail the build.
- Taskloop check script `/home/combine/agent/taskloop/check.py` is missing in this env (external, not fixable here); t09 criteria were verified manually: cargo build + cargo test green, t09_ tests present, app ran 20s without crash.
