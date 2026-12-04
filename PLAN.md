# AVBD (Augmented Vertex Block Descent) — Rust/Bevy Port Plan

## 1. What we are building

A reimplementation of **AVBD — Augmented Vertex Block Descent** in Rust, integrated into the
**Bevy** game engine.

AVBD is a real-time physics solver from the University of Utah Graphics Lab (Chris Giles,
Elie Diaz, Cem Yuksel) published at SIGGRAPH 2025. It extends the **Vertex Block Descent (VBD)**
method with an augmented Lagrangian formulation, giving us:

- **Hard constraints** (infinite stiffness) without numerical instability — contacts, stacking,
  articulated joints with limited DOF.
- **Fixed convergence in high-stiffness-ratio** problems (soft cloth + stiff poles, mixed springs).
- **Unconditional stability**, linear scaling with body count, high parallelism, convergence to the
  implicit (backward Euler) solution.
- Rigid bodies with **stacking + friction**, joints, springs, breakable constraints — all solved in
  one unified solver (no separation between "physics engine" and "soft body").

This is **not** a Rapier-style impulse-based engine. AVBD is a *primal* position-based solver that
works on bodies (6-DOF: position + quaternion rotation) and constraints.

### References (all collected/verified)
| Item | Link |
|---|---|
| Project page | https://graphics.cs.utah.edu/research/projects/avbd/ |
| Paper (AVBD, SIGGRAPH 2025) | https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf (DOI 10.1145/3731195) |
| Paper (VBD, SIGGRAPH 2024, the base method) | DOI 10.1145/3658179 |
| C++ reference impl (3D demo, MIT) | https://github.com/savant117/avbd-demo3d |
| C++ reference impl (2D demo) | https://github.com/savant117/avbd-demo2d |

The C++ demo (~3,400 lines) is explicitly "an easy to understand demonstration" — it is the best
reference for a faithful port.

## 2. How the algorithm works (summary for implementation)

Per timestep (dt = 1/60 s by default), from Algorithm 1 of the paper:

```
1. Collision detection using x
2. Update vertex/body coloring (greedy, for parallelism)
3. y = x + v·dt + 1/2·a_ext·dt²            (inertial position, semi-implicit Euler)
4. x <- warmstarted initial guess          (adaptive init from VBD)
5. for it in 1..N (N = ~4-10 iterations):
     for each body m (parallel per color):
       f = -(M/dt²)·(x - y) + sum_forces Jᵀ·F
       H = M/dt² + sum Jᵀ·K·J + G_tilde
       x += H⁻¹·f                          (6x6 coupled lin/ang system, LDLᵀ solve)
     for each force (parallel):
       update dual λ and penalty ρ         (augmented Lagrangian)
6. v = (x - x⁻)/dt                        (BDF1 velocity update)
```

Key AVBD ingredients (over VBD):

1. **Hard constraints** (infinite stiffness), e.g. joints/contacts:
   - Energy: 1/2·ρ·C(x)² + λ·C(x); force: F = -ρ·C·∂C/∂x + λ·∂C/∂x
   - Dual: λ⁺ = ρ·C(x) + λ; penalty ramp: ρ⁺ = ρ + β·|C| (clamped to [PENALTY_MIN, PENALTY_MAX])
   - Stiffness ρ stays *finite* while λ carries the actual force → no instability.
2. **Inequality constraints** (contact): clamp the dual (normal force ≥ 0); friction cone
   |t| ≤ μ·n; stick detection to preserve static friction.
3. **High stiffness ratios** (finite forces): ramp ρ up *up to the actual stiffness* instead of
   to infinity.
4. **Indefinite Hessian**: replace second-order geometric stiffness G with a diagonal
   approximation G̃ = diag(||columns of G||) → guarantees SPD; solve with LDLᵀ (quasi-Newton).
5. **Explosive error correction**: regularized constraint C(x) ← C(x) - α·C(x⁻) (α ≈ 0.95–0.99),
   a Baumgarte-stabilization-like spread of error correction over frames.
6. **Warm starting**: λ⁰ = α·γ·λ⁻, ρ⁰ = γ·ρ⁻ (γ ≈ 0.99); warmstart of body positions.
7. **Taylor approximation** of C(x) over iterations (computed once per step, cached) to avoid
   re-evaluating contacts every iteration.

Demo parameter defaults (from `solver.cpp::defaultParams`):
- `dt = 1/60`, `gravity = -10` (Y-down in their convention), `iterations = 10`
- `betaLin = 10000`, `betaAng = 100` (penalty ramp; paper suggests ~10, demo uses larger due to units)
- `alpha = 0.99` (stabilization), `gamma = 0.999` (warmstart decay)
- `PENALTY_MIN = 1.0`, `PENALTY_MAX = 1e10`, `COLLISION_MARGIN = 0.01`, `STICK_THRESH = 1e-5`

## 3. C++ reference implementation → Rust module map

| C++ file | Rust module | Notes |
|---|---|---|
| `maths.h` | `avbd-solver::maths` | Use **glam** (Vec3, Quat, Mat3) instead of re-implementing; write the custom 6x6 LDLᵀ solve for the coupled (linear + angular) system |
| `solver.h` / `solver.cpp` | `avbd-solver::solver` | `Solver::step()`, inertial positions, warmstart, iteration loop |
| `force.cpp` | `avbd-solver::force` | `Force` trait: `initialize()`, `update_primal(body, lhs, rhs)`, `update_dual()` |
| `spring.cpp` | `avbd-solver::forces::spring` | finite-stiffness distance constraint |
| `joint.cpp` | `avbd-solver::forces::joint` | ball-socket (linear + angular), infinite stiffness, fracture, geometric stiffness |
| `manifold.cpp` + `collide.cpp` | `avbd-solver::forces::manifold` + `avbd-solver::collision` | OBB-OBB SAT narrow phase, up to 8 contacts, friction cone, stick |
| `main.cpp` / `scenes.h` | Bevy app crate | scene builders, input, rendering |

## 4. Architecture decisions

### 4.1 Two-crate workspace

```
test2/
├── Cargo.toml          # workspace
├── avbd-solver/        # pure Rust solver, NO Bevy dependency (unit-testable)
│   ├── src/lib.rs
│   ├── src/maths.rs    # glam wrappers, 6x6 LDL solve
│   ├── src/solver.rs   # Solver struct, step()
│   ├── src/body.rs     # RigidBody (6-DOF)
│   ├── src/force.rs    # Force trait
│   ├── src/forces/     # spring.rs, joint.rs, manifold.rs
│   ├── src/collision.rs# OBB-OBB SAT, sphere pairs, broad phase
│   └── tests/
└── avbd-bevy/          # Bevy 0.20 app crate (gameplay/rendering/integration)
    ├── src/main.rs
    ├── src/physics.rs  # systems: create solver, step, write transforms back
    ├── src/scenes.rs   # box pile, pendulum, flag, card tower, drag demo
    └── src/input.rs
```

**Why:** the solver must be the single source of truth for body state (positions, velocities,
constraint data). Bevy only renders the result. This avoids duplicating physics state into
ECS components and sync bugs. The solver crate can be unit-tested headlessly without a GPU.

### 4.2 Bevy integration model
- One `Solver` instance stored in a Bevy **Resource** (`SolverResource { solver: Solver, ... }`).
- System `step_physics` (fixed timestep): run `solver.step()`, then a system `update_transforms`
  writes each body's position/orientation into the corresponding Bevy entity's `Transform`.
- Body entities carry a `BodyHandle { solver_id: usize }` component for the mapping.
- Scenes are built by calling the solver API (create bodies/joints/springs) + creating Bevy
  entities/meshes in lockstep.
- Do **not** use bevy_rapier or other Bevy physics plugins — they would conflict with the
  custom solver.

### 4.3 Rendering
- `bevy_view_model` (part of `bevy` core) with `Mesh` boxes/spheres; optional wireframe +
  contact debug draw (draw contact points, constraint normals as lines).

## 5. Step-by-step plan

### Phase 0 — Research (DONE)
- [x] Read AVBD + VBD papers, project page.
- [x] Download & study C++ reference implementation (`avbd-demo3d`).
- [x] Verify ecosystem versions: bevy 0.20.1, glam 0.34.3, rayon 1.12.0, wgpu 30.0.2.
- [x] Confirm MIT license on demo source.

### Phase 1 — Scaffolding (1 day)
1. `cargo new avbd-solver` (lib) + `cargo new avbd-bevy` (binary); workspace in `test2/`.
2. `avbd-bevy/Cargo.toml`: `bevy = "0.20"`, `glam = "0.34"`, `rayon = "1.12"`; dev-deps `criterion`.
3. Get a trivial Bevy app running: window, camera, 1 static box, directional light.
4. **Milestone:** `cargo run` shows a box in a window.

### Phase 2 — Math core (0.5–1 day)
1. `avbd-solver::maths`: glam-based Vec3/Quat/Mat3 helpers (rotate, skew, outer,
   diagonalize — port the needed ops from `maths.h`).
2. Port the coupled 6x6 **LDLᵀ solve** from `maths.h::solve` (linear + angular with cross term) —
   verbatim port of the reference; this is critical for fidelity.
3. Unit tests: LDL solve vs. naive solve of random SPD 6x6 systems; quaternion math vs. glam.
4. **Milestone:** solver crate compiles standalone; `cargo test` green.

### Phase 3 — VBD core: bodies + springs (1–2 days)
1. `RigidBody` struct (position, orientation, velocity, angular velocity, mass, moment of
   inertia, friction, size, radius) — port from `rigid.cpp`.
   - Moment of inertia for box: e.g. `Iy = (y²+z²)/12·m` etc.
2. `Force` trait (`initialize`, `update_primal`, `update_dual`).
3. `Spring` force (finite stiffness, distance constraint) — port from `spring.cpp`.
4. `Solver` struct + `step()`:
   - inertial position `y = x + v·dt + 1/2·g·dt²`,
   - adaptive warmstart of initial position (from VBD paper, ported from `solver.cpp`),
   - N-iteration primal loop (sequential Gauss-Seidel over bodies — same as the C++ demo),
   - BDF1 velocity update.
5. Headless test: 3-block chain with 2 springs + gravity (paper Fig. 2 setup, low stiffness ratio) —
   assert stability and convergence to expected rest positions.
6. Bevy integration: render the chain as boxes connected by lines; run the solver in a system;
   update transforms each frame.
7. **Milestone:** Bevy app shows a swinging spring chain that behaves like the C++ demo.

### Phase 4 — Augmented Lagrangian: hard-constraint joints (1–2 days)
1. `Joint` force (ball-socket): linear + angular constraints, infinite stiffness, penalty
   ramping, dual lambda, geometric-stiffness approximation (`geometricStiffnessBallSocket`),
   fracture (torque threshold) — port from `joint.cpp`.
2. Support world-anchored joints (bodyA = null → attach to world position).
3. Headless test: **pendulum chain** (50 rigid bodies, ball-socket joints, heavy ball at the end,
   50,000:1 mass ratio) — paper Fig. 7. Assert: chain length preserved (no excessive stretching)
   with low iteration count; heavy ball swings.
4. **Milestone:** pendulum in Bevy behaves like the demo (the "wow" scene).

### Phase 5 — Contacts, friction, stacking (2–3 days)
1. OBB-OBB SAT narrow phase (port `collide.cpp`): up to 8 contacts, face/edge axes, contact
   feature keys for contact persistence.
2. `Manifold` force: per-contact penalty + lambda, normal-force clamp (>= 0), friction cone
   (|t| <= mu*n), stick detection (STICK_THRESH), static/dynamic friction switch, contact
   merging across frames (feature key), `COLLISION_MARGIN`.
3. Broad phase: naive O(n²) with radius overlap (as in the demo) first.
4. Headless tests:
   - 10-block stack — must stay stable with 5 iterations (paper Fig. 6 card tower).
   - Friction slide: block with initial velocity on ground, different mu — stops at expected distance
     (paper Fig. 11).
   - Ball dropped on a chain-mail of boxes — stays intact (paper Fig. 12).
5. Bevy: box pile scene with a dropped ball; drag interaction (mouse ray-pick via the
   `Solver::pick` OBB raycast).
6. **Milestone:** stable stacking + friction + collisions in Bevy.

### Phase 6 — Scene polish & controls (1 day)
1. Scenes: box pile, pendulum, flag (mass-spring cloth + hard-constraint attachment to a
   20-segment pole — paper Fig. 5), card tower, wall-break with breakable joints (Fig. 13).
2. UI (bevy_ui): scene selector, iteration count slider, gravity toggle, substep count.
3. Debug draw: contact points, constraint normals, velocity arrows.
4. Fixed timestep + accumulation; handle frame-rate independence.
5. **Milestone:** interactive demo matching the project page's "Online Demo" behavior.

### Phase 7 — Performance (1–2 weeks, optional but recommended)
1. **Vertex coloring** (paper's greedy coloring, parallel Jacobi) + **rayon** parallel primal
   step — the C++ demo is sequential; this is the main CPU speedup.
2. Broad phase upgrade: spatial hash grid (cheap) or BVH (LBVH-style, as in the paper).
3. Profile with `criterion`; target: >= 5,000 boxes @ 60 fps on a desktop CPU, <= 4 iterations.
4. Optional: **GPU port** with wgpu (the paper's production implementation is GPU; this is a
   much larger effort — treat as a separate milestone).
5. **Milestone:** box-pile scene (10k+ boxes) at 60 fps.

### Phase 8 — Validation & benchmarking (ongoing)
1. Compare results against the C++ demo (same parameters) on the paper's test scenes.
2. Convergence sweep: iterations 1/5/20/100 — verify AVBD converges faster than VBD on
   high-stiffness-ratio cases (Fig. 4).
3. Mass-ratio sweep (Fig. 7/9), friction comparison vs. sequential impulse (Fig. 11).
4. Document parameter table (paper Table 2) in README with tuning guidance.
5. **Milestone:** README with screenshots/video of each test scene + performance table.

## 6. Key risks & mitigations

| Risk | Mitigation |
|---|---|
| Quaternion / coupled 6x6 Hessian handling is the hardest part to get right | Port `maths.h` + `solver.cpp` verbatim first; test against C++ demo output before extending |
| f32 numerical issues (penalty up to 1e10) | Use f32 like the reference (paper runs on GPU in f32); watch for NaNs in tests |
| Bevy 0.20 API churn | Pin exact versions in Cargo.toml; keep Bevy out of the solver crate |
| Sequential Gauss-Seidel too slow in Rust for large scenes | Add rayon + coloring in Phase 7 before needing it; start with demo-scale scenes |
| Contact jitter / penetration at low iterations | Use demo defaults (alpha=0.99, gamma=0.999, margin=0.01); tune from the paper's parameter table |
| Scope creep (GPU, cloth, fluids) | Cloth/springs come free (same solver); GPU is a Phase 7+ separate milestone |

## 7. Success criteria

- Bevy app renders and simulates, in real time:
  - a box pile (10k+ boxes) smashed by a sphere — stable with 3–5 iterations,
  - a 50-link pendulum with 50,000:1 mass ratio — no excessive stretching,
  - a flag (soft cloth) attached to a stiff articulated pole — attachment exact, pole bend correct,
  - friction: cards stack, blocks slide and stop correctly.
- Solver crate has passing unit tests (convergence, energy stability, fracture).
- Performance table in README comparing iterations vs. stability.

## 8. Next immediate step

**Start Phase 1:** `cargo new` the two-crate workspace and get the trivial Bevy scene running,
then begin Phase 2 by porting `maths.h`'s 6x6 LDL solve and the `RigidBody` struct.
