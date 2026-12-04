# PRD: AVBD (Augmented Vertex Block Descent) Rust/Bevy Solver — Remaining Phases

## Overview

Reimplement **AVBD (Augmented Vertex Block Descent)** — a primal position-based rigid-body solver (SIGGRAPH 2025) — in Rust, integrated with Bevy 0.20. Phases 0–3 are already complete (two-crate workspace, math core with the coupled 6×6 LDLᵀ solve, `RigidBody`, `Force` trait, `Spring`, `Solver::step()`, and a passing 3-block spring-chain headless test).

This PRD covers the remaining work (task list t16–t40): rendering the spring chain in Bevy, ball-socket joints and the 50-link pendulum, OBB-OBB SAT + manifold/friction contacts, naive then upgraded broad phase, headless validation tests, interactive scenes (box pile + drag, flag, card tower, wall-break), bevy_ui controls, debug draw, fixed timestep, vertex coloring + rayon-parallel step, criterion profiling, and validation/benchmarking against the C++ reference.

The solver crate (`avbd-solver`) remains the **single source of truth** for body state and is testable headlessly with no Bevy dependency. Bevy (`avbd-bevy`) only renders the result. `bevy_rapier` or any other physics plugin is **not** to be used.

## Goals

- Get the spring chain rendering and simulating in Bevy (end-to-end solver → transform writeback).
- Implement ball-socket joints (augmented Lagrangian, infinite stiffness, fracture, world-anchored) and a stable 50-link pendulum with a 50,000:1 mass ratio.
- Implement OBB-OBB SAT narrow phase + manifold contacts (friction cone, stick detection, contact merging, COLLISION_MARGIN) with a naive then upgraded broad phase.
- Achieve stable stacking (10-block card tower at 5 iterations), correct friction slide, and robust ball-on-chain-mail collision via headless tests.
- Add interactive scenes (box pile + drag, flag cloth, card tower, wall-break) plus bevy_ui controls (scene selector, iteration slider, gravity toggle, substep count).
- Make the simulation frame-rate independent (fixed timestep + accumulation).
- Parallelize the primal step with vertex coloring + rayon; upgrade the broad phase; profile with criterion targeting ≥5,000 boxes at 60 fps with ≤4 iterations.
- Validate against the C++ reference and document parameters + performance in the README.

## Quality Gates

These commands must pass for every user story:
- `cargo build` — the workspace (`avbd-solver` + `avbd-bevy`) compiles cleanly.
- `cargo test` — all unit tests pass; **do not delete or weaken existing tests**.

For scene/UI stories (any story that builds or renders a Bevy scene), additionally:
- Run the Bevy app under a timeout (e.g. `timeout 30 cargo run` from the workspace root, targeting `avbd-bevy`) and confirm it runs for the full duration without panicking (exit code 124 = killed by timeout, not a crash). This assumes a display/GPU environment (the project has been verified to run on RTX 3080 / Vulkan).

## User Stories

### US-001: Render spring chain in Bevy
As a developer, I want the Bevy app to render the 3-block spring chain as boxes connected by lines and to run the solver in a system that writes each body's transform every frame, so that I can verify the solver works end-to-end in the engine.

**Acceptance Criteria:**
- [ ] Add a Bevy system that steps the solver each frame and writes each body's position/orientation to the corresponding entity's `Transform`.
- [ ] Add a `BodyHandle { solver_id: usize }` component mapping Bevy entities to solver bodies.
- [ ] Build the 3-block spring chain (same setup as the t15 test) in Bevy and render each body as a `Mesh3d` box connected by line segments between spring anchors.
- [ ] The chain stretches and settles in the window like the C++ demo — no NaNs, no diverging motion.
- [ ] Scene construction calls the solver API and creates Bevy entities/meshes in lockstep.

### US-002: Implement ball-socket Joint force
As a developer, I want a `Joint` force implementing the ball-socket constraint (linear + angular, infinite stiffness, penalty ramping, dual lambda, geometric stiffness, fracture threshold) ported from `joint.cpp`, so that articulated bodies have stable hard constraints.

**Acceptance Criteria:**
- [ ] Create `avbd-solver/src/forces/joint.rs` with a `Joint` struct implementing the `Force` trait.
- [ ] Implement the ball-socket linear + angular constraints as in `joint.cpp`.
- [ ] Implement infinite-stiffness handling via the augmented-Lagrangian penalty ramp, with `rho` clamped to `[PENALTY_MIN, PENALTY_MAX]`.
- [ ] Maintain the dual `lambda` and update it in `update_dual`.
- [ ] Compute the geometric-stiffness approximation (`geometricStiffnessBallSocket`).
- [ ] Implement the fracture threshold (constraint breaks when torque exceeds the limit).
- [ ] Add unit tests verifying the joint stamps the correct Hessian/force for known configurations.

### US-003: Support world-anchored joints
As a developer, I want a joint whose body A is null to attach to a fixed world position, so that I can anchor a chain to the scene (e.g. the top of a pendulum).

**Acceptance Criteria:**
- [ ] `Joint` supports a "world-anchored" mode where body A is absent/null.
- [ ] A world-anchored joint applies the constraint relative to a fixed world position/orientation.
- [ ] Add unit tests verifying a world-anchored joint holds the attached body at the anchor point.
- [ ] The solver handles a null body A without panicking and produces the correct transform.

### US-004: Headless pendulum test (50 bodies, 50,000:1 mass ratio)
As a developer, I want a headless test of a 50-body pendulum chain with ball-socket joints and a heavy ball at the end (50,000:1 mass ratio), so that I can verify the hard-constraint joints prevent excessive stretching and the ball swings.

**Acceptance Criteria:**
- [ ] Build a 50-body pendulum: 50 rigid bodies connected by ball-socket joints, with the final body at 50,000× the mass of the others.
- [ ] Run N solver steps headlessly.
- [ ] Assert total chain length is preserved — each segment stays within tolerance (no excessive stretching).
- [ ] Assert the heavy end ball actually swings (its position/angle varies over time).
- [ ] Assert all positions and velocities remain finite (no NaN/Inf).

### US-005: Pendulum scene in Bevy
As a developer, I want a pendulum scene in the Bevy app that behaves like the C++ demo, so that I can visually verify the hard-constraint joints and the extreme mass-ratio case.

**Acceptance Criteria:**
- [ ] Build the 50-link pendulum as a Bevy scene (boxes + joint/line visualization).
- [ ] The pendulum swings in the window without excessive chain stretching.
- [ ] The end ball is visibly heavier/larger.
- [ ] The scene runs stably for at least 30 seconds without crashing.

### US-006: Port OBB-OBB SAT narrow phase
As a developer, I want the OBB-OBB SAT narrow phase ported from `collide.cpp` (up to 8 contacts, face/edge axes, contact feature keys for persistence), so that I can detect contacts between oriented box bodies.

**Acceptance Criteria:**
- [ ] Create `avbd-solver/src/collision.rs` implementing OBB-OBB SAT.
- [ ] Produce up to 8 contact points for intersecting OBBs.
- [ ] Handle face-face, face-edge, edge-edge, and corner-face configurations (face/edge axes).
- [ ] Assign a stable "feature key" to each contact so it can be matched across frames (for persistence/merging).
- [ ] Add unit tests with known OBB configurations and expected contact points/normals.
- [ ] Return an empty contact list (no false positives) for non-intersecting OBBs.

### US-007: Implement Manifold (contact) force
As a developer, I want a `Manifold` force implementing per-contact penalty + lambda, normal-force clamp (≥ 0), friction cone (|t| ≤ μ·n), stick detection, static/dynamic friction switch, contact merging, and COLLISION_MARGIN, so that contacts produce stable, frictional collisions.

**Acceptance Criteria:**
- [ ] Create `avbd-solver/src/forces/manifold.rs` with a `Manifold` struct implementing the `Force` trait.
- [ ] Implement per-contact penalty + dual lambda.
- [ ] Clamp the normal force to be non-negative.
- [ ] Enforce the friction cone (|t| ≤ μ·n) and stick detection (STICK_THRESH).
- [ ] Implement the static/dynamic friction switch.
- [ ] Merge contacts across frames using the feature key.
- [ ] Apply COLLISION_MARGIN in contact generation.
- [ ] Add unit tests verifying contact response on simple configurations.

### US-008: Implement naive O(n²) broad phase
As a developer, I want a naive O(n²) broad phase using radius overlap (as in the C++ demo), so that I can find candidate contact pairs before narrow-phase testing.

**Acceptance Criteria:**
- [ ] Implement a broad-phase function that returns candidate pairs whose radii overlap.
- [ ] Use radius overlap as the spatial test (matching the C++ demo).
- [ ] Add unit tests verifying the candidate-pair set is correct for known overlapping and non-overlapping configurations.
- [ ] The broad phase is called from `Solver::step()` before narrow-phase collision detection.

### US-009: Headless card-tower stack stability test
As a developer, I want a headless test of a 10-block stack that stays stable with 5 iterations, so that I can verify stacking works with few iterations (paper Fig. 6).

**Acceptance Criteria:**
- [ ] Build a 10-block stack (boxes stacked vertically).
- [ ] Run the solver with 5 iterations for a fixed number of steps.
- [ ] Assert the stack remains stable (blocks stay near their initial positions, no collapse, bounded penetration).
- [ ] Assert all positions/velocities remain finite.

### US-010: Headless friction-slide test
As a developer, I want a headless test of a block with initial velocity sliding on a ground with various friction coefficients that stops at the expected distance, so that I can verify friction (paper Fig. 11).

**Acceptance Criteria:**
- [ ] Build a block with an initial velocity on a ground plane.
- [ ] Run the solver with several friction coefficients (μ).
- [ ] Assert the block comes to rest at a distance consistent with the friction model (within tolerance).
- [ ] Assert the block's velocity approaches zero (it comes to rest).
- [ ] Assert the stopping distance decreases as μ increases.

### US-011: Headless ball-on-chain-mail test
As a developer, I want a headless test of a ball dropped on a chain-mail of boxes that stays intact, so that I can verify contact robustness (paper Fig. 12).

**Acceptance Criteria:**
- [ ] Build a chain-mail lattice of boxes and a ball above it.
- [ ] Run the solver with gravity so the ball falls onto the chain mail.
- [ ] Assert the chain mail stays intact (boxes remain in their lattice positions, no collapse).
- [ ] Assert the ball comes to rest on top of the chain mail.
- [ ] Assert all positions/velocities remain finite.

### US-012: Box pile scene + drag interaction
As a developer, I want a box pile scene in Bevy with a dropped ball and drag interaction via the `Solver::pick` OBB raycast, so that I can visually verify collisions and enable user interaction.

**Acceptance Criteria:**
- [ ] Build a box pile scene in Bevy with a dropped ball.
- [ ] Implement `Solver::pick` (OBB raycast) to pick the body under a mouse ray.
- [ ] Add mouse-drag interaction: dragging on a body applies a force/sets velocity so the user can move it.
- [ ] The box pile renders and the dropped ball collides with it in the Bevy window.
- [ ] Drag interaction works (moving the mouse drags the picked body).

### US-013: Add remaining scenes (flag, card tower, wall-break)
As a developer, I want additional scenes (flag cloth, card tower, wall-break with breakable joints) in Bevy, so that I can demonstrate the full range of solver capabilities.

**Acceptance Criteria:**
- [ ] Add a flag scene: a mass-spring cloth attached to a 20-segment pole via hard constraints (paper Fig. 5).
- [ ] Add a card tower scene (10-block stack as an interactive scene).
- [ ] Add a wall-break scene with breakable joints (joints that fracture under load, paper Fig. 13).
- [ ] Each scene is selectable and renders in the Bevy window.
- [ ] The flag cloth flutters and stays attached to the pole.

### US-014: Add bevy_ui controls
As a user, I want a UI (bevy_ui) with a scene selector, iteration-count slider, gravity toggle, and substep count, so that I can change simulation parameters and scenes at runtime.

**Acceptance Criteria:**
- [ ] Add a scene selector that switches between the available scenes.
- [ ] Add an iteration-count slider that updates the solver's iteration count at runtime.
- [ ] Add a gravity toggle that turns gravity on/off at runtime.
- [ ] Add a substep-count control that changes the number of substeps per frame.
- [ ] UI changes take effect in the simulation without restarting the app.

### US-015: Add debug draw
As a developer, I want debug drawing of contact points, constraint normals, and velocity arrows, so that I can debug the solver's contacts and forces.

**Acceptance Criteria:**
- [ ] Draw contact points as small markers in the Bevy scene.
- [ ] Draw constraint normals as lines at contact points.
- [ ] Draw velocity arrows on bodies.
- [ ] Add a toggle to enable/disable debug draw.
- [ ] Debug draw updates each frame with the current solver state.

### US-016: Fixed timestep + accumulation
As a developer, I want a fixed timestep with an accumulation buffer so that the simulation is frame-rate independent, so that results are consistent regardless of display refresh rate.

**Acceptance Criteria:**
- [ ] Implement a fixed timestep (e.g. dt = 1/60) with an accumulator that collects frame time.
- [ ] Step the solver a fixed number of substeps per frame based on accumulated time.
- [ ] The simulation remains stable and deterministic regardless of frame rate.
- [ ] Verify the number of solver steps per second matches the fixed timestep rate.

### US-017: Vertex coloring + rayon-parallel primal step
As a developer, I want vertex coloring (greedy, parallel Jacobi) and a rayon-parallel primal step, so that the solver scales to large scenes (the main CPU speedup over the sequential C++ demo).

**Acceptance Criteria:**
- [ ] Implement greedy vertex coloring of bodies so concurrent bodies are not adjacent.
- [ ] Implement a parallel primal step using rayon that processes bodies grouped by color.
- [ ] The parallel step produces results equivalent to the sequential step (same or within tolerance).
- [ ] Add a test comparing parallel vs. sequential step results.

### US-018: Upgrade broad phase (spatial hash or BVH)
As a developer, I want to upgrade the broad phase to a spatial hash grid (or BVH, LBVH-style), so that large scenes (5,000+ boxes) don't suffer O(n²) pair testing.

**Acceptance Criteria:**
- [ ] Implement a spatial hash grid broad phase (or an LBVH-style BVH).
- [ ] The broad phase returns the same candidate pairs as the naive O(n²) for small scenes (regression check).
- [ ] The broad phase is faster than naive O(n²) on a large scene (e.g. 5,000 boxes).
- [ ] Add unit tests for the spatial hash (correct pair generation, no missed pairs).

### US-019: Profile with criterion
As a developer, I want to profile with criterion and hit the target of ≥5,000 boxes at 60 fps with ≤4 iterations, so that I can verify performance.

**Acceptance Criteria:**
- [ ] Add a `criterion` benchmark to `avbd-solver` (dev-dependency).
- [ ] Benchmark the solver step on a scene of 5,000 boxes with 4 iterations.
- [ ] Verify the step runs within the 60 fps budget (step time ≤ ~16.67 ms).
- [ ] Record the numbers for the README performance table.

### US-020: (Optional) GPU port with wgpu
As a developer, I want to (optionally) port the solver to the GPU using wgpu as a separate milestone, so that I can match the paper's production implementation.

**Acceptance Criteria:**
- [ ] Define the GPU port scope as a separate milestone with its own planning (not blocking the core work).
- [ ] Create a wgpu-based module separate from the CPU solver.
- [ ] Implement the primal step on the GPU and verify it matches the CPU results.

### US-021: Compare results against the C++ demo
As a developer, I want to compare my Rust results against the C++ demo (same parameters) on the paper's test scenes, so that I can verify the fidelity of the port.

**Acceptance Criteria:**
- [ ] Build the same test scenes in both Rust and C++ with identical parameters.
- [ ] Run both and record key metrics (final positions, contact counts, energy).
- [ ] Compare results and document discrepancies (within expected f32 tolerance).
- [ ] Document which scenes match and which differ, with explanations.

### US-022: Convergence sweep (1/5/20/100 iterations)
As a developer, I want a convergence sweep at 1/5/20/100 iterations to verify AVBD converges faster than VBD on high-stiffness-ratio cases, so that I can validate the core advantage of AVBD.

**Acceptance Criteria:**
- [ ] Implement a sweep that runs the solver at 1, 5, 20, and 100 iterations.
- [ ] Test on high-stiffness-ratio cases (e.g. flag/pole, mixed springs, paper Fig. 4).
- [ ] Record convergence metrics (constraint error, energy) vs. iteration count.
- [ ] Document that AVBD converges faster than VBD on high-stiffness-ratio cases.

### US-023: Mass-ratio sweep + friction comparison
As a developer, I want a mass-ratio sweep and a friction comparison vs. sequential impulse, so that I can validate the solver's robustness on extreme mass ratios and friction (paper Figs. 7/9, 11).

**Acceptance Criteria:**
- [ ] Implement a mass-ratio sweep (e.g. 1:1 up to 50,000:1).
- [ ] Record stability metrics across the sweep (no excessive stretching, finite values).
- [ ] Implement a friction comparison vs. sequential impulse on the friction-slide scenario.
- [ ] Document the results and any discrepancies.

### US-024: Document parameter table in README
As a developer, I want to document the parameter table (paper Table 2) in the README with tuning guidance, so that users can tune the solver.

**Acceptance Criteria:**
- [ ] Add a README section with the parameter table (dt, gravity, iterations, betaLin, betaAng, alpha, gamma, PENALTY_MIN/MAX, COLLISION_MARGIN, STICK_THRESH).
- [ ] Add tuning guidance for each parameter (what it controls, recommended range, symptoms of mis-tuning).
- [ ] Verify the documented defaults match the values in the code (`solver.cpp::defaultParams`).

### US-025: README with screenshots + performance table
As a developer, I want the README to include screenshots of each test scene and a performance table, so that the project is well documented and demonstrable.

**Acceptance Criteria:**
- [ ] Ensure the README exists in the repo.
- [ ] Include screenshots of each test scene (box pile, pendulum, flag, card tower, wall-break).
- [ ] Include a performance table (iterations vs. stability, body count vs. FPS).
- [ ] Include usage instructions (build, run, how to use the UI).
- [ ] Include the parameter table (from US-024) and links to the paper/references.

## Functional Requirements

- FR-1: The solver crate is the single source of truth for body state (position, orientation, velocity, angular velocity); Bevy only reads state and renders.
- FR-2: `Solver::step()` computes the inertial position, warmstarts the initial guess, runs N sequential Gauss–Seidel primal iterations, and updates velocity with BDF1.
- FR-3: The simulation uses a fixed timestep (dt = 1/60 by default) with an accumulation buffer for frame-rate independence.
- FR-4: Joints implement the augmented Lagrangian formulation (finite penalty ρ, dual λ, penalty ramp clamped to [PENALTY_MIN, PENALTY_MAX]).
- FR-5: Contacts use OBB-OBB SAT narrow phase producing up to 8 contacts, with friction cone (|t| ≤ μ·n), stick detection (STICK_THRESH), static/dynamic friction switch, contact merging, and COLLISION_MARGIN.
- FR-6: Joints support world-anchored mode (body A = null attaches to a fixed world position).
- FR-7: Joints support fracture (breakable constraints that break when torque exceeds a threshold).
- FR-8: The Bevy app writes body transforms each frame and maintains a body ↔ entity mapping (`BodyHandle { solver_id }`).
- FR-9: The UI allows runtime changes to scene, iteration count, gravity, and substep count.
- FR-10: The solver is testable headlessly without a window.
- FR-11: The solver must not use `bevy_rapier` or any other Bevy physics plugin.

## Non-Goals (Out of Scope)

- GPU port with wgpu — treated as a separate, later milestone (tracked as optional story US-020, not part of the core delivery).
- Cloth beyond the flag demo; fluids; soft-body systems other than mass-spring.
- Any Bevy physics plugin integration (`bevy_rapier` or similar).
- Network/multiplayer.
- Custom per-component UI theming or advanced styling beyond basic controls.

## Technical Considerations

- **Two-crate workspace**: `avbd-solver` (pure Rust lib, no Bevy dependency) + `avbd-bevy` (binary, path dependency on solver).
- **Pinned versions** (do not change): bevy 0.20.1, glam 0.34.3, rayon 1.12.0.
- **Source of truth**: the C++ reference implementation (`savant117/avbd-demo3d`) for algorithm details, parameter defaults, and test setups.
- **Floating point**: use f32 like the reference (the paper runs on GPU in f32); watch for NaNs in tests.
- **Force/body references**: forces store body *indices* (`usize`), not `&RigidBody`, to avoid self-referential borrows; the solver passes the body list to forces.
- **Quaternion ops**: follow `maths.h` conventions (custom quat arithmetic, e.g. `quat - quat` = `(a * inverse(b)).vec() * 2.0`), not glam's component-wise operations.
- **File discipline**: one module per feature, one file per module, keep files under ~300 lines; solver logic in plain structs/functions.
- **Key known discrepancies (documented in NOTES.md)**: C++ uses `y = x + v·dt + g·dt²` (no 0.5 factor) and Z-up gravity; Rust uses Y-up — keep C++ as source of truth and document the discrepancy.

## Success Metrics

- `cargo build` and `cargo test` pass.
- Bevy app renders and simulates in real time: box pile stable at 3–5 iterations, 50-link pendulum without excessive stretching, flag cloth, card tower.
- Solver unit tests pass: LDL solve vs. naive solve, spring-chain stability, pendulum (50,000:1 mass ratio), 10-block stack, friction slide, ball-on-chain-mail.
- Performance: ≥5,000 boxes at 60 fps with ≤4 iterations (measured via criterion).
- README includes screenshots of each scene and a performance table.

## Open Questions

- Should the GPU port (wgpu) be scheduled as a concrete future milestone, and in which phase?
- Which broad-phase upgrade to pursue first: spatial hash grid (cheap) or BVH (LBVH-style)?
- What exact tolerances should the headless tests use (stretch tolerance, stopping distance, stack-penetration bounds)?
- Is there a GPU/display environment available in CI, so headless app smoke-runs can be a mandatory CI gate?