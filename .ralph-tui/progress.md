# Ralph Progress Log

This file tracks progress across iterations. Agents update this file
after each iteration and it's included in prompts for context.

## Codebase Patterns (Study These First)

*Add reusable patterns discovered during development here.*

- **OBB-OBB SAT collision (`avbd-solver/src/collision.rs`)** — faithful port of the C++ reference (`savant117/avbd-demo3d/source/collide.cpp`), verified against a standalone C++ harness. Key invariants: (1) best axis = max separation `distance - (r_a + r_b)` (the minimum-penetration axis); (2) face-vs-edge selection is `0.95 * edgeSep > faceSep + 0.01` — deep penetration (e.g. 0.5) yields a single *edge* contact, shallow (0.1) yields 4 *face* contacts; (3) feature keys: face = `(AXIS_FACE_A|B << 24)|(refAxis << 16)|(incAxis << 8)|i`, edge = `(AXIS_EDGE << 24)|(axisA << 8)|axisB` (AXIS_FACE_A=0, AXIS_FACE_B=1, AXIS_EDGE=2); (4) `r_a`/`r_b` are in each body's **local** frame, basis row 0 = normal B→A. When porting, assert expected values against the C++ harness — the SAT classification can differ from visual geometry (a corner-into-face config can produce an edge key).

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

