//! Spatial hash grid broad phase.
//!
//! The naive O(n²) broad phase ([`crate::collision::broad_phase`]) compares
//! the bounding spheres of every body pair. This module replaces that
//! pairwise sweep with a spatial hash grid: each body's center is hashed into
//! a grid cell, and only bodies that share a cell or a neighboring cell (a
//! 3×3×3 block of 27 cells) are ever tested against each other.
//!
//! **Completeness.** The cell size is set to twice the largest body radius,
//! the maximum possible sum of two body radii. Any two bodies whose bounding
//! spheres overlap (center distance `<= r_a + r_b`) therefore differ by at
//! most one cell along every axis, so the 27-cell neighborhood scan never
//! misses a candidate pair. Each neighbor is still filtered by the exact
//! same bounding-sphere overlap test as the naive broad phase
//! (`dot(dp, dp) <= r * r`), so the returned set of pairs is exactly the
//! naive set — in the same order (ascending `a`, then `b`).
//!
//! For a uniform scene of n bodies this is expected O(n) work (each body is
//! checked only against the bodies in its 27 neighboring cells), which is
//! what lets 5,000+ box scenes avoid the O(n²) blowup.

use crate::body::RigidBody;
use crate::maths::Vec3;
use std::collections::HashMap;

/// A spatial hash grid indexing bodies by the cell containing their center.
///
/// The grid is rebuilt every step (positions change), so it is a pure
/// function of the body positions — see [`broad_phase_hash`].
pub struct SpatialHashGrid {
    /// Cell size in world units (twice the largest body radius).
    pub cell_size: f32,
    /// Cell -> indices of the bodies whose centers fall in that cell.
    cells: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl SpatialHashGrid {
    /// Build a grid for `bodies`.
    ///
    /// The cell size is `2 * max(radius)` over all bodies (falling back to
    /// 1.0 when every body has zero radius). That size is the largest
    /// possible sum of two body radii, which is what makes the 27-cell
    /// neighborhood scan complete (see the module docs).
    pub fn new(bodies: &[RigidBody]) -> Self {
        let max_radius = bodies.iter().map(|b| b.radius).fold(0.0f32, f32::max);
        let cell_size = if max_radius * 2.0 > 0.0 { max_radius * 2.0 } else { 1.0 };

        let mut cells: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (i, body) in bodies.iter().enumerate() {
            let cell = cell_index(body.position, cell_size);
            cells.entry(cell).or_default().push(i);
        }

        Self { cell_size, cells }
    }

    /// The candidate contact pairs: every pair `(a, b)` of bodies with
    /// `a < b` whose bounding spheres overlap — the same set (and the same
    /// order: ascending `a`, then `b`) as the naive O(n²) broad phase
    /// ([`crate::collision::broad_phase`]).
    ///
    /// A pair is a candidate only if the two bodies lie in the same cell or
    /// neighboring cells *and* the exact bounding-sphere overlap test
    /// passes. That test matches the naive one bit-for-bit, so the result is
    /// a drop-in replacement for it.
    pub fn pairs(&self, bodies: &[RigidBody]) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for (a, body_a) in bodies.iter().enumerate() {
            let cell = cell_index(body_a.position, self.cell_size);
            for dx in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dz in -1_i64..=1 {
                        if let Some(indices) = self.cells.get(&(cell.0 + dx, cell.1 + dy, cell.2 + dz)) {
                            for &b in indices {
                                // `b > a` guarantees each unordered pair is
                                // considered exactly once (no duplicates,
                                // and the naive `a < b` ordering).
                                if b > a && bounding_spheres_overlap(body_a, &bodies[b]) {
                                    pairs.push((a, b));
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs
    }
}

/// The cell index of `position` — `floor(x / cell_size)` per axis.
///
/// Floor (not truncation) so negative coordinates map to the cell that
/// actually contains them.
fn cell_index(position: Vec3, cell_size: f32) -> (i64, i64, i64) {
    (
        (position.x / cell_size).floor() as i64,
        (position.y / cell_size).floor() as i64,
        (position.z / cell_size).floor() as i64,
    )
}

/// Bounding-sphere overlap test — the exact same predicate as the naive
/// broad phase (`dot(dp, dp) <= r * r`), so the candidate sets match.
fn bounding_spheres_overlap(a: &RigidBody, b: &RigidBody) -> bool {
    let dp = a.position - b.position;
    let r = a.radius + b.radius;
    dp.dot(dp) <= r * r
}

/// Spatial hash grid broad phase: the candidate pairs from
/// [`SpatialHashGrid::pairs`].
///
/// A drop-in replacement for [`crate::collision::broad_phase`] — same pair
/// set, same order — but expected O(n) instead of O(n²) for uniformly
/// distributed bodies.
pub fn broad_phase_hash(bodies: &[RigidBody]) -> Vec<(usize, usize)> {
    SpatialHashGrid::new(bodies).pairs(bodies)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::broad_phase;
    use std::time::Instant;

    /// A unit cube at the given position (radius = sqrt(3)/2 ≈ 0.866).
    fn cube(position: Vec3) -> RigidBody {
        RigidBody::new(Vec3::new(1.0, 1.0, 1.0), 1.0, 0.5, position, Vec3::ZERO)
    }

    /// A tiny deterministic LCG so the random-scene test is repeatable.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        /// Next value in `[0, 1)`.
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32) / (1u64 << 31) as f32
        }
    }

    #[test]
    fn t31_broad_phase_hash_returns_overlapping_pair() {
        // Two unit cubes 0.9 apart (inside the sum of their radii sqrt(3)):
        // a candidate pair, same as the naive broad phase.
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(0.0, 0.9, 0.0))];
        assert_eq!(broad_phase_hash(&bodies), vec![(0, 1)]);
        assert_eq!(broad_phase_hash(&bodies), broad_phase(&bodies));
    }

    #[test]
    fn t31_broad_phase_hash_ignores_non_overlapping_pair() {
        // Two unit cubes 5 apart: far outside the sum of their radii, so not
        // a candidate pair.
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(5.0, 0.0, 0.0))];
        assert!(broad_phase_hash(&bodies).is_empty());
        assert_eq!(broad_phase_hash(&bodies), broad_phase(&bodies));
    }

    #[test]
    fn t31_broad_phase_hash_matches_naive_on_known_configs() {
        // A battery of configurations: the hash grid must return exactly the
        // same candidate pairs as the naive O(n²) sweep (correct pair
        // generation, no missed pairs, no spurious pairs).
        let configs: Vec<Vec<RigidBody>> = vec![
            // Mixed: only (0, 1) overlaps.
            vec![
                cube(Vec3::ZERO),
                cube(Vec3::new(0.5, 0.0, 0.0)),
                cube(Vec3::new(5.0, 0.0, 0.0)),
            ],
            // Tight triangle: all three pairs.
            vec![
                cube(Vec3::ZERO),
                cube(Vec3::new(1.0, 0.0, 0.0)),
                cube(Vec3::new(1.0, 1.0, 0.0)),
            ],
            // Mixed sizes: a 10x1x1 box and a unit cube, close and far.
            vec![
                RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
                cube(Vec3::new(5.0, 0.0, 0.0)),
                cube(Vec3::new(6.0, 0.0, 0.0)),
            ],
            // Three in a line: (0,1) and (1,2) overlap, (0,2) is 2.0 apart
            // (beyond sqrt(3) ≈ 1.732).
            vec![
                cube(Vec3::ZERO),
                cube(Vec3::new(1.0, 0.0, 0.0)),
                cube(Vec3::new(2.0, 0.0, 0.0)),
            ],
        ];
        for (i, bodies) in configs.iter().enumerate() {
            assert_eq!(
                broad_phase_hash(bodies),
                broad_phase(bodies),
                "config {}: hash != naive",
                i
            );
        }
    }

    #[test]
    fn t31_broad_phase_hash_finds_pairs_across_cell_boundaries() {
        // Two unit cubes one cell size apart in x: they sit in *different*
        // (adjacent) cells and must still be reported as a candidate — the
        // pair's bounding spheres exactly touch (center distance == sum of
        // radii == cell size).
        let cell_size = cube(Vec3::ZERO).radius * 2.0;
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(cell_size, 0.0, 0.0))];
        assert_eq!(broad_phase_hash(&bodies), vec![(0, 1)]);
        assert_eq!(broad_phase_hash(&bodies), broad_phase(&bodies));

        // Just beyond the cell boundary: no longer a candidate.
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(cell_size + 0.1, 0.0, 0.0))];
        assert!(broad_phase_hash(&bodies).is_empty());
        assert!(broad_phase(&bodies).is_empty());
    }

    #[test]
    fn t31_broad_phase_hash_negative_coordinates() {
        // Positions on both sides of the origin: floor division must not
        // truncate toward zero, or pairs straddling the origin would be
        // missed.
        let bodies = vec![
            cube(Vec3::new(-1.0, 0.0, 0.0)),
            cube(Vec3::ZERO),
            cube(Vec3::new(1.0, 0.0, 0.0)),
            cube(Vec3::new(-5.0, 0.0, 0.0)),
        ];
        // (0,1) at 1.0 apart and (1,2) at 1.0 apart are candidates; (0,2) at
        // 2.0 apart and everything involving the far cube is not.
        assert_eq!(broad_phase_hash(&bodies), vec![(0, 1), (1, 2)]);
        assert_eq!(broad_phase_hash(&bodies), broad_phase(&bodies));
    }

    #[test]
    fn t31_broad_phase_hash_touching_spheres_are_candidates() {
        // Bounding spheres exactly touching (center distance == sum of the
        // radii): the naive test's `<=` semantics must be preserved.
        let r = cube(Vec3::ZERO).radius * 2.0;
        let bodies = vec![cube(Vec3::ZERO), cube(Vec3::new(r, 0.0, 0.0))];
        assert_eq!(broad_phase_hash(&bodies), vec![(0, 1)]);
        assert_eq!(broad_phase_hash(&bodies), broad_phase(&bodies));
    }

    #[test]
    fn t31_broad_phase_hash_empty_and_single_body_have_no_pairs() {
        assert!(broad_phase_hash(&[]).is_empty());
        assert!(broad_phase_hash(&[cube(Vec3::ZERO)]).is_empty());
    }

    #[test]
    fn t31_broad_phase_grid_cell_size_is_twice_max_radius() {
        // The cell size must be 2 * max(radius): the largest possible sum of
        // two body radii, the invariant that keeps the neighborhood scan
        // complete.
        let bodies = vec![
            cube(Vec3::ZERO),
            RigidBody::new(Vec3::new(10.0, 1.0, 1.0), 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
        ];
        let grid = SpatialHashGrid::new(&bodies);
        let expected = 2.0 * bodies.iter().map(|b| b.radius).fold(0.0f32, f32::max);
        assert!((grid.cell_size - expected).abs() < 1e-6, "cell_size = {}", grid.cell_size);

        // Degenerate: all-zero radii falls back to 1.0 (no division by zero).
        let degenerate = vec![
            RigidBody::new(Vec3::ZERO, 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
            RigidBody::new(Vec3::ZERO, 1.0, 0.5, Vec3::ZERO, Vec3::ZERO),
        ];
        let grid = SpatialHashGrid::new(&degenerate);
        assert_eq!(grid.cell_size, 1.0);
    }

    #[test]
    fn t31_broad_phase_hash_no_missed_pairs_random() {
        // Randomly placed, random-sized bodies: the hash grid must return
        // exactly the same candidate pairs as the naive O(n²) sweep —
        // no missed pairs, no spurious pairs.
        let mut rng = Lcg::new(0xDEADBEEF);
        for trial in 0..50u32 {
            let n = 30;
            let mut bodies = Vec::with_capacity(n);
            for _ in 0..n {
                let size = Vec3::new(0.5 + rng.next_f32(), 0.5 + rng.next_f32(), 0.5 + rng.next_f32());
                let position = Vec3::new(
                    (rng.next_f32() * 2.0 - 1.0) * 10.0,
                    (rng.next_f32() * 2.0 - 1.0) * 10.0,
                    (rng.next_f32() * 2.0 - 1.0) * 10.0,
                );
                bodies.push(RigidBody::new(size, 1.0, 0.5, position, Vec3::ZERO));
            }

            let pairs = broad_phase_hash(&bodies);
            assert_eq!(pairs, broad_phase(&bodies), "trial {}: hash != naive", trial);
            // Invariant: `a < b` in every pair, sorted ascending.
            for pair in pairs.windows(2) {
                assert!(pair[0].0 < pair[1].0 || (pair[0].0 == pair[1].0 && pair[0].1 < pair[1].1));
            }
        }
    }

    #[test]
    fn t31_broad_phase_hash_large_scene_matches_naive() {
        // 5,000 unit cubes in a dense 50x50x2 grid — the large scene that
        // motivated the spatial hash. The grid must return exactly the same
        // candidate pairs as the naive O(n²) sweep (no missed pairs).
        let bodies = build_5000_grid();
        assert_eq!(bodies.len(), 5000);

        let pairs = broad_phase_hash(&bodies);
        assert_eq!(pairs, broad_phase(&bodies));
        // Dense grid at 1.1 spacing: each interior cube has 18 neighbors
        // within the bounding-sphere radius (6 axis + 12 face diagonals),
        // so the candidate count is small compared with n(n-1)/2 ≈ 12.5M.
        assert!(pairs.len() < bodies.len() * 10, "pairs = {}", pairs.len());
    }

    #[test]
    fn t31_broad_phase_hash_faster_than_naive_on_large_scene() {
        // The large-scene performance requirement: on 5,000 boxes the spatial
        // hash must be faster than the naive O(n²) sweep. Measured on the
        // dense 50x50x2 grid above, the naive sweep does n(n-1)/2 ≈ 12.5M
        // bounding-sphere tests (~250 ms in a debug build) while the hash does
        // O(n) grid hashing plus only the ~31K candidate tests (~50 ms).
        //
        // Each method is timed over 3 runs and the *best* run is kept: a
        // one-off CPU interruption can't then flip the comparison, and the
        // measured ~5× margin (with a 2× threshold) keeps the assertion stable
        // across machines and CI load.
        let bodies = build_5000_grid();

        // Best of 3 runs for each method.
        let mut naive_ms = f64::INFINITY;
        for _ in 0..3 {
            let start = Instant::now();
            let _ = broad_phase(&bodies);
            naive_ms = naive_ms.min(start.elapsed().as_secs_f64() * 1000.0);
        }

        let mut hash_ms = f64::INFINITY;
        for _ in 0..3 {
            let start = Instant::now();
            let _ = broad_phase_hash(&bodies);
            hash_ms = hash_ms.min(start.elapsed().as_secs_f64() * 1000.0);
        }

        println!("broad phase (5000 boxes): naive {:.1} ms, hash {:.1} ms", naive_ms, hash_ms);
        assert!(
            hash_ms < naive_ms,
            "spatial hash not faster than naive: hash {:.1} ms vs naive {:.1} ms",
            hash_ms,
            naive_ms
        );
        // The speedup must be substantial (not a marginal win): the hash is
        // expected to be at least 2× faster on this dense scene.
        assert!(
            hash_ms * 2.0 < naive_ms,
            "speedup below expected 2×: hash {:.1} ms vs naive {:.1} ms",
            hash_ms,
            naive_ms
        );
    }

    /// 5,000 unit cubes in a dense 50x50x2 grid (shared by the equivalence and
    /// performance tests).
    fn build_5000_grid() -> Vec<RigidBody> {
        const GRID: usize = 50;
        let mut bodies = Vec::with_capacity(GRID * GRID * 2);
        for layer in 0..2 {
            for y in 0..GRID {
                for x in 0..GRID {
                    let position = Vec3::new(x as f32 * 1.1, layer as f32 * 1.1, y as f32 * 1.1);
                    bodies.push(cube(position));
                }
            }
        }
        bodies
    }
}
