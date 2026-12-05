//! Greedy vertex coloring of the solver's body graph.
//!
//! The body graph has one vertex per rigid body and an undirected edge between
//! two bodies whenever a force connects them. Two adjacent bodies are coupled
//! by a constraint, so they must **not** be updated concurrently in the primal
//! step: each body's update reads the current (partially updated) state of the
//! bodies processed earlier in the iteration. Coloring the graph so that
//! adjacent bodies always carry different colors is exactly what lets a future
//! parallel primal step process all bodies of one color at once.
//!
//! The coloring is computed greedily in body-index order: each body is given
//! the smallest non-negative color not already used by any of its
//! already-colored neighbors. This is the classic greedy coloring — it always
//! produces a valid coloring (adjacent vertices never share a color) and uses
//! at most `degree + 1` colors.

use crate::body::RigidBody;
use crate::force::Force;

/// Greedily vertex-color the bodies given the forces that connect them.
///
/// Returns a `Vec` with one entry per body: the color assigned to that body
/// (a non-negative `usize`). Adjacent bodies — i.e. any pair connected by a
/// force — always receive different colors. Bodies not connected by any force
/// may share colors (and in practice do, since color 0 is preferred).
///
/// The adjacency graph is derived from the forces via [`Force::body_indices`]:
/// each force that connects exactly two bodies adds an undirected edge between
/// them. Forces that anchor a single body to the world (e.g. a world-anchored
/// joint) add no edge, so the bodies they touch remain free to share colors
/// with unrelated bodies. Only the number of bodies is needed from `bodies`,
/// so the body list is taken by reference (and not consumed).
pub fn color_bodies(bodies: &[RigidBody], forces: &[Box<dyn Force>]) -> Vec<usize> {
    let n = bodies.len();

    // Build the adjacency list: for each body, the indices of the bodies it is
    // connected to by at least one force.
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for force in forces {
        if let Some((a, b)) = force.body_indices() {
            // Ignore degenerate self-loops and out-of-range indices so an
            // inconsistent force list can never panic the coloring.
            if a != b && a < n && b < n {
                adjacency[a].push(b);
                adjacency[b].push(a);
            }
        }
    }

    // Greedy coloring in body-index order.
    let mut colors = vec![0usize; n];
    for body in 0..n {
        // Colors used by already-colored neighbors (those with a smaller index).
        let mut neighbor_colors: Vec<usize> = Vec::with_capacity(adjacency[body].len());
        for &neighbor in &adjacency[body] {
            if neighbor < body {
                neighbor_colors.push(colors[neighbor]);
            }
        }
        // The answer is at most `neighbor_colors.len()` (pigeonhole principle),
        // so a boolean array of that size + 1 is always sufficient.
        let mut used = vec![false; neighbor_colors.len() + 1];
        for &c in &neighbor_colors {
            if c < used.len() {
                used[c] = true;
            }
        }
        let mut color = 0;
        while used[color] {
            color += 1;
        }
        colors[body] = color;
    }

    colors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::force::Force;
    use crate::forces::joint::Joint;
    use crate::forces::spring::Spring;
    use crate::maths::Vec3;

    /// Build `n` unit-cube bodies spaced 3 units apart along X.
    fn bodies(n: usize, density: f32) -> Vec<RigidBody> {
        (0..n)
            .map(|i| {
                RigidBody::new(
                    Vec3::new(1.0, 1.0, 1.0),
                    density,
                    0.5,
                    Vec3::new(i as f32 * 3.0, 0.0, 0.0),
                    Vec3::ZERO,
                )
            })
            .collect()
    }

    /// A spring between bodies `a` and `b` (attachment offsets at the centers),
    /// boxed as a trait object so it can be stored alongside other forces.
    fn spring(bodies: &[RigidBody], a: usize, b: usize) -> Box<dyn Force> {
        Box::new(Spring::new(bodies, a, b, Vec3::ZERO, Vec3::ZERO, 100.0, 3.0))
    }

    /// Assert that the coloring is valid: it has one entry per body and no pair
    /// of bodies connected by a force shares a color.
    fn assert_valid(bodies: &[RigidBody], forces: &[Box<dyn Force>], colors: &[usize]) {
        assert_eq!(colors.len(), bodies.len(), "colors must have one entry per body");
        for force in forces {
            if let Some((a, b)) = force.body_indices() {
                assert!(a < colors.len() && b < colors.len(), "body index out of range");
                assert_ne!(
                    colors[a],
                    colors[b],
                    "adjacent bodies {} and {} share color {}",
                    a,
                    b,
                    colors[a]
                );
            }
        }
    }

    #[test]
    fn t29_coloring_chain_adjacent_bodies_have_different_colors() {
        // Chain of 4 bodies: edges 0-1, 1-2, 2-3. Each adjacent pair must
        // carry a different color, while non-adjacent bodies may share.
        let n = 4;
        let body_list = bodies(n, 1.0);
        let forces: Vec<Box<dyn Force>> = (0..n - 1)
            .map(|a| spring(&body_list, a, a + 1))
            .collect();
        let colors = color_bodies(&body_list, &forces);
        assert_valid(&body_list, &forces, &colors);
        // Non-adjacent bodies (0 and 2) are not connected, so they share a color.
        assert_eq!(colors[0], colors[2], "non-adjacent chain bodies should share a color");
    }

    #[test]
    fn t29_coloring_triangle_needs_three_colors() {
        // Complete graph on 3 bodies (0-1, 1-2, 0-2): each body is adjacent to
        // the other two, so all three must get distinct colors.
        let body_list = bodies(3, 1.0);
        let forces = vec![
            spring(&body_list, 0, 1),
            spring(&body_list, 1, 2),
            spring(&body_list, 0, 2),
        ];
        let colors = color_bodies(&body_list, &forces);
        assert_valid(&body_list, &forces, &colors);
        let mut distinct = vec![colors[0], colors[1], colors[2]];
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 3, "triangle needs 3 colors, got {:?}", colors);
    }

    #[test]
    fn t29_coloring_disjoint_bodies_share_color() {
        // Two bodies with no force between them: both get color 0.
        let body_list = bodies(2, 1.0);
        let forces: Vec<Box<dyn Force>> = Vec::new();
        let colors = color_bodies(&body_list, &forces);
        assert_eq!(colors.len(), 2, "colors must have one entry per body");
        assert_eq!(colors[0], 0, "isolated body gets color 0");
        assert_eq!(colors[1], 0, "isolated body gets color 0");
    }

    #[test]
    fn t29_coloring_empty_and_single() {
        // Empty scene: no bodies, no colors.
        let colors = color_bodies(&[], &[]);
        assert!(colors.is_empty(), "empty scene -> empty colors");

        // Single body: one color, equal to 0.
        let body_list = bodies(1, 1.0);
        let colors = color_bodies(&body_list, &[]);
        assert_eq!(colors, vec![0], "single body gets color 0");
    }

    #[test]
    fn t29_coloring_world_anchored_force_adds_no_edge() {
        // A world-anchored joint connects only body B to the world (body_a =
        // None), so it must not create an edge between bodies. Body 0 (attached
        // to the world) and body 1 (unconnected) are therefore not adjacent and
        // share a color.
        let body_list = bodies(2, 1.0);
        let joint = Joint::new(
            &body_list,
            None,
            0,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            1000.0,
            100.0,
            0.0,
        );
        let forces = vec![Box::new(joint) as Box<dyn Force>];
        let colors = color_bodies(&body_list, &forces);
        assert_valid(&body_list, &forces, &colors);
        assert_eq!(colors[0], colors[1], "world-anchored force must not connect the bodies");
    }

    #[test]
    fn t29_coloring_grid_no_adjacent_share_color() {
        // A 5x5 grid of bodies with springs along the X and Z axes. Verify the
        // coloring is valid for every edge, and that the number of colors used
        // stays small (a grid is bipartite, so 2 colors suffice; greedy never
        // uses more than degree + 1 = 5).
        const W: usize = 5;
        let body_list: Vec<RigidBody> = (0..W * W)
            .map(|i| {
                let x = (i % W) as f32 * 3.0;
                let z = (i / W) as f32 * 3.0;
                RigidBody::new(
                    Vec3::new(1.0, 1.0, 1.0),
                    1.0,
                    0.5,
                    Vec3::new(x, 0.0, z),
                    Vec3::ZERO,
                )
            })
            .collect();
        let forces: Vec<Box<dyn Force>> = (0..W * W)
            .flat_map(|i| {
                let mut edges: Vec<Box<dyn Force>> = Vec::new();
                if i % W + 1 < W {
                    edges.push(spring(&body_list, i, i + 1)); // along X
                }
                if i + W < W * W {
                    edges.push(spring(&body_list, i, i + W)); // along Z
                }
                edges
            })
            .collect();

        let colors = color_bodies(&body_list, &forces);
        assert_valid(&body_list, &forces, &colors);

        let max_color = colors.iter().max().copied().unwrap_or(0);
        assert!(max_color <= 5, "grid should be colored with few colors, got max {}", max_color);
    }
}
