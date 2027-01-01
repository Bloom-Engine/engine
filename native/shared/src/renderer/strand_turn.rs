//! Which faces of a hair ribbon the strand light map may leave unlit.
//!
//! The map holds the light of both faces, and a pixel reads the face it sees, from the two rows
//! nearest to it. The light pass knows how the triangle at a sample stands to the camera, but the
//! pixels that read the sample may be on other triangles of the ribbon, up to a row away. So the
//! mesh says here, per vertex, how far those are turned against each other, how far apart they
//! are and how narrow the narrowest is; the shader (`strand_margin` in `strand_light.rs`) makes
//! of it the angle past edge-on from which none of them can show the face.
//!
//! That holds while skinning moves this part of the ribbon as one piece, so all of it must hang
//! on one and the same joint. Where it does not, both faces are lit. So are all of a mesh whose
//! triangles have too many others within a row to look at them all.

use super::strand_light::MIN_STEPS;
use super::strand_rows::StrandRows;
use super::Vertex3D;
use std::f32::consts::PI;

/// Rows of the map between a sample and the farthest pixel that reads it: one, or 1.01 at a
/// ribbon's end (`last` in `strand_color`), and a little for rounding. The rows are the longest
/// there are while a face is left out, `MIN_STEPS` of them.
pub(super) const REACH_ROWS: f32 = 1.02;

/// Triangles looked at per triangle of the mesh, on average. A row of the longest ribbon holds a
/// few; a mesh with far more (very finely cut ribbons, triangles many times over) would take time
/// with the square of its size.
const MOST_NEAR: usize = 64;

/// Never leave a face out here.
const BOTH: [f32; 3] = [PI, 0.0, 0.0];

/// One triangle, with its place along its ribbon.
struct Piece {
    ribbon: u32,
    from: f32,
    to: f32,
    corners: [u32; 3],
    /// None where it is too thin to have one (and to cover a pixel).
    normal: Option<[f32; 3]>,
    /// Its height over its longest side.
    thin: f32,
    /// The joint all three corners hang on alone.
    joint: Option<u32>,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The joint a vertex hangs on, if it is a single one. Any weight on a second one bends the
/// ribbon in a way neither this nor the shader measures.
fn only_joint(vertex: &Vertex3D) -> Option<u32> {
    let k = (0..4).find(|&k| (vertex.weights[k] - 1.0).abs() <= 1e-4)?;
    let rest: f32 = (0..4)
        .filter(|&other| other != k)
        .map(|other| vertex.weights[other].abs())
        .sum();
    (rest == 0.0).then_some(vertex.joints[k] as u32)
}

fn piece(vertices: &[Vertex3D], corners: [u32; 3], rows: &StrandRows) -> Piece {
    let [a, b, c] = corners.map(|i| vertices[i as usize].position);
    let (ab, ac, bc) = (sub(b, a), sub(c, a), sub(c, b));
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let twice_area = dot(cross, cross).sqrt();
    let side = dot(ab, ab).max(dot(ac, ac)).max(dot(bc, bc)).sqrt();
    let thin = twice_area / side.max(1e-20);
    let at = corners.map(|i| rows.coords[i as usize][1]);
    let joints = corners.map(|i| only_joint(&vertices[i as usize]));
    Piece {
        ribbon: rows.coords[corners[0] as usize][0] as u32,
        from: at[0].min(at[1]).min(at[2]),
        to: at[0].max(at[1]).max(at[2]),
        corners,
        normal: (thin > 1e-6 * rows.longest).then(|| cross.map(|v| v / twice_area)),
        thin,
        joint: joints[0].filter(|_| joints[0] == joints[1] && joints[0] == joints[2]),
    }
}

/// For `one` and what is within a row of it: the largest angle between it and another triangle,
/// the size of the box around them all, and how thin the thinnest is.
fn around(vertices: &[Vertex3D], one: &Piece, near: &[&Piece]) -> [f32; 3] {
    let (Some(normal), Some(joint)) = (one.normal, one.joint) else {
        return BOTH;
    };
    let mut least = 1.0f32;
    let mut thin = one.thin;
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for piece in near {
        if piece.joint != Some(joint) {
            return BOTH;
        }
        if let Some(other) = piece.normal {
            least = least.min(dot(normal, other));
            thin = thin.min(piece.thin);
        }
        for &corner in &piece.corners {
            let position = vertices[corner as usize].position;
            for k in 0..3 {
                low[k] = low[k].min(position[k]);
                high[k] = high[k].max(position[k]);
            }
        }
    }
    let size = sub(high, low);
    [least.clamp(-1.0, 1.0).acos(), dot(size, size).sqrt(), thin]
}

/// Per vertex: an angle, a length and a thickness that hold for every triangle it is a corner of
/// (the largest, the largest and the smallest), so anything between two vertices of a triangle
/// holds for it too. `indices` are those `rows` was made from.
pub(super) fn turns(vertices: &[Vertex3D], indices: &[u32], rows: &StrandRows) -> Vec<[f32; 3]> {
    let mut pieces: Vec<Piece> = indices
        .chunks_exact(3)
        .map(|t| piece(vertices, [t[0], t[1], t[2]], rows))
        .collect();
    pieces.sort_by(|a, b| {
        (a.ribbon.cmp(&b.ribbon))
            .then(a.from.total_cmp(&b.from))
            .then(a.to.total_cmp(&b.to))
    });
    // How far each triangle or one before it on its ribbon goes. `to` itself is in no order: a long
    // triangle may lie before a short one.
    let mut furthest: Vec<f32> = Vec::with_capacity(pieces.len());
    for (i, piece) in pieces.iter().enumerate() {
        let before = match furthest.last() {
            Some(&to) if pieces[i - 1].ribbon == piece.ribbon => to,
            _ => piece.to,
        };
        furthest.push(before.max(piece.to));
    }
    let reach = REACH_ROWS * rows.longest / MIN_STEPS;
    let mut out = vec![[0.0, 0.0, f32::MAX]; vertices.len()];
    let mut near = Vec::new();
    let mut left = MOST_NEAR.saturating_mul(pieces.len());
    for (i, one) in pieces.iter().enumerate() {
        // Along a ribbon `furthest` and `from` only grow.
        let before = (0..i)
            .rev()
            .take_while(|&k| pieces[k].ribbon == one.ribbon && furthest[k] >= one.from - reach)
            .count();
        let after = (pieces[i..].iter())
            .take_while(|p| p.ribbon == one.ribbon && p.from <= one.to + reach)
            .count();
        // (every triangle looked at counts, near or not)
        let Some(rest) = left.checked_sub(before + after) else {
            return vec![BOTH; vertices.len()];
        };
        left = rest;
        near.clear();
        near.extend((pieces[i - before..i + after].iter()).filter(|p| p.to >= one.from - reach));
        let [turn, size, thin] = around(vertices, one, &near);
        for &corner in &one.corners {
            let held = &mut out[corner as usize];
            *held = [held[0].max(turn), held[1].max(size), held[2].min(thin)];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::strand_rows::analyze;
    use super::*;

    /// A ribbon 24 cm long and 2 mm wide in 24 steps, a row of the map each, turned about its
    /// middle by `angle(step)` and hanging on joint `joint(step)`.
    fn ribbon(angle: impl Fn(u32) -> f32, joint: impl Fn(u32) -> f32) -> (Vec<Vertex3D>, Vec<u32>) {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for step in 0..=24 {
            for side in 0..2 {
                let out = (side as f32 - 0.5) * 0.002;
                let (sin, cos) = angle(step).sin_cos();
                vertices.push(Vertex3D {
                    position: [out * cos, -0.01 * step as f32, out * sin],
                    normal: [0.0, 0.0, 1.0],
                    color: [1.0; 4],
                    uv: [side as f32, step as f32 / 24.0],
                    joints: [joint(step), 0.0, 0.0, 0.0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    tangent: [0.0; 4],
                });
            }
        }
        for step in 0..24 {
            let a = 2 * step;
            indices.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
        (vertices, indices)
    }

    fn turns_of((vertices, indices): &(Vec<Vertex3D>, Vec<u32>)) -> Vec<[f32; 3]> {
        let rows = analyze(vertices, indices).expect("a ribbon");
        turns(vertices, indices, &rows)
    }

    #[test]
    fn a_flat_ribbon_does_not_turn() {
        for [turn, size, thin] in turns_of(&ribbon(|_| 0.0, |_| 3.0)) {
            assert!(turn < 1e-3, "{turn}");
            // At a vertex inside: its two steps, and two more either way.
            assert!((0.03..0.06).contains(&size), "{size}");
            assert!((thin - 0.002).abs() < 1e-4, "{thin}");
        }
    }

    #[test]
    fn a_twist_counts_where_a_row_reaches_it() {
        // A quarter turn between steps 12 and 13.
        let turns = turns_of(&ribbon(
            |step| if step > 12 { PI / 2.0 } else { 0.0 },
            |_| 0.0,
        ));
        for (vertex, [turn, ..]) in turns.into_iter().enumerate() {
            let step = vertex / 2;
            if (11..=14).contains(&step) {
                assert!(turn > 0.6, "step {step}: {turn}");
            }
            // Two steps more: a row, its rounding, and the triangle the vertex shares.
            if !(9..=16).contains(&step) {
                assert!(turn < 1e-3, "step {step}: {turn}");
            }
        }
    }

    #[test]
    fn a_ribbon_that_can_bend_there_keeps_both_faces() {
        let turns = turns_of(&ribbon(|_| 0.0, |step| if step > 12 { 1.0 } else { 0.0 }));
        assert!(turns[20][0] == PI && turns[26][0] == PI);
        assert!(turns[0][0] < 1e-3 && turns[48][0] < 1e-3);
        // Two joints on one vertex.
        let mut mesh = ribbon(|_| 0.0, |_| 0.0);
        for vertex in &mut mesh.0 {
            vertex.weights = [0.5, 0.5, 0.0, 0.0];
        }
        assert!(turns_of(&mesh).iter().all(|turn| turn[0] == PI));
        // However little of it is on the second.
        for vertex in &mut mesh.0 {
            vertex.weights = [1.0 - 6e-5, 6e-5, 0.0, 0.0];
        }
        assert!(turns_of(&mesh).iter().all(|turn| turn[0] == PI));
    }

    /// A triangle from step 0 to step 10, one from 1 to 2 after it, and one from 10 to 11 at a
    /// right angle to them, with corners of its own.
    #[test]
    fn a_long_triangle_before_a_short_one_counts_at_its_far_end() {
        let at = |x: f32, step: f32, z: f32| Vertex3D {
            position: [x, -0.01 * step, z],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let vertices = [
            [at(0.0, 0.0, 0.0), at(0.002, 0.0, 0.0), at(0.0, 10.0, 0.0)],
            [at(0.0, 1.0, 0.0), at(0.002, 1.0, 0.0), at(0.0, 2.0, 0.0)],
            [at(0.0, 10.0, 0.0), at(0.0, 10.0, 0.002), at(0.0, 11.0, 0.0)],
        ]
        .concat();
        let rows = StrandRows {
            rows: 1,
            coords: vertices.iter().map(|v| [0.0, -v.position[1]]).collect(),
            tangents: Vec::new(),
            turns: Vec::new(),
            steps: Vec::new(),
            lengths: vec![0.24],
            longest: 0.24,
        };
        let turns = turns(&vertices, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &rows);
        for vertex in [0, 1, 2, 6, 7, 8] {
            let turn = turns[vertex][0];
            assert!((turn - PI / 2.0).abs() < 1e-3, "vertex {vertex}: {turn}");
        }
        // The short one is within a row of the long one only.
        for vertex in 3..6 {
            assert!(turns[vertex][0] < 1e-3, "{vertex}: {:?}", turns[vertex]);
        }
    }

    #[test]
    fn a_mesh_with_too_much_within_a_row_keeps_both_faces() {
        let (vertices, indices) = ribbon(|_| 0.0, |_| 0.0);
        let twice = (vertices.clone(), indices.repeat(2));
        assert!(turns_of(&twice).iter().all(|turn| turn[0] < 1e-3));
        // Every triangle twenty times over: each has some two hundred within a row.
        let often = (vertices, indices.repeat(20));
        assert!(turns_of(&often).iter().all(|&turn| turn == BOTH));
    }

    #[test]
    fn triangles_drawn_both_ways_round_keep_both_faces() {
        let mut mesh = ribbon(|_| 0.0, |_| 0.0);
        let back: Vec<u32> = mesh
            .1
            .chunks_exact(3)
            .flat_map(|t| [t[0], t[2], t[1]])
            .collect();
        mesh.1.extend(back);
        assert!(turns_of(&mesh).iter().all(|turn| turn[0] > 3.0));
    }
}
