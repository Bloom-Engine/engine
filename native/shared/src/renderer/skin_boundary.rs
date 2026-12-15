//! Fade back to the ordinary BRDF at the open edges of a skin patch so a
//! separate face and neck meet in the same light. Weld UV/tangent duplicates
//! by bind-pose position. Closed meshes receive full weight everywhere.
//!
//! Each vertex also carries the surface's bind-pose curvature (1/m in model
//! units): light scatters a fixed distance under skin, so it carries across a
//! tightly curved nose or ear much further, in angle, than across a cheek.
use super::Vertex3D;
use std::collections::{HashMap, VecDeque};

/// Rounds of neighbour averaging applied to the per-edge curvature estimate.
const CURVATURE_SMOOTHING: usize = 2;
/// Light scatters a few millimetres under skin, so the curvature that matters is
/// the surface's at that scale, not a fold of an eyelid or a lip crease: it is
/// measured against the vertices up to about this far away (model units, taken
/// as metres, as glTF specifies), in whole rings of the mesh. A mesh authored
/// in other units and scaled by its node still gets k right (the shader divides
/// by the draw's scale) but measures it over a different physical distance.
/// The search is about 100 neighbours a vertex at 6 rings, once per mesh when
/// the profile binds (cached after), so a very dense head costs a few million
/// steps on the main thread then.
const CURVATURE_SCALE: f32 = 0.006;
/// Cap on the rings searched, for very dense meshes.
const CURVATURE_MAX_RINGS: usize = 6;

/// Per vertex: [boundary weight 0..1, mean absolute curvature in 1/model unit].
pub(super) fn weights(vertices: &[Vertex3D], indices: &[u32]) -> Vec<[f32; 2]> {
    const RINGS: u8 = 5;
    let mut positions = HashMap::new();
    let mut weld = Vec::with_capacity(vertices.len());
    for v in vertices {
        let key = v.position.map(|p| if p == 0.0 { 0 } else { p.to_bits() });
        let next = positions.len();
        weld.push(*positions.entry(key).or_insert(next));
    }
    let mut edges = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let (Some(&a), Some(&b), Some(&c)) = (
            weld.get(tri[0] as usize),
            weld.get(tri[1] as usize),
            weld.get(tri[2] as usize),
        ) else {
            continue;
        };
        if a == b || b == c || c == a {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *edges.entry((u.min(v), u.max(v))).or_insert(0u32) += 1;
        }
    }
    let mut neighbors = vec![Vec::new(); positions.len()];
    let mut distance = vec![RINGS; positions.len()];
    let mut queue = VecDeque::new();
    for ((a, b), count) in edges {
        neighbors[a].push(b);
        neighbors[b].push(a);
        if count == 1 {
            for i in [a, b] {
                if distance[i] != 0 {
                    distance[i] = 0;
                    queue.push_back(i);
                }
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        let next = distance[i] + 1;
        for &j in &neighbors[i] {
            if next < distance[j] {
                distance[j] = next;
                queue.push_back(j);
            }
        }
    }
    let curvature = curvature(vertices, &weld, &neighbors);
    weld.into_iter()
        .map(|i| {
            let t = f32::from(distance[i]) / f32::from(RINGS);
            [t * t * (3.0 - 2.0 * t), curvature[i]]
        })
        .collect()
}

/// Mean absolute normal curvature at CURVATURE_SCALE. Against every vertex j in
/// the rings around i, k = sum |(n_j - n_i)·(p_j - p_i)| / sum |p_j - p_i|^2: exact
/// (1/r) for any pair on a sphere, and weighted toward the longest baselines, so
/// detail finer than the scatter distance barely counts. UV and tangent
/// duplicates share one averaged normal, so a texture seam does not read as a
/// crease. Two rounds of neighbour averaging take out the remaining noise of an
/// irregular triangulation.
fn curvature(vertices: &[Vertex3D], weld: &[usize], neighbors: &[Vec<usize>]) -> Vec<f32> {
    let count = neighbors.len();
    let mut position = vec![[0.0f32; 3]; count];
    let mut normal = vec![[0.0f32; 3]; count];
    for (v, &i) in vertices.iter().zip(weld) {
        position[i] = v.position;
        for (sum, c) in normal[i].iter_mut().zip(v.normal) {
            *sum += c;
        }
    }
    for n in &mut normal {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            n.iter_mut().for_each(|c| *c /= len);
        }
    }
    let delta = |i: usize, j: usize| -> ([f32; 3], [f32; 3]) {
        (
            std::array::from_fn(|c| position[j][c] - position[i][c]),
            std::array::from_fn(|c| normal[j][c] - normal[i][c]),
        )
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut lengths: Vec<f32> = (0..count)
        .flat_map(|i| {
            neighbors[i]
                .iter()
                .filter(move |&&j| j > i)
                .map(move |&j| (i, j))
        })
        .map(|(i, j)| dot(delta(i, j).0, delta(i, j).0).sqrt())
        .filter(|l| *l > 0.0)
        .collect();
    if lengths.is_empty() {
        return vec![0.0; count];
    }
    let mid = lengths.len() / 2;
    let edge = *lengths.select_nth_unstable_by(mid, f32::total_cmp).1;
    let rings = ((CURVATURE_SCALE / edge).round() as usize).clamp(1, CURVATURE_MAX_RINGS);
    // (visit stamps instead of a set per vertex)
    let mut stamp = vec![usize::MAX; count];
    let (mut front, mut next) = (Vec::new(), Vec::new());
    let mut k: Vec<f32> = (0..count)
        .map(|i| {
            stamp[i] = i;
            front.clear();
            front.push(i);
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for _ in 0..rings {
                next.clear();
                for &u in &front {
                    for &j in &neighbors[u] {
                        if stamp[j] != i {
                            stamp[j] = i;
                            next.push(j);
                            let (d, dn) = delta(i, j);
                            num += dot(dn, d).abs();
                            den += dot(d, d);
                        }
                    }
                }
                std::mem::swap(&mut front, &mut next);
            }
            if den > 1e-20 {
                num / den
            } else {
                0.0
            }
        })
        .collect();
    for _ in 0..CURVATURE_SMOOTHING {
        k = (0..count)
            .map(|i| {
                let ring = &neighbors[i];
                (k[i] + ring.iter().map(|&j| k[j]).sum::<f32>()) / (1 + ring.len()) as f32
            })
            .collect();
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A UV sphere of radius r (with a duplicated seam column, like an exported mesh).
    fn sphere(r: f32, rings: u32, segments: u32) -> (Vec<Vertex3D>, Vec<u32>) {
        let mut vertices = Vec::new();
        for i in 0..=rings {
            let theta = std::f32::consts::PI * i as f32 / rings as f32;
            for j in 0..=segments {
                let phi = std::f32::consts::TAU * j as f32 / segments as f32;
                let n = [
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ];
                vertices.push(Vertex3D {
                    position: n.map(|c| c * r),
                    normal: n,
                    ..Default::default()
                });
            }
        }
        let mut indices = Vec::new();
        let row = segments + 1;
        for i in 0..rings {
            for j in 0..segments {
                let a = i * row + j;
                indices.extend_from_slice(&[a, a + row, a + 1, a + 1, a + row, a + row + 1]);
            }
        }
        (vertices, indices)
    }

    #[test]
    fn sphere_curvature_is_one_over_radius() {
        for r in [0.01f32, 0.06] {
            let (v, i) = sphere(r, 32, 64);
            let w = weights(&v, &i);
            // skip the poles, where the UV sphere's fan degenerates
            // (the boundary weight is left out: the poles' fans of zero-area
            // triangles read as open edges)
            for (vertex, [_, k]) in v.iter().zip(&w) {
                if vertex.normal[1].abs() < 0.9 {
                    assert!((k * r - 1.0).abs() < 0.05, "r {r}: k {k}");
                }
            }
        }
    }

    #[test]
    fn flat_sheet_has_no_curvature_and_open_edges_fade() {
        let mut v = Vec::new();
        for y in 0..12 {
            for x in 0..12 {
                v.push(Vertex3D {
                    position: [x as f32 * 0.01, y as f32 * 0.01, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    ..Default::default()
                });
            }
        }
        let mut i = Vec::new();
        for y in 0..11u32 {
            for x in 0..11u32 {
                let a = y * 12 + x;
                i.extend_from_slice(&[a, a + 12, a + 1, a + 1, a + 12, a + 13]);
            }
        }
        let w = weights(&v, &i);
        assert!(w.iter().all(|[_, k]| *k == 0.0));
        assert_eq!(w[0][0], 0.0);
        assert_eq!(w[6 * 12 + 6][0], 1.0);
    }
}
