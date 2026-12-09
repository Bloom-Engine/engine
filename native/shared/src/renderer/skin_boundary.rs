//! Fade back to the ordinary BRDF at the open edges of a skin patch so a
//! separate face and neck meet in the same light. Weld UV/tangent duplicates
//! by bind-pose position. Closed meshes receive full weight everywhere.
use super::Vertex3D;
use std::collections::{HashMap, VecDeque};

pub(super) fn weights(vertices: &[Vertex3D], indices: &[u32]) -> Vec<f32> {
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
    weld.into_iter()
        .map(|i| {
            let t = f32::from(distance[i]) / f32::from(RINGS);
            t * t * (3.0 - 2.0 * t)
        })
        .collect()
}
