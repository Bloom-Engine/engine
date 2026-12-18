//! What every loader reads of a glTF primitive before its material: positions, triangles, normals,
//! tangents and bones, with the file's other ways of writing them turned into the one the renderer
//! draws.
//!
//! - Strips and fans become separate triangles. Points and lines are not drawn.
//! - A primitive without normals is lit flat, as glTF asks: each triangle gets its own three vertices
//!   and its own normal, and the file's tangents, if any, are not used. `Corners` then says which of
//!   the file's vertices each new one is, for everything that is read a vertex at a time.
//! - A vertex with more than four bones keeps the four strongest, their weights scaled to sum to 1.

use gltf::mesh::Mode;

/// Which of the file's vertices each vertex is; `None` when they are the same ones.
pub(super) struct Corners(Option<Vec<u32>>);

impl Corners {
    /// A vertex attribute of the file, for the vertices drawn. (A file whose attribute is shorter
    /// than its positions has zeros there.)
    pub(super) fn each<T: Copy + Default>(&self, values: Vec<T>) -> Vec<T> {
        match &self.0 {
            None => values,
            Some(corners) => corners
                .iter()
                .map(|&corner| values.get(corner as usize).copied().unwrap_or_default())
                .collect(),
        }
    }
}

pub(super) struct Shape {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) normals: Vec<[f32; 3]>,
    /// xyz = tangent, w = bitangent sign. Zero where the file has none: the shader then leaves the
    /// normal map out.
    pub(super) tangents: Vec<[f32; 4]>,
    pub(super) indices: Vec<u32>,
    pub(super) joints: Option<Vec<[u16; 4]>>,
    pub(super) weights: Option<Vec<[f32; 4]>>,
    pub(super) corners: Corners,
}

impl Shape {
    /// `None` for a primitive that is not drawn: no positions, no triangles, or points or lines.
    pub(super) fn read<'a, 's, F>(
        primitive: &gltf::Primitive<'a>,
        reader: &gltf::mesh::Reader<'a, 's, F>,
    ) -> Option<Self>
    where
        F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'s [u8]>,
    {
        let positions: Vec<[f32; 3]> = reader.read_positions()?.collect();
        let listed: Vec<u32> = match reader.read_indices() {
            Some(indices) => indices.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        let indices = triangles(primitive.mode(), listed)?;
        if indices.is_empty() {
            return None;
        }
        let (joints, weights) = bones(reader);
        let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|normals| normals.collect());
        if let Some(normals) = normals {
            let tangents = reader
                .read_tangents()
                .map(|tangents| tangents.map(super::sanitize_imported_tangent).collect())
                .unwrap_or_else(|| vec![[0.0; 4]; positions.len()]);
            return Some(Self {
                positions,
                normals,
                tangents,
                indices,
                joints,
                weights,
                corners: Corners(None),
            });
        }
        let (corners, normals) = flat_corners(&positions, &indices);
        let count = corners.len();
        if count == 0 {
            return None;
        }
        let corners = Corners(Some(corners));
        Some(Self {
            positions: corners.each(positions),
            normals,
            tangents: vec![[0.0; 4]; count],
            indices: (0..count as u32).collect(),
            joints: joints.map(|joints| corners.each(joints)),
            weights: weights.map(|weights| corners.each(weights)),
            corners,
        })
    }
}

/// A list of separate triangles, from a list in any mode that has triangles.
pub(super) fn triangles(mode: Mode, listed: Vec<u32>) -> Option<Vec<u32>> {
    let count = listed.len().saturating_sub(2);
    match mode {
        Mode::Triangles => Some(listed),
        // Every second triangle of a strip runs the other way round.
        Mode::TriangleStrip => Some(
            (0..count)
                .flat_map(|i| {
                    let odd = i % 2;
                    [listed[i], listed[i + 1 + odd], listed[i + 2 - odd]]
                })
                .collect(),
        ),
        Mode::TriangleFan => Some(
            (0..count)
                .flat_map(|i| [listed[i + 1], listed[i + 2], listed[0]])
                .collect(),
        ),
        _ => None,
    }
}

/// For a mesh without normals: the file's vertex behind each corner of each triangle, and each
/// corner's normal. A triangle that names a vertex the file does not have is left out; one without an
/// area points up. The cooker (tools/bloom-cook/geometry_cook.rs) calls it too, so that a model looks
/// the same cooked and imported.
pub fn flat_corners(positions: &[[f32; 3]], indices: &[u32]) -> (Vec<u32>, Vec<[f32; 3]>) {
    let mut corners = Vec::with_capacity(indices.len());
    let mut normals = Vec::with_capacity(indices.len());
    for triangle in indices.chunks_exact(3) {
        let at = |corner: usize| positions.get(triangle[corner] as usize).copied();
        let (Some(a), Some(b), Some(c)) = (at(0), at(1), at(2)) else {
            continue;
        };
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        // (scaled first: the square of a small triangle's area is below what an f32 holds)
        let largest = n[0].abs().max(n[1].abs()).max(n[2].abs());
        let normal = if largest > 0.0 && largest.is_finite() {
            let n = [n[0] / largest, n[1] / largest, n[2] / largest];
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / length, n[1] / length, n[2] / length]
        } else {
            [0.0, 1.0, 0.0]
        };
        corners.extend_from_slice(triangle);
        normals.extend([normal; 3]);
    }
    (corners, normals)
}

type Bones = (Option<Vec<[u16; 4]>>, Option<Vec<[f32; 4]>>);

/// The bones of each vertex and their weights. The file writes them in sets of four.
pub(super) fn bones<'a, 's, F>(reader: &gltf::mesh::Reader<'a, 's, F>) -> Bones
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'s [u8]>,
{
    let joints: Option<Vec<[u16; 4]>> = reader
        .read_joints(0)
        .map(|joints| joints.into_u16().collect());
    let weights: Option<Vec<[f32; 4]>> = reader
        .read_weights(0)
        .map(|weights| weights.into_f32().collect());
    let (mut joints, mut weights) = match (joints, weights) {
        (Some(joints), Some(weights)) => (joints, weights),
        one_or_none => return one_or_none,
    };
    let mut more: Vec<(Vec<[u16; 4]>, Vec<[f32; 4]>)> = Vec::new();
    for set in 1.. {
        let (Some(joints), Some(weights)) = (reader.read_joints(set), reader.read_weights(set))
        else {
            break;
        };
        more.push((joints.into_u16().collect(), weights.into_f32().collect()));
    }
    if !more.is_empty() {
        for (vertex, (joints, weights)) in joints.iter_mut().zip(&mut weights).enumerate() {
            let others = more
                .iter()
                .filter_map(|(j, w)| Some((*j.get(vertex)?, *w.get(vertex)?)));
            (*joints, *weights) = strongest_four((*joints, *weights), others);
        }
    }
    (Some(joints), Some(weights))
}

/// The four strongest of a vertex's bones. A vertex with no weight in the further sets keeps its
/// first set as it is written.
fn strongest_four(
    first: ([u16; 4], [f32; 4]),
    others: impl Iterator<Item = ([u16; 4], [f32; 4])>,
) -> ([u16; 4], [f32; 4]) {
    let pairs = |(joints, weights): ([u16; 4], [f32; 4])| joints.into_iter().zip(weights);
    let others: Vec<(u16, f32)> = others
        .flat_map(pairs)
        .filter(|(_, weight)| *weight > 0.0)
        .collect();
    if others.is_empty() {
        return first;
    }
    let mut all: Vec<(u16, f32)> = pairs(first).chain(others).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    let sum: f32 = all[..4].iter().map(|(_, weight)| weight).sum();
    (
        std::array::from_fn(|i| all[i].0),
        std::array::from_fn(|i| all[i].1 / sum),
    )
}
