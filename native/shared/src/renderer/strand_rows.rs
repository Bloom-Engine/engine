//! The strands of a hair mesh: which ribbon each vertex is on, and how far along it.
//!
//! A groom made of ribbons (`set_fiber_material_profile(suffix, 2.0)`) is lit once per strand
//! and step along it instead of once per pixel and layer: the light goes into a map with a row
//! per ribbon. Nothing in the file says which triangles are one ribbon, so it is found here
//! from the mesh, and a mesh that is not built this way gives a `Refusal` and is lit as before.
//!
//! A ribbon is a connected piece of the mesh, two vertices wide: at each step one on either
//! side (texture u), with v running along it. Its triangles join neighbouring steps only.
//! A vertex no triangle uses (left over where strands were removed from a groom) is not looked
//! at: it keeps its place in everything kept per vertex, with values nothing reads.

use super::Vertex3D;

/// Two vertices with v closer than this are the two sides of one step.
const SAME_STEP: f32 = 1e-4;

/// Why a mesh is not made of such ribbons: the first cause found. Ribbons are counted from 0 in
/// the order of their first vertex, as the rows of the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Refusal {
    /// No vertices or no triangles.
    Empty,
    /// The indices are no whole triangles.
    NotTriangles { indices: usize },
    /// An index is past the last vertex.
    IndexPastEnd { index: u32 },
    /// A position or uv is no finite number.
    NotFinite { vertex: u32 },
    /// A connected piece has an odd number of vertices, or fewer than two steps' worth.
    RibbonSize {
        ribbon: u32,
        vertex: u32,
        vertices: usize,
    },
    /// A step without one vertex on either side: two v differ, or both u are on one side.
    OneSide { ribbon: u32, vertex: u32 },
    /// More than two vertices at one v: a tube, a card or two ribbons joined.
    SameV { ribbon: u32, vertex: u32 },
    /// A ribbon whose steps are all in one place.
    NoLength { ribbon: u32 },
    /// A triangle that does not join two neighbouring steps.
    AcrossSteps { triangle: usize },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Empty => write!(f, "it has no vertices or no triangles"),
            Self::NotTriangles { indices } => {
                write!(f, "its {indices} indices are no whole triangles")
            }
            Self::IndexPastEnd { index } => write!(f, "index {index} is past the last vertex"),
            Self::NotFinite { vertex } => {
                write!(
                    f,
                    "vertex {vertex} has a position or uv that is no finite number"
                )
            }
            Self::RibbonSize {
                ribbon,
                vertex,
                vertices,
            } => write!(
                f,
                "ribbon {ribbon} (at vertex {vertex}) has {vertices} vertices, not two at each \
                 of two or more steps"
            ),
            Self::OneSide { ribbon, vertex } => write!(
                f,
                "ribbon {ribbon} has a step without two sides at vertex {vertex} (two vertices \
                 at one v, u on either side of 0.5)"
            ),
            Self::SameV { ribbon, vertex } => write!(
                f,
                "ribbon {ribbon} has more than two vertices at one v at vertex {vertex} (a tube, \
                 a card or ribbons joined)"
            ),
            Self::NoLength { ribbon } => write!(f, "ribbon {ribbon} has no length"),
            Self::AcrossSteps { triangle } => write!(
                f,
                "triangle {triangle} does not join two neighbouring steps"
            ),
        }
    }
}

/// The log line for hair that is lit per pixel because of its mesh. `file` is the model's where it
/// is known; `handle` is the model's, as the game has it.
pub(super) fn unlit_line(
    material: &str,
    file: Option<&str>,
    handle: u64,
    mesh: usize,
    why: Refusal,
) -> String {
    let model = match file {
        Some(file) => format!("`{file}` (handle {}, mesh {mesh})", f64::from_bits(handle)),
        None => format!("handle {} (mesh {mesh})", f64::from_bits(handle)),
    };
    format!(
        "bloom: hair `{material}` of model {model} is not made of ribbons two vertices wide: it \
         is lit per pixel, because {why} (strand_rows.rs)"
    )
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct StrandRows {
    /// Ribbons, so rows of the map.
    pub rows: u32,
    /// Per vertex: its row, and metres along the ribbon's middle from its first step.
    pub coords: Vec<[f32; 2]>,
    /// Per vertex: a glTF tangent, across the ribbon, whose bitangent runs along the hair.
    /// The way along turns evenly from step to step, where the triangles' own jumps.
    pub tangents: Vec<[f32; 4]>,
    /// Per vertex: how the ribbon turns around it (`strand_turn.rs`).
    pub turns: Vec<[f32; 3]>,
    /// The triangles by ribbon and step (`strand_faces.rs`); empty where they have no such order.
    pub steps: Vec<super::strand_faces::Step>,
    /// Per ribbon: its length in metres.
    pub lengths: Vec<f32>,
    /// The longest ribbon, in metres.
    pub longest: f32,
}

impl StrandRows {
    /// Give a ribbon mesh without tangents these, so its highlights follow the hair evenly.
    pub(super) fn fill_tangents(&self, vertices: &mut [Vertex3D]) {
        // Only the ribbons' own vertices are asked: one no triangle uses has no tangent here.
        let mut of_ribbons = vertices.iter().zip(&self.tangents);
        if of_ribbons.all(|(v, tangent)| tangent[3] == 0.0 || v.tangent == [0.0; 4]) {
            for (vertex, tangent) in vertices.iter_mut().zip(&self.tangents) {
                vertex.tangent = *tangent;
            }
        }
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Zero for what has no direction.
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = length(a);
    if l > 1e-12 {
        a.map(|v| v / l)
    } else {
        [0.0; 3]
    }
}

/// The ribbons of a mesh of a skinned model: only a blended one with a named material is looked at.
#[cfg(feature = "models3d")]
pub(super) fn of_mesh(
    mesh: &crate::models::MeshData,
    vertices: &[Vertex3D],
) -> Option<Result<StrandRows, Refusal>> {
    if mesh.alpha_mode != super::MaterialAlphaMode::Blend || mesh.material_name.is_none() {
        return None;
    }
    Some(analyze(vertices, &mesh.indices))
}

/// Whether `of_mesh` can find ribbons in a loaded mesh, without the time it takes: false only where
/// it would find none. A mesh that is on the GPU alone was looked at before it went there.
#[cfg(feature = "models3d")]
pub(super) fn may_have(mesh: &crate::models::MeshData) -> bool {
    if let Some(geometry) = mesh.gpu_only() {
        let figure = geometry.figure.as_ref();
        return figure.is_some_and(|figure| matches!(figure.strands, Some(Ok(_))));
    }
    starts_with_ribbons(mesh.vertices.len(), |i| mesh.vertices.uv(i), &mesh.indices)
}

/// Whether the first triangles can be a ribbon's: each has both sides of one step.
#[cfg(any(feature = "models3d", test))]
fn starts_with_ribbons(vertices: usize, uv: impl Fn(usize) -> [f32; 2], indices: &[u32]) -> bool {
    const LOOKED_AT: usize = 64;
    // (an odd number of vertices says nothing: some may be in no triangle)
    if vertices < 4 || indices.is_empty() || indices.len() % 3 != 0 {
        return false;
    }
    let one_step = |a: u32, b: u32| {
        let (a, b) = (uv(a as usize), uv(b as usize));
        (a[1] - b[1]).abs() <= SAME_STEP && (a[0] > 0.5) != (b[0] > 0.5)
    };
    indices.chunks_exact(3).take(LOOKED_AT).all(|t| {
        let (a, b, c) = (t[0], t[1], t[2]);
        t.iter().all(|&i| (i as usize) < vertices)
            // (`analyze` takes a triangle without an area)
            && (a == b || b == c || c == a || one_step(a, b) || one_step(b, c) || one_step(c, a))
    })
}

/// A `Refusal` where any part of the mesh is not such a ribbon. Vertices no triangle uses are no
/// part of it.
pub(super) fn analyze(vertices: &[Vertex3D], indices: &[u32]) -> Result<StrandRows, Refusal> {
    if vertices.is_empty() || indices.is_empty() {
        return Err(Refusal::Empty);
    }
    if indices.len() % 3 != 0 {
        return Err(Refusal::NotTriangles {
            indices: indices.len(),
        });
    }
    let mut parent: Vec<u32> = (0..vertices.len() as u32).collect();
    let mut used = vec![false; vertices.len()];
    for triangle in indices.chunks_exact(3) {
        if let Some(&index) = triangle.iter().find(|&&i| i as usize >= vertices.len()) {
            return Err(Refusal::IndexPastEnd { index });
        }
        for &corner in triangle {
            used[corner as usize] = true;
        }
        let root = find(&mut parent, triangle[0]);
        for &corner in &triangle[1..] {
            let other = find(&mut parent, corner);
            parent[other as usize] = root;
        }
    }
    // By ribbon, then along it, then across it. The ribbons keep the order of their first
    // vertex, so the same mesh always gives the same rows.
    let mut first = vec![u32::MAX; vertices.len()];
    let ribbon: Vec<u32> = (0..vertices.len() as u32)
        .map(|i| {
            let root = find(&mut parent, i) as usize;
            first[root] = first[root].min(i);
            first[root]
        })
        .collect();
    let mut order: Vec<u32> = (0..vertices.len() as u32)
        .filter(|&i| used[i as usize])
        .collect();
    let uv = |i: u32| vertices[i as usize].uv;
    if let Some(&vertex) = order.iter().find(|&&i| {
        let v = &vertices[i as usize];
        !v.uv.iter().chain(&v.position).all(|x| x.is_finite())
    }) {
        return Err(Refusal::NotFinite { vertex });
    }
    order.sort_by(|&a, &b| {
        ribbon[a as usize]
            .cmp(&ribbon[b as usize])
            .then(uv(a)[1].total_cmp(&uv(b)[1]))
    });

    let mut out = StrandRows {
        rows: 0,
        coords: vec![[0.0; 2]; vertices.len()],
        tangents: vec![[0.0; 4]; vertices.len()],
        turns: Vec::new(),
        steps: Vec::new(),
        lengths: Vec::new(),
        longest: 0.0,
    };
    let mut step_of = vec![0u32; vertices.len()];
    let mut middles: Vec<[f32; 3]> = Vec::new();
    for members in order.chunk_by(|&a, &b| ribbon[a as usize] == ribbon[b as usize]) {
        if members.len() < 4 || members.len() % 2 != 0 {
            return Err(Refusal::RibbonSize {
                ribbon: out.rows,
                vertex: members[0],
                vertices: members.len(),
            });
        }
        middles.clear();
        for (step, pair) in members.chunks_exact(2).enumerate() {
            let (a, b) = (uv(pair[0]), uv(pair[1]));
            // (first: where three are at one v, the next pair is also one-sided)
            if step > 0 && a[1] - uv(members[2 * step - 1])[1] <= SAME_STEP {
                return Err(Refusal::SameV {
                    ribbon: out.rows,
                    vertex: pair[0],
                });
            }
            if (a[1] - b[1]).abs() > SAME_STEP || (a[0] > 0.5) == (b[0] > 0.5) {
                return Err(Refusal::OneSide {
                    ribbon: out.rows,
                    vertex: pair[0],
                });
            }
            let (p, q) = (
                vertices[pair[0] as usize].position,
                vertices[pair[1] as usize].position,
            );
            middles.push([0, 1, 2].map(|k| 0.5 * (p[k] + q[k])));
            for &i in pair {
                step_of[i as usize] = step as u32;
            }
        }
        let mut at = 0.0;
        for (step, pair) in members.chunks_exact(2).enumerate() {
            if step > 0 {
                at += length(sub(middles[step], middles[step - 1]));
            }
            for &i in pair {
                out.coords[i as usize] = [out.rows as f32, at];
            }
        }
        for (step, pair) in members.chunks_exact(2).enumerate() {
            // Half of the step before and half of the one after, however long each is.
            let way = |from: usize, to: usize| unit(sub(middles[to], middles[from]));
            let before = if step > 0 {
                way(step - 1, step)
            } else {
                [0.0; 3]
            };
            let after = if step + 1 < middles.len() {
                way(step, step + 1)
            } else {
                [0.0; 3]
            };
            let along = unit([0, 1, 2].map(|k| before[k] + after[k]));
            let (low, high) = if uv(pair[0])[0] > 0.5 {
                (pair[1], pair[0])
            } else {
                (pair[0], pair[1])
            };
            let across = sub(
                vertices[high as usize].position,
                vertices[low as usize].position,
            );
            for &i in pair {
                let side = unit(cross(along, vertices[i as usize].normal));
                let sign = if dot(side, across) < 0.0 { -1.0 } else { 1.0 };
                out.tangents[i as usize] = [side[0] * sign, side[1] * sign, side[2] * sign, sign];
            }
        }
        if at <= 1e-6 {
            return Err(Refusal::NoLength { ribbon: out.rows });
        }
        out.lengths.push(at);
        out.longest = out.longest.max(at);
        out.rows += 1;
    }
    let across = indices.chunks_exact(3).position(|t| {
        let steps = [t[0], t[1], t[2]].map(|i| step_of[i as usize]);
        steps.iter().max().unwrap() - steps.iter().min().unwrap() != 1
    });
    if let Some(triangle) = across {
        return Err(Refusal::AcrossSteps { triangle });
    }
    out.turns = super::strand_turn::turns(vertices, indices, &out);
    let high_side = |i| uv(i)[0] > 0.5;
    out.steps = super::strand_faces::steps(indices, &step_of, high_side, &out.coords, out.longest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ribbon of `steps` steps `pitch` metres apart, running along `way` from `root`.
    fn ribbon(
        mesh: &mut (Vec<Vertex3D>, Vec<u32>),
        root: [f32; 3],
        way: [f32; 3],
        steps: u32,
        pitch: f32,
    ) {
        let base = mesh.0.len() as u32;
        for step in 0..steps {
            for side in 0..2 {
                let d = step as f32 * pitch;
                mesh.0.push(Vertex3D {
                    position: [
                        root[0] + way[0] * d,
                        root[1] + way[1] * d,
                        root[2] + way[2] * d + side as f32 * 0.002,
                    ],
                    normal: [1.0, 0.0, 0.0],
                    color: [1.0; 4],
                    uv: [side as f32, step as f32 / (steps - 1) as f32],
                    joints: [0.0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    tangent: [0.0; 4],
                });
            }
        }
        for step in 0..steps - 1 {
            let a = base + 2 * step;
            mesh.1.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }

    fn two_ribbons() -> (Vec<Vertex3D>, Vec<u32>) {
        let mut mesh = Default::default();
        ribbon(&mut mesh, [0.0; 3], [0.0, -1.0, 0.0], 5, 0.01);
        ribbon(&mut mesh, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 3, 0.03);
        mesh
    }

    #[test]
    fn each_ribbon_gets_a_row_with_the_metres_along_it() {
        let (vertices, indices) = two_ribbons();
        let rows = analyze(&vertices, &indices).expect("two ribbons");
        assert_eq!(rows.rows, 2);
        assert!((rows.longest - 0.06).abs() < 1e-6, "{}", rows.longest);
        assert!((rows.lengths[0] - 0.04).abs() < 1e-6 && rows.lengths[1] == rows.longest);
        for i in 0..10 {
            let [row, at] = rows.coords[i];
            assert_eq!(row, 0.0);
            assert!((at - (i / 2) as f32 * 0.01).abs() < 1e-6);
        }
        for i in 10..16 {
            let [row, at] = rows.coords[i];
            assert_eq!(row, 1.0);
            assert!((at - ((i - 10) / 2) as f32 * 0.03).abs() < 1e-6);
        }
    }

    /// The way along the hair as the scene shader has it from a tangent (`set_strand_flow`).
    fn along(vertex: &Vertex3D, tangent: [f32; 4]) -> [f32; 3] {
        cross(vertex.normal, [tangent[0], tangent[1], tangent[2]]).map(|v| tangent[3] * v)
    }

    #[test]
    fn tangents_run_across_and_give_the_way_along() {
        let (mut vertices, indices) = two_ribbons();
        // The first ribbon turns from down to sideways at its middle step.
        for i in 6..10 {
            let past = (i / 2 - 2) as f32 * 0.01;
            vertices[i].position[1] = -0.02;
            vertices[i].position[2] = (i % 2) as f32 * 0.002;
            vertices[i].position[0] = 0.0;
            vertices[i].position[2] += past;
        }
        // The second has a normal its way lies across.
        for vertex in &mut vertices[10..] {
            vertex.normal = [0.0, 1.0, 0.0];
        }
        let tangents = analyze(&vertices, &indices).expect("two ribbons").tangents;
        let near = |a: [f32; 3], b: [f32; 3]| length(sub(a, b)) < 1e-4;
        for i in [0, 1, 2, 3] {
            assert!(near(along(&vertices[i], tangents[i]), [0.0, -1.0, 0.0]));
            assert!(
                tangents[i][2] > 0.999,
                "from low u to high: {:?}",
                tangents[i]
            );
        }
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert!(near(along(&vertices[4], tangents[4]), [0.0, -half, half]));
        for i in [6, 8] {
            assert!(near(along(&vertices[i], tangents[i]), [0.0, 0.0, 1.0]));
        }
        for i in 10..16 {
            assert!(near(along(&vertices[i], tangents[i]), [1.0, 0.0, 0.0]));
            assert!(
                tangents[i][2] > 0.999,
                "from low u to high: {:?}",
                tangents[i]
            );
        }
    }

    #[test]
    fn the_order_of_the_triangles_changes_nothing() {
        let (vertices, indices) = two_ribbons();
        let mut turned: Vec<u32> = indices.chunks_exact(3).rev().flatten().copied().collect();
        turned.rotate_left(3);
        assert_eq!(analyze(&vertices, &turned), analyze(&vertices, &indices));
    }

    /// To stderr past the test harness, so CI logs show it.
    fn say(line: &str) {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "strand loose: {line}");
    }

    /// `two_ribbons` with vertices no triangle uses before, between and after the ribbons' own:
    /// an odd number of them, with values that would each be refused or count as a longer strand.
    fn loose_ribbons() -> (Vec<Vertex3D>, Vec<u32>, Vec<usize>) {
        let (vertices, indices) = two_ribbons();
        let mut stray = vertices[0];
        stray.position = [9.0, 9.0, 9.0];
        let mut no_number = stray;
        no_number.position[0] = f32::NAN;
        no_number.uv = [f32::NAN; 2];
        let mut loose = vec![stray, no_number];
        loose.extend(&vertices[..10]);
        loose.extend([stray, vertices[0], no_number]);
        loose.extend(&vertices[10..]);
        loose.extend([stray, stray]);
        // where the clean mesh's vertices went
        let at: Vec<usize> = (2..12).chain(15..21).collect();
        let indices = indices.iter().map(|&i| at[i as usize] as u32).collect();
        (loose, indices, at)
    }

    #[test]
    fn vertices_no_triangle_uses_change_nothing() {
        let (vertices, indices) = two_ribbons();
        let clean = analyze(&vertices, &indices).expect("two ribbons");
        let (loose, loose_indices, at) = loose_ribbons();
        assert_eq!(loose.len(), vertices.len() + 7);
        let rows = analyze(&loose, &loose_indices).expect("two ribbons and loose vertices");
        assert_eq!(rows.rows, clean.rows);
        assert_eq!(rows.longest, clean.longest);
        assert_eq!(rows.lengths, clean.lengths);
        assert_eq!(rows.coords.len(), loose.len());
        assert_eq!(rows.tangents.len(), loose.len());
        assert_eq!(rows.turns.len(), loose.len());
        for i in 0..loose.len() {
            match at.iter().position(|&to| to == i) {
                Some(from) => {
                    assert_eq!(rows.coords[i], clean.coords[from]);
                    assert_eq!(rows.tangents[i], clean.tangents[from]);
                    assert_eq!(rows.turns[i], clean.turns[from]);
                }
                None => {
                    assert_eq!(rows.coords[i], [0.0; 2]);
                    assert_eq!(rows.tangents[i], [0.0; 4]);
                    assert!(rows.turns[i].iter().all(|x| x.is_finite()));
                }
            }
        }
        // A tangent on an unused vertex does not keep the ribbons from getting theirs.
        let mut filled = loose.clone();
        filled[0].tangent = [1.0, 0.0, 0.0, 1.0];
        rows.fill_tangents(&mut filled);
        for &to in &at {
            assert_eq!(filled[to].tangent, rows.tangents[to]);
            assert_ne!(filled[to].tangent, [0.0; 4]);
        }
        // The same steps, with the corners' new numbers.
        assert!(!clean.steps.is_empty());
        let moved: Vec<_> = (clean.steps.iter())
            .map(|&step| {
                // (its six corners come first)
                let mut words: [u32; 9] = bytemuck::cast(step);
                for corner in &mut words[..6] {
                    *corner = at[*corner as usize] as u32;
                }
                bytemuck::cast::<_, super::super::strand_faces::Step>(words)
            })
            .collect();
        assert_eq!(rows.steps, moved);
        assert!(starts_with_ribbons(
            loose.len(),
            |i| loose[i].uv,
            &loose_indices
        ));
        say(&format!(
            "{} vertices, 7 of them in no triangle: {} rows and {} steps as without them",
            loose.len(),
            rows.rows,
            rows.steps.len()
        ));
    }

    #[test]
    fn each_cause_is_told() {
        let (vertices, indices) = two_ribbons();
        let told = |vertices: &[Vertex3D], indices: &[u32], why: Refusal| {
            assert_eq!(analyze(vertices, indices), Err(why));
            say(&format!("{why:?}: {why}"));
        };
        told(&[], &[], Refusal::Empty);
        told(&vertices, &[], Refusal::Empty);
        told(&vertices, &[0, 1], Refusal::NotTriangles { indices: 2 });
        told(&vertices, &[0, 1, 99], Refusal::IndexPastEnd { index: 99 });
        let mut no_number = vertices.clone();
        no_number[3].position[1] = f32::INFINITY;
        told(&no_number, &indices, Refusal::NotFinite { vertex: 3 });
        // A third vertex on the second ribbon's last step.
        let mut odd = vertices.clone();
        odd.push(vertices[15]);
        let mut with_odd = indices.clone();
        with_odd.extend([14, 15, 16]);
        let size = Refusal::RibbonSize {
            ribbon: 1,
            vertex: 10,
            vertices: 7,
        };
        told(&odd, &with_odd, size);
        // Both sides of a step with the same u: a tube or a card, not a ribbon.
        let mut narrow = vertices.clone();
        narrow[1].uv[0] = 0.0;
        let one_side = Refusal::OneSide {
            ribbon: 0,
            vertex: 0,
        };
        told(&narrow, &indices, one_side);
        // Two ribbons joined into one piece.
        let mut joined = indices.clone();
        joined.extend([0, 1, 10]);
        let same_v = Refusal::SameV {
            ribbon: 0,
            vertex: 10,
        };
        told(&vertices, &joined, same_v);
        let mut dot = vertices.clone();
        for vertex in &mut dot[10..] {
            vertex.position = [1.0, 0.0, 0.0];
        }
        told(&dot, &indices, Refusal::NoLength { ribbon: 1 });
        // A triangle across two steps.
        let mut skips = indices.clone();
        skips.extend([0, 1, 4]);
        let triangle = indices.len() / 3;
        told(&vertices, &skips, Refusal::AcrossSteps { triangle });
    }

    #[test]
    fn the_line_names_the_model_and_the_cause() {
        let why = Refusal::NoLength { ribbon: 3 };
        let handle = 7.0f64.to_bits();
        let named = unlit_line("hair_fringe", Some("groom.glb"), handle, 2, why);
        assert_eq!(
            named,
            "bloom: hair `hair_fringe` of model `groom.glb` (handle 7, mesh 2) is not made of \
             ribbons two vertices wide: it is lit per pixel, because ribbon 3 has no length \
             (strand_rows.rs)"
        );
        let unnamed = unlit_line("hair_fringe", None, handle, 2, why);
        assert_eq!(
            unnamed,
            "bloom: hair `hair_fringe` of model handle 7 (mesh 2) is not made of ribbons two \
             vertices wide: it is lit per pixel, because ribbon 3 has no length (strand_rows.rs)"
        );
        say(&named);
        say(&unnamed);
    }

    #[test]
    fn the_quick_look_refuses_no_ribbons() {
        let look = |vertices: &[Vertex3D], indices: &[u32]| {
            starts_with_ribbons(vertices.len(), |i| vertices[i].uv, indices)
        };
        let (vertices, mut indices) = two_ribbons();
        assert!(look(&vertices, &indices));
        // A triangle without an area, which `analyze` takes.
        indices.splice(0..0, [0, 0, 2]);
        assert!(analyze(&vertices, &indices).is_ok());
        assert!(look(&vertices, &indices));
        // A card three vertices wide.
        let mut card = vertices.clone();
        for (i, vertex) in card.iter_mut().enumerate() {
            vertex.uv = [(i % 3) as f32 * 0.5, (i / 3) as f32 * 0.25];
        }
        assert!(!look(&card, &[0, 1, 3, 1, 4, 3]));
        assert!(!look(&vertices, &[0, 1, 99]));
        assert!(!look(&[], &[]));
    }
}
