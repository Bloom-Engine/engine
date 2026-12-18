//! Keep centres in file vertex order until each placement has its final vertices.
use super::{bake, primitive, skeleton, MeshData, ModelPrimitiveSource};
use crate::models_cor::{self, Centers, Mesh, Vertex};
use gltf::Semantic;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{atomic::AtomicBool, Arc};

#[cfg(test)]
thread_local! {
    pub(super) static FALLBACKS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}

fn enabled(skin: &gltf::Skin<'_>) -> bool {
    let Some(raw) = skin.extras() else {
        return false;
    };
    if !raw.get().contains("bloomCenterOfRotation") && !raw.get().contains('\\') {
        return false;
    }
    let Ok(extras) = serde_json::from_str::<serde_json::Value>(raw.get()) else {
        return false;
    };
    match extras.get("bloomCenterOfRotation") {
        Some(serde_json::Value::Bool(flag)) => *flag,
        None => false,
        _ => {
            log::warn!(
                "skin {}: bloomCenterOfRotation must be a boolean",
                skin.index()
            );
            false
        }
    }
}

fn skinned(p: &gltf::Primitive<'_>) -> bool {
    p.get(&Semantic::Joints(0)).is_some() && p.get(&Semantic::Weights(0)).is_some()
}

fn indices<'a, 'b, F>(
    p: &gltf::Primitive<'a>,
    reader: &gltf::mesh::Reader<'a, 'b, F>,
    count: usize,
) -> Option<Vec<u32>>
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'b [u8]>,
{
    let listed = if p.indices().is_some() {
        reader.read_indices()?.into_u32().collect()
    } else {
        (0..count as u32).collect()
    };
    Some(primitive::triangles(p.mode(), listed).unwrap_or_default())
}

fn multiple<T: PartialEq>(joints: [T; 4], weights: [f32; 4]) -> bool {
    let mut active = joints
        .into_iter()
        .zip(weights)
        .filter(|(_, w)| w.is_finite() && *w > 0.0);
    active
        .next()
        .is_some_and(|(first, _)| active.any(|(j, _)| j != first))
}

/// Only exceptional multi-joint vertices need an explicit fallback marker in a GLB.
pub struct CorPrimitive {
    pub mesh: usize,
    pub primitive: usize,
    pub positions: Vec<[f32; 3]>,
    pub linear_exceptions: Vec<usize>,
}

// Work in the file's bind units and skin-local numbering. A uniform scale
// and a renaming of joints commute with the integration.
fn compute(
    mesh: &gltf::Mesh<'_>,
    buffers: &[Cow<[u8]>],
    cook: bool,
    cancel: &AtomicBool,
) -> Option<Vec<CorPrimitive>> {
    let mut input = Mesh::default();
    let mut ranges = Vec::new();
    for p in mesh.primitives().filter(skinned) {
        let reader = p.reader(|b| buffers.get(b.index()).map(|v| v.as_ref()));
        let positions = reader.read_positions()?;
        let n = positions.len();
        let (joints, weights) = primitive::bones(&reader);
        let (joints, weights) = (joints?, weights?);
        if joints.len() != n || weights.len() != n {
            return None;
        }
        let start = input.vertices.len();
        let end = start.checked_add(n)?;
        u32::try_from(end).ok()?;
        ranges.push((p.index(), start..end));
        for (i, position) in positions.enumerate() {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            if !position.iter().all(|x| x.is_finite()) {
                return None;
            }
            input.vertices.push(Vertex {
                position,
                influences: std::array::from_fn(|k| (joints[i][k], weights[i][k])),
            });
        }
        for tri in indices(&p, &reader, n)?.chunks_exact(3) {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            if tri.iter().all(|&i| (i as usize) < n) {
                input
                    .triangles
                    .push(std::array::from_fn(|k| start as u32 + tri[k]));
            }
        }
    }
    let solved = if cook {
        Arc::new(models_cor::solve(&input))
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            models_cor::cache::load(&input, cancel)?
        }
        #[cfg(target_arch = "wasm32")]
        {
            Arc::new(models_cor::solve(&input))
        }
    };
    Some(
        ranges
            .into_iter()
            .map(|(primitive, range)| {
                let linear_exceptions = solved.linear[range.clone()]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &linear)| {
                        if !linear {
                            return None;
                        }
                        let pairs = input.vertices[range.start + i].influences;
                        multiple(pairs.map(|p| p.0), pairs.map(|p| p.1)).then_some(i)
                    })
                    .collect();
                CorPrimitive {
                    mesh: mesh.index(),
                    primitive,
                    positions: solved.positions[range].to_vec(),
                    linear_exceptions,
                }
            })
            .collect(),
    )
}

/// Solve in source order so the cooker can append attributes without rewriting geometry.
pub fn cook_cor(gltf: &gltf::Gltf, bin: &[u8], all: bool) -> Result<Vec<CorPrimitive>, String> {
    let selected: HashSet<_> = gltf
        .nodes()
        .filter_map(|node| {
            let skin = node.skin()?;
            (all || enabled(&skin)).then_some(node.mesh()?.index())
        })
        .collect();
    if selected.is_empty() {
        return Ok(Vec::new());
    }
    if !matches!(
        gltf.buffers().next().map(|b| b.source()),
        Some(gltf::buffer::Source::Bin)
    ) {
        return Err("CoR output requires an embedded first buffer".into());
    }
    let buffers = super::take_buffers(&mut gltf.clone(), Some(bin), None, None, true)
        .ok_or("CoR cooking requires embedded or inline buffers")?;
    let mut result = Vec::new();
    for mesh in gltf.meshes().filter(|m| selected.contains(&m.index())) {
        let streams = compute(&mesh, &buffers, true, &AtomicBool::new(false))
            .ok_or_else(|| format!("invalid skin data in mesh {}", mesh.index()))?;
        result.extend(streams);
    }
    Ok(result)
}

fn stored(mesh: usize, p: &gltf::Primitive<'_>, buffers: &[Cow<[u8]>]) -> Option<CorPrimitive> {
    use gltf::accessor::{DataType, Dimensions, Iter};
    let a = p.get(&Semantic::Extras("BLOOM_COR_CENTER".into()))?;
    let n = p.get(&Semantic::Positions)?.count();
    if a.count() != n
        || n == 0
        || a.data_type() != DataType::F32
        || a.dimensions() != Dimensions::Vec3
        || a.normalized()
    {
        return None;
    }
    let mut linear_exceptions = Vec::new();
    if let Some(raw) = a.extras() {
        let extras: serde_json::Value = serde_json::from_str(raw.get()).ok()?;
        if let Some(list) = extras.get("bloomCorLinear") {
            for id in list.as_array()? {
                let i = usize::try_from(id.as_u64()?).ok()?;
                if i >= n {
                    return None;
                }
                linear_exceptions.push(i);
            }
        }
    }
    let positions: Vec<_> =
        Iter::<[f32; 3]>::new(a, |b| buffers.get(b.index()).map(|v| v.as_ref()))?.collect();
    if positions.len() != n || !positions.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    Some(CorPrimitive {
        mesh,
        primitive: p.index(),
        positions,
        linear_exceptions,
    })
}

fn streams(
    mesh: &gltf::Mesh<'_>,
    buffers: &[Cow<[u8]>],
    cancel: &AtomicBool,
) -> Option<HashMap<usize, CorPrimitive>> {
    let mut streams = HashMap::new();
    let mut missing = false;
    for p in mesh.primitives().filter(skinned) {
        if let Some(stream) = stored(mesh.index(), &p, buffers) {
            streams.insert(p.index(), stream);
        } else {
            missing = true;
        }
    }
    if missing {
        // Missing primitives still integrate over neighbours with stored centres.
        #[cfg(test)]
        FALLBACKS.with(|n| n.set(n.get() + 1));
        let fallback = || compute(mesh, buffers, false, cancel);
        #[cfg(not(target_arch = "wasm32"))]
        let solved = std::thread::scope(|scope| scope.spawn(fallback).join().unwrap())?;
        #[cfg(target_arch = "wasm32")]
        let solved = fallback()?;
        for stream in solved {
            streams.entry(stream.primitive).or_insert(stream);
        }
    }
    Some(streams)
}

pub(super) struct Skins(HashSet<usize>);

impl Skins {
    pub(super) fn new(gltf: &gltf::Gltf) -> Self {
        Self(gltf.skins().filter(enabled).map(|s| s.index()).collect())
    }

    pub(super) fn uses_mesh(&self, gltf: &gltf::Gltf, mesh: usize) -> bool {
        !self.0.is_empty()
            && gltf.nodes().any(|n| {
                n.mesh().is_some_and(|m| m.index() == mesh)
                    && n.skin().is_some_and(|s| self.0.contains(&s.index()))
            })
    }

    pub(super) fn attach(
        &self,
        gltf: &gltf::Gltf,
        buffers: &[Cow<[u8]>],
        bones: &skeleton::Layout,
        sources: &[Option<ModelPrimitiveSource>],
        meshes: &mut [Arc<MeshData>],
        scale: f32,
        cancel: &AtomicBool,
    ) -> Option<()> {
        let flags = &self.0;
        if flags.is_empty() {
            return Some(());
        }
        let nodes: Vec<_> = gltf.nodes().map(|n| n.skin().map(|s| s.index())).collect();
        let placements = bake::selected_scene_instances(gltf);
        let mut by_mesh = vec![Vec::new(); placements.len()];
        for (i, src) in sources.iter().enumerate() {
            let Some(src) = src else { continue };
            let m = src.mesh_index as usize;
            let skin = placements[m]
                .get(src.placement_index as usize)
                .map(|p| nodes[p.node])
                .unwrap_or(bones.mesh_skins[m]);
            if let Some(skin) = skin {
                by_mesh[m].push((i, src.primitive_index as usize, skin));
            }
        }
        for mesh in gltf.meshes() {
            let m = mesh.index();
            let instances = &by_mesh[m];
            if !instances.iter().any(|(_, _, s)| flags.contains(s)) {
                continue;
            }
            let streams = streams(&mesh, buffers, cancel)?;
            let mut expanded = HashMap::new();
            for &(i, primitive, skin) in instances {
                let Some(stream) = streams.get(&primitive) else {
                    continue;
                };
                let data = Arc::make_mut(&mut meshes[i]);
                // The ordinary importer numbered this mesh for its first skin.
                if Some(skin) != bones.mesh_skins[m] {
                    let table = &bones.skins[skin];
                    let remap: HashMap<_, _> = bones.skins[bones.mesh_skins[m]?]
                        .iter()
                        .copied()
                        .zip(table.iter().copied())
                        .collect();
                    let mut vertices = data.vertices.to_vertices();
                    for v in &mut vertices {
                        v.joints = v
                            .joints
                            .map(|j| remap.get(&(j as usize)).map_or(j, |&k| k as f32));
                    }
                    data.vertices = vertices.into();
                }
                if !flags.contains(&skin) {
                    continue;
                }
                if let Some(centers) = expanded.get(&primitive) {
                    data.vertices.cor = Some(Arc::clone(centers));
                    continue;
                }
                let p = mesh.primitives().nth(primitive)?;
                let centers = Arc::new(expand(stream, &p, buffers, &data.vertices, scale)?);
                data.vertices.cor = Some(Arc::clone(&centers));
                expanded.insert(primitive, centers);
            }
        }
        // Cache hits must also match bytes stored outside the document.
        let mut external = Vec::new();
        for b in gltf.buffers() {
            if let gltf::buffer::Source::Uri(uri) = b.source() {
                if !uri.starts_with("data:") {
                    external.push((
                        uri.to_owned(),
                        crate::models::source_cache::fingerprint(&buffers[b.index()]),
                    ));
                }
            }
        }
        if !external.is_empty() {
            Arc::make_mut(meshes.first_mut()?).vertices.external_buffers = Some(Arc::new(external));
        }
        Some(())
    }
}

// The geometry reader duplicates corners for flat normals. Duplicate their
// centres in the same order, after integrating each source triangle once.
fn expand(
    stream: &CorPrimitive,
    p: &gltf::Primitive<'_>,
    buffers: &[Cow<[u8]>],
    vertices: &crate::models::VertexStore,
    scale: f32,
) -> Option<Centers> {
    let n = stream.positions.len();
    let mut exceptional = vec![false; n];
    for &id in &stream.linear_exceptions {
        exceptional[id] = true;
    }
    let order = if p.get(&Semantic::Normals).is_none() {
        let reader = p.reader(|b| buffers.get(b.index()).map(|v| v.as_ref()));
        indices(p, &reader, n)?
            .chunks_exact(3)
            .filter(|t| t.iter().all(|&i| (i as usize) < n))
            .flatten()
            .copied()
            .collect::<Vec<_>>()
    } else {
        (0..n as u32).collect()
    };
    if order.len() != vertices.len() {
        return None;
    }
    let (positions, linear) = order
        .into_iter()
        .enumerate()
        .map(|(i, src)| {
            let w = vertices.weight(i);
            let mut center = stream.positions[src as usize];
            if w.iter().sum::<f32>() > 0.01 && (scale - 1.0).abs() > 0.01 {
                center = center.map(|x| x * scale);
            }
            (
                center,
                exceptional[src as usize] || !multiple(vertices.joint(i), w),
            )
        })
        .unzip();
    Some(Centers { positions, linear })
}
