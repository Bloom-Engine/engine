//! `bloom-cook world-tiles`: cut a level GLB into streaming tiles.
//!
//! A level authored as one GLB (one mesh per material, each spanning the
//! whole map) cannot be loaded, culled or dropped by place. This command cuts
//! it on a grid in the XZ plane into one GLB per tile, and writes for each
//! tile a *far stand-in*: the same materials on simplified meshes, for the
//! engine's world streamer (`native/shared/src/world_stream`) to show while
//! the tile's full detail is not resident.
//!
//! * A triangle belongs to the cell its centroid lies in, so every triangle
//!   is in exactly one tile and neighbouring tiles neither overlap nor gap.
//! * Inside `--region` the cells are `--tile` metres; what lies outside is
//!   *horizon*: cut on the coarser `--horizon-tile` grid and written once,
//!   as authored (nothing is simplified that the author already made light).
//! * Images are copied byte for byte with their `extras` (the content hashes
//!   the engine shares textures by), so a material used by forty tiles is
//!   still one texture in memory, and a stand-in adds no texture at all.
//! * The stand-in: parts smaller than `--far-min-size` are dropped (opaque
//!   materials), alpha-tested foliage is thinned to `--far-foliage` of its
//!   cards with the kept ones enlarged to hold the coverage, and what remains
//!   is simplified by meshoptimizer to a positional error of `--far-error`
//!   metres. `--skirt D` hangs a strip D metres down from every open border
//!   (terrain: it closes the crack between a full tile and a simplified
//!   neighbour).
//! * `<prefix>.tiles.json` lists every tile with its box, files and counts.
//!
//! Node transforms must be identity (a level builder bakes them); anything
//! but indexed triangle lists is rejected. Skins, morph targets and
//! animations do not belong in a level tile and are refused.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use meshopt::{SimplifyOptions, VertexDataAdapter};
use serde_json::{json, Map, Value};

const GLB_MAGIC: u32 = 0x4654_6C67;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

#[derive(Clone, Debug)]
struct Options {
    tile: f32,
    origin: [f32; 2],
    region: Option<[f32; 4]>,
    horizon_tile: f32,
    far_error: f32,
    far_min_size: f32,
    far_foliage: f32,
    skirt: f32,
    no_shadow: Vec<String>,
}

fn parse_options(flags: &[String]) -> Result<Options, String> {
    let mut options = Options {
        tile: 64.0,
        origin: [0.0, 0.0],
        region: None,
        horizon_tile: 512.0,
        far_error: 0.15,
        far_min_size: 0.6,
        far_foliage: 0.5,
        skirt: 0.0,
        no_shadow: Vec::new(),
    };
    let mut at = 0usize;
    let number = |flags: &[String], at: usize| -> Result<f32, String> {
        flags
            .get(at)
            .and_then(|value| value.parse::<f32>().ok())
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("{} needs a number", flags[at - 1]))
    };
    while at < flags.len() {
        match flags[at].as_str() {
            "--tile" => {
                options.tile = number(flags, at + 1)?;
                at += 2;
            }
            "--horizon-tile" => {
                options.horizon_tile = number(flags, at + 1)?;
                at += 2;
            }
            "--far-error" => {
                options.far_error = number(flags, at + 1)?;
                at += 2;
            }
            "--far-min-size" => {
                options.far_min_size = number(flags, at + 1)?;
                at += 2;
            }
            "--far-foliage" => {
                options.far_foliage = number(flags, at + 1)?;
                at += 2;
            }
            "--skirt" => {
                options.skirt = number(flags, at + 1)?;
                at += 2;
            }
            "--origin" => {
                options.origin = [number(flags, at + 1)?, number(flags, at + 2)?];
                at += 3;
            }
            "--region" => {
                options.region = Some([
                    number(flags, at + 1)?,
                    number(flags, at + 2)?,
                    number(flags, at + 3)?,
                    number(flags, at + 4)?,
                ]);
                at += 5;
            }
            "--no-shadow" => {
                let names = flags.get(at + 1).ok_or("--no-shadow needs a list")?;
                options.no_shadow = names.split(',').map(str::to_string).collect();
                at += 2;
            }
            other => return Err(format!("unknown world-tiles option {other}")),
        }
    }
    if options.tile.is_nan()
        || options.tile <= 0.0
        || options.horizon_tile.is_nan()
        || options.horizon_tile <= 0.0
    {
        return Err("tile sizes must be positive".to_string());
    }
    if !(options.far_foliage > 0.0 && options.far_foliage <= 1.0) {
        return Err("--far-foliage is a fraction in (0, 1]".to_string());
    }
    Ok(options)
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn split_glb(data: &[u8]) -> Result<(Value, &[u8]), String> {
    if read_u32(data, 0) != Some(GLB_MAGIC) || read_u32(data, 4) != Some(2) {
        return Err("not a glTF 2.0 binary (.glb)".to_string());
    }
    let mut json = None;
    let mut bin: Option<&[u8]> = None;
    let mut at = 12usize;
    while let (Some(length), Some(kind)) = (read_u32(data, at), read_u32(data, at + 4)) {
        let end = at + 8 + length as usize;
        let body = data.get(at + 8..end).ok_or("truncated GLB chunk")?;
        match kind {
            CHUNK_JSON if json.is_none() => {
                json = Some(serde_json::from_slice::<Value>(body).map_err(|e| e.to_string())?)
            }
            CHUNK_BIN if bin.is_none() => bin = Some(body),
            _ => {}
        }
        at = end.next_multiple_of(4);
    }
    Ok((json.ok_or("GLB has no JSON chunk")?, bin.unwrap_or(&[])))
}

/// One vertex attribute other than the position, kept as the bytes it had.
#[derive(Clone)]
struct Attribute {
    name: String,
    component_type: u64,
    kind: String,
    normalized: bool,
    element_bytes: usize,
    data: Vec<u8>,
}

impl Attribute {
    fn components(&self) -> usize {
        match self.kind.as_str() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 0,
        }
    }
    /// Component `c` of vertex `v` as a float (normalized integers to 0..1).
    fn float(&self, v: usize, c: usize) -> f32 {
        let size = self.element_bytes / self.components().max(1);
        let at = v * self.element_bytes + c * size;
        match self.component_type {
            5126 => f32::from_le_bytes(self.data[at..at + 4].try_into().unwrap()),
            5123 => {
                let value = u16::from_le_bytes(self.data[at..at + 2].try_into().unwrap()) as f32;
                if self.normalized {
                    value / 65535.0
                } else {
                    value
                }
            }
            5121 => {
                let value = self.data[at] as f32;
                if self.normalized {
                    value / 255.0
                } else {
                    value
                }
            }
            _ => 0.0,
        }
    }
    fn like(&self) -> Attribute {
        Attribute {
            name: self.name.clone(),
            component_type: self.component_type,
            kind: self.kind.clone(),
            normalized: self.normalized,
            element_bytes: self.element_bytes,
            data: Vec::new(),
        }
    }
}

/// One primitive: of the source, or the part of one that fell in a cell.
#[derive(Clone)]
struct Part {
    name: String,
    material: Option<usize>,
    cast_shadow: bool,
    positions: Vec<[f32; 3]>,
    attributes: Vec<Attribute>,
    indices: Vec<u32>,
}

impl Part {
    fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
    fn empty_like(&self) -> Part {
        Part {
            name: self.name.clone(),
            material: self.material,
            cast_shadow: self.cast_shadow,
            positions: Vec::new(),
            attributes: self.attributes.iter().map(Attribute::like).collect(),
            indices: Vec::new(),
        }
    }
    /// The triangles `keep` selects, with only the vertices they use.
    fn subset(&self, keep: impl Fn(usize) -> bool) -> Part {
        let mut out = self.empty_like();
        let mut remap: Vec<u32> = vec![u32::MAX; self.positions.len()];
        for triangle in 0..self.triangles() {
            if !keep(triangle) {
                continue;
            }
            for corner in 0..3 {
                let v = self.indices[triangle * 3 + corner] as usize;
                if remap[v] == u32::MAX {
                    remap[v] = out.positions.len() as u32;
                    out.positions.push(self.positions[v]);
                    for (to, from) in out.attributes.iter_mut().zip(&self.attributes) {
                        let at = v * from.element_bytes;
                        to.data
                            .extend_from_slice(&from.data[at..at + from.element_bytes]);
                    }
                }
                out.indices.push(remap[v]);
            }
        }
        out
    }
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in &self.positions {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        (lo, hi)
    }
    fn push_vertex_copy(&mut self, v: usize, position: [f32; 3]) -> u32 {
        let index = self.positions.len() as u32;
        self.positions.push(position);
        for attribute in &mut self.attributes {
            let at = v * attribute.element_bytes;
            let bytes = attribute.data[at..at + attribute.element_bytes].to_vec();
            attribute.data.extend_from_slice(&bytes);
        }
        index
    }
}

/// The bytes of an accessor with its component type, type name, normalized flag, count and stride.
type AccessorBytes<'a> = (&'a [u8], u64, String, bool, usize, usize);

fn accessor_bytes<'a>(
    root: &Value,
    bin: &'a [u8],
    accessor: usize,
) -> Result<AccessorBytes<'a>, String> {
    let accessor = root
        .get("accessors")
        .and_then(|a| a.get(accessor))
        .ok_or("accessor index out of range")?;
    if accessor.get("sparse").is_some() {
        return Err("sparse accessors are not supported in level tiles".to_string());
    }
    let component_type = accessor
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or("accessor without componentType")?;
    let kind = accessor
        .get("type")
        .and_then(Value::as_str)
        .ok_or("accessor without type")?
        .to_string();
    let count = accessor.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
    let normalized = accessor
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let component_bytes = match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => return Err(format!("unsupported component type {other}")),
    };
    let components = match kind.as_str() {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => return Err(format!("unsupported accessor type {other}")),
    };
    let element = component_bytes * components;
    let view_index = accessor
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or("accessor without a buffer view")? as usize;
    let view = root
        .get("bufferViews")
        .and_then(|v| v.get(view_index))
        .ok_or("buffer view index out of range")?;
    let stride = view
        .get("byteStride")
        .and_then(Value::as_u64)
        .map_or(element, |s| s as usize);
    if stride != element {
        return Err("interleaved buffer views are not supported in level tiles".to_string());
    }
    let offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize
        + accessor
            .get("byteOffset")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
    let bytes = bin
        .get(offset..offset + count * element)
        .ok_or("accessor lies outside the binary chunk")?;
    Ok((bytes, component_type, kind, normalized, element, count))
}

fn node_is_identity(node: &Value) -> bool {
    let near = |value: &Value, want: &[f64]| {
        value.as_array().is_none_or(|array| {
            array.len() == want.len()
                && array
                    .iter()
                    .zip(want)
                    .all(|(v, w)| (v.as_f64().unwrap_or(f64::NAN) - w).abs() < 1e-6)
        })
    };
    let identity = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    node.get("matrix").is_none_or(|m| near(m, &identity))
        && node
            .get("translation")
            .is_none_or(|t| near(t, &[0.0, 0.0, 0.0]))
        && node
            .get("rotation")
            .is_none_or(|r| near(r, &[0.0, 0.0, 0.0, 1.0]))
        && node.get("scale").is_none_or(|s| near(s, &[1.0, 1.0, 1.0]))
}

fn read_parts(root: &Value, bin: &[u8], options: &Options) -> Result<Vec<Part>, String> {
    if root
        .get("skins")
        .and_then(Value::as_array)
        .is_some_and(|skins| !skins.is_empty())
    {
        return Err("a level tile source may not carry skins".to_string());
    }
    let mut parts = Vec::new();
    let nodes = root
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or("GLB has no nodes")?;
    for node in nodes {
        let Some(mesh_index) = node.get("mesh").and_then(Value::as_u64) else {
            continue;
        };
        if !node_is_identity(node) {
            return Err(format!(
                "node {:?} has a transform: bake transforms before cutting tiles",
                node.get("name")
            ));
        }
        let mesh = root
            .get("meshes")
            .and_then(|m| m.get(mesh_index as usize))
            .ok_or("mesh index out of range")?;
        let name = mesh
            .get("name")
            .or_else(|| node.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("mesh")
            .to_string();
        let authored_shadow = node
            .get("extras")
            .and_then(|extras| extras.get("BLOOM_cast_shadow"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let cast_shadow = authored_shadow && !options.no_shadow.iter().any(|n| n == &name);
        for primitive in mesh
            .get("primitives")
            .and_then(Value::as_array)
            .ok_or("mesh without primitives")?
        {
            if primitive.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                return Err(format!("mesh {name}: only triangle lists can be cut"));
            }
            if primitive.get("targets").is_some() {
                return Err(format!(
                    "mesh {name}: morph targets do not belong in a tile"
                ));
            }
            let attributes = primitive
                .get("attributes")
                .and_then(Value::as_object)
                .ok_or("primitive without attributes")?;
            let position = attributes
                .get("POSITION")
                .and_then(Value::as_u64)
                .ok_or("primitive without POSITION")? as usize;
            let (bytes, component_type, kind, _, _, count) = accessor_bytes(root, bin, position)?;
            if component_type != 5126 || kind != "VEC3" {
                return Err(format!("mesh {name}: POSITION must be float VEC3"));
            }
            let positions: Vec<[f32; 3]> = (0..count)
                .map(|v| {
                    let f = |c: usize| {
                        f32::from_le_bytes(
                            bytes[v * 12 + c * 4..v * 12 + c * 4 + 4]
                                .try_into()
                                .unwrap(),
                        )
                    };
                    [f(0), f(1), f(2)]
                })
                .collect();
            let mut kept = Vec::new();
            for (attribute_name, accessor) in attributes {
                if attribute_name == "POSITION" {
                    continue;
                }
                let (bytes, component_type, kind, normalized, element, attribute_count) =
                    accessor_bytes(root, bin, accessor.as_u64().unwrap_or(u64::MAX) as usize)?;
                if attribute_count != count {
                    return Err(format!(
                        "mesh {name}: attribute {attribute_name} count differs"
                    ));
                }
                kept.push(Attribute {
                    name: attribute_name.clone(),
                    component_type,
                    kind,
                    normalized,
                    element_bytes: element,
                    data: bytes.to_vec(),
                });
            }
            let index_accessor = primitive
                .get("indices")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("mesh {name}: only indexed primitives can be cut"))?;
            let (bytes, component_type, _, _, element, index_count) =
                accessor_bytes(root, bin, index_accessor as usize)?;
            let indices: Vec<u32> = (0..index_count)
                .map(|i| match component_type {
                    5121 => bytes[i] as u32,
                    5123 => u16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap()) as u32,
                    _ => {
                        u32::from_le_bytes(bytes[i * element..i * element + 4].try_into().unwrap())
                    }
                })
                .collect();
            if indices.iter().any(|&i| i as usize >= count) {
                return Err(format!("mesh {name}: an index is out of range"));
            }
            parts.push(Part {
                name: name.clone(),
                material: primitive
                    .get("material")
                    .and_then(Value::as_u64)
                    .map(|m| m as usize),
                cast_shadow,
                positions,
                attributes: kept,
                indices,
            });
        }
    }
    Ok(parts)
}

/// Connected pieces of a part: the component of every triangle, and how many.
/// Vertices at the same place (to a millimetre) are one, so a wall split by
/// texture seams is still one piece.
fn components(part: &Part) -> (Vec<u32>, usize) {
    let mut welded: HashMap<[i64; 3], u32> = HashMap::new();
    let key = |p: &[f32; 3]| {
        [
            (p[0] as f64 * 1000.0).round() as i64,
            (p[1] as f64 * 1000.0).round() as i64,
            (p[2] as f64 * 1000.0).round() as i64,
        ]
    };
    let weld: Vec<u32> = part
        .positions
        .iter()
        .map(|p| {
            let next = welded.len() as u32;
            *welded.entry(key(p)).or_insert(next)
        })
        .collect();
    let mut parent: Vec<u32> = (0..welded.len() as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    for triangle in part.indices.as_chunks::<3>().0.iter() {
        let a = find(&mut parent, weld[triangle[0] as usize]);
        for &corner in &triangle[1..] {
            let b = find(&mut parent, weld[corner as usize]);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut ids: HashMap<u32, u32> = HashMap::new();
    let of_triangle: Vec<u32> = part
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|triangle| {
            let root = find(&mut parent, weld[triangle[0] as usize]);
            let next = ids.len() as u32;
            *ids.entry(root).or_insert(next)
        })
        .collect();
    (of_triangle, ids.len())
}

fn component_boxes(part: &Part, of_triangle: &[u32], count: usize) -> Vec<([f32; 3], [f32; 3])> {
    let mut boxes = vec![([f32::MAX; 3], [f32::MIN; 3]); count];
    for (triangle, &component) in of_triangle.iter().enumerate() {
        let (lo, hi) = &mut boxes[component as usize];
        for corner in 0..3 {
            let p = part.positions[part.indices[triangle * 3 + corner] as usize];
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    boxes
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Alpha-tested cards far away: a fraction of them, each enlarged about its
/// own middle so that the crown covers what it covered.
fn thin_foliage(part: &Part, keep_fraction: f32) -> Part {
    if keep_fraction >= 1.0 {
        return part.clone();
    }
    let (of_triangle, count) = components(part);
    let boxes = component_boxes(part, &of_triangle, count);
    let threshold = (keep_fraction as f64 * u32::MAX as f64) as u32;
    // by where the card is, so the choice does not depend on the cut
    let kept: Vec<bool> = boxes
        .iter()
        .map(|(lo, hi)| {
            let q = |a: usize| (((lo[a] + hi[a]) * 0.5) as f64 * 100.0).round() as i64 as u32;
            hash_u32(q(0) ^ hash_u32(q(1) ^ hash_u32(q(2)))) <= threshold
        })
        .collect();
    let mut out = part.subset(|triangle| kept[of_triangle[triangle] as usize]);
    // enlarge: every kept vertex away from its card's middle
    let (of_triangle, count) = components(&out);
    let boxes = component_boxes(&out, &of_triangle, count);
    let scale = 1.0 / keep_fraction.sqrt();
    let mut component_of_vertex = vec![u32::MAX; out.positions.len()];
    for (triangle, &component) in of_triangle.iter().enumerate() {
        for corner in 0..3 {
            component_of_vertex[out.indices[triangle * 3 + corner] as usize] = component;
        }
    }
    for (v, position) in out.positions.iter_mut().enumerate() {
        let component = component_of_vertex[v];
        if component == u32::MAX {
            continue;
        }
        let (lo, hi) = boxes[component as usize];
        for a in 0..3 {
            let middle = (lo[a] + hi[a]) * 0.5;
            position[a] = middle + (position[a] - middle) * scale;
        }
    }
    out
}

fn drop_small_pieces(part: &Part, min_size: f32) -> Part {
    if min_size.is_nan() || min_size <= 0.0 {
        return part.clone();
    }
    let (of_triangle, count) = components(part);
    let boxes = component_boxes(part, &of_triangle, count);
    let big: Vec<bool> = boxes
        .iter()
        .map(|(lo, hi)| {
            let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() >= min_size
        })
        .collect();
    part.subset(|triangle| big[of_triangle[triangle] as usize])
}

/// Simplify to a positional error of `error` metres; open borders stay where
/// they are when `lock_border` (terrain tiles must meet their neighbours).
fn simplify(part: &Part, error: f32, lock_border: bool) -> Part {
    if part.triangles() < 8 || error.is_nan() || error <= 0.0 {
        return part.clone();
    }
    let position_bytes: Vec<u8> = part
        .positions
        .iter()
        .flat_map(|p| p.iter().flat_map(|c| c.to_le_bytes()))
        .collect();
    let Ok(adapter) = VertexDataAdapter::new(&position_bytes, 12, 0) else {
        return part.clone();
    };
    // what steers the collapses besides the surface: normals a little, texture
    // coordinates a little, vertex colours (terrain material weights) more
    let mut weights: Vec<f32> = Vec::new();
    let mut sources: Vec<(&Attribute, usize)> = Vec::new();
    for attribute in &part.attributes {
        let weight = if attribute.name == "NORMAL" || attribute.name.starts_with("TEXCOORD") {
            0.2
        } else if attribute.name.starts_with("COLOR") {
            0.5
        } else {
            continue;
        };
        for c in 0..attribute.components() {
            if weights.len() < 16 {
                weights.push(weight);
                sources.push((attribute, c));
            }
        }
    }
    let mut options = SimplifyOptions::ErrorAbsolute;
    if lock_border {
        options |= SimplifyOptions::LockBorder;
    }
    let mut reached = 0.0f32;
    let simplified = if weights.is_empty() {
        meshopt::simplify(
            &part.indices,
            &adapter,
            0,
            error,
            options,
            Some(&mut reached),
        )
    } else {
        let mut attributes: Vec<f32> = Vec::with_capacity(part.positions.len() * weights.len());
        for v in 0..part.positions.len() {
            for (attribute, c) in &sources {
                attributes.push(attribute.float(v, *c));
            }
        }
        let locks = vec![false; part.positions.len()];
        meshopt::simplify_with_attributes_and_locks(
            &part.indices,
            &adapter,
            &attributes,
            &weights,
            weights.len() * std::mem::size_of::<f32>(),
            &locks,
            0,
            error,
            options,
            Some(&mut reached),
        )
    };
    if simplified.is_empty() || simplified.len() % 3 != 0 || simplified.len() >= part.indices.len()
    {
        return part.clone();
    }
    let mut whole = part.clone();
    whole.indices = meshopt::optimize_vertex_cache(&simplified, part.positions.len());
    whole.subset(|_| true)
}

type EdgeMap = HashMap<([i64; 3], [i64; 3]), (u32, u32, u32)>;

/// A strip hanging `depth` metres down from every open border edge.
fn add_skirt(part: &mut Part, depth: f32) {
    if depth.is_nan() || depth <= 0.0 || part.indices.is_empty() {
        return;
    }
    let key = |p: &[f32; 3]| {
        [
            (p[0] as f64 * 1000.0).round() as i64,
            (p[1] as f64 * 1000.0).round() as i64,
            (p[2] as f64 * 1000.0).round() as i64,
        ]
    };
    let mut edges: EdgeMap = HashMap::new();
    for triangle in part.indices.as_chunks::<3>().0.iter() {
        for corner in 0..3 {
            let (a, b) = (triangle[corner], triangle[(corner + 1) % 3]);
            let (ka, kb) = (
                key(&part.positions[a as usize]),
                key(&part.positions[b as usize]),
            );
            let ordered = if ka <= kb { (ka, kb) } else { (kb, ka) };
            let entry = edges.entry(ordered).or_insert((a, b, 0));
            entry.2 += 1;
        }
    }
    let mut border: Vec<(u32, u32)> = edges
        .values()
        .filter(|edge| edge.2 == 1)
        .map(|edge| (edge.0, edge.1))
        .collect();
    border.sort_unstable();
    let mut lowered: HashMap<u32, u32> = HashMap::new();
    for (a, b) in border {
        let mut low = |part: &mut Part, v: u32| -> u32 {
            if let Some(&index) = lowered.get(&v) {
                return index;
            }
            let p = part.positions[v as usize];
            let index = part.push_vertex_copy(v as usize, [p[0], p[1] - depth, p[2]]);
            lowered.insert(v, index);
            index
        };
        let (la, lb) = (low(part, a), low(part, b));
        // both windings: the strip is seen from either side of the crack
        part.indices.extend_from_slice(&[a, la, b, b, la, lb]);
        part.indices.extend_from_slice(&[a, b, la, b, lb, la]);
    }
}

fn is_cutout(root: &Value, material: Option<usize>) -> bool {
    material
        .and_then(|m| root.get("materials")?.get(m))
        .and_then(|m| m.get("alphaMode"))
        .and_then(Value::as_str)
        .is_some_and(|mode| mode == "MASK" || mode == "BLEND")
}

fn far_part(root: &Value, part: &Part, options: &Options) -> Part {
    if is_cutout(root, part.material) {
        return thin_foliage(part, options.far_foliage);
    }
    let ground = options.skirt > 0.0;
    let kept = if ground {
        part.clone()
    } else {
        drop_small_pieces(part, options.far_min_size)
    };
    simplify(&kept, options.far_error, ground)
}

fn remap_texture_refs(value: &mut Value, textures: &mut BTreeMap<usize, usize>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                if key.ends_with("Texture") || key.ends_with("texture") {
                    if let Some(index) = child.get("index").and_then(Value::as_u64) {
                        let next = textures.len();
                        let new = *textures.entry(index as usize).or_insert(next);
                        child["index"] = Value::from(new);
                        continue;
                    }
                }
                remap_texture_refs(child, textures);
            }
        }
        Value::Array(array) => {
            for child in array {
                remap_texture_refs(child, textures);
            }
        }
        _ => {}
    }
}

/// A GLB holding `parts`, with the materials, textures, samplers and images
/// of `root` that they use. The images are not in the file: each is named by
/// `uri` (`tex/<content hash>.<ext>`) and its bytes, exactly as they were,
/// go once into `pool`, however many tiles show it. A world of tiles that
/// each carried their textures would hold every texture dozens of times.
fn write_glb(
    root: &Value,
    bin: &[u8],
    parts: &[Part],
    pool: &mut BTreeMap<String, Vec<u8>>,
) -> Result<Vec<u8>, String> {
    let mut out_bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut materials: BTreeMap<usize, usize> = BTreeMap::new();
    let mut push_view = |out_bin: &mut Vec<u8>, bytes: &[u8], target: Option<u32>| -> usize {
        out_bin.resize(out_bin.len().next_multiple_of(4), 0);
        let mut view = json!({"buffer": 0, "byteOffset": out_bin.len(), "byteLength": bytes.len()});
        if let Some(target) = target {
            view["target"] = Value::from(target);
        }
        out_bin.extend_from_slice(bytes);
        views.push(view);
        views.len() - 1
    };
    for part in parts {
        let mut attributes = Map::new();
        let (lo, hi) = part.bounds();
        let position_bytes: Vec<u8> = part
            .positions
            .iter()
            .flat_map(|p| p.iter().flat_map(|c| c.to_le_bytes()))
            .collect();
        let view = push_view(&mut out_bin, &position_bytes, Some(34962));
        accessors.push(json!({
            "bufferView": view, "componentType": 5126, "count": part.positions.len(),
            "type": "VEC3", "min": lo, "max": hi,
        }));
        attributes.insert("POSITION".to_string(), Value::from(accessors.len() - 1));
        for attribute in &part.attributes {
            let view = push_view(&mut out_bin, &attribute.data, Some(34962));
            let mut accessor = json!({
                "bufferView": view, "componentType": attribute.component_type,
                "count": part.positions.len(), "type": attribute.kind,
            });
            if attribute.normalized {
                accessor["normalized"] = Value::from(true);
            }
            accessors.push(accessor);
            attributes.insert(attribute.name.clone(), Value::from(accessors.len() - 1));
        }
        let (index_bytes, component_type): (Vec<u8>, u32) = if part.positions.len() <= 65535 {
            (
                part.indices
                    .iter()
                    .flat_map(|&i| (i as u16).to_le_bytes())
                    .collect(),
                5123,
            )
        } else {
            (
                part.indices.iter().flat_map(|i| i.to_le_bytes()).collect(),
                5125,
            )
        };
        let view = push_view(&mut out_bin, &index_bytes, Some(34963));
        accessors.push(json!({
            "bufferView": view, "componentType": component_type,
            "count": part.indices.len(), "type": "SCALAR",
        }));
        let mut primitive = json!({"attributes": attributes, "indices": accessors.len() - 1});
        if let Some(material) = part.material {
            let next = materials.len();
            primitive["material"] = Value::from(*materials.entry(material).or_insert(next));
        }
        meshes.push(json!({"name": part.name, "primitives": [primitive]}));
        let mut node = json!({"name": part.name, "mesh": meshes.len() - 1});
        if !part.cast_shadow {
            node["extras"] = json!({"BLOOM_cast_shadow": false});
        }
        nodes.push(node);
    }

    // materials in their new order, then the textures, samplers and images they reach
    let mut material_list: Vec<(usize, usize)> = materials.iter().map(|(o, n)| (*n, *o)).collect();
    material_list.sort_unstable();
    let mut textures: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_materials = Vec::new();
    for (_, old) in &material_list {
        let mut material = root
            .get("materials")
            .and_then(|m| m.get(*old))
            .cloned()
            .ok_or("material index out of range")?;
        remap_texture_refs(&mut material, &mut textures);
        out_materials.push(material);
    }
    let mut texture_list: Vec<(usize, usize)> = textures.iter().map(|(o, n)| (*n, *o)).collect();
    texture_list.sort_unstable();
    let mut samplers: BTreeMap<usize, usize> = BTreeMap::new();
    let mut images: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_textures = Vec::new();
    for (_, old) in &texture_list {
        let mut texture = root
            .get("textures")
            .and_then(|t| t.get(*old))
            .cloned()
            .ok_or("texture index out of range")?;
        if let Some(sampler) = texture.get("sampler").and_then(Value::as_u64) {
            let next = samplers.len();
            texture["sampler"] = Value::from(*samplers.entry(sampler as usize).or_insert(next));
        }
        let mut remap_source = |holder: &mut Value| {
            if let Some(source) = holder.get("source").and_then(Value::as_u64) {
                let next = images.len();
                holder["source"] = Value::from(*images.entry(source as usize).or_insert(next));
            }
        };
        remap_source(&mut texture);
        if let Some(extensions) = texture.get_mut("extensions").and_then(Value::as_object_mut) {
            for (_, extension) in extensions.iter_mut() {
                remap_source(extension);
            }
        }
        out_textures.push(texture);
    }
    let mut sampler_list: Vec<(usize, usize)> = samplers.iter().map(|(o, n)| (*n, *o)).collect();
    sampler_list.sort_unstable();
    let out_samplers: Vec<Value> = sampler_list
        .iter()
        .filter_map(|(_, old)| root.get("samplers")?.get(*old).cloned())
        .collect();
    let mut image_list: Vec<(usize, usize)> = images.iter().map(|(o, n)| (*n, *o)).collect();
    image_list.sort_unstable();
    let mut out_images = Vec::new();
    for (_, old) in &image_list {
        let mut image = root
            .get("images")
            .and_then(|i| i.get(*old))
            .cloned()
            .ok_or("image index out of range")?;
        if let Some(view) = image.get("bufferView").and_then(Value::as_u64) {
            let view = root
                .get("bufferViews")
                .and_then(|v| v.get(view as usize))
                .ok_or("image buffer view out of range")?;
            let offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let length = view.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            let bytes = bin
                .get(offset..offset + length)
                .ok_or("image lies outside the binary chunk")?;
            let mime = image.get("mimeType").and_then(Value::as_str).unwrap_or("");
            let extension = match mime {
                "image/ktx2" => "ktx2",
                "image/png" => "png",
                "image/jpeg" => "jpg",
                "image/vnd-ms.dds" => "dds",
                _ => "img",
            };
            let name = match image
                .get("extras")
                .and_then(|e| e.get("bloomContentHash"))
                .and_then(Value::as_str)
            {
                Some(hash) => hash.to_string(),
                None => {
                    // FNV-1a, 64 bits, of the bytes: the same image, the same name
                    let mut hash = 0xcbf2_9ce4_8422_2325u64;
                    for byte in bytes {
                        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    format!("{hash:016x}_{length}")
                }
            };
            let file = format!("{name}.{extension}");
            pool.entry(file.clone()).or_insert_with(|| bytes.to_vec());
            if let Some(object) = image.as_object_mut() {
                object.remove("bufferView");
                object.insert("uri".to_string(), Value::from(format!("tex/{file}")));
            }
        }
        out_images.push(image);
    }
    out_bin.resize(out_bin.len().next_multiple_of(4), 0);

    let mut document = Map::new();
    document.insert(
        "asset".to_string(),
        json!({"version": "2.0", "generator": "bloom-cook world-tiles"}),
    );
    document.insert("scene".to_string(), Value::from(0));
    document.insert(
        "scenes".to_string(),
        json!([{"nodes": (0..nodes.len()).collect::<Vec<usize>>()}]),
    );
    document.insert("nodes".to_string(), Value::Array(nodes));
    document.insert("meshes".to_string(), Value::Array(meshes));
    document.insert("accessors".to_string(), Value::Array(accessors));
    document.insert("bufferViews".to_string(), Value::Array(views));
    document.insert(
        "buffers".to_string(),
        json!([{"byteLength": out_bin.len()}]),
    );
    if !out_materials.is_empty() {
        document.insert("materials".to_string(), Value::Array(out_materials));
    }
    if !out_textures.is_empty() {
        document.insert("textures".to_string(), Value::Array(out_textures));
    }
    if !out_samplers.is_empty() {
        document.insert("samplers".to_string(), Value::Array(out_samplers));
    }
    if !out_images.is_empty() {
        document.insert("images".to_string(), Value::Array(out_images));
    }
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(value) = root.get(key) {
            document.insert(key.to_string(), value.clone());
        }
    }
    let mut json = serde_json::to_vec(&Value::Object(document)).map_err(|e| e.to_string())?;
    json.resize(json.len().next_multiple_of(4), b' ');
    let total = 12 + 8 + json.len() + 8 + out_bin.len();
    let mut out = Vec::with_capacity(total);
    for value in [GLB_MAGIC, 2, total as u32, json.len() as u32, CHUNK_JSON] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&json);
    out.extend_from_slice(&(out_bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&out_bin);
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Cell {
    Tile(i32, i32),
    Horizon(i32, i32),
}

fn cell_of(centroid: [f32; 2], options: &Options) -> Cell {
    let inside = options.region.is_none_or(|r| {
        centroid[0] >= r[0] && centroid[1] >= r[1] && centroid[0] < r[2] && centroid[1] < r[3]
    });
    let grid = |size: f32| {
        (
            ((centroid[0] - options.origin[0]) / size).floor() as i32,
            ((centroid[1] - options.origin[1]) / size).floor() as i32,
        )
    };
    if inside {
        let (ix, iz) = grid(options.tile);
        Cell::Tile(ix, iz)
    } else {
        let (ix, iz) = grid(options.horizon_tile);
        Cell::Horizon(ix, iz)
    }
}

pub(crate) struct CutTile {
    pub id: String,
    pub horizon: bool,
    pub ix: i32,
    pub iz: i32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub near: Option<(Vec<u8>, usize)>,
    pub far: Option<(Vec<u8>, usize)>,
}

/// The cut tiles and the pool of images they name.
pub(crate) type CutWorld = (Vec<CutTile>, BTreeMap<String, Vec<u8>>);

/// Cut `data` (a GLB) into tiles and the pool of images they name
/// (file name in `tex/` -> bytes). Pure: the caller writes the files.
pub(crate) fn cut_world(data: &[u8], prefix: &str, flags: &[String]) -> Result<CutWorld, String> {
    let mut pool = BTreeMap::new();
    let options = parse_options(flags)?;
    let (root, bin) = split_glb(data)?;
    let parts = read_parts(&root, bin, &options)?;
    let mut cells: BTreeMap<Cell, Vec<Part>> = BTreeMap::new();
    for part in &parts {
        let cell_of_triangle: Vec<Cell> = part
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|triangle| {
                let p = |i: usize| part.positions[triangle[i] as usize];
                let (a, b, c) = (p(0), p(1), p(2));
                cell_of(
                    [(a[0] + b[0] + c[0]) / 3.0, (a[2] + b[2] + c[2]) / 3.0],
                    &options,
                )
            })
            .collect();
        let mut present: Vec<Cell> = cell_of_triangle.clone();
        present.sort_unstable();
        present.dedup();
        for cell in present {
            let piece = part.subset(|triangle| cell_of_triangle[triangle] == cell);
            if piece.triangles() > 0 {
                cells.entry(cell).or_default().push(piece);
            }
        }
    }
    let mut tiles = Vec::new();
    for (cell, mut near_parts) in cells {
        let (horizon, ix, iz) = match cell {
            Cell::Tile(ix, iz) => (false, ix, iz),
            Cell::Horizon(ix, iz) => (true, ix, iz),
        };
        let id = if horizon {
            format!("{prefix}_h_{ix}_{iz}")
        } else {
            format!("{prefix}_{ix}_{iz}")
        };
        let mut far_parts: Vec<Part> = if horizon {
            near_parts.clone()
        } else {
            near_parts
                .iter()
                .map(|part| far_part(&root, part, &options))
                .filter(|part| part.triangles() > 0)
                .collect()
        };
        if options.skirt > 0.0 {
            for part in near_parts.iter_mut().chain(far_parts.iter_mut()) {
                add_skirt(part, options.skirt);
            }
        }
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for part in near_parts.iter().chain(&far_parts) {
            let (part_lo, part_hi) = part.bounds();
            for a in 0..3 {
                lo[a] = lo[a].min(part_lo[a]);
                hi[a] = hi[a].max(part_hi[a]);
            }
        }
        let count = |parts: &[Part]| parts.iter().map(Part::triangles).sum::<usize>();
        let far = if far_parts.is_empty() {
            None
        } else {
            Some((
                write_glb(&root, bin, &far_parts, &mut pool)?,
                count(&far_parts),
            ))
        };
        let near = if horizon {
            None
        } else {
            Some((
                write_glb(&root, bin, &near_parts, &mut pool)?,
                count(&near_parts),
            ))
        };
        tiles.push(CutTile {
            id,
            horizon,
            ix,
            iz,
            min: lo,
            max: hi,
            near,
            far,
        });
    }
    Ok((tiles, pool))
}

pub(crate) fn world_tiles_command(
    input: &Path,
    out_dir: &Path,
    prefix: &str,
    flags: &[String],
) -> Result<String, String> {
    let data =
        std::fs::read(input).map_err(|error| format!("read {}: {error}", input.display()))?;
    let options = parse_options(flags)?;
    let (tiles, pool) = cut_world(&data, prefix, flags)?;
    let texture_dir = out_dir.join("tex");
    std::fs::create_dir_all(&texture_dir).map_err(|error| error.to_string())?;
    let mut pool_bytes = 0usize;
    for (file, bytes) in &pool {
        pool_bytes += bytes.len();
        let path = texture_dir.join(file);
        // named by content: one that is already there is the same image
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64) {
            continue;
        }
        std::fs::write(&path, bytes).map_err(|error| format!("write tex/{file}: {error}"))?;
    }
    let mut listed = Vec::new();
    let (mut near_triangles, mut far_triangles, mut near_bytes, mut far_bytes) = (0, 0, 0, 0);
    for tile in &tiles {
        let mut entry = json!({
            "id": tile.id, "horizon": tile.horizon, "ix": tile.ix, "iz": tile.iz,
            "min": tile.min, "max": tile.max,
        });
        let write = |suffix: &str, level: &Option<(Vec<u8>, usize)>| -> Result<Value, String> {
            let Some((bytes, triangles)) = level else {
                return Ok(Value::Null);
            };
            let file = format!("{}{suffix}.glb", tile.id);
            std::fs::write(out_dir.join(&file), bytes)
                .map_err(|error| format!("write {file}: {error}"))?;
            Ok(json!({"file": file, "triangles": triangles, "bytes": bytes.len()}))
        };
        entry["near"] = write("", &tile.near)?;
        entry["far"] = write("_far", &tile.far)?;
        if let Some((bytes, triangles)) = &tile.near {
            near_triangles += triangles;
            near_bytes += bytes.len();
        }
        if let Some((bytes, triangles)) = &tile.far {
            far_triangles += triangles;
            far_bytes += bytes.len();
        }
        listed.push(entry);
    }
    let table = json!({
        "version": 1, "prefix": prefix, "tile": options.tile, "horizonTile": options.horizon_tile,
        "origin": options.origin, "region": options.region, "farError": options.far_error,
        "textures": pool.keys().collect::<Vec<_>>(),
        "tiles": listed,
    });
    let table_path = out_dir.join(format!("{prefix}.tiles.json"));
    std::fs::write(
        &table_path,
        serde_json::to_vec_pretty(&table).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("write {}: {error}", table_path.display()))?;
    Ok(format!(
        "{} -> {}: {} tiles ({} horizon); near {} triangles in {} bytes, far {} triangles in {} bytes; {} images in {} bytes",
        input.display(),
        out_dir.display(),
        tiles.len(),
        tiles.iter().filter(|tile| tile.horizon).count(),
        near_triangles,
        near_bytes,
        far_triangles,
        far_bytes,
        pool.len(),
        pool_bytes
    ))
}

/// One KTX2 image with every level larger than `max_dim` texels a side left
/// out: the levels kept are the source's own bytes, so the derived image is
/// exactly the source seen from further away. `None` when the bytes are not
/// a KTX2 image the engine reads; the source itself when it is small enough.
pub(crate) fn cap_ktx2(bytes: &[u8], max_dim: u32) -> Option<Vec<u8>> {
    use bloom_shared::compressed_texture::CompressedImage;
    let whole = CompressedImage::from_ktx2(bytes)?;
    let largest = whole.width.max(whole.height);
    if max_dim == 0 || largest <= max_dim {
        return Some(bytes.to_vec());
    }
    let mut first = 0u32;
    while (largest >> first) > max_dim && (first as usize) + 1 < whole.levels.len() {
        first += 1;
    }
    CompressedImage::from_ktx2_from(bytes, first)?.to_ktx2()
}

/// `bloom-cook texture-pool-cap <in-dir> <out-dir> <max-dim>`: a device's
/// copy of a texture pool (the `tex/` folder `world-tiles` writes). The
/// source pool holds every image at the size it was authored (4K, 8K); a
/// device ships and streams the copy capped at what its memory and screen
/// can use. File names (the content hashes the tiles name their images by)
/// stay, so the same tile files work with either pool.
pub(crate) fn texture_pool_cap_command(
    input: &Path,
    output: &Path,
    max_dim: u32,
) -> Result<String, String> {
    std::fs::create_dir_all(output).map_err(|error| error.to_string())?;
    let (mut count, mut bytes_in, mut bytes_out) = (0usize, 0usize, 0usize);
    let mut names: Vec<_> = std::fs::read_dir(input)
        .map_err(|error| format!("read {}: {error}", input.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "ktx2"))
        .collect();
    names.sort();
    for path in names {
        let source =
            std::fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let capped = cap_ktx2(&source, max_dim)
            .ok_or_else(|| format!("{} is not a KTX2 image the engine reads", path.display()))?;
        let target = output.join(path.file_name().unwrap_or_default());
        std::fs::write(&target, &capped)
            .map_err(|error| format!("write {}: {error}", target.display()))?;
        count += 1;
        bytes_in += source.len();
        bytes_out += capped.len();
    }
    Ok(format!(
        "{} -> {}: {count} images capped at {max_dim} texels, {bytes_in} bytes -> {bytes_out} bytes",
        input.display(),
        output.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_capped_image_keeps_the_small_levels_byte_for_byte() {
        use bloom_shared::compressed_texture::{BlockFormat, CompressedImage};
        let levels: Vec<Vec<u8>> = (0..5u32)
            .map(|level| {
                let side = (64u32 >> level).max(4);
                vec![level as u8 + 1; ((side / 4) * (side / 4) * 16) as usize]
            })
            .collect();
        let source = CompressedImage {
            format: BlockFormat::Astc {
                width: 4,
                height: 4,
            },
            srgb: true,
            width: 64,
            height: 64,
            levels: levels.clone(),
        }
        .to_ktx2()
        .unwrap();
        let capped = cap_ktx2(&source, 16).unwrap();
        let image = CompressedImage::from_ktx2(&capped).unwrap();
        assert_eq!((image.width, image.height), (16, 16));
        assert_eq!(image.levels, levels[2..].to_vec());
        assert_eq!(cap_ktx2(&source, 64).unwrap(), source);
        assert_eq!(cap_ktx2(&source, 0).unwrap(), source);
    }

    /// A flat 8 x 8 m grid of 1 m quads at y = 0 (plus a bump), one material.
    fn grid_glb() -> Vec<u8> {
        let n = 9usize;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let y = if x == 4 && z == 4 { 0.02f32 } else { 0.0 };
                positions.extend_from_slice(&[x as f32, y, z as f32]);
                normals.extend_from_slice(&[0.0f32, 1.0, 0.0]);
            }
        }
        let mut indices: Vec<u16> = Vec::new();
        for z in 0..n - 1 {
            for x in 0..n - 1 {
                let a = (z * n + x) as u16;
                let (b, c, d) = (a + 1, a + n as u16, a + n as u16 + 1);
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let mut bin: Vec<u8> = Vec::new();
        for value in &positions {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let normal_offset = bin.len();
        for value in &normals {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let index_offset = bin.len();
        for value in &indices {
            bin.extend_from_slice(&value.to_le_bytes());
        }
        let image_offset = bin.len();
        bin.extend_from_slice(b"KTXfake!");
        let root = json!({
            "asset": {"version": "2.0"},
            "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "ground", "mesh": 0}],
            "meshes": [{"name": "ground", "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
            "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": 3, "mimeType": "image/ktx2",
                        "extras": {"bloomContentHash": "0123456789abcdef0123456789abcdef"}}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": n * n, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": n * n, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5123, "count": indices.len(), "type": "SCALAR"}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": normal_offset},
                {"buffer": 0, "byteOffset": normal_offset, "byteLength": index_offset - normal_offset},
                {"buffer": 0, "byteOffset": index_offset, "byteLength": image_offset - index_offset},
                {"buffer": 0, "byteOffset": image_offset, "byteLength": 8}],
            "buffers": [{"byteLength": bin.len()}],
        });
        let mut json = serde_json::to_vec(&root).unwrap();
        json.resize(json.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::new();
        for value in [GLB_MAGIC, 2, total as u32, json.len() as u32, CHUNK_JSON] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    fn flags(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_triangle_lands_in_exactly_one_tile() {
        let (tiles, _) = cut_world(
            &grid_glb(),
            "t",
            &flags(&["--tile", "4", "--far-error", "0"]),
        )
        .unwrap();
        assert_eq!(tiles.len(), 4);
        let total: usize = tiles.iter().map(|t| t.near.as_ref().unwrap().1).sum();
        assert_eq!(total, 8 * 8 * 2);
        for tile in &tiles {
            assert_eq!(tile.near.as_ref().unwrap().1, 32);
            assert!(tile.max[0] - tile.min[0] <= 4.0 + 1e-4);
        }
    }

    #[test]
    fn the_far_level_is_simpler_and_keeps_the_image_bytes_and_hash() {
        let (tiles, pool) = cut_world(
            &grid_glb(),
            "t",
            &flags(&["--tile", "8", "--far-error", "0.1"]),
        )
        .unwrap();
        assert_eq!(tiles.len(), 1);
        // one image, once, however many files name it
        assert_eq!(pool.len(), 1);
        assert_eq!(pool["0123456789abcdef0123456789abcdef.ktx2"], b"KTXfake!");
        let (near, near_triangles) = tiles[0].near.as_ref().unwrap();
        let (far, far_triangles) = tiles[0].far.as_ref().unwrap();
        assert_eq!(*near_triangles, 128);
        assert!(*far_triangles < 32, "far has {far_triangles} triangles");
        for glb in [near, far] {
            let (root, _) = split_glb(glb).unwrap();
            assert_eq!(
                root["images"][0]["extras"]["bloomContentHash"],
                "0123456789abcdef0123456789abcdef"
            );
            assert_eq!(
                root["images"][0]["uri"],
                "tex/0123456789abcdef0123456789abcdef.ktx2"
            );
            assert!(root["images"][0].get("bufferView").is_none());
            assert_eq!(
                root["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"],
                0
            );
        }
    }

    #[test]
    fn what_lies_outside_the_region_is_horizon_and_is_not_simplified() {
        let (tiles, _) = cut_world(
            &grid_glb(),
            "t",
            &flags(&[
                "--tile",
                "4",
                "--region",
                "0",
                "0",
                "4",
                "8",
                "--horizon-tile",
                "100",
            ]),
        )
        .unwrap();
        let horizon: Vec<&CutTile> = tiles.iter().filter(|t| t.horizon).collect();
        assert_eq!(horizon.len(), 1);
        assert!(horizon[0].near.is_none());
        assert_eq!(horizon[0].far.as_ref().unwrap().1, 64);
        assert_eq!(tiles.iter().filter(|t| !t.horizon).count(), 2);
    }

    #[test]
    fn a_skirt_hangs_from_the_border_and_the_border_stays() {
        let (tiles, _) = cut_world(
            &grid_glb(),
            "t",
            &flags(&["--tile", "8", "--far-error", "0.1", "--skirt", "1"]),
        )
        .unwrap();
        let tile = &tiles[0];
        assert!((tile.min[1] + 1.0).abs() < 1e-4, "skirt reaches y = -1");
        // 32 border edges of the near level, four triangles each
        assert_eq!(tile.near.as_ref().unwrap().1, 128 + 32 * 4);
        // the far level keeps the outline (x and z extents) of the tile
        assert!((tile.max[0] - 8.0).abs() < 1e-4 && tile.min[0].abs() < 1e-4);
    }

    #[test]
    fn transforms_and_unknown_flags_are_refused() {
        assert!(cut_world(&grid_glb(), "t", &flags(&["--nope"])).is_err());
        let glb = grid_glb();
        let (mut root, bin) = split_glb(&glb).unwrap();
        root["nodes"][0]["translation"] = json!([1.0, 0.0, 0.0]);
        let mut json = serde_json::to_vec(&root).unwrap();
        json.resize(json.len().next_multiple_of(4), b' ');
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut moved = Vec::new();
        for value in [GLB_MAGIC, 2, total as u32, json.len() as u32, CHUNK_JSON] {
            moved.extend_from_slice(&value.to_le_bytes());
        }
        moved.extend_from_slice(&json);
        moved.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        moved.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        moved.extend_from_slice(bin);
        assert!(cut_world(&moved, "t", &[]).is_err());
    }
}
