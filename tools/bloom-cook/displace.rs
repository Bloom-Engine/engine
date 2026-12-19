//! Cooker displacement (#821 step 1): fine relief from real geometry.
//!
//! `bloom-cook geometry --displace <edge>` tessellates every primitive that has
//! a height source until no edge is longer than `<edge>` (in the mesh's own
//! units), moves each vertex along its normal by
//! `(height - midpoint) * scale`, recomputes normals and tangents, and hands the
//! result to the ordinary meshlet and hierarchy build. The runtime needs no
//! tessellation stage; the cluster hierarchy scales the detail per device.
//!
//! Height comes from the material (`extras.BLOOM_displacement`, see
//! `displace_source`) or from `--height-map` on the command line, which
//! overrides it for every primitive.
//!
//! Seams stay closed: the displaced primitives of one mesh are welded together
//! by position (within a millionth of the mesh's size, and the near copies
//! snapped together) before anything moves. So the copies of one position on
//! either side of a UV or normal seam, or on the border between two
//! primitives, split the same edges at the same midpoints, take one height
//! (the mean of their samples) and move along one direction (the normalized
//! sum of their distinct normals). Normals are recomputed per smoothing group
//! (one position, one source normal), so hard edges stay hard and UV seams and
//! material borders stay smooth. Memory is bounded by a triangle budget
//! (`--displace-max-triangles`) that is checked before each refinement pass
//! allocates.

pub(crate) use crate::displace_source::{
    load_height_field, material_height_source, validate_height_params, HeightImage, HeightSource,
};
use crate::meshlet::{StaticPrimitive, StaticVertex};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Output triangles the displaced primitives of one cook may hold in total.
pub(crate) const DEFAULT_MAX_TRIANGLES: u64 = 8_000_000;
/// Each pass at least halves every edge it splits; 48 passes cover any finite
/// ratio between a source edge and the target that fits the triangle budget.
const MAX_PASSES: u32 = 48;
/// Positions closer than this share of the mesh's size (the larger of its
/// extent and its largest coordinate, since float rounding grows with both)
/// are one position.
const WELD_RELATIVE: f64 = 1e-6;
/// Two copies of a position whose source normals are closer than this (cosine,
/// about 0.8 degrees) are one smoothing group.
const SMOOTH_GROUP_COS: f32 = 0.9999;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Wrap {
    Repeat,
    Clamp,
    Mirror,
}

impl Wrap {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "repeat" => Ok(Self::Repeat),
            "clamp" => Ok(Self::Clamp),
            "mirror" => Ok(Self::Mirror),
            _ => Err(format!(
                "--height-wrap must be repeat, clamp or mirror, got {text:?}"
            )),
        }
    }

    pub(crate) fn from_gltf(mode: gltf::texture::WrappingMode) -> Self {
        match mode {
            gltf::texture::WrappingMode::Repeat => Self::Repeat,
            gltf::texture::WrappingMode::ClampToEdge => Self::Clamp,
            gltf::texture::WrappingMode::MirroredRepeat => Self::Mirror,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Repeat => "repeat",
            Self::Clamp => "clamp",
            Self::Mirror => "mirror",
        }
    }

    /// The texel a (possibly outside) integer coordinate reads, as glTF
    /// samplers define it.
    fn index(self, i: i64, n: usize) -> usize {
        let n = n as i64;
        let wrapped = match self {
            Self::Clamp => i.clamp(0, n - 1),
            Self::Repeat => i.rem_euclid(n),
            Self::Mirror => {
                let m = i.rem_euclid(2 * n);
                if m < n {
                    m
                } else {
                    2 * n - 1 - m
                }
            }
        };
        wrapped as usize
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DisplaceOptions {
    /// Target longest edge after tessellation, in mesh units.
    pub edge_length: f32,
    pub max_triangles: u64,
    /// `--height-map`: the height source for every primitive.
    pub height_override: Option<HeightSource>,
}

/// One channel of a height map, 16 bits per texel, with its sampler wrap.
pub(crate) struct HeightField {
    width: usize,
    height: usize,
    texels: Vec<u16>,
    wrap: [Wrap; 2],
}

impl HeightField {
    /// Decode a PNG, JPEG, BMP or TGA height map. The first channel is the
    /// height (a grayscale map's only one); 16-bit maps keep their precision.
    pub fn decode(bytes: &[u8], wrap: [Wrap; 2]) -> Result<Self, String> {
        use image::DynamicImage as D;
        let image = image::load_from_memory(bytes).map_err(|error| error.to_string())?;
        let (width, height) = (image.width() as usize, image.height() as usize);
        if width == 0 || height == 0 {
            return Err("height map is empty".to_string());
        }
        let channels = usize::from(image.color().channel_count());
        let wide = |value: u8| u16::from(value) * 257;
        let unit = |value: f32| (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let texels = match &image {
            D::ImageLuma8(b) => first_channel(b.as_raw(), channels, wide),
            D::ImageLumaA8(b) => first_channel(b.as_raw(), channels, wide),
            D::ImageRgb8(b) => first_channel(b.as_raw(), channels, wide),
            D::ImageRgba8(b) => first_channel(b.as_raw(), channels, wide),
            D::ImageLuma16(b) => first_channel(b.as_raw(), channels, |v| v),
            D::ImageLumaA16(b) => first_channel(b.as_raw(), channels, |v| v),
            D::ImageRgb16(b) => first_channel(b.as_raw(), channels, |v| v),
            D::ImageRgba16(b) => first_channel(b.as_raw(), channels, |v| v),
            D::ImageRgb32F(b) => first_channel(b.as_raw(), channels, unit),
            D::ImageRgba32F(b) => first_channel(b.as_raw(), channels, unit),
            other => other.to_luma16().into_raw(),
        };
        Ok(Self {
            width,
            height,
            texels,
            wrap,
        })
    }

    /// A field whose texel centres hold `f(u, v)`, for tests.
    #[cfg(test)]
    pub fn from_fn(
        width: usize,
        height: usize,
        wrap: [Wrap; 2],
        f: impl Fn(f32, f32) -> f32,
    ) -> Self {
        let mut texels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / width as f32;
                let v = (y as f32 + 0.5) / height as f32;
                texels.push((f(u, v).clamp(0.0, 1.0) * 65535.0).round() as u16);
            }
        }
        Self {
            width,
            height,
            texels,
            wrap,
        }
    }

    /// Bilinear height (0 to 1) at a glTF texture coordinate: (0, 0) is the
    /// image's top-left corner and texel centres sit at half-texel offsets.
    pub fn sample(&self, uv: [f32; 2]) -> f32 {
        let finite = |value: f32| if value.is_finite() { value } else { 0.0 };
        let x = f64::from(finite(uv[0])) * self.width as f64 - 0.5;
        let y = f64::from(finite(uv[1])) * self.height as f64 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let texel = |xi: i64, yi: i64| {
            let column = self.wrap[0].index(xi, self.width);
            let row = self.wrap[1].index(yi, self.height);
            f64::from(self.texels[row * self.width + column])
        };
        let top = texel(x0, y0) * (1.0 - fx) + texel(x0 + 1, y0) * fx;
        let bottom = texel(x0, y0 + 1) * (1.0 - fx) + texel(x0 + 1, y0 + 1) * fx;
        ((top * (1.0 - fy) + bottom * fy) / 65535.0) as f32
    }
}

fn first_channel<T: Copy>(raw: &[T], channels: usize, convert: impl Fn(T) -> u16) -> Vec<u16> {
    raw.chunks_exact(channels)
        .map(|texel| convert(texel[0]))
        .collect()
}

/// The height sources the materials name, and which of those materials also
/// carry a normal map.
#[derive(Debug, Default)]
pub(crate) struct MaterialHeights {
    pub sources: BTreeMap<u32, HeightSource>,
    /// Materials with both a height and a normal map: if the normal map was
    /// baked from the same height, the displaced surface shows the relief twice.
    pub normal_mapped: BTreeSet<u32>,
}

/// The decoded height maps a cook reads. A cook over many 8K maps keeps one in
/// memory at a time.
#[derive(Default)]
struct Fields<'a> {
    /// Tests: one field for every source.
    fixed: Option<&'a HeightField>,
    cached: Option<(HeightSource, HeightField)>,
}

impl Fields<'_> {
    fn get(&mut self, source: &HeightSource) -> Result<&HeightField, String> {
        if let Some(field) = self.fixed {
            return Ok(field);
        }
        // The decoded field depends on the image and the wrap only.
        let same = |key: &HeightSource| key.image == source.image && key.wrap == source.wrap;
        if self.cached.as_ref().is_none_or(|(key, _)| !same(key)) {
            drop(self.cached.take()); // free the previous map before decoding the next
            self.cached = Some((source.clone(), load_height_field(source)?));
        }
        Ok(&self.cached.as_ref().expect("cached above").1)
    }
}

/// Displace every primitive that has a height source. The displaced
/// primitives of one mesh are displaced together, so a border they share
/// stays closed. Primitives without a source are left as they are and listed
/// in the report.
pub(crate) fn displace_primitives(
    primitives: &mut [StaticPrimitive],
    heights: &MaterialHeights,
    options: &DisplaceOptions,
) -> Result<serde_json::Value, String> {
    let mut fields = Fields::default();
    let mut used = 0u64;
    let mut displaced = Vec::new();
    let mut skipped = Vec::new();
    let mut warnings = Vec::new();
    let mut normal_mapped_used = BTreeSet::new();
    let mut meshes = BTreeMap::<u32, Vec<usize>>::new();
    for (index, primitive) in primitives.iter().enumerate() {
        meshes.entry(primitive.mesh_index).or_default().push(index);
    }
    for (mesh, members) in meshes {
        let mut parts = Vec::new();
        let mut plain = Vec::new();
        for index in members {
            let primitive = &primitives[index];
            let material = primitive.material_index;
            match options
                .height_override
                .as_ref()
                .or_else(|| material.and_then(|material| heights.sources.get(&material)))
            {
                Some(source) => {
                    if options.height_override.is_none() {
                        if let Some(material) =
                            material.filter(|m| heights.normal_mapped.contains(m))
                        {
                            normal_mapped_used.insert(material);
                        }
                    }
                    parts.push((index, source));
                }
                None => {
                    skipped.push(json!({
                        "mesh": primitive.mesh_index,
                        "primitive": primitive.primitive_index,
                    }));
                    plain.push(index);
                }
            }
        }
        if parts.is_empty() {
            continue;
        }
        let budget = options.max_triangles.saturating_sub(used);
        let stats = displace_mesh(
            primitives,
            &parts,
            &plain,
            &mut fields,
            options.edge_length,
            budget,
        )
        .map_err(|error| format!("displace mesh {mesh}: {error}"))?;
        for (&(index, source), part) in parts.iter().zip(&stats.parts) {
            used += part.output_triangles;
            displaced.push(json!({
                "mesh": primitives[index].mesh_index,
                "primitive": primitives[index].primitive_index,
                "height_map": source.image.label(),
                "wrap": [source.wrap[0].label(), source.wrap[1].label()],
                "tex_coord": source.tex_coord,
                "uv_transform": source.transform.is_some(),
                "scale": source.scale,
                "midpoint": source.midpoint,
                "source_triangles": part.source_triangles,
                "output_triangles": part.output_triangles,
                "passes": stats.passes,
                "welded_positions": stats.welded_positions,
                "max_offset": part.max_offset,
            }));
        }
        if stats.open_border_positions > 0 {
            warnings.push(json!({
                "kind": "open_border",
                "mesh": mesh,
                "positions": stats.open_border_positions,
                "message": "a primitive without a height shares positions with a displaced one; \
                            the border between them can open (give it a height, scale 0 to \
                            hold it still)",
            }));
        }
    }
    for material in normal_mapped_used {
        warnings.push(json!({
            "kind": "normal_map_with_height",
            "material": material,
            "message": "this material has both a BLOOM_displacement height and a normal map; \
                        a normal map baked from the same height shows the relief twice \
                        (use a detail normal map that holds only the finer detail, or none)",
        }));
    }
    Ok(json!({
        "edge_length": options.edge_length,
        "max_triangles": options.max_triangles,
        "output_triangles": used,
        "displaced": displaced,
        "without_height": skipped,
        "warnings": warnings,
    }))
}

/// What displacing one primitive did (tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DisplaceStats {
    pub source_triangles: u64,
    pub output_triangles: u64,
    pub passes: u32,
    pub welded_positions: u64,
    pub max_offset: f32,
}

/// What displacing one mesh did, with one entry per displaced primitive.
#[derive(Debug, Default)]
struct MeshStats {
    parts: Vec<PartStats>,
    passes: u32,
    welded_positions: u64,
    /// Welded positions that a primitive without a height also uses.
    open_border_positions: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PartStats {
    source_triangles: u64,
    output_triangles: u64,
    max_offset: f32,
}

/// Tessellate, displace and relight one primitive in place.
#[cfg(test)]
pub(crate) fn displace_primitive(
    primitive: &mut StaticPrimitive,
    field: &HeightField,
    source: &HeightSource,
    edge_length: f32,
    max_triangles: u64,
) -> Result<DisplaceStats, String> {
    let stats = displace_mesh(
        std::slice::from_mut(primitive),
        &[(0, source)],
        &[],
        &mut Fields {
            fixed: Some(field),
            cached: None,
        },
        edge_length,
        max_triangles,
    )?;
    Ok(DisplaceStats {
        source_triangles: stats.parts[0].source_triangles,
        output_triangles: stats.parts[0].output_triangles,
        passes: stats.passes,
        welded_positions: stats.welded_positions,
        max_offset: stats.parts[0].max_offset,
    })
}

/// Tessellate, displace and relight the displaced primitives of one mesh
/// (`parts`) together, in place. `plain` are the mesh's primitives without a
/// height, checked for borders they share with the displaced ones.
fn displace_mesh(
    primitives: &mut [StaticPrimitive],
    parts: &[(usize, &HeightSource)],
    plain: &[usize],
    fields: &mut Fields<'_>,
    edge_length: f32,
    max_triangles: u64,
) -> Result<MeshStats, String> {
    if !(edge_length.is_finite() && edge_length > 0.0) {
        return Err(format!("edge length must be positive, got {edge_length}"));
    }
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut vertex_part = Vec::new();
    let mut triangle_part = Vec::new();
    let mut stats = MeshStats::default();
    for (part, &(index, _)) in parts.iter().enumerate() {
        let primitive = &mut primitives[index];
        let base = u32::try_from(vertices.len()).map_err(|_| "too many vertices")?;
        let count = primitive.vertices.len();
        if base.checked_add(count as u32).is_none() || count > u32::MAX as usize {
            return Err("too many vertices".to_string());
        }
        if !primitive.indices.len().is_multiple_of(3) {
            return Err(format!(
                "primitive {} has {} indices, not whole triangles",
                primitive.primitive_index,
                primitive.indices.len()
            ));
        }
        for &i in &primitive.indices {
            if i as usize >= count {
                return Err(format!(
                    "primitive {} index {i} is out of range",
                    primitive.primitive_index
                ));
            }
            indices.push(base + i);
        }
        let triangles = primitive.indices.len() / 3;
        triangle_part.extend(std::iter::repeat_n(part as u32, triangles));
        vertex_part.extend(std::iter::repeat_n(part as u32, count));
        vertices.append(&mut primitive.vertices);
        primitive.indices = Vec::new();
        stats.parts.push(PartStats {
            source_triangles: triangles as u64,
            ..PartStats::default()
        });
    }
    let (mut mesh, welder) = Work::weld(vertices, indices, vertex_part, triangle_part)?;
    let mut shared = BTreeSet::new();
    for &index in plain {
        for vertex in &primitives[index].vertices {
            if let Some(id) = welder.find(vertex.position) {
                shared.insert(id);
            }
        }
    }
    drop(welder);
    stats.open_border_positions = shared.len() as u64;
    stats.passes = mesh.tessellate(edge_length, max_triangles)?;

    // Each vertex's offset from its own primitive's height source, read one
    // map at a time.
    let mut distinct: Vec<&HeightSource> = Vec::new();
    let part_source: Vec<u32> = parts
        .iter()
        .map(|&(_, source)| {
            let found = distinct.iter().position(|known| *known == source);
            found.unwrap_or_else(|| {
                distinct.push(source);
                distinct.len() - 1
            }) as u32
        })
        .collect();
    let vertex_source: Vec<u32> = mesh
        .vertex_part
        .iter()
        .map(|&part| part_source[part as usize])
        .collect();
    let mut offsets = vec![0.0f32; mesh.vertices.len()];
    for (index, source) in distinct.iter().enumerate() {
        let field = fields.get(source)?;
        let vertices = mesh.vertices.iter().zip(&vertex_source);
        for ((vertex, &from), offset) in vertices.zip(offsets.iter_mut()) {
            if from != index as u32 {
                continue;
            }
            let height = field.sample(source.uv(vertex.uv0, vertex.uv1));
            *offset = (height - source.midpoint) * source.scale;
        }
    }
    let uv_sets: Vec<u32> = distinct.iter().map(|source| source.tex_coord).collect();
    let moved = mesh.displace(&offsets, &vertex_source, &uv_sets);
    drop(offsets);
    mesh.relight();
    stats.welded_positions = u64::from(mesh.position_count);

    // Hand each primitive its own vertices and triangles back.
    let mut local = vec![0u32; mesh.vertices.len()];
    let mut counts = vec![0u32; parts.len()];
    for (vertex, &part) in mesh.vertex_part.iter().enumerate() {
        local[vertex] = counts[part as usize];
        counts[part as usize] += 1;
        let max = &mut stats.parts[part as usize].max_offset;
        *max = max.max(moved[mesh.position_ids[vertex] as usize].abs());
    }
    for (&(index, _), &count) in parts.iter().zip(&counts) {
        primitives[index].vertices.reserve_exact(count as usize);
        // A flat-lit source (no normals) leaves here with shared vertices
        // inside each source triangle and rebuilt normals, smooth within it
        // and hard between them. That is no longer flat lighting: the
        // hierarchy simplifies it as an ordinary mesh and keeps its normals
        // (#847).
        primitives[index].flat_lit = false;
    }
    for (vertex, part) in mesh.vertices.into_iter().zip(&mesh.vertex_part) {
        primitives[parts[*part as usize].0].vertices.push(vertex);
    }
    for (triangle, &part) in mesh.indices.chunks_exact(3).zip(&mesh.triangle_part) {
        let primitive = &mut primitives[parts[part as usize].0];
        for &vertex in triangle {
            debug_assert_eq!(mesh.vertex_part[vertex as usize], part);
            primitive.indices.push(local[vertex as usize]);
        }
        stats.parts[part as usize].output_triangles += 1;
    }
    Ok(stats)
}

/// One refinement pass's new vertices, by edge, and new positions, by pair of
/// welded positions.
#[derive(Default)]
struct Midpoints {
    vertices: HashMap<(u32, u32), u32>,
    positions: HashMap<(u32, u32), u32>,
}

/// The displaced primitives of one mesh: their vertices, for each the welded
/// position it is a copy of and the primitive (part) it belongs to, and each
/// triangle's part.
struct Work {
    vertices: Vec<StaticVertex>,
    indices: Vec<u32>,
    position_ids: Vec<u32>,
    position_count: u32,
    vertex_part: Vec<u32>,
    triangle_part: Vec<u32>,
}

/// Finds the welded position within the weld distance of a point: a hash
/// grid with cells one weld distance wide, each cell a chain of positions.
struct Welder {
    origin: [f64; 3],
    cell: f64,
    distance_squared: f64,
    heads: HashMap<[i64; 3], u32>,
    next: Vec<u32>,
    positions: Vec<[f32; 3]>,
}

impl Welder {
    const NONE: u32 = u32::MAX;

    fn new(vertices: &[StaticVertex]) -> Result<Self, String> {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for vertex in vertices {
            if !vertex.position.iter().all(|value| value.is_finite()) {
                return Err("a vertex position is not finite".to_string());
            }
            for axis in 0..3 {
                let value = f64::from(vertex.position[axis]);
                low[axis] = low[axis].min(value);
                high[axis] = high[axis].max(value);
            }
        }
        let mut size = 0.0f64;
        for axis in 0..3 {
            if low[axis] <= high[axis] {
                size = size
                    .max(high[axis] - low[axis])
                    .max(low[axis].abs())
                    .max(high[axis].abs());
            }
        }
        let distance = size * WELD_RELATIVE;
        Ok(Self {
            origin: low.map(|value| if value.is_finite() { value } else { 0.0 }),
            // Without any extent only equal positions weld; any cell size works.
            cell: if distance > 0.0 { distance } else { 1.0 },
            distance_squared: distance * distance,
            heads: HashMap::with_capacity(vertices.len()),
            next: Vec::with_capacity(vertices.len()),
            positions: Vec::with_capacity(vertices.len()),
        })
    }

    fn cell_of(&self, p: [f32; 3]) -> [i64; 3] {
        std::array::from_fn(|axis| {
            ((f64::from(p[axis]) - self.origin[axis]) / self.cell).floor() as i64
        })
    }

    /// The first welded position within the weld distance of `p`.
    fn find(&self, p: [f32; 3]) -> Option<u32> {
        let cell = self.cell_of(p);
        let mut best: Option<u32> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = [cell[0] + dx, cell[1] + dy, cell[2] + dz];
                    let mut id = self.heads.get(&key).copied().unwrap_or(Self::NONE);
                    while id != Self::NONE {
                        let q = self.positions[id as usize];
                        let d: f64 = (0..3)
                            .map(|axis| (f64::from(p[axis]) - f64::from(q[axis])).powi(2))
                            .sum();
                        if d <= self.distance_squared && best.is_none_or(|best| id < best) {
                            best = Some(id);
                        }
                        id = self.next[id as usize];
                    }
                }
            }
        }
        best
    }

    /// The welded position for `p`, made if there is none near it, and the
    /// point every copy of it takes.
    fn weld(&mut self, p: [f32; 3]) -> (u32, [f32; 3]) {
        if let Some(id) = self.find(p) {
            return (id, self.positions[id as usize]);
        }
        let id = self.positions.len() as u32;
        let key = self.cell_of(p);
        let head = self.heads.entry(key).or_insert(Self::NONE);
        self.next.push(*head);
        *head = id;
        // + 0.0 turns -0.0 into 0.0.
        let p = p.map(|value| value + 0.0);
        self.positions.push(p);
        (id, p)
    }
}

impl Work {
    /// Weld positions within the weld distance and snap each copy onto its
    /// welded position, so copies that differ by rounding split, move and
    /// land as one.
    fn weld(
        mut vertices: Vec<StaticVertex>,
        indices: Vec<u32>,
        vertex_part: Vec<u32>,
        triangle_part: Vec<u32>,
    ) -> Result<(Self, Welder), String> {
        let mut welder = Welder::new(&vertices)?;
        let mut position_ids = Vec::with_capacity(vertices.len());
        for vertex in &mut vertices {
            let (id, position) = welder.weld(vertex.position);
            vertex.position = position;
            position_ids.push(id);
        }
        let position_count =
            u32::try_from(welder.positions.len()).map_err(|_| "too many positions")?;
        Ok((
            Self {
                vertices,
                indices,
                position_ids,
                position_count,
                vertex_part,
                triangle_part,
            },
            welder,
        ))
    }

    /// Split every edge longer than `edge_length` at its midpoint until none
    /// is left. A split is decided per edge, from its two positions, so the
    /// triangles on either side of an edge (and the copies of it across a
    /// seam) always split it the same way: no T-junctions.
    fn tessellate(&mut self, edge_length: f32, max_triangles: u64) -> Result<u32, String> {
        let limit = edge_length * edge_length;
        for pass in 0..MAX_PASSES {
            let triangles = self.indices.len() / 3;
            let mut masks = Vec::with_capacity(triangles);
            let mut added = 0u64;
            for triangle in self.indices.chunks_exact(3) {
                let mut mask = 0u8;
                for edge in 0..3 {
                    let a = self.vertices[triangle[edge] as usize].position;
                    let b = self.vertices[triangle[(edge + 1) % 3] as usize].position;
                    if distance_squared(a, b) > limit {
                        mask |= 1 << edge;
                    }
                }
                added += u64::from(mask.count_ones());
                masks.push(mask);
            }
            if added == 0 {
                return Ok(pass);
            }
            let next = triangles as u64 + added;
            if next > max_triangles {
                return Err(format!(
                    "tessellating to edge length {edge_length} needs more than {max_triangles} \
                     triangles (raise --displace-max-triangles or the edge length)"
                ));
            }
            let mut maps = Midpoints::default();
            let mut out = Vec::with_capacity(next as usize * 3);
            let mut parts = Vec::with_capacity(next as usize);
            let indices = std::mem::take(&mut self.indices);
            let triangle_part = std::mem::take(&mut self.triangle_part);
            for ((triangle, mask), part) in indices.chunks_exact(3).zip(masks).zip(triangle_part) {
                let v = [triangle[0], triangle[1], triangle[2]];
                parts.extend(std::iter::repeat_n(part, mask.count_ones() as usize + 1));
                match mask.count_ones() {
                    0 => out.extend_from_slice(&v),
                    1 => {
                        let r = mask.trailing_zeros() as usize;
                        let [a, b, c] = [v[r], v[(r + 1) % 3], v[(r + 2) % 3]];
                        let m = self.midpoint(a, b, &mut maps);
                        out.extend_from_slice(&[a, m, c, m, b, c]);
                    }
                    2 => {
                        // Rotate so the unmarked edge is c-a.
                        let unmarked = (!mask & 7).trailing_zeros() as usize;
                        let [a, b, c] = [v[(unmarked + 1) % 3], v[(unmarked + 2) % 3], v[unmarked]];
                        let m0 = self.midpoint(a, b, &mut maps);
                        let m1 = self.midpoint(b, c, &mut maps);
                        out.extend_from_slice(&[m0, b, m1]);
                        // The quad a, m0, m1, c along its shorter diagonal.
                        let p = |i: u32| self.vertices[i as usize].position;
                        if distance_squared(p(a), p(m1)) <= distance_squared(p(m0), p(c)) {
                            out.extend_from_slice(&[a, m0, m1, a, m1, c]);
                        } else {
                            out.extend_from_slice(&[a, m0, c, m0, m1, c]);
                        }
                    }
                    _ => {
                        let [a, b, c] = v;
                        let m0 = self.midpoint(a, b, &mut maps);
                        let m1 = self.midpoint(b, c, &mut maps);
                        let m2 = self.midpoint(c, a, &mut maps);
                        out.extend_from_slice(&[a, m0, m2, m0, b, m1, m2, m1, c, m0, m1, m2]);
                    }
                }
            }
            self.indices = out;
            self.triangle_part = parts;
        }
        Err(format!(
            "tessellation did not reach edge length {edge_length} in {MAX_PASSES} passes"
        ))
    }

    /// The vertex halfway along edge a-b, made once per edge. Its welded
    /// position is made once per pair of positions, so the copies of an edge
    /// across a seam share it.
    fn midpoint(&mut self, a: u32, b: u32, maps: &mut Midpoints) -> u32 {
        let key = (a.min(b), a.max(b));
        if let Some(&index) = maps.vertices.get(&key) {
            return index;
        }
        let (pa, pb) = (self.position_ids[a as usize], self.position_ids[b as usize]);
        let position_key = (pa.min(pb), pa.max(pb));
        let position_id = *maps.positions.entry(position_key).or_insert_with(|| {
            self.position_count += 1;
            self.position_count - 1
        });
        // (x + y) * 0.5 is symmetric, so a seam's copies get the same bits.
        let (x, y) = (&self.vertices[a as usize], &self.vertices[b as usize]);
        let half2 = |p: [f32; 2], q: [f32; 2]| [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5];
        let half3 = |p: [f32; 3], q: [f32; 3]| {
            [
                (p[0] + q[0]) * 0.5,
                (p[1] + q[1]) * 0.5,
                (p[2] + q[2]) * 0.5,
            ]
        };
        let half4 = |p: [f32; 4], q: [f32; 4]| {
            [
                (p[0] + q[0]) * 0.5,
                (p[1] + q[1]) * 0.5,
                (p[2] + q[2]) * 0.5,
                (p[3] + q[3]) * 0.5,
            ]
        };
        let tangent = if x.tangent == [0.0; 4] || y.tangent == [0.0; 4] {
            [0.0; 4]
        } else {
            let t = normalize_or(
                half3(
                    [x.tangent[0], x.tangent[1], x.tangent[2]],
                    [y.tangent[0], y.tangent[1], y.tangent[2]],
                ),
                [x.tangent[0], x.tangent[1], x.tangent[2]],
            );
            [
                t[0],
                t[1],
                t[2],
                if x.tangent[3] < 0.0 { -1.0 } else { 1.0 },
            ]
        };
        let vertex = StaticVertex {
            position: half3(x.position, y.position),
            normal: normalize_or(half3(x.normal, y.normal), [0.0; 3]),
            tangent,
            uv0: half2(x.uv0, y.uv0),
            uv1: half2(x.uv1, y.uv1),
            color: half4(x.color, y.color),
        };
        let index = self.vertices.len() as u32;
        self.vertices.push(vertex);
        self.position_ids.push(position_id);
        self.vertex_part.push(self.vertex_part[a as usize]);
        maps.vertices.insert(key, index);
        index
    }

    /// Vertex indices grouped by welded position (a counting sort).
    fn groups(&self) -> (Vec<u32>, Vec<u32>) {
        let count = self.position_count as usize;
        let mut offsets = vec![0u32; count + 1];
        for &id in &self.position_ids {
            offsets[id as usize + 1] += 1;
        }
        for i in 0..count {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut members = vec![0u32; self.position_ids.len()];
        for (vertex, &id) in self.position_ids.iter().enumerate() {
            members[cursor[id as usize] as usize] = vertex as u32;
            cursor[id as usize] += 1;
        }
        (offsets, members)
    }

    /// Move each welded position once, so every copy of it lands on the same
    /// point: by the mean of its copies' offsets (each distinct source and
    /// texture coordinate counted once), along the normalized sum of their
    /// distinct normals. `offsets` and `sources` are per vertex; `uv_sets`
    /// is the texture coordinate set each source reads. Returns each
    /// position's offset.
    fn displace(&mut self, offsets: &[f32], sources: &[u32], uv_sets: &[u32]) -> Vec<f32> {
        let (offsets_by_position, members) = self.groups();
        let fallback = self.face_normals_by_position();
        let mut moved = vec![0.0f32; self.position_count as usize];
        for (position, moved) in moved.iter_mut().enumerate() {
            let group = &members[offsets_by_position[position] as usize
                ..offsets_by_position[position + 1] as usize];
            let mut direction = [0.0f32; 3];
            let mut sum = 0.0f64;
            let mut samples = 0u32;
            for (i, &vertex) in group.iter().enumerate() {
                let v = &self.vertices[vertex as usize];
                let normal = v.normal;
                // Each distinct normal counts once, however many UV copies carry it.
                if !group[..i]
                    .iter()
                    .any(|&other| self.vertices[other as usize].normal == normal)
                {
                    direction = add(direction, normalize_or(normal, [0.0; 3]));
                }
                // Each distinct sample counts once: copies that read the same
                // texel of the same map are one reading.
                let read = |index: u32| {
                    let o = &self.vertices[index as usize];
                    let source = sources[index as usize];
                    let uv = if uv_sets[source as usize] == 0 {
                        o.uv0
                    } else {
                        o.uv1
                    };
                    (source, uv)
                };
                let this = read(vertex);
                if !group[..i].iter().any(|&other| read(other) == this) {
                    sum += f64::from(offsets[vertex as usize]);
                    samples += 1;
                }
            }
            let mut direction = normalize_or(direction, [0.0; 3]);
            if direction == [0.0; 3] {
                direction = normalize_or(fallback[position], [0.0; 3]);
            }
            let offset = (sum / f64::from(samples.max(1))) as f32;
            *moved = offset;
            for &vertex in group {
                let p = &mut self.vertices[vertex as usize].position;
                *p = add(*p, scale(direction, offset));
            }
        }
        moved
    }

    /// Angle-weighted face normals summed per welded position: the direction
    /// for a position whose vertex normals cancel or are missing.
    fn face_normals_by_position(&self) -> Vec<[f32; 3]> {
        let mut sums = vec![[0.0f32; 3]; self.position_count as usize];
        self.for_each_corner(|corner, weighted| {
            let id = self.position_ids[corner as usize] as usize;
            sums[id] = add(sums[id], weighted);
        });
        sums
    }

    /// For every triangle corner, the corner's vertex and the triangle's unit
    /// normal weighted by the corner's angle.
    fn for_each_corner(&self, mut visit: impl FnMut(u32, [f32; 3])) {
        for triangle in self.indices.chunks_exact(3) {
            let p =
                [triangle[0], triangle[1], triangle[2]].map(|i| self.vertices[i as usize].position);
            let normal = normalize_or(cross(sub(p[1], p[0]), sub(p[2], p[0])), [0.0; 3]);
            if normal == [0.0; 3] {
                continue;
            }
            for corner in 0..3 {
                let e0 = normalize_or(sub(p[(corner + 1) % 3], p[corner]), [0.0; 3]);
                let e1 = normalize_or(sub(p[(corner + 2) % 3], p[corner]), [0.0; 3]);
                let angle = dot(e0, e1).clamp(-1.0, 1.0).acos();
                visit(triangle[corner], scale(normal, angle));
            }
        }
    }

    /// New normals per smoothing group (one welded position and one source
    /// normal), then tangents from the displaced positions and TEXCOORD_0.
    fn relight(&mut self) {
        let (offsets, members) = self.groups();
        // Each vertex's group representative: the first copy of its position
        // whose source normal matches.
        let mut representative: Vec<u32> = (0..self.vertices.len() as u32).collect();
        for position in 0..self.position_count as usize {
            let group = &members[offsets[position] as usize..offsets[position + 1] as usize];
            for (i, &vertex) in group.iter().enumerate() {
                let normal = self.vertices[vertex as usize].normal;
                if let Some(&same) = group[..i].iter().find(|&&other| {
                    dot(self.vertices[other as usize].normal, normal) >= SMOOTH_GROUP_COS
                }) {
                    representative[vertex as usize] = representative[same as usize];
                }
            }
        }
        drop(members);
        let mut sums = vec![[0.0f32; 3]; self.vertices.len()];
        self.for_each_corner(|corner, weighted| {
            let r = representative[corner as usize] as usize;
            sums[r] = add(sums[r], weighted);
        });
        for vertex in 0..self.vertices.len() {
            let sum = sums[representative[vertex] as usize];
            let source = self.vertices[vertex].normal;
            self.vertices[vertex].normal = normalize_or(sum, source);
        }
        drop(sums);
        self.retangent();
    }

    /// Per-vertex tangents (Lengyel's method on TEXCOORD_0), for the vertices
    /// that had one; a vertex without a tangent keeps Bloom's
    /// missing-tangent value.
    fn retangent(&mut self) {
        let mut s = vec![[0.0f32; 3]; self.vertices.len()];
        let mut t = vec![[0.0f32; 3]; self.vertices.len()];
        for triangle in self.indices.chunks_exact(3) {
            let [a, b, c] =
                [triangle[0], triangle[1], triangle[2]].map(|i| &self.vertices[i as usize]);
            let (e1, e2) = (sub(b.position, a.position), sub(c.position, a.position));
            let (du1, dv1) = (b.uv0[0] - a.uv0[0], b.uv0[1] - a.uv0[1]);
            let (du2, dv2) = (c.uv0[0] - a.uv0[0], c.uv0[1] - a.uv0[1]);
            let r = (du1 * dv2 - du2 * dv1).recip();
            if !r.is_finite() {
                continue; // no UV area: this triangle says nothing about tangents
            }
            let sdir = scale(sub(scale(e1, dv2), scale(e2, dv1)), r);
            let tdir = scale(sub(scale(e2, du1), scale(e1, du2)), r);
            for &i in triangle {
                s[i as usize] = add(s[i as usize], sdir);
                t[i as usize] = add(t[i as usize], tdir);
            }
        }
        for (vertex, (sdir, tdir)) in self.vertices.iter_mut().zip(s.into_iter().zip(t)) {
            if vertex.tangent == [0.0; 4] {
                continue;
            }
            let n = vertex.normal;
            let old = [vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]];
            let orthogonal = |v: [f32; 3]| sub(v, scale(n, dot(n, v)));
            let mut tangent = normalize_or(orthogonal(sdir), [0.0; 3]);
            if tangent == [0.0; 3] {
                tangent = normalize_or(orthogonal(old), [0.0; 3]);
            }
            if tangent == [0.0; 3] {
                tangent = any_perpendicular(n);
            }
            let handedness = if dot(tdir, tdir) == 0.0 {
                vertex.tangent[3]
            } else if dot(cross(n, tangent), tdir) < 0.0 {
                -1.0
            } else {
                1.0
            };
            vertex.tangent = [tangent[0], tangent[1], tangent[2], handedness];
        }
    }
}

fn any_perpendicular(n: [f32; 3]) -> [f32; 3] {
    let axis = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize_or(cross(n, axis), [1.0, 0.0, 0.0])
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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

fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub(a, b);
    dot(d, d)
}

fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = dot(v, v).sqrt();
    if length.is_finite() && length > 1e-20 {
        scale(v, length.recip())
    } else {
        fallback
    }
}

#[cfg(test)]
#[path = "displace_tests.rs"]
mod tests;
