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
//! `material_height_source`) or from `--height-map` on the command line, which
//! overrides it for every primitive.
//!
//! Seams stay closed: vertices are welded by exact position before anything
//! moves, so the copies of one position on either side of a UV or normal seam
//! split the same edges at the same midpoints, take one height (the mean of
//! their samples) and move along one direction (the normalized sum of their
//! distinct normals). Normals are recomputed per smoothing group (one
//! position, one source normal), so hard edges stay hard and UV seams stay
//! smooth. Memory is bounded by a triangle budget (`--displace-max-triangles`)
//! that is checked before each refinement pass allocates.

use crate::meshlet::{StaticPrimitive, StaticVertex};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Output triangles the displaced primitives of one cook may hold in total.
pub(crate) const DEFAULT_MAX_TRIANGLES: u64 = 8_000_000;
/// Each pass at least halves every edge it splits; 48 passes cover any finite
/// ratio between a source edge and the target that fits the triangle budget.
const MAX_PASSES: u32 = 48;
/// The material extras key that names a height source.
pub(crate) const MATERIAL_EXTRAS_KEY: &str = "BLOOM_displacement";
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

    fn from_gltf(mode: gltf::texture::WrappingMode) -> Self {
        match mode {
            gltf::texture::WrappingMode::Repeat => Self::Repeat,
            gltf::texture::WrappingMode::ClampToEdge => Self::Clamp,
            gltf::texture::WrappingMode::MirroredRepeat => Self::Mirror,
        }
    }

    fn label(self) -> &'static str {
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

/// Where a height map's bytes come from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum HeightImage {
    File(PathBuf),
    /// An image embedded in a glTF buffer view.
    Bytes {
        label: String,
        bytes: Vec<u8>,
    },
}

impl HeightImage {
    fn label(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::Bytes { label, .. } => label.clone(),
        }
    }
}

/// A height map and how a material reads it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeightSource {
    pub image: HeightImage,
    pub wrap: [Wrap; 2],
    /// 0 reads TEXCOORD_0, 1 reads TEXCOORD_1.
    pub tex_coord: u32,
    /// Offset in mesh units for a height of 1 above the midpoint.
    pub scale: f32,
    /// The height (0 to 1) that leaves the surface where it is.
    pub midpoint: f32,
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

/// The height source a material names in `extras.BLOOM_displacement`:
///
/// ```json
/// "extras": { "BLOOM_displacement": {
///     "heightTexture": { "index": 3, "texCoord": 0 },
///     "scale": 0.02, "midpoint": 0.5 } }
/// ```
///
/// `index` is a glTF texture (its image and sampler wrap are used),
/// `texCoord` defaults to 0, `scale` is required and is in mesh units,
/// `midpoint` defaults to 0.5. glTF has no standard height field, so this is
/// Bloom's own, beside `extras.cloth`.
pub(crate) fn material_height_source(
    document: &gltf::Document,
    material: &gltf::Material<'_>,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
) -> Result<Option<HeightSource>, String> {
    let Some(raw) = material.extras().as_ref() else {
        return Ok(None);
    };
    let extras: serde_json::Value = serde_json::from_str(raw.get())
        .map_err(|error| format!("material extras are not JSON: {error}"))?;
    let Some(spec) = extras.get(MATERIAL_EXTRAS_KEY) else {
        return Ok(None);
    };
    let name = format!(
        "material {} {MATERIAL_EXTRAS_KEY}",
        material.index().map_or(-1, |index| index as i64)
    );
    let number = |key: &str| spec.get(key).and_then(serde_json::Value::as_f64);
    let scale = number("scale").ok_or_else(|| format!("{name} needs a number \"scale\""))?;
    let midpoint = match spec.get("midpoint") {
        None => 0.5,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("{name} \"midpoint\" must be a number"))?,
    };
    let texture_info = spec
        .get("heightTexture")
        .ok_or_else(|| format!("{name} needs \"heightTexture\": {{\"index\": N}}"))?;
    let index = texture_info
        .get("index")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("{name} heightTexture needs an integer \"index\""))?;
    let tex_coord = match texture_info.get("texCoord") {
        None => 0,
        Some(value) => value
            .as_u64()
            .filter(|value| *value <= 1)
            .ok_or_else(|| format!("{name} heightTexture texCoord must be 0 or 1"))?
            as u32,
    };
    let texture = document
        .textures()
        .nth(index as usize)
        .ok_or_else(|| format!("{name} names texture {index}, which does not exist"))?;
    let sampler = texture.sampler();
    let wrap = [
        Wrap::from_gltf(sampler.wrap_s()),
        Wrap::from_gltf(sampler.wrap_t()),
    ];
    let image = match texture.source().source() {
        gltf::image::Source::View { view, .. } => {
            let buffer = buffers
                .get(view.buffer().index())
                .ok_or_else(|| format!("{name}: buffer {} is missing", view.buffer().index()))?;
            let bytes = buffer
                .0
                .get(view.offset()..view.offset() + view.length())
                .ok_or_else(|| format!("{name}: the image's buffer view is out of range"))?;
            HeightImage::Bytes {
                label: format!("texture {index}"),
                bytes: bytes.to_vec(),
            }
        }
        gltf::image::Source::Uri { uri, .. } => {
            if uri.starts_with("data:") {
                return Err(format!(
                    "{name}: a data: URI height map is not read; put it in a file or a buffer view"
                ));
            }
            let path = base.map_or_else(|| PathBuf::from(uri), |base| base.join(uri));
            HeightImage::File(path)
        }
    };
    let source = HeightSource {
        image,
        wrap,
        tex_coord,
        scale: scale as f32,
        midpoint: midpoint as f32,
    };
    validate_height_params(&source, &name)?;
    Ok(Some(source))
}

pub(crate) fn validate_height_params(source: &HeightSource, name: &str) -> Result<(), String> {
    if !source.scale.is_finite() {
        return Err(format!("{name}: scale must be finite"));
    }
    if !source.midpoint.is_finite() {
        return Err(format!("{name}: midpoint must be finite"));
    }
    if source.tex_coord > 1 {
        return Err(format!("{name}: texture coordinate set must be 0 or 1"));
    }
    Ok(())
}

fn load_height_field(source: &HeightSource) -> Result<HeightField, String> {
    let label = source.image.label();
    let field = match &source.image {
        HeightImage::File(path) => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("read height map {}: {error}", path.display()))?;
            HeightField::decode(&bytes, source.wrap)
        }
        HeightImage::Bytes { bytes, .. } => HeightField::decode(bytes, source.wrap),
    };
    field.map_err(|error| format!("decode height map {label}: {error}"))
}

/// Displace every primitive that has a height source. Primitives without one
/// are left as they are and listed in the report.
pub(crate) fn displace_primitives(
    primitives: &mut [StaticPrimitive],
    material_heights: &BTreeMap<u32, HeightSource>,
    options: &DisplaceOptions,
) -> Result<serde_json::Value, String> {
    // One decoded map at a time: a cook over many 8K maps keeps one in memory.
    let mut cached: Option<(HeightSource, HeightField)> = None;
    let mut used = 0u64;
    let mut displaced = Vec::new();
    let mut skipped = Vec::new();
    for primitive in primitives.iter_mut() {
        let source = options.height_override.as_ref().or_else(|| {
            primitive
                .material_index
                .and_then(|index| material_heights.get(&index))
        });
        let Some(source) = source else {
            skipped.push(json!({
                "mesh": primitive.mesh_index,
                "primitive": primitive.primitive_index,
            }));
            continue;
        };
        if cached.as_ref().is_none_or(|(key, _)| key != source) {
            drop(cached.take()); // free the previous map before decoding the next
            cached = Some((source.clone(), load_height_field(source)?));
        }
        let field = &cached.as_ref().expect("cached above").1;
        let budget = options.max_triangles.saturating_sub(used);
        let stats = displace_primitive(primitive, field, source, options.edge_length, budget)
            .map_err(|error| {
                format!(
                    "displace mesh {} primitive {}: {error}",
                    primitive.mesh_index, primitive.primitive_index
                )
            })?;
        used += stats.output_triangles;
        displaced.push(json!({
            "mesh": primitive.mesh_index,
            "primitive": primitive.primitive_index,
            "height_map": source.image.label(),
            "wrap": [source.wrap[0].label(), source.wrap[1].label()],
            "tex_coord": source.tex_coord,
            "scale": source.scale,
            "midpoint": source.midpoint,
            "source_triangles": stats.source_triangles,
            "output_triangles": stats.output_triangles,
            "passes": stats.passes,
            "welded_positions": stats.welded_positions,
            "max_offset": stats.max_offset,
        }));
    }
    Ok(json!({
        "edge_length": options.edge_length,
        "max_triangles": options.max_triangles,
        "output_triangles": used,
        "displaced": displaced,
        "without_height": skipped,
    }))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DisplaceStats {
    pub source_triangles: u64,
    pub output_triangles: u64,
    pub passes: u32,
    pub welded_positions: u64,
    pub max_offset: f32,
}

/// Tessellate, displace and relight one primitive in place.
pub(crate) fn displace_primitive(
    primitive: &mut StaticPrimitive,
    field: &HeightField,
    source: &HeightSource,
    edge_length: f32,
    max_triangles: u64,
) -> Result<DisplaceStats, String> {
    if !(edge_length.is_finite() && edge_length > 0.0) {
        return Err(format!("edge length must be positive, got {edge_length}"));
    }
    let source_triangles = (primitive.indices.len() / 3) as u64;
    let mut mesh = Work::weld(
        std::mem::take(&mut primitive.vertices),
        std::mem::take(&mut primitive.indices),
    )?;
    let passes = mesh.tessellate(edge_length, max_triangles)?;
    let max_offset = mesh.displace(field, source);
    mesh.relight();
    let stats = DisplaceStats {
        source_triangles,
        output_triangles: (mesh.indices.len() / 3) as u64,
        passes,
        welded_positions: u64::from(mesh.position_count),
        max_offset,
    };
    primitive.vertices = mesh.vertices;
    primitive.indices = mesh.indices;
    // A flat-lit source (no normals) leaves here with shared vertices inside
    // each source triangle and rebuilt normals, smooth within it and hard
    // between them. That is no longer flat lighting: the hierarchy simplifies
    // it as an ordinary mesh and keeps its normals (#847).
    primitive.flat_lit = false;
    Ok(stats)
}

/// One refinement pass's new vertices, by edge, and new positions, by pair of
/// welded positions.
#[derive(Default)]
struct Midpoints {
    vertices: HashMap<(u32, u32), u32>,
    positions: HashMap<(u32, u32), u32>,
}

/// A primitive being displaced: its vertices, and for each the welded
/// position it is a copy of.
struct Work {
    vertices: Vec<StaticVertex>,
    indices: Vec<u32>,
    position_ids: Vec<u32>,
    position_count: u32,
}

impl Work {
    fn weld(vertices: Vec<StaticVertex>, indices: Vec<u32>) -> Result<Self, String> {
        let mut ids = HashMap::<[u32; 3], u32>::with_capacity(vertices.len());
        let mut position_ids = Vec::with_capacity(vertices.len());
        for vertex in &vertices {
            if !vertex.position.iter().all(|value| value.is_finite()) {
                return Err("a vertex position is not finite".to_string());
            }
            // + 0.0 turns -0.0 into 0.0, so the two weld.
            let key = vertex.position.map(|value| (value + 0.0).to_bits());
            let next = ids.len() as u32;
            position_ids.push(*ids.entry(key).or_insert(next));
        }
        let position_count = u32::try_from(ids.len()).map_err(|_| "too many positions")?;
        Ok(Self {
            vertices,
            indices,
            position_ids,
            position_count,
        })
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
            let indices = std::mem::take(&mut self.indices);
            for (triangle, mask) in indices.chunks_exact(3).zip(masks) {
                let v = [triangle[0], triangle[1], triangle[2]];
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
    /// point. Returns the largest offset.
    fn displace(&mut self, field: &HeightField, source: &HeightSource) -> f32 {
        let (offsets, members) = self.groups();
        let fallback = self.face_normals_by_position();
        let mut max_offset = 0.0f32;
        for position in 0..self.position_count as usize {
            let group = &members[offsets[position] as usize..offsets[position + 1] as usize];
            let mut direction = [0.0f32; 3];
            let mut heights = 0.0f64;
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
                let uv = if source.tex_coord == 0 { v.uv0 } else { v.uv1 };
                if !group[..i].iter().any(|&other| {
                    let o = &self.vertices[other as usize];
                    (if source.tex_coord == 0 { o.uv0 } else { o.uv1 }) == uv
                }) {
                    heights += f64::from(field.sample(uv));
                    samples += 1;
                }
            }
            let mut direction = normalize_or(direction, [0.0; 3]);
            if direction == [0.0; 3] {
                direction = normalize_or(fallback[position], [0.0; 3]);
            }
            let height = (heights / f64::from(samples.max(1))) as f32;
            let offset = (height - source.midpoint) * source.scale;
            max_offset = max_offset.max(offset.abs());
            for &vertex in group {
                let p = &mut self.vertices[vertex as usize].position;
                *p = add(*p, scale(direction, offset));
            }
        }
        max_offset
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
