//! glTF-to-meshlet cooking and command-line reporting.

use crate::displace::{
    displace_primitives, material_height_source, validate_height_params, DisplaceOptions,
    HeightImage, HeightSource, MaterialHeights, Wrap,
};
use crate::geometry_format::{
    decode_geometry, encode_geometry, encode_geometry_with_vertex_encoding, geometry_source_sha256,
    hex_hash, measure_vertex_error, CompatibilityReason, CompatibilityRecord, DEFAULT_PAGE_BYTES,
};
use crate::geometry_quantization::VertexEncoding;
use crate::hierarchy::{
    build_meshlet_hierarchy, build_spatial_leaf_meshlets, offset_relations, order_for_streaming,
    HierarchyStats,
};
use crate::meshlet::{build_leaf_meshlets, Meshlet, MeshletLimits, StaticPrimitive, StaticVertex};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) const GEOMETRY_RECIPE_VERSION: u32 = 7;
/// The displacement recipe a store build key names beside the geometry
/// recipe: bump it when the same heights would displace differently.
pub(crate) const DISPLACEMENT_RECIPE_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
struct CookOptions {
    meshlet_limits: MeshletLimits,
    page_bytes: u32,
    hierarchy_levels: u32,
    vertex_encoding: VertexEncoding,
    /// `--displace`: tessellate and displace by height before the build.
    displace: Option<DisplaceOptions>,
}

impl Default for CookOptions {
    fn default() -> Self {
        Self {
            meshlet_limits: MeshletLimits::default(),
            page_bytes: DEFAULT_PAGE_BYTES,
            hierarchy_levels: 0,
            vertex_encoding: VertexEncoding::Float32,
            displace: None,
        }
    }
}

#[derive(Debug)]
struct GeometrySource {
    source_sha256: [u8; 32],
    primitives: Vec<StaticPrimitive>,
    compatibility: Vec<CompatibilityRecord>,
    source_meshes: usize,
    source_primitives: usize,
    eligible_triangles: u64,
    sanitized_non_finite_tangent_vertices: u64,
    /// Height sources named by materials (`extras.BLOOM_displacement`), read
    /// only for a displaced cook.
    material_heights: MaterialHeights,
    /// What `--displace` did, for the report.
    displacement: Option<serde_json::Value>,
}

pub(crate) struct PreparedGeometry {
    options: CookOptions,
    source: GeometrySource,
    /// What decides a displaced cook's result, for the build key and the
    /// manifest settings: the edge length and each height source's content
    /// hash, scale, midpoint, wrap, UV set and transform.
    displacement_key: Option<serde_json::Value>,
}

pub(crate) struct CookedGeometry {
    pub bytes: Vec<u8>,
    pub report: serde_json::Value,
}

impl PreparedGeometry {
    pub fn source_sha256(&self) -> [u8; 32] {
        self.source.source_sha256
    }

    pub fn build_key_sha256(&self) -> [u8; 32] {
        let base = geometry_build_key_sha256(
            self.source.source_sha256,
            self.options.meshlet_limits.max_vertices,
            self.options.meshlet_limits.max_triangles,
            self.options.page_bytes,
            self.options.hierarchy_levels,
            self.options.vertex_encoding,
        );
        displaced_build_key_sha256(base, self.displacement_key.as_ref())
    }

    pub fn settings_json(&self) -> serde_json::Value {
        let mut settings = json!({
            "hierarchy_levels": self.options.hierarchy_levels,
            "max_triangles_per_meshlet": self.options.meshlet_limits.max_triangles,
            "max_vertices_per_meshlet": self.options.meshlet_limits.max_vertices,
            "page_budget_bytes": self.options.page_bytes,
            "vertex_format": self.options.vertex_encoding.label(),
        });
        if let Some(key) = &self.displacement_key {
            settings["displacement"] = key.clone();
        }
        settings
    }

    /// The content hashes of the height maps, for the manifest's dependencies.
    pub fn height_map_sha256s(&self) -> Vec<String> {
        height_map_sha256s(self.displacement_key.as_ref())
    }

    pub fn expected_format_version(&self) -> u32 {
        match self.options.vertex_encoding {
            VertexEncoding::Float32 => crate::geometry_format::VERSION,
            VertexEncoding::Quantized => crate::geometry_format::QUANTIZED_VERSION,
        }
    }
}

pub(crate) fn geometry_build_key_sha256(
    source_sha256: [u8; 32],
    max_vertices: u32,
    max_triangles: u32,
    page_bytes: u32,
    hierarchy_levels: u32,
    vertex_encoding: VertexEncoding,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"bloom-geometry-recipe\0");
    hasher.update(GEOMETRY_RECIPE_VERSION.to_le_bytes());
    hasher.update(source_sha256);
    hasher.update(max_vertices.to_le_bytes());
    hasher.update(max_triangles.to_le_bytes());
    hasher.update(page_bytes.to_le_bytes());
    hasher.update(hierarchy_levels.to_le_bytes());
    hasher.update(
        match vertex_encoding {
            VertexEncoding::Float32 => 1u32,
            VertexEncoding::Quantized => 2u32,
        }
        .to_le_bytes(),
    );
    hasher.finalize().into()
}

/// A store build key for a displaced cook: the geometry key extended by the
/// displacement settings (`None`: the geometry key as it is).
pub(crate) fn displaced_build_key_sha256(
    base: [u8; 32],
    displacement: Option<&serde_json::Value>,
) -> [u8; 32] {
    let Some(displacement) = displacement else {
        return base;
    };
    let mut hasher = Sha256::new();
    hasher.update(b"bloom-geometry-displacement\0");
    hasher.update(base);
    // serde_json writes object keys sorted, so this is canonical.
    hasher.update(serde_json::to_vec(displacement).expect("JSON values serialize"));
    hasher.finalize().into()
}

/// The distinct height map hashes a displacement key names, sorted.
pub(crate) fn height_map_sha256s(displacement: Option<&serde_json::Value>) -> Vec<String> {
    let mut hashes: Vec<String> = displacement
        .and_then(|key| key.get("heights"))
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|height| height.get("image_sha256")?.as_str().map(str::to_string))
        .collect();
    hashes.sort();
    hashes.dedup();
    hashes
}

/// Read the source and the height sources, but do not displace yet: a store
/// whose build key matches never needs to.
pub(crate) fn prepare_geometry(input: &Path, flags: &[String]) -> Result<PreparedGeometry, String> {
    let options = parse_options(flags)?;
    let source = load_geometry_source_with(input, options.displace.is_some())?;
    let displacement_key = match &options.displace {
        None => None,
        Some(displace) => {
            let heights = match &displace.height_override {
                Some(source) => vec![source.key_json(None)?],
                None => source
                    .material_heights
                    .sources
                    .iter()
                    .map(|(material, height)| height.key_json(Some(*material)))
                    .collect::<Result<Vec<_>, _>>()?,
            };
            Some(json!({
                "recipe_version": DISPLACEMENT_RECIPE_VERSION,
                "edge_length": displace.edge_length,
                "heights": heights,
            }))
        }
    };
    Ok(PreparedGeometry {
        options,
        source,
        displacement_key,
    })
}

pub fn cook_geometry_command(
    input: &Path,
    output: &Path,
    flags: &[String],
) -> Result<String, String> {
    let prepared = prepare_geometry(input, flags)?;
    let mut cooked = cook_prepared_geometry(input, prepared)?;
    write_atomically(output, &cooked.bytes)?;
    cooked.report["output"] = json!(output.display().to_string());
    serde_json::to_string_pretty(&cooked.report)
        .map_err(|error| format!("serialize geometry report: {error}"))
}

pub(crate) fn cook_prepared_geometry(
    input: &Path,
    prepared: PreparedGeometry,
) -> Result<CookedGeometry, String> {
    let options = prepared.options;
    let mut source = prepared.source;
    if let Some(displace) = &options.displace {
        source.displacement = Some(displace_primitives(
            &mut source.primitives,
            &source.material_heights,
            displace,
        )?);
    }
    let mut meshlets = Vec::<Meshlet>::new();
    let mut hierarchy = HierarchyStats::default();
    for primitive in &source.primitives {
        let leaves = if options.hierarchy_levels == 0 {
            build_leaf_meshlets(primitive, options.meshlet_limits)?
        } else {
            build_spatial_leaf_meshlets(primitive, options.meshlet_limits)?
        };
        if options.hierarchy_levels == 0 {
            meshlets.extend(leaves);
        } else {
            let base = meshlets.len();
            let (mut primitive_hierarchy, stats) =
                build_meshlet_hierarchy(leaves, options.meshlet_limits, options.hierarchy_levels)?;
            offset_relations(&mut primitive_hierarchy, base)?;
            hierarchy.merge(stats);
            meshlets.extend(primitive_hierarchy);
        }
    }
    if options.hierarchy_levels != 0 {
        order_for_streaming(&mut meshlets)?;
    }
    let bytes = encode_geometry_with_vertex_encoding(
        &meshlets,
        &source.compatibility,
        source.source_sha256,
        options.page_bytes,
        options.vertex_encoding,
    )?;
    let archive = decode_geometry(&bytes)?;
    let quantization = measure_vertex_error(&meshlets, &bytes)?;
    let float32_archive = if options.vertex_encoding == VertexEncoding::Quantized {
        Some(decode_geometry(&encode_geometry(
            &meshlets,
            &source.compatibility,
            source.source_sha256,
            options.page_bytes,
        )?)?)
    } else {
        None
    };
    let baseline_payload_bytes = float32_archive
        .as_ref()
        .map_or_else(|| archive.payload_bytes(), |value| value.payload_bytes());
    let baseline_root_page_bytes = float32_archive.as_ref().map_or_else(
        || archive.coarse_root_page_bytes(),
        |value| value.coarse_root_page_bytes(),
    );
    let payload_reduction_bytes = baseline_payload_bytes.saturating_sub(archive.payload_bytes());
    let root_reduction_bytes =
        baseline_root_page_bytes.saturating_sub(archive.coarse_root_page_bytes());
    let reduction_percent = |reduction: u64, baseline: u64| {
        if baseline == 0 {
            0.0
        } else {
            reduction as f64 * 100.0 / baseline as f64
        }
    };

    let mut report = json!({
        "schema": "bloom-geometry-cook-report-v1",
        "input": input.display().to_string(),
        "output": serde_json::Value::Null,
        "format_version": archive.format_version,
        "source_sha256": hex_hash(archive.source_sha256),
        "payload_sha256": hex_hash(archive.payload_sha256),
        "source": {
            "meshes": source.source_meshes,
            "primitives": source.source_primitives,
            "eligible_triangles": source.eligible_triangles,
            "sanitized_non_finite_tangent_vertices":
                source.sanitized_non_finite_tangent_vertices,
        },
        "cooked": {
            "meshlets": archive.clusters.len(),
            "triangles": archive.triangle_count(),
            "pages": archive.pages.len(),
            "payload_bytes": archive.payload_bytes(),
            "page_budget_bytes": archive.page_budget_bytes,
            "maximum_page_bytes": archive.maximum_page_bytes(),
            "vertex_encoding": {
                "name": archive.vertex_encoding.label(),
                "stride_bytes": archive.vertex_encoding.stride(),
                "float32_baseline_payload_bytes": baseline_payload_bytes,
                "payload_reduction_bytes": payload_reduction_bytes,
                "payload_reduction_percent":
                    reduction_percent(payload_reduction_bytes, baseline_payload_bytes),
                "float32_baseline_root_page_bytes": baseline_root_page_bytes,
                "root_page_reduction_bytes": root_reduction_bytes,
                "root_page_reduction_percent":
                    reduction_percent(root_reduction_bytes, baseline_root_page_bytes),
                "max_position_absolute_error": quantization.max_position_absolute_error,
                "max_position_cluster_relative_error":
                    quantization.max_position_cluster_relative_error,
                "max_normal_angular_error_degrees":
                    quantization.max_normal_angular_error_degrees,
                "max_tangent_angular_error_degrees":
                    quantization.max_tangent_angular_error_degrees,
                "max_uv_absolute_error": quantization.max_uv_absolute_error,
                "max_color_absolute_error": quantization.max_color_absolute_error,
                "max_tangent_handedness_error":
                    quantization.max_tangent_handedness_error,
            },
            "max_vertices_per_meshlet": options.meshlet_limits.max_vertices,
            "max_triangles_per_meshlet": options.meshlet_limits.max_triangles,
            "leaf_hierarchy_only": options.hierarchy_levels == 0,
            "hierarchy": {
                "requested_levels": options.hierarchy_levels,
                "leaf_clusters": hierarchy.leaf_clusters,
                "leaf_triangles": hierarchy.leaf_triangles,
                "leaf_payload_bytes": hierarchy.leaf_payload_bytes,
                "parent_clusters": hierarchy.parent_clusters,
                "root_clusters": hierarchy.root_clusters,
                "root_triangles": hierarchy.root_triangles,
                "maximum_level": hierarchy.maximum_level,
                "maximum_absolute_error": hierarchy.maximum_error,
                "root_payload_bytes": hierarchy.root_payload_bytes,
                "root_pages": archive.coarse_root_page_count(),
                "root_resident_page_bytes": archive.coarse_root_page_bytes(),
                "root_clusters_by_level": hierarchy.root_clusters_by_level,
                "root_payload_bytes_by_level": hierarchy.root_payload_bytes_by_level,
            },
        },
        "compatibility": compatibility_json(&archive.compatibility),
        "shipping_runtime_changes": {
            "passes": 0,
            "draws": 0,
            "buffers": 0,
            "shader_branches": 0,
        }
    });
    if let Some(displacement) = source.displacement {
        report["displacement"] = displacement;
    }
    Ok(CookedGeometry { bytes, report })
}

pub fn inspect_geometry_command(input: &Path) -> Result<String, String> {
    let bytes = std::fs::read(input).map_err(|error| format!("read {input:?}: {error}"))?;
    let archive = decode_geometry(&bytes)?;
    serde_json::to_string_pretty(&json!({
        "schema": "bloom-geometry-inspect-report-v1",
        "input": input.display().to_string(),
        "format_version": archive.format_version,
        "vertex_encoding": archive.vertex_encoding.label(),
        "vertex_stride_bytes": archive.vertex_encoding.stride(),
        "file_bytes": bytes.len(),
        "source_sha256": hex_hash(archive.source_sha256),
        "payload_sha256": hex_hash(archive.payload_sha256),
        "meshlets": archive.clusters.len(),
        "triangles": archive.triangle_count(),
        "pages": archive.pages.len(),
        "payload_bytes": archive.payload_bytes(),
        "page_budget_bytes": archive.page_budget_bytes,
        "maximum_page_bytes": archive.maximum_page_bytes(),
        "coarse_root_pages": archive.coarse_root_page_count(),
        "coarse_root_page_bytes": archive.coarse_root_page_bytes(),
        "compatibility": compatibility_json(&archive.compatibility),
        "validation": "pass",
    }))
    .map_err(|error| format!("serialize geometry inspection: {error}"))
}

fn compatibility_json(records: &[CompatibilityRecord]) -> serde_json::Value {
    serde_json::Value::Array(
        records
            .iter()
            .map(|record| {
                json!({
                    "mesh": record.mesh_index,
                    "primitive": record.primitive_index,
                    "reason": record.reason.label(),
                    "detail": record.detail,
                })
            })
            .collect(),
    )
}

fn parse_options(flags: &[String]) -> Result<CookOptions, String> {
    let mut options = CookOptions::default();
    let mut height = HeightFlags::default();
    let mut index = 0;
    while index < flags.len() {
        let flag = &flags[index];
        let value = flags
            .get(index + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        if height.take(flag, value)? {
            index += 2;
            continue;
        }
        if flag == "--vertex-format" {
            options.vertex_encoding = match value.as_str() {
                "float32" => VertexEncoding::Float32,
                "quantized32" => VertexEncoding::Quantized,
                _ => {
                    return Err(format!(
                        "--vertex-format must be float32 or quantized32, got {value:?}"
                    ))
                }
            };
            index += 2;
            continue;
        }
        let parsed = value
            .parse::<u32>()
            .map_err(|_| format!("{flag} requires an unsigned integer, got {value:?}"))?;
        match flag.as_str() {
            "--max-vertices" => options.meshlet_limits.max_vertices = parsed,
            "--max-triangles" => options.meshlet_limits.max_triangles = parsed,
            "--page-bytes" => options.page_bytes = parsed,
            "--hierarchy-levels" => options.hierarchy_levels = parsed,
            _ => return Err(format!("unknown geometry option {flag:?}")),
        }
        index += 2;
    }
    options.meshlet_limits.validate()?;
    if options.hierarchy_levels > 16 {
        return Err(format!(
            "geometry hierarchy levels must be in 0..=16, got {}",
            options.hierarchy_levels
        ));
    }
    // The format writer owns the exact power-of-two/range validation. This
    // dry call keeps CLI errors local without duplicating that contract.
    if options.page_bytes == 0 {
        return Err("geometry page budget must be greater than zero".to_string());
    }
    options.displace = height.finish()?;
    Ok(options)
}

/// The displacement flags, gathered before they are checked together.
#[derive(Default)]
struct HeightFlags {
    edge_length: Option<f32>,
    max_triangles: Option<u64>,
    map: Option<PathBuf>,
    scale: Option<f32>,
    midpoint: Option<f32>,
    wrap: Option<Wrap>,
    tex_coord: Option<u32>,
}

impl HeightFlags {
    fn take(&mut self, flag: &str, value: &str) -> Result<bool, String> {
        let float = || {
            value
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| format!("{flag} requires a finite number, got {value:?}"))
        };
        match flag {
            "--displace" => self.edge_length = Some(float()?),
            "--displace-max-triangles" => {
                self.max_triangles =
                    Some(value.parse::<u64>().map_err(|_| {
                        format!("{flag} requires an unsigned integer, got {value:?}")
                    })?)
            }
            "--height-map" => self.map = Some(PathBuf::from(value)),
            "--height-scale" => self.scale = Some(float()?),
            "--height-midpoint" => self.midpoint = Some(float()?),
            "--height-wrap" => self.wrap = Some(Wrap::parse(value)?),
            "--height-uv" => {
                self.tex_coord = Some(match value {
                    "0" => 0,
                    "1" => 1,
                    _ => return Err(format!("{flag} must be 0 or 1, got {value:?}")),
                })
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn finish(self) -> Result<Option<DisplaceOptions>, String> {
        let Some(edge_length) = self.edge_length else {
            if self.max_triangles.is_some()
                || self.map.is_some()
                || self.scale.is_some()
                || self.midpoint.is_some()
                || self.wrap.is_some()
                || self.tex_coord.is_some()
            {
                return Err(
                    "the height and displacement flags need --displace <edge length>".to_string(),
                );
            }
            return Ok(None);
        };
        if edge_length <= 0.0 {
            return Err(format!(
                "--displace edge length must be greater than zero, got {edge_length}"
            ));
        }
        let max_triangles = self
            .max_triangles
            .unwrap_or(crate::displace::DEFAULT_MAX_TRIANGLES);
        if max_triangles == 0 {
            return Err("--displace-max-triangles must be greater than zero".to_string());
        }
        let height_override = match self.map {
            Some(path) => {
                let source = HeightSource {
                    image: HeightImage::File(path),
                    wrap: [self.wrap.unwrap_or(Wrap::Repeat); 2],
                    tex_coord: self.tex_coord.unwrap_or(0),
                    transform: None,
                    scale: self.scale.ok_or(
                        "--height-map needs --height-scale (mesh units for a height of 1)",
                    )?,
                    midpoint: self.midpoint.unwrap_or(0.5),
                };
                validate_height_params(&source, "--height-map")?;
                Some(source)
            }
            None if self.scale.is_some()
                || self.midpoint.is_some()
                || self.wrap.is_some()
                || self.tex_coord.is_some() =>
            {
                return Err(
                    "--height-scale, --height-midpoint, --height-wrap and --height-uv \
                            describe --height-map; a material's height carries its own"
                        .to_string(),
                );
            }
            None => None,
        };
        Ok(Some(DisplaceOptions {
            edge_length,
            max_triangles,
            height_override,
        }))
    }
}

#[cfg(test)]
fn load_geometry_source(path: &Path) -> Result<GeometrySource, String> {
    load_geometry_source_with(path, false)
}

fn load_geometry_source_with(path: &Path, read_heights: bool) -> Result<GeometrySource, String> {
    let source_bytes = std::fs::read(path).map_err(|error| format!("read {path:?}: {error}"))?;
    let mut gltf = bloom_shared::models::parse_gltf_document(&source_bytes)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let buffers = gltf::import_buffers(&gltf.document, path.parent(), gltf.blob.take())
        .map_err(|error| format!("load buffers for {}: {error}", path.display()))?;
    let skinned_meshes: HashSet<usize> = gltf
        .nodes()
        .filter(|node| node.skin().is_some())
        .filter_map(|node| node.mesh().map(|mesh| mesh.index()))
        .collect();

    let buffer_slices = buffers
        .iter()
        .map(|buffer| buffer.0.as_slice())
        .collect::<Vec<_>>();
    let source_sha256 = geometry_source_sha256(&source_bytes, &buffer_slices);

    let mut primitives = Vec::new();
    let mut compatibility = Vec::new();
    let mut source_primitives = 0usize;
    let mut eligible_triangles = 0u64;
    let mut sanitized_non_finite_tangent_vertices = 0u64;
    let source_meshes = gltf.meshes().len();
    let mut material_heights = MaterialHeights::default();
    if read_heights {
        for material in gltf.materials() {
            let Some(index) = material.index() else {
                continue;
            };
            if let Some(height) =
                material_height_source(&gltf.document, &material, &buffers, path.parent())?
            {
                material_heights.sources.insert(index as u32, height);
                if material.normal_texture().is_some() {
                    material_heights.normal_mapped.insert(index as u32);
                }
            }
        }
    }

    for mesh in gltf.meshes() {
        for primitive in mesh.primitives() {
            source_primitives += 1;
            let mesh_index = mesh.index() as u32;
            let primitive_index = primitive.index() as u32;
            let material = primitive.material();
            let material_index = material.index().map(|index| index as u32);
            let base_color_factor = runtime_base_color_factor(&material);

            let compatibility_reason = if primitive.mode() != gltf::mesh::Mode::Triangles {
                Some((
                    CompatibilityReason::NonTriangleTopology,
                    mode_code(primitive.mode()),
                ))
            } else if skinned_meshes.contains(&mesh.index()) {
                Some((CompatibilityReason::Skinned, 0))
            } else if primitive.morph_targets().next().is_some() {
                Some((CompatibilityReason::MorphTargets, 0))
            } else if material.alpha_mode() == gltf::material::AlphaMode::Blend {
                Some((
                    CompatibilityReason::AlphaBlend,
                    material_index.unwrap_or(u32::MAX),
                ))
            } else if material_has_active_transmission(&material) {
                Some((
                    CompatibilityReason::Transmission,
                    material_index.unwrap_or(u32::MAX),
                ))
            } else if material_has_layered_pbr(&material) {
                Some((
                    CompatibilityReason::LayeredPbr,
                    material_index.unwrap_or(u32::MAX),
                ))
            } else {
                None
            };
            if let Some((reason, detail)) = compatibility_reason {
                compatibility.push(CompatibilityRecord {
                    mesh_index,
                    primitive_index,
                    reason,
                    detail,
                });
                continue;
            }

            let reader = primitive
                .reader(|buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));
            let positions: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| {
                    format!("mesh {mesh_index} primitive {primitive_index} is missing POSITION")
                })?
                .collect();
            if positions.is_empty() {
                return Err(format!(
                    "mesh {mesh_index} primitive {primitive_index} has no positions"
                ));
            }
            let indices: Vec<u32> = match reader.read_indices() {
                Some(indices) => indices.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            if indices.is_empty() || !indices.len().is_multiple_of(3) {
                return Err(format!(
                    "mesh {mesh_index} primitive {primitive_index} has {} indices, \
                     expected a non-empty triangle list",
                    indices.len()
                ));
            }
            if let Some(index) = indices
                .iter()
                .find(|index| **index as usize >= positions.len())
            {
                return Err(format!(
                    "mesh {mesh_index} primitive {primitive_index} index {index} \
                     exceeds {} positions",
                    positions.len()
                ));
            }

            let has_normals = reader.read_normals().is_some();
            let normals = match reader.read_normals() {
                Some(normals) => collect_attribute(
                    normals,
                    positions.len(),
                    mesh_index,
                    primitive_index,
                    "NORMAL",
                )?,
                None => vec![[0.0; 3]; positions.len()], // (light_flat below)
            };
            let mut tangents = match reader.read_tangents() {
                Some(tangents) => collect_attribute(
                    tangents,
                    positions.len(),
                    mesh_index,
                    primitive_index,
                    "TANGENT",
                )?,
                None => vec![[0.0; 4]; positions.len()],
            };
            for tangent in &mut tangents {
                if sanitize_non_finite_tangent(tangent) {
                    sanitized_non_finite_tangent_vertices += 1;
                }
            }
            let uv0 = match reader.read_tex_coords(0) {
                Some(uvs) => collect_attribute(
                    uvs.into_f32(),
                    positions.len(),
                    mesh_index,
                    primitive_index,
                    "TEXCOORD_0",
                )?,
                None => vec![[0.0; 2]; positions.len()],
            };
            let uv1 = match reader.read_tex_coords(1) {
                Some(uvs) => collect_attribute(
                    uvs.into_f32(),
                    positions.len(),
                    mesh_index,
                    primitive_index,
                    "TEXCOORD_1",
                )?,
                None => vec![[0.0; 2]; positions.len()],
            };
            let colors = match reader.read_colors(0) {
                Some(colors) => collect_attribute(
                    colors.into_rgba_f32(),
                    positions.len(),
                    mesh_index,
                    primitive_index,
                    "COLOR_0",
                )?,
                None => vec![[1.0; 4]; positions.len()],
            };
            let mut indices = indices;
            let mut vertices: Vec<StaticVertex> = positions
                .into_iter()
                .zip(normals)
                .zip(tangents)
                .zip(uv0)
                .zip(uv1)
                .zip(colors)
                .map(
                    |(((((position, normal), tangent), uv0), uv1), color)| StaticVertex {
                        position,
                        normal,
                        tangent,
                        uv0,
                        uv1,
                        color: multiply_rgba(color, base_color_factor),
                    },
                )
                .collect();
            if !has_normals {
                (vertices, indices) = light_flat(&vertices, &indices);
            }
            eligible_triangles += (indices.len() / 3) as u64;
            primitives.push(StaticPrimitive {
                mesh_index,
                primitive_index,
                material_index,
                double_sided: material.double_sided(),
                alpha_masked: material.alpha_mode() == gltf::material::AlphaMode::Mask,
                flat_lit: !has_normals,
                vertices,
                indices,
            });
        }
    }

    if source_primitives == 0 {
        return Err(format!("{} contains no mesh primitives", path.display()));
    }
    Ok(GeometrySource {
        source_sha256,
        primitives,
        compatibility,
        source_meshes,
        source_primitives,
        eligible_triangles,
        sanitized_non_finite_tangent_vertices,
        material_heights,
        displacement: None,
    })
}

fn sanitize_non_finite_tangent(tangent: &mut [f32; 4]) -> bool {
    if tangent.iter().all(|component| component.is_finite()) {
        return false;
    }
    // glTF tangents are optional. A malformed optional tangent cannot be
    // reconstructed faithfully, so retain Bloom's established missing-
    // tangent contract instead of feeding NaN into meshoptimizer or inventing
    // a direction that would enable normal mapping.
    *tangent = [0.0; 4];
    true
}

fn material_has_active_transmission(material: &gltf::Material<'_>) -> bool {
    material.transmission().is_some_and(|transmission| {
        let factor = transmission.transmission_factor();
        factor.is_finite() && factor > 0.0
    })
}

fn material_has_layered_pbr(material: &gltf::Material<'_>) -> bool {
    // The virtual material ABI currently owns base metallic/roughness and
    // specular-glossiness only. Conservatively keep any explicitly authored
    // layered extension on the ordinary renderer—even an authored default—so
    // a future virtual implementation cannot reinterpret it silently.
    // Specular and IOR are the exception: exporters often write their
    // defaults, which the engine takes. It refuses the whole archive for
    // other values, except on alpha-masked geometry, which it draws the
    // ordinary way.
    if material.alpha_mode() != gltf::material::AlphaMode::Mask
        && bloom_shared::models::material_has_own_specular_or_ior(material)
    {
        return true;
    }
    [
        "KHR_materials_clearcoat",
        "KHR_materials_sheen",
        "KHR_materials_anisotropy",
        "KHR_materials_iridescence",
    ]
    .into_iter()
    .any(|extension| material.extension_value(extension).is_some())
}

fn collect_attribute<T>(
    values: impl Iterator<Item = T>,
    expected: usize,
    mesh_index: u32,
    primitive_index: u32,
    semantic: &str,
) -> Result<Vec<T>, String> {
    let values: Vec<_> = values.collect();
    if values.len() != expected {
        return Err(format!(
            "mesh {mesh_index} primitive {primitive_index} {semantic} count {} \
             does not match POSITION count {expected}",
            values.len()
        ));
    }
    Ok(values)
}

/// A mesh without normals as the runtime loader draws it: each triangle with its own three vertices
/// and its own normal, and no tangents.
pub(crate) fn light_flat(
    vertices: &[StaticVertex],
    indices: &[u32],
) -> (Vec<StaticVertex>, Vec<u32>) {
    let positions: Vec<[f32; 3]> = vertices.iter().map(|vertex| vertex.position).collect();
    let (corners, normals) = bloom_shared::models::flat_corners(&positions, indices);
    let vertices: Vec<StaticVertex> = corners
        .into_iter()
        .zip(normals)
        .map(|(corner, normal)| StaticVertex {
            normal,
            tangent: [0.0; 4],
            ..vertices[corner as usize]
        })
        .collect();
    let indices = (0..vertices.len() as u32).collect();
    (vertices, indices)
}

/// Match the runtime glTF loader's vertex-color contract. Bloom carries the
/// material base/diffuse factor in `Vertex3D::color`; the global material
/// record intentionally contains only texture/scalar response state. Virtual
/// vertices therefore have to bake the same factor or residency changes the
/// authored color.
fn runtime_base_color_factor(material: &gltf::Material<'_>) -> [f32; 4] {
    let pbr = material.pbr_metallic_roughness();
    if pbr.base_color_texture().is_none() {
        if let Some(spec_gloss) = material.pbr_specular_glossiness() {
            let diffuse = spec_gloss.diffuse_factor();
            if spec_gloss.specular_glossiness_texture().is_some() {
                return diffuse;
            }
            return specgloss_to_metalrough(diffuse, spec_gloss.specular_factor()).0;
        }
    }
    pbr.base_color_factor()
}

fn multiply_rgba(lhs: [f32; 4], rhs: [f32; 4]) -> [f32; 4] {
    [
        lhs[0] * rhs[0],
        lhs[1] * rhs[1],
        lhs[2] * rhs[2],
        lhs[3] * rhs[3],
    ]
}

/// Khronos' reference specular-glossiness to metallic-roughness base-color
/// conversion, kept byte-for-byte equivalent to the runtime importer.
fn specgloss_to_metalrough(diffuse: [f32; 4], specular: [f32; 3]) -> ([f32; 4], f32) {
    let dielectric_specular = 0.04_f32;
    let epsilon = 1e-6_f32;
    let one_minus_dielectric = 1.0 - dielectric_specular;
    let diffuse_max = diffuse[0].max(diffuse[1]).max(diffuse[2]);
    let specular_max = specular[0].max(specular[1]).max(specular[2]);
    let a = dielectric_specular;
    let b = diffuse_max * one_minus_dielectric / dielectric_specular.max(epsilon) + specular_max
        - 2.0 * dielectric_specular;
    let c = dielectric_specular - specular_max;
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let metallic = if specular_max < dielectric_specular {
        0.0
    } else {
        (((-b + discriminant.sqrt()) / (2.0 * a)).clamp(0.0, 1.0)).min(1.0)
    };
    let diffuse_branch_scale =
        one_minus_dielectric / (1.0 - metallic * dielectric_specular).max(epsilon);
    let metal_weight = metallic * metallic;
    let lerp = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
    (
        [
            lerp(diffuse[0] * diffuse_branch_scale, specular[0], metal_weight).clamp(0.0, 1.0),
            lerp(diffuse[1] * diffuse_branch_scale, specular[1], metal_weight).clamp(0.0, 1.0),
            lerp(diffuse[2] * diffuse_branch_scale, specular[2], metal_weight).clamp(0.0, 1.0),
            diffuse[3],
        ],
        metallic,
    )
}

fn mode_code(mode: gltf::mesh::Mode) -> u32 {
    match mode {
        gltf::mesh::Mode::Points => 0,
        gltf::mesh::Mode::Lines => 1,
        gltf::mesh::Mode::LineLoop => 2,
        gltf::mesh::Mode::LineStrip => 3,
        gltf::mesh::Mode::Triangles => 4,
        gltf::mesh::Mode::TriangleStrip => 5,
        gltf::mesh::Mode::TriangleFan => 6,
    }
}

pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_checked(path, bytes, || Ok(()))
}

pub(crate) fn write_checked(
    path: &Path,
    bytes: &[u8],
    check: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    match path.symlink_metadata() {
        Ok(meta) if !meta.is_file() => {
            return Err(format!("{} is not a regular file", path.display()))
        }
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("{}: {e}", path.display()))
        }
        _ => {}
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    check()?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("output path {} has no UTF-8 file name", path.display()))?;
    let unique = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| format!("system clock precedes Unix epoch: {error}"))?
            .as_nanos()
    );
    let temporary = path.with_file_name(format!(".{file_name}.{unique}.tmp"));
    let write_result = (|| {
        let mut file = std::fs::File::create(&temporary)
            .map_err(|error| format!("create {}: {error}", temporary.display()))?;
        file.write_all(bytes)
            .map_err(|error| format!("write {}: {error}", temporary.display()))?;
        file.sync_all()
            .map_err(|error| format!("flush {}: {error}", temporary.display()))?;
        check()?;
        match std::fs::rename(&temporary, path) {
            Ok(()) => Ok(()),
            Err(first_error) if path.symlink_metadata().is_ok_and(|m| m.is_file()) => {
                // Unix replaces atomically in the first branch. Windows does
                // not replace an existing destination, so preserve the old
                // artifact as a rollback target while installing the fully
                // flushed temporary.
                let backup = path.with_file_name(format!(".{file_name}.{unique}.previous"));
                check()?;
                std::fs::rename(path, &backup).map_err(|backup_error| {
                    format!(
                        "replace {} after rename error {first_error}: \
                         could not preserve prior artifact: {backup_error}",
                        path.display()
                    )
                })?;
                match std::fs::rename(&temporary, path) {
                    Ok(()) => {
                        std::fs::remove_file(&backup).map_err(|error| {
                            format!(
                                "installed {} but could not remove backup {}: {error}",
                                path.display(),
                                backup.display()
                            )
                        })?;
                        Ok(())
                    }
                    Err(install_error) => {
                        let restore = std::fs::rename(&backup, path);
                        Err(format!(
                            "install {} failed: {install_error}; prior artifact restore: {}",
                            path.display(),
                            if restore.is_ok() { "pass" } else { "failed" }
                        ))
                    }
                }
            }
            Err(error) => Err(format!(
                "install {} as {}: {error}",
                temporary.display(),
                path.display()
            )),
        }
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    write_result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_options_are_strict_and_bounded() {
        let flags = vec![
            "--max-vertices".to_string(),
            "32".to_string(),
            "--max-triangles".to_string(),
            "48".to_string(),
            "--page-bytes".to_string(),
            "32768".to_string(),
            "--hierarchy-levels".to_string(),
            "6".to_string(),
        ];
        let options = parse_options(&flags).unwrap();
        assert_eq!(options.meshlet_limits.max_vertices, 32);
        assert_eq!(options.meshlet_limits.max_triangles, 48);
        assert_eq!(options.page_bytes, 32768);
        assert_eq!(options.hierarchy_levels, 6);
        assert_eq!(options.vertex_encoding, VertexEncoding::Float32);
        let quantized =
            parse_options(&["--vertex-format".to_string(), "quantized32".to_string()]).unwrap();
        assert_eq!(quantized.vertex_encoding, VertexEncoding::Quantized);
        assert!(
            parse_options(&["--vertex-format".to_string(), "packed-magic".to_string(),])
                .unwrap_err()
                .contains("float32 or quantized32")
        );
        assert!(parse_options(&["--surprise".to_string(), "1".to_string()])
            .unwrap_err()
            .contains("unknown"));
        assert!(parse_options(&["--max-vertices".to_string()])
            .unwrap_err()
            .contains("requires"));
    }

    /// A roof of two triangles that share an edge, with texture coordinates and tangents and without
    /// normals: the cooker's vertices are the loader's, one for one.
    #[test]
    fn a_mesh_without_normals_is_cooked_as_it_is_imported() {
        let directory =
            std::env::temp_dir().join(format!("bloom-cook-flat-normals-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let mut binary: Vec<u8> = Vec::new();
        let positions: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ];
        let places: [[f32; 2]; 4] = [[0.0, 0.0], [0.25, 0.0], [0.5, 1.0], [0.75, 0.0]];
        let tangents = [[1.0_f32, 0.0, 0.0, 1.0]; 4];
        let floats = positions
            .iter()
            .flatten()
            .chain(places.iter().flatten())
            .chain(tangents.iter().flatten());
        binary.extend(floats.flat_map(|value| value.to_le_bytes()));
        binary.extend([0_u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()));
        std::fs::write(directory.join("roof.bin"), &binary).unwrap();
        let document = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "roof.bin", "byteLength": 156 }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 48 },
                { "buffer": 0, "byteOffset": 48, "byteLength": 32 },
                { "buffer": 0, "byteOffset": 80, "byteLength": 64 },
                { "buffer": 0, "byteOffset": 144, "byteLength": 12 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                  "min": [-1, -1, -1], "max": [0, 0, 0] },
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4" },
                { "bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR" }
            ],
            "materials": [{ "pbrMetallicRoughness": { "baseColorFactor": [0.5, 0.25, 1.0, 1.0] } }],
            "meshes": [{ "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1, "TANGENT": 2 },
                "indices": 3, "material": 0
            }]}],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        })
        .to_string();
        let path = directory.join("roof.gltf");
        std::fs::write(&path, &document).unwrap();

        let cooked = load_geometry_source(&path).unwrap();
        let imported =
            bloom_shared::models::load_gltf_staged_from_source_path(document.as_bytes(), &path)
                .expect("the loader reads it");
        std::fs::remove_dir_all(&directory).unwrap();

        let (cooked, imported) = (&cooked.primitives[0], &imported.model.meshes[0]);
        assert_eq!(cooked.indices, imported.indices);
        let vertices = imported.vertices.to_vertices();
        assert_eq!((cooked.vertices.len(), vertices.len()), (6, 6));
        for (cooked, imported) in cooked.vertices.iter().zip(&vertices) {
            assert_eq!(cooked.position, imported.position);
            assert_eq!(cooked.normal, imported.normal);
            assert_eq!(cooked.tangent, imported.tangent);
            assert_eq!(cooked.uv0, imported.uv);
            assert_eq!(cooked.color, imported.color);
        }
        assert_eq!(cooked.vertices[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(cooked.vertices[3].normal, [1.0, 0.0, 0.0]);
    }

    /// Issue #847: the 10M stress tile, scaled down (48 x 48 quads of relief), without normals. Its
    /// cooked hierarchy keeps a root level of one page; on recipe v5 and v6 every leaf was a root.
    #[test]
    fn a_mesh_without_normals_cooks_a_small_root_level() {
        let directory =
            std::env::temp_dir().join(format!("bloom-cook-flat-roots-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let quads = 48u32;
        let mut binary: Vec<u8> = Vec::new();
        for z in 0..=quads {
            for x in 0..=quads {
                let (u, v) = (x as f32 / quads as f32, z as f32 / quads as f32);
                let tau = std::f32::consts::TAU;
                let height = 0.6 * (4.0 * tau * u).sin() * (4.0 * tau * v).cos()
                    + 0.2 * (16.0 * tau * u + 1.3).sin() * (16.0 * tau * v).cos();
                for value in [10.0 * u, height, 10.0 * v] {
                    binary.extend(value.to_le_bytes());
                }
            }
        }
        let position_bytes = binary.len();
        let row = quads + 1;
        for z in 0..quads {
            for x in 0..quads {
                let a = z * row + x;
                let (b, c) = (a + 1, a + row);
                for index in [a, c, b, b, c, c + 1] {
                    binary.extend(index.to_le_bytes());
                }
            }
        }
        std::fs::write(directory.join("tile.bin"), &binary).unwrap();
        let document = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "tile.bin", "byteLength": binary.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": position_bytes },
                { "buffer": 0, "byteOffset": position_bytes,
                  "byteLength": binary.len() - position_bytes }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": row * row, "type": "VEC3",
                  "min": [0, -1, 0], "max": [10, 1, 10] },
                { "bufferView": 1, "componentType": 5125, "count": quads * quads * 6,
                  "type": "SCALAR" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }]}],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        })
        .to_string();
        let path = directory.join("tile.gltf");
        std::fs::write(&path, &document).unwrap();
        let flags = ["--hierarchy-levels".to_string(), "8".to_string()];
        let cooked = prepare_geometry(&path, &flags).and_then(|prepared| {
            assert!(prepared.source.primitives[0].flat_lit);
            cook_prepared_geometry(&path, prepared)
        });
        std::fs::remove_dir_all(&directory).unwrap();

        let hierarchy = &cooked.unwrap().report["cooked"]["hierarchy"];
        let number = |key: &str| hierarchy[key].as_u64().unwrap();
        assert_eq!(number("leaf_triangles"), u64::from(quads * quads * 2));
        assert_eq!(number("root_pages"), 1, "{hierarchy}");
        assert!(
            number("root_triangles") * 16 <= number("leaf_triangles"),
            "{hierarchy}"
        );
    }

    #[test]
    fn the_cooker_takes_the_files_that_the_loader_takes() {
        let requires = |extension: &str| {
            let path = std::env::temp_dir().join(format!(
                "bloom-cook-requires-{extension}-{}.gltf",
                std::process::id()
            ));
            let document = json!({
                "asset": { "version": "2.0" },
                "extensionsUsed": [extension],
                "extensionsRequired": [extension]
            });
            std::fs::write(&path, document.to_string()).unwrap();
            let source = load_geometry_source(&path);
            let _ = std::fs::remove_file(&path);
            source.map(|_| ()).unwrap_err()
        };
        // (read, and then there is nothing in it to cook)
        for extension in ["KHR_materials_sheen", "KHR_materials_emissive_strength"] {
            let error = requires(extension);
            assert!(error.contains("no mesh primitives"), "{extension}: {error}");
        }
        let error = requires("KHR_draco_mesh_compression");
        assert!(error.starts_with("parse "), "{error}");
    }

    #[test]
    fn non_finite_optional_tangents_become_the_missing_tangent_sentinel() {
        let mut valid = [1.0, 0.0, 0.0, -1.0];
        assert!(!sanitize_non_finite_tangent(&mut valid));
        assert_eq!(valid, [1.0, 0.0, 0.0, -1.0]);

        for invalid in [
            [f32::NAN, f32::NAN, f32::NAN, 0.0],
            [1.0, f32::INFINITY, 0.0, 1.0],
        ] {
            let mut sanitized = invalid;
            assert!(sanitize_non_finite_tangent(&mut sanitized));
            assert_eq!(sanitized, [0.0; 4]);
        }
    }

    #[test]
    fn minimal_glb_loads_and_cooks_without_images() {
        let bytes = minimal_triangle_glb();
        let path = std::env::temp_dir().join(format!(
            "bloom-cook-geometry-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, bytes).unwrap();
        let source = load_geometry_source(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(source.source_meshes, 1);
        assert_eq!(source.source_primitives, 1);
        assert_eq!(source.eligible_triangles, 1);
        assert_eq!(source.primitives.len(), 1);
        assert_eq!(source.primitives[0].vertices[0].normal, [0.0, 0.0, 1.0]);
        let meshlets =
            build_leaf_meshlets(&source.primitives[0], MeshletLimits::default()).unwrap();
        let encoded = encode_geometry(
            &meshlets,
            &source.compatibility,
            source.source_sha256,
            DEFAULT_PAGE_BYTES,
        )
        .unwrap();
        assert_eq!(decode_geometry(&encoded).unwrap().triangle_count(), 1);
    }

    #[test]
    fn cooked_vertex_colors_include_runtime_material_factor() {
        let factor = [0.5, 0.25, 0.75, 0.8];
        let bytes = minimal_triangle_glb_with_material(Some(factor));
        let path = std::env::temp_dir().join(format!(
            "bloom-cook-color-factor-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, bytes).unwrap();
        let source = load_geometry_source(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(source.primitives[0]
            .vertices
            .iter()
            .all(|vertex| vertex.color == factor));
    }

    #[test]
    fn unsupported_physical_materials_are_inspectable_compatibility_routes() {
        for (extension, body, expected_reason) in [
            (
                "KHR_materials_transmission",
                json!({ "transmissionFactor": 0.9 }),
                CompatibilityReason::Transmission,
            ),
            (
                "KHR_materials_clearcoat",
                json!({ "clearcoatFactor": 0.5 }),
                CompatibilityReason::LayeredPbr,
            ),
        ] {
            let bytes = minimal_triangle_glb_with_raw_material(
                Some(json!({ "extensions": { (extension): body } })),
                &[extension],
            );
            let path = std::env::temp_dir().join(format!(
                "bloom-cook-{extension}-{}-{}.glb",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::write(&path, bytes).unwrap();
            let source = load_geometry_source(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert!(source.primitives.is_empty());
            assert_eq!(source.compatibility.len(), 1);
            assert_eq!(source.compatibility[0].reason, expected_reason);
            assert_eq!(source.compatibility[0].detail, 0);
        }
    }

    /// What the engine would refuse the whole archive for stays out of it, and no more.
    #[test]
    fn only_specular_and_ior_values_of_their_own_stay_out() {
        let default = json!({ "extensions": {
            "KHR_materials_specular": { "specularFactor": 1.0, "specularColorFactor": [1.0, 1.0, 1.0] },
            "KHR_materials_ior": { "ior": 1.5 }
        }});
        let own = [
            json!({ "KHR_materials_specular": { "specularFactor": 0.4 } }),
            json!({ "KHR_materials_specular": { "specularColorFactor": [1.0, 0.9, 1.0] } }),
            json!({ "KHR_materials_ior": { "ior": 1.45 } }),
        ];
        let cook = |name: String, material: serde_json::Value| {
            let bytes = minimal_triangle_glb_with_raw_material(
                Some(material),
                &["KHR_materials_specular", "KHR_materials_ior"],
            );
            let path = std::env::temp_dir().join(format!(
                "bloom-cook-specular-{name}-{}.glb",
                std::process::id()
            ));
            std::fs::write(&path, bytes).unwrap();
            let source = load_geometry_source(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            source
        };
        assert_eq!(cook("default".into(), default).primitives.len(), 1);
        for (index, extensions) in own.into_iter().enumerate() {
            let source = cook(format!("own-{index}"), json!({ "extensions": extensions }));
            assert!(source.primitives.is_empty(), "{extensions}");
            assert_eq!(
                source.compatibility[0].reason,
                CompatibilityReason::LayeredPbr
            );
            let masked = json!({ "extensions": extensions, "alphaMode": "MASK" });
            let source = cook(format!("masked-{index}"), masked);
            assert_eq!(source.primitives.len(), 1, "masked {extensions}");
        }
    }

    #[test]
    fn atomic_output_can_replace_an_existing_artifact() {
        let path = std::env::temp_dir().join(format!(
            "bloom-cook-atomic-{}-{}.bgeo",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        write_atomically(&path, b"first").unwrap();
        write_atomically(&path, b"second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let _ = std::fs::remove_file(path);
    }

    fn minimal_triangle_glb() -> Vec<u8> {
        minimal_triangle_glb_with_material(None)
    }

    fn minimal_triangle_glb_with_material(base_color_factor: Option<[f32; 4]>) -> Vec<u8> {
        let material = base_color_factor.map(|factor| {
            json!({
                "pbrMetallicRoughness": { "baseColorFactor": factor }
            })
        });
        minimal_triangle_glb_with_raw_material(material, &[])
    }

    fn minimal_triangle_glb_with_raw_material(
        material: Option<serde_json::Value>,
        extensions_used: &[&str],
    ) -> Vec<u8> {
        let mut binary = Vec::new();
        for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            binary.extend_from_slice(&value.to_le_bytes());
        }
        for index in [0u16, 1, 2] {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        binary.resize(binary.len().div_ceil(4) * 4, 0);
        let material_json = material.as_ref().map_or_else(String::new, |material| {
            format!("\"materials\":[{material}],")
        });
        let extensions_json = if extensions_used.is_empty() {
            String::new()
        } else {
            format!("\"extensionsUsed\":{},", json!(extensions_used))
        };
        let primitive_material = if material.is_some() {
            r#", "material":0"#
        } else {
            ""
        };
        let json = format!(
            r#"{{
                "asset":{{"version":"2.0"}},
                {extensions_json}
                "buffers":[{{"byteLength":{}}}],
                "bufferViews":[
                    {{"buffer":0,"byteOffset":0,"byteLength":36}},
                    {{"buffer":0,"byteOffset":36,"byteLength":6}}
                ],
                "accessors":[
                    {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                      "min":[0,0,0],"max":[1,1,0]}},
                    {{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}
                ],
                {material_json}
                "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1{primitive_material}}}]}}],
                "nodes":[{{"mesh":0}}],
                "scenes":[{{"nodes":[0]}}],
                "scene":0
            }}"#,
            binary.len()
        );
        let mut json = json.into_bytes();
        json.resize(json.len().div_ceil(4) * 4, b' ');
        let total_length = 12 + 8 + json.len() + 8 + binary.len();
        let mut glb = Vec::with_capacity(total_length);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_length as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4e4f_534au32.to_le_bytes());
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(binary.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004e_4942u32.to_le_bytes());
        glb.extend_from_slice(&binary);
        glb
    }
}
