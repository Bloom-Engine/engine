//! Virtual geometry's visibility shading without texture binding arrays.
//!
//! Tier A shades every virtual pixel in one fullscreen draw that indexes one
//! global binding array of textures. WebGPU and low-end Android GPUs have no
//! binding arrays, so there the materials are put in **buckets**: a bucket
//! binds the few texture and sampler pairs its materials use (at most
//! [`BUCKET_ENTRIES`] - 1 of them, and up to [`BUCKET_MEMBERS`] materials).
//!
//! - **Plan** (CPU, when materials or textures change): virtual geometry's
//!   materials are packed first-fit into buckets by the pairs they sample.
//! - **Classify** (one compute pass a frame, after the visibility raster):
//!   each 16x16 tile of the visibility target lists itself under every bucket
//!   one of its virtual pixels needs, and counts six vertices for that
//!   bucket's indirect draw.
//! - **Shade** (in the main pass): one indirect draw a bucket over its tiles,
//!   with the bucket's textures bound; a pixel whose material the bucket does
//!   not hold is discarded before any shading.
//!
//! Each virtual pixel is shaded by exactly one bucket, with the same shading
//! code, textures, samplers and explicit gradients as the binding-array path,
//! so the two give the same picture. `BLOOM_VIRTUAL_MATERIAL_BUCKETS=1` takes
//! this path on a device that has binding arrays, to compare them.

use super::material_indirection::{MaterialId, MaterialIndirection};
use crate::gpu;
use std::collections::BTreeSet;

/// Texture and sampler pairs a bucket binds; entry 0 is the fallback pair.
pub(crate) const BUCKET_ENTRIES: usize = 6;
/// Materials a bucket holds.
pub(crate) const BUCKET_MEMBERS: usize = 8;
/// Buckets the classification pass can mark (32 mask words of 32 bits).
pub(crate) const MAX_BUCKETS: usize = 1024;
const TILE_SIZE: u32 = 16;
const TILE_HEADER_WORDS: u64 = 4;
const BUCKET_UNIFORM_STRIDE: u64 = 256;
const ARGS_BYTES: u64 = 16;
/// The virtual tables (group 4 of the binding-array pass) sit in a bucket's
/// group from this binding on.
const VIRTUAL_TABLES_FIRST_BINDING: u32 = 18;

const MATERIAL_INDIRECTION_WGSL: &str = include_str!("../../shaders/material_indirection.wgsl");
const MATERIAL_BUCKETS_WGSL: &str =
    include_str!("../../shaders/virtual_geometry/material_buckets.wgsl");
const BUCKET_SHADE_WGSL: &str =
    include_str!("../../shaders/virtual_geometry/material_bucket_shade.wgsl");
const CLASSIFY_WGSL: &str =
    include_str!("../../shaders/virtual_geometry/material_bucket_classify.wgsl");

/// Whether `BLOOM_VIRTUAL_MATERIAL_BUCKETS=1` asks for buckets on a device
/// with binding arrays (for comparison; read once).
pub(crate) fn buckets_forced() -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCED.get_or_init(|| {
        !cfg!(target_arch = "wasm32")
            && std::env::var("BLOOM_VIRTUAL_MATERIAL_BUCKETS")
                .is_ok_and(|value| matches!(value.trim(), "1" | "true" | "on"))
    })
}

/// The visibility shader for buckets: the binding-array virtual shader with
/// the material header and the gradient samplers swapped for the bucket ones,
/// and the bucket's vertex stage and ownership test added.
pub(crate) fn make_bucket_shader(gpu_scene_source: &str) -> String {
    let source = super::visibility_shading::make_virtual_shader(gpu_scene_source);
    assert_eq!(
        source.matches(MATERIAL_INDIRECTION_WGSL).count(),
        1,
        "the virtual shader keeps the material indirection header whole"
    );
    assert_eq!(
        source
            .matches(super::visibility_shading::VISIBILITY_GRADIENT_WGSL)
            .count(),
        1,
        "the virtual shader keeps the visibility gradient samplers whole"
    );
    const OWNERSHIP_ANCHOR: &str = "    if (!visibility.virtual_geometry) { discard; }\n";
    assert_eq!(source.matches(OWNERSHIP_ANCHOR).count(), 1);
    // Group 4's virtual tables move into the bucket's group 2, so the pass
    // binds four groups (WebGPU's default limit).
    let mut source = source;
    for binding in 0..6 {
        let from = format!("@group(4) @binding({binding})");
        assert_eq!(source.matches(&from).count(), 1, "virtual table {binding}");
        source = source.replace(
            &from,
            &format!(
                "@group(2) @binding({})",
                VIRTUAL_TABLES_FIRST_BINDING + binding
            ),
        );
    }
    assert!(!source.contains("@group(4)"));
    let source = source
        .replace(MATERIAL_INDIRECTION_WGSL, MATERIAL_BUCKETS_WGSL)
        .replace(
            super::visibility_shading::VISIBILITY_GRADIENT_WGSL,
            BUCKET_GRADIENT_WGSL,
        )
        .replace(
            OWNERSHIP_ANCHOR,
            "    if (!visibility.virtual_geometry) { discard; }\n    if (!bloom_bucket_owns(visibility.draw_id)) { discard; }\n",
        );
    format!("{source}\n{BUCKET_SHADE_WGSL}")
}

/// `VISIBILITY_GRADIENT_WGSL` with the samples taken from the bucket.
const BUCKET_GRADIENT_WGSL: &str = r#"
struct BloomVisibilityGradients {
    world_dx: vec3<f32>,
    world_dy: vec3<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    normal_x: vec3<f32>,
    normal_y: vec3<f32>,
    tangent_x: vec4<f32>,
    tangent_y: vec4<f32>,
    uv_x: vec2<f32>,
    uv_y: vec2<f32>,
    x_sign: f32,
    y_sign: f32,
};

fn bloom_visibility_sample_raw_grad(
    texture_id: u32,
    sampler_id: u32,
    uv: vec2<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
) -> vec4<f32> {
    return bloom_bucket_sample_grad(
        bloom_texture_slot(texture_id),
        bloom_sampler_slot(sampler_id),
        uv,
        uv_dx,
        uv_dy,
    );
}

fn bloom_visibility_sample_raw_grad_bias(
    texture_id: u32,
    sampler_id: u32,
    uv: vec2<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    bias: f32,
) -> vec4<f32> {
    let gradient_scale = exp2(bias);
    return bloom_visibility_sample_raw_grad(
        texture_id,
        sampler_id,
        uv,
        uv_dx * gradient_scale,
        uv_dy * gradient_scale,
    );
}

fn bloom_visibility_sample_normal_raw_grad_bias(
    material_record: GlobalMaterialRecord,
    uv: vec2<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    bias: f32,
) -> vec4<f32> {
    let texture_slot = bloom_texture_slot(material_record.texture_ids_0.y);
    if (texture_slot == 0u) {
        return vec4<f32>(128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0);
    }
    let sampler_slot = bloom_sampler_slot(material_record.sampler_ids_0.y);
    let gradient_scale = exp2(bias);
    return bloom_bucket_sample_grad(
        texture_slot,
        sampler_slot,
        uv,
        uv_dx * gradient_scale,
        uv_dy * gradient_scale,
    );
}

"#;

/// One material's texture and sampler pairs, as the shader resolves them:
/// base colour, normal, metallic-roughness, emissive, occlusion.
pub(crate) type MaterialPairs = [(u32, u32); 5];

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct PlannedBucket {
    /// Pairs bound as entries 1.. (entry 0 is the fallback pair).
    pub entries: Vec<(u32, u32)>,
    /// Material slots shaded by this bucket.
    pub members: Vec<u32>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct BucketPlan {
    pub buckets: Vec<PlannedBucket>,
    /// Material slot -> bucket index + 1 (0: none). Slot 0 is bucket 0's.
    pub table: Vec<u32>,
}

/// First-fit packing of materials into buckets. Bucket 0 always exists and
/// owns material slot 0 (the fallback material and faults). A material goes
/// to the first bucket with a free member place whose pairs, with its own,
/// still fit; otherwise to a new bucket.
pub(crate) fn plan_buckets(materials: &[(u32, MaterialPairs)]) -> BucketPlan {
    let mut buckets = vec![PlannedBucket::default()];
    let mut placed: Vec<(u32, usize)> = Vec::new();
    let mut seen = BTreeSet::new();
    for &(slot, pairs) in materials {
        if slot == 0 || !seen.insert(slot) {
            continue;
        }
        let needed: BTreeSet<(u32, u32)> =
            pairs.into_iter().filter(|pair| *pair != (0, 0)).collect();
        let fits = |bucket: &PlannedBucket| {
            bucket.members.len() < BUCKET_MEMBERS
                && bucket
                    .entries
                    .iter()
                    .copied()
                    .chain(needed.iter().copied())
                    .collect::<BTreeSet<_>>()
                    .len()
                    < BUCKET_ENTRIES
        };
        let index = match buckets.iter().position(fits) {
            Some(index) => index,
            None => {
                buckets.push(PlannedBucket::default());
                buckets.len() - 1
            }
        };
        let bucket = &mut buckets[index];
        for pair in &needed {
            if !bucket.entries.contains(pair) {
                bucket.entries.push(*pair);
            }
        }
        bucket.members.push(slot);
        placed.push((slot, index));
    }
    let table_len = placed
        .iter()
        .map(|(slot, _)| *slot as usize + 1)
        .max()
        .unwrap_or(1);
    let mut table = vec![0u32; table_len];
    table[0] = 1;
    for (slot, index) in placed {
        table[slot as usize] = index as u32 + 1;
    }
    BucketPlan { buckets, table }
}

/// The pairs a material record samples in the visibility pass, resolved as
/// the shader resolves them.
pub(crate) fn material_pairs(
    indirection: &MaterialIndirection,
    record: &super::material_indirection::GpuMaterialRecord,
) -> MaterialPairs {
    let pair = |texture: u32, sampler: u32| {
        (
            indirection.resolved_texture_slot(texture),
            indirection.resolved_sampler_slot(sampler),
        )
    };
    [
        pair(record.texture_ids_0[0], record.sampler_ids_0[0]),
        pair(record.texture_ids_0[1], record.sampler_ids_0[1]),
        pair(record.texture_ids_0[2], record.sampler_ids_0[2]),
        pair(record.texture_ids_0[3], record.sampler_ids_0[3]),
        pair(record.texture_ids_1[0], record.sampler_ids_1[0]),
    ]
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuBucket {
    texture_slots: [u32; 8],
    sampler_slots: [u32; 8],
    members: [u32; 8],
    info: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ClassifyParams {
    counts: [u32; 4],
}

/// The virtual tables a bucket's group carries.
#[derive(Copy, Clone)]
pub(crate) struct VirtualTables<'a> {
    pub pool: &'a crate::virtual_geometry::GpuVirtualGeometryPool,
    pub selector: &'a crate::virtual_geometry::GpuVirtualHierarchySelector,
    pub raster: &'a crate::virtual_geometry::GpuVirtualVisibilityRaster,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Signature {
    binding_generation: u64,
    /// Each material's slot and the pairs it samples.
    materials: Vec<(u32, MaterialPairs)>,
    extent: (u32, u32),
}

/// The buckets' GPU side: their layout, the classification pipelines and
/// buffers, and one bind group a bucket.
pub(crate) struct VirtualMaterialBuckets {
    layout: gpu::BindGroupLayout,
    classify_layout: gpu::BindGroupLayout,
    reset_pipeline: gpu::ComputePipeline,
    classify_pipeline: gpu::ComputePipeline,
    params: gpu::Buffer,
    uniforms: Option<gpu::Buffer>,
    tiles: Option<gpu::Buffer>,
    args: Option<gpu::Buffer>,
    table: Option<gpu::Buffer>,
    classify_group: Option<gpu::BindGroup>,
    groups: Vec<gpu::BindGroup>,
    tile_counts: (u32, u32),
    signature: Option<Signature>,
}

impl VirtualMaterialBuckets {
    pub(crate) fn new(device: &gpu::Device) -> Self {
        let layout = create_bucket_layout(device);
        let classify_layout = create_classify_layout(device);
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("virtual_material_bucket_classify"),
            source: gpu::ShaderSource::Wgsl(CLASSIFY_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("virtual_material_bucket_classify_layout"),
            bind_group_layouts: &[Some(&classify_layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &'static str| {
            device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let reset_pipeline = pipeline("reset_args");
        let classify_pipeline = pipeline("classify");
        let params = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_material_bucket_params"),
            size: std::mem::size_of::<ClassifyParams>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            layout,
            classify_layout,
            reset_pipeline,
            classify_pipeline,
            params,
            uniforms: None,
            tiles: None,
            args: None,
            table: None,
            classify_group: None,
            groups: Vec::new(),
            tile_counts: (0, 0),
            signature: None,
        }
    }

    pub(crate) fn layout(&self) -> &gpu::BindGroupLayout {
        &self.layout
    }

    pub(crate) fn bucket_count(&self) -> usize {
        self.groups.len()
    }

    /// Re-plan and rebuild the bind groups when the materials, their
    /// textures or the render size changed. False when the plan needs more
    /// buckets than the classification pass can mark.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        indirection: &MaterialIndirection,
        materials: Vec<MaterialId>,
        visibility: &gpu::Texture,
        tables: VirtualTables<'_>,
    ) -> bool {
        let selected = tables.selector.selected_buffer();
        let extent = (visibility.width(), visibility.height());
        let records: Vec<(u32, MaterialPairs)> = materials
            .iter()
            .filter_map(|id| {
                let record = indirection.material(*id)?;
                Some((id.descriptor_index(), material_pairs(indirection, &record)))
            })
            .collect();
        let signature = Signature {
            binding_generation: indirection.binding_generation(),
            materials: records,
            extent,
        };
        if self.signature.as_ref() == Some(&signature) {
            return true;
        }
        let plan = plan_buckets(&signature.materials);
        if plan.buckets.len() > MAX_BUCKETS {
            log::error!(
                "bloom: virtual geometry needs {} material buckets, more than {MAX_BUCKETS}",
                plan.buckets.len()
            );
            self.signature = None;
            self.groups.clear();
            return false;
        }
        let (Some(fallback_texture), Some(fallback_sampler)) =
            (indirection.texture_view_at(0), indirection.sampler_at(0))
        else {
            return false;
        };
        let tiles_x = extent.0.div_ceil(TILE_SIZE).max(1);
        let tiles_y = extent.1.div_ceil(TILE_SIZE).max(1);
        let capacity = tiles_x * tiles_y;
        let count = plan.buckets.len() as u64;
        let uniforms = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_material_bucket_uniforms"),
            size: count * BUCKET_UNIFORM_STRIDE,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tiles = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_material_bucket_tiles"),
            size: (TILE_HEADER_WORDS + count * u64::from(capacity)) * 4,
            usage: gpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let args = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_material_bucket_args"),
            size: count * ARGS_BYTES,
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let table = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_material_bucket_table"),
            size: (plan.table.len() as u64 * 4).max(16),
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&table, 0, bytemuck::cast_slice(&plan.table));
        let ids = visibility.create_view(&Default::default());
        let table_entries = crate::virtual_geometry::shading::virtual_table_entries(
            VIRTUAL_TABLES_FIRST_BINDING,
            &ids,
            tables.pool,
            tables.selector,
            tables.raster,
        );
        let mut uniform_bytes = vec![0u8; (count * BUCKET_UNIFORM_STRIDE) as usize];
        let mut groups = Vec::with_capacity(plan.buckets.len());
        for (index, bucket) in plan.buckets.iter().enumerate() {
            let mut entries = [(0u32, 0u32); BUCKET_ENTRIES];
            entries[1..=bucket.entries.len()].copy_from_slice(&bucket.entries);
            let mut gpu_bucket = GpuBucket {
                texture_slots: [0; 8],
                sampler_slots: [0; 8],
                members: [0; 8],
                info: [
                    index as u32,
                    index as u32 * capacity,
                    bucket.members.len() as u32,
                    0,
                ],
            };
            for (entry, (texture, sampler)) in entries.iter().enumerate() {
                gpu_bucket.texture_slots[entry] = *texture;
                gpu_bucket.sampler_slots[entry] = *sampler;
            }
            gpu_bucket.members[..bucket.members.len()].copy_from_slice(&bucket.members);
            let offset = index * BUCKET_UNIFORM_STRIDE as usize;
            uniform_bytes[offset..offset + std::mem::size_of::<GpuBucket>()]
                .copy_from_slice(bytemuck::bytes_of(&gpu_bucket));
            let views: Vec<&gpu::TextureView> = entries
                .iter()
                .map(|(texture, _)| {
                    indirection
                        .texture_view_at(*texture)
                        .unwrap_or(fallback_texture)
                })
                .collect();
            let samplers: Vec<&gpu::Sampler> = entries
                .iter()
                .map(|(_, sampler)| indirection.sampler_at(*sampler).unwrap_or(fallback_sampler))
                .collect();
            let mut group_entries = vec![
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: indirection.material_buffer().as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: indirection.resource_generation_buffer().as_entire_binding(),
                },
            ];
            for (entry, view) in views.iter().enumerate() {
                group_entries.push(gpu::BindGroupEntry {
                    binding: 4 + entry as u32,
                    resource: gpu::BindingResource::TextureView(view),
                });
            }
            for (entry, sampler) in samplers.iter().enumerate() {
                group_entries.push(gpu::BindGroupEntry {
                    binding: 4 + BUCKET_ENTRIES as u32 + entry as u32,
                    resource: gpu::BindingResource::Sampler(sampler),
                });
            }
            group_entries.push(gpu::BindGroupEntry {
                binding: 16,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: &uniforms,
                    offset: offset as u64,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<GpuBucket>() as u64),
                }),
            });
            group_entries.push(gpu::BindGroupEntry {
                binding: 17,
                resource: tiles.as_entire_binding(),
            });
            group_entries.extend(table_entries.iter().cloned());
            groups.push(device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("virtual_material_bucket"),
                layout: &self.layout,
                entries: &group_entries,
            }));
        }
        queue.write_buffer(&uniforms, 0, &uniform_bytes);
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&ClassifyParams {
                counts: [count as u32, tiles_x, tiles_y, capacity],
            }),
        );
        self.classify_group = Some(device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("virtual_material_bucket_classify"),
            layout: &self.classify_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&ids),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: selected.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: table.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: tiles.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: args.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: self.params.as_entire_binding(),
                },
            ],
        }));
        self.uniforms = Some(uniforms);
        self.tiles = Some(tiles);
        self.args = Some(args);
        self.table = Some(table);
        self.groups = groups;
        self.tile_counts = (tiles_x, tiles_y);
        self.signature = Some(signature);
        true
    }

    /// The classification pass: after the visibility raster, before the
    /// main pass.
    pub(crate) fn record_classify(
        &self,
        encoder: &mut gpu::CommandEncoder,
        timestamp_writes: Option<gpu::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(group) = self.classify_group.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("virtual_material_bucket_classify"),
            timestamp_writes,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&self.reset_pipeline);
        pass.dispatch_workgroups((self.groups.len() as u32).div_ceil(64).max(1), 1, 1);
        pass.set_pipeline(&self.classify_pipeline);
        pass.dispatch_workgroups(self.tile_counts.0, self.tile_counts.1, 1);
    }

    /// One indirect draw a bucket. The caller has set the pipeline and every
    /// other group.
    pub(crate) fn draw<'a>(&'a self, pass: &mut gpu::RenderPass<'a>) {
        let Some(args) = self.args.as_ref() else {
            return;
        };
        for (index, group) in self.groups.iter().enumerate() {
            pass.set_bind_group(2, group, &[]);
            pass.draw_indirect(args, index as u64 * ARGS_BYTES);
        }
    }
}

fn create_bucket_layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    let storage = |binding, visibility| gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = vec![
        storage(0, gpu::ShaderStages::FRAGMENT),
        storage(3, gpu::ShaderStages::FRAGMENT),
    ];
    for entry in 0..BUCKET_ENTRIES as u32 {
        entries.push(gpu::BindGroupLayoutEntry {
            binding: 4 + entry,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    for entry in 0..BUCKET_ENTRIES as u32 {
        entries.push(gpu::BindGroupLayoutEntry {
            binding: 4 + BUCKET_ENTRIES as u32 + entry,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        });
    }
    entries.push(gpu::BindGroupLayoutEntry {
        binding: 16,
        visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    entries.push(storage(17, gpu::ShaderStages::VERTEX));
    entries.extend(
        crate::virtual_geometry::shading::virtual_table_layout_entries(
            VIRTUAL_TABLES_FIRST_BINDING,
        ),
    );
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("virtual_material_bucket_layout"),
        entries: &entries,
    })
}

fn create_classify_layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    let storage = |binding, read_only| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::COMPUTE,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("virtual_material_bucket_classify_layout"),
        entries: &[
            gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::COMPUTE,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Uint,
                    view_dimension: gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage(1, true),
            storage(2, true),
            storage(3, false),
            storage(4, false),
            gpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: gpu::ShaderStages::COMPUTE,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

#[cfg(test)]
#[path = "virtual_material_buckets_tests.rs"]
mod tests;
