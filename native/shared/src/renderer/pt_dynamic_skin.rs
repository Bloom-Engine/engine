//! Skinned meshes in the ray scene: the per-frame compute pre-skin into the
//! PT megabuffer and the pooled BLAS each dynamic window is built into.

use super::{gpu_driven, shaders, Renderer};
use crate::gpu;

/// A dynamic slot's bind group for the pre-skin, kept while the slot skins the
/// same vertices into the same window.
pub(super) struct PtSkinBindGroup {
    pub(super) cor_handle: Option<u64>,
    source: gpu::Buffer,
    geometry: gpu::Buffer,
    window: (u64, u64),
    joints: gpu::Buffer,
    bind_group: gpu::BindGroup,
}

/// One pooled BLAS for a skinned mesh in the ray scene, and the mesh it
/// was sized (and, with refit, first built) for.
pub(super) struct PtDynBlas {
    pub(super) blas: gpu::Blas,
    /// Unique to this BLAS (`next_dyn_blas_id`): the ray scene's skip key tells BLASes apart by it.
    pub(super) id: u64,
    /// Refits since it was built (`DYN_BLAS_REBUILD_INTERVAL`).
    refits: u32,
    v_count: u32,
    i_count: u32,
    cache_handle: u64,
    mesh_idx: usize,
}

/// Whether a per-frame build of a dynamic BLAS can be an in-place refit: a BLAS
/// created with `PreferUpdate` + `ALLOW_UPDATE`, which Bloom's Metal refits. On
/// Apple's systems only, as when the patched wgpu-core did it (gone with wgpu,
/// issue 402); a backend asked for a refit it does not do still renders
/// correctly, with full rebuilds.
pub(super) const DYN_BLAS_REFIT: bool = cfg!(target_vendor = "apple");

/// Refits between full rebuilds of a refitted dynamic BLAS (frames, with
/// `BLOOM_RAY_REBUILD_BY_FRAMES=1`).
pub(super) const DYN_BLAS_REBUILD_INTERVAL: u32 = 240;

/// The profiler row of the pre-skin: `accel_rebuild`, with the builds; its own `accel_skin` with
/// `BLOOM_RAY_SKIN_ROW=1`, to tell the two apart.
fn skin_row() -> &'static str {
    static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OWN.get_or_init(|| std::env::var("BLOOM_RAY_SKIN_ROW").is_ok_and(|v| v == "1")) {
        "accel_skin"
    } else {
        "accel_rebuild"
    }
}

fn rebuild_by_frames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLOOM_RAY_REBUILD_BY_FRAMES").is_ok_and(|v| v == "1"))
}

/// A new dynamic BLAS's id: never given twice in a process.
fn next_dyn_blas_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Slot `i`'s BLAS id (`PtDynBlas::id`): its pool window's or the slot's own.
pub(super) fn dyn_blas_id(
    windows: &[super::PtDynWindow],
    pool: &super::pt_dyn_pool::PtDynPool,
    slots: &[PtDynBlas],
    i: usize,
) -> u64 {
    let p = windows[i].pool;
    if p != super::pt_dyn_pool::NO_POOL {
        pool.wins[p].blas.as_ref().map_or(0, |b| b.id)
    } else {
        slots.get(i).map_or(0, |b| b.id)
    }
}

/// Slot `i`'s BLAS: its pool window's (`pt_dyn_pool.rs`) or the slot's own.
pub(super) fn dyn_blas<'a>(
    windows: &'a [super::PtDynWindow],
    pool: &'a super::pt_dyn_pool::PtDynPool,
    slots: &'a [PtDynBlas],
    i: usize,
) -> &'a gpu::Blas {
    let p = windows[i].pool;
    if p != super::pt_dyn_pool::NO_POOL {
        &pool.wins[p]
            .blas
            .as_ref()
            .expect("pool window BLAS made in encode_dynamic_skin")
            .blas
    } else {
        &slots[i].blas
    }
}

pub(super) fn skin_pipeline(
    device: &gpu::Device,
    cor: bool,
) -> (gpu::BindGroupLayout, gpu::ComputePipeline) {
    build_skin_pipeline(device, cor.then_some(super::cor_shader::Kind::Ray))
}

pub(super) fn build_skin_pipeline(
    device: &gpu::Device,
    kind: Option<super::cor_shader::Kind>,
) -> (gpu::BindGroupLayout, gpu::ComputePipeline) {
    let source = if let Some(kind) = kind {
        super::cor_shader::specialize(shaders::PT_SKIN_WGSL, kind).into()
    } else {
        shaders::PT_SKIN_WGSL.into()
    };
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("pt_skin_shader"),
        source: gpu::ShaderSource::Wgsl(source),
    });
    let stage = gpu::ShaderStages::COMPUTE;
    let entry = |binding, ty| gpu::BindGroupLayoutEntry {
        binding,
        visibility: stage,
        ty: gpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let plain = [
        entry(0, gpu::BufferBindingType::Uniform),
        super::cor_pipeline::storage(1, stage),
        entry(2, gpu::BufferBindingType::Storage { read_only: false }),
        entry(3, gpu::BufferBindingType::Uniform),
    ];
    let mut extended;
    let entries = if kind.is_some() {
        extended = plain.to_vec();
        extended.extend([4, 5].map(|i| super::cor_pipeline::storage(i, stage)));
        extended.as_slice()
    } else {
        plain.as_slice()
    };
    let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("pt_skin_layout"),
        entries,
    });
    let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("pt_skin_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("pt_skin_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("cs_skin"),
        compilation_options: Default::default(),
        cache: None,
    });
    (layout, pipeline)
}

impl Renderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn skin_window_group(
        &self,
        layout: &gpu::BindGroupLayout,
        params: &gpu::Buffer,
        source: &gpu::Buffer,
        geometry: &gpu::Buffer,
        window: (u64, u64),
        offset: f32,
        cor: Option<&super::cor_skin::Mesh>,
    ) -> gpu::BindGroup {
        let page = super::joint_pages::joint_page_of(offset);
        let plain = [
            gpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: source.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: geometry,
                    offset: window.0,
                    size: std::num::NonZeroU64::new(window.1),
                }),
            },
            gpu::BindGroupEntry {
                binding: 3,
                resource: self.joint_page_buffer(page).as_entire_binding(),
            },
        ];
        let mut extended;
        let entries = if let Some(cor) = cor {
            extended = plain.to_vec();
            extended.extend([
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: cor.centers.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: self.cor.as_ref().unwrap().pages[&page].as_entire_binding(),
                },
            ]);
            extended.as_slice()
        } else {
            plain.as_slice()
        };
        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("pt_skin_bg"),
            layout,
            entries,
        })
    }

    /// PT-6 — encode the compute pre-skin dispatches for this frame's
    /// dynamic windows (posed world-space position/normal written over
    /// the bind-pose data in the megabuffer) and (re)create each slot's
    /// BLAS when its geometry size changed. Runs before the combined
    /// BLAS+TLAS build on the same encoder, so the build reads posed
    /// vertices.
    pub(super) fn encode_dynamic_skin(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        dyn_count: usize,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) {
        if dyn_count == 0 {
            return;
        }
        if self.pt_skin_pipeline.is_none() {
            let (layout, pipeline) = skin_pipeline(&self.device, false);
            self.pt_skin_layout = Some(layout);
            self.pt_skin_pipeline = Some(pipeline);
            self.created_pipelines(1);
        }
        while self.pt_skin_params.len() < dyn_count {
            self.pt_skin_params
                .push(self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("pt_skin_params"),
                    size: 80,
                    usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
        }

        self.pt_dyn_blas_frame = self.pt_dyn_blas_frame.wrapping_add(1);
        // Per-slot: params upload, BLAS pool upkeep, bind group.
        self.pt_skin_bgs.resize_with(dyn_count, || None);
        let mut dispatches: Vec<(usize, u32)> = Vec::with_capacity(dyn_count);
        let geo_budget = self.pt_geometry_budget(false);
        // The camera, for the ray-scene cut (`pt_dyn_still.rs`): where it is, where it looks.
        let v = self.current_view_matrix;
        let look = [-v[0][2], -v[1][2], -v[2][2]];
        self.pt_dyn_still
            .begin(dyn_count, (self.current_camera_pos, look));
        for i in 0..dyn_count {
            let w = &self.pt_dyn_windows[i];
            let mut words = [0f32; 20];
            for c in 0..4 {
                for r in 0..4 {
                    words[c * 4 + r] = w.model[c][r];
                }
            }
            // Binding 2 is this mesh's window of the megabuffer, not the
            // whole buffer: the buffer may be larger than a storage binding
            // is allowed to be (EN-070). The shader's vertex base counts
            // from the window's start.
            let (window_offset, window_bytes, local_base) =
                geo_budget.skin_window(w.v_base, u64::from(w.v_count));
            words[16] = f32::from_bits(local_base);
            words[17] = f32::from_bits(w.v_count);
            words[18] =
                f32::from_bits(super::joint_pages::joint_offset_in_page(w.joint_offset) as u32);
            words[19] = 0.0;
            self.queue
                .write_buffer(&self.pt_skin_params[i], 0, bytemuck::cast_slice(&words));

            // A slot keeps its BLAS while it holds the same mesh. Where the
            // backend can refit (see `DYN_BLAS_REFIT`), the per-frame build of
            // a kept BLAS is an in-place refit, which keeps the tree of the
            // pose it was first built in; a staggered full rebuild every
            // `DYN_BLAS_REBUILD_INTERVAL` frames stops that tree from
            // drifting too far from the current pose.
            // (with the skin pool a BLAS belongs to its window, which keeps
            // its occupant: staggered by window, and built afresh when
            // someone else is in it)
            let pooled = w.pool != super::pt_dyn_pool::NO_POOL;
            let stagger = if pooled { w.pool } else { i };
            // Past the ray-scene cut a window is not refitted, so it needs no periodic rebuild.
            // (nor between its turns: its rebuild falls on a turn some later frame)
            let cut = self.pt_dyn_still.cuts(&w.model, w.pose, stagger);
            // The periodic rebuild counts the refits since the build, not frames: a window refitted
            // one frame in N (turns) or kept still is not rebuilt N times as often as it drifts.
            // (`BLOOM_RAY_REBUILD_BY_FRAMES=1`: by frames, as before, for A/B measurements)
            let by_frames = rebuild_by_frames()
                && (self.pt_dyn_blas_frame.wrapping_add(stagger as u32 * 37))
                    % DYN_BLAS_REBUILD_INTERVAL
                    == 0;
            let stale = |slot: &PtDynBlas| {
                DYN_BLAS_REFIT
                    && !cut
                    && (by_frames
                        || (!rebuild_by_frames() && slot.refits >= DYN_BLAS_REBUILD_INTERVAL))
            };
            let current = if pooled {
                self.pt_dyn_pool.wins[w.pool].blas.as_ref()
            } else {
                self.pt_dyn_blas.get(i)
            };
            use super::ray_build_log::BuildWhy;
            let why = match current {
                None if pooled && self.pt_dyn_pool.wins[w.pool].dropped => Some(BuildWhy::Idle),
                None => Some(BuildWhy::New),
                Some(slot)
                    if slot.cache_handle != w.cache_handle || slot.mesh_idx != w.mesh_idx =>
                {
                    Some(BuildWhy::Order)
                }
                Some(slot) if slot.v_count != w.v_count || slot.i_count != w.i_count => {
                    Some(BuildWhy::Size)
                }
                Some(_) if w.fresh => Some(BuildWhy::Moved),
                Some(slot) if stale(slot) => Some(BuildWhy::Rebuild),
                Some(_) => None,
            };
            let need_new = why.is_some();
            if need_new {
                // Without refit the BLAS is rebuilt from scratch every frame,
                // so build time dominates: on an M1 Max five characters (72k
                // triangles) cost 14.5 ms per frame as FAST_TRACE builds,
                // 4.5 ms as FAST_BUILD and under 1 ms as refits.
                let (flags, update_mode) = if DYN_BLAS_REFIT {
                    (
                        gpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                            | gpu::AccelerationStructureFlags::ALLOW_UPDATE,
                        gpu::AccelerationStructureUpdateMode::PreferUpdate,
                    )
                } else {
                    (
                        gpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
                        gpu::AccelerationStructureUpdateMode::Build,
                    )
                };
                let blas = self.device.create_blas(
                    &gpu::CreateBlasDescriptor {
                        label: Some("pt_dyn_blas"),
                        flags,
                        update_mode,
                    },
                    gpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![gpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: gpu::VertexFormat::Float32x3,
                            vertex_count: w.v_count,
                            index_format: Some(gpu::IndexFormat::Uint32),
                            index_count: Some(w.i_count),
                            flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
                        }],
                    },
                );
                let material = self
                    .model_gpu_cache
                    .get(&w.cache_handle)
                    .and_then(|m| m.as_ref()?.get(w.mesh_idx)?.material_name.clone());
                self.ray_build_log.note(super::ray_build_log::Built {
                    why: why.unwrap_or(BuildWhy::New),
                    handle: w.cache_handle,
                    mesh: w.mesh_idx,
                    material: material.as_deref(),
                    tris: w.i_count / 3,
                    at: if pooled { w.pool } else { i },
                });
                let slot = PtDynBlas {
                    blas,
                    id: next_dyn_blas_id(),
                    // Staggered, so windows built on one frame are not all rebuilt on one frame.
                    refits: (stagger as u32).wrapping_mul(37) % DYN_BLAS_REBUILD_INTERVAL,
                    v_count: w.v_count,
                    i_count: w.i_count,
                    cache_handle: w.cache_handle,
                    mesh_idx: w.mesh_idx,
                };
                if pooled {
                    self.pt_dyn_pool.wins[w.pool].blas = Some(slot);
                    self.pt_dyn_pool.wins[w.pool].dropped = false;
                } else if i < self.pt_dyn_blas.len() {
                    self.pt_dyn_blas[i] = slot;
                } else {
                    self.pt_dyn_blas.push(slot);
                }
            }

            let (src_vb, cor) = match self.model_gpu_cache.get(&w.cache_handle) {
                Some(Some(meshes)) => match meshes.get(w.mesh_idx) {
                    Some(m) => match &m.geometry {
                        // Dynamic PT windows are registered only for skinned
                        // cached meshes, which always retain dedicated 96-byte
                        // input (cs_skin reads 24 words a vertex).
                        gpu_driven::MeshGeometry::Dedicated {
                            vertex,
                            layout: super::VertexLayout::Full96,
                            ..
                        } => (vertex, m.cor.as_deref().filter(|_| w.cor)),
                        _ => continue,
                    },
                    None => continue,
                },
                _ => continue,
            };
            // A morphed instance skins from its own morphed vertices.
            let morph_vb = self
                .morph
                .vertex_buffer(w.cache_handle, w.joint_offset, w.mesh_idx);
            let morphed = w.morphed || morph_vb.is_some();
            let src_vb = morph_vb.unwrap_or(src_vb);
            let geometry = self.pt_geo_vertex_buffer.as_ref().unwrap();
            // Nothing that feeds the pre-skin changed since the window was last skinned: it
            // holds those vertices and its BLAS was built from them (pt_dyn_still.rs).
            let kept = self.pt_dyn_still.decide(
                i,
                pooled,
                if pooled { w.pool } else { i },
                need_new,
                morphed,
                cut,
                super::pt_dyn_still::Inputs {
                    pose: w.pose,
                    cor: w.cor,
                    model: &w.model,
                    source: src_vb,
                    geometry,
                    v_base: w.v_base,
                    v_count: w.v_count,
                    written: (self.pt_dyn_still.written, self.pt_dyn_pool.layouts),
                },
            );
            if kept {
                continue;
            }
            // Skinned and built this frame: a refit unless just made.
            if !need_new {
                let slot = if pooled {
                    self.pt_dyn_pool.wins[w.pool].blas.as_mut()
                } else {
                    self.pt_dyn_blas.get_mut(i)
                };
                if let Some(slot) = slot {
                    slot.refits = slot.refits.saturating_add(1);
                }
            }
            let page = super::joint_pages::joint_page_of(w.joint_offset);
            if cor.is_some() && self.cor.as_ref().unwrap().ray.is_none() {
                self.cor.as_mut().unwrap().ray = Some(skin_pipeline(&self.device, true));
            }
            let joints = self.joint_page_buffer(page);
            let cor_handle = cor.map(|_| w.cache_handle);
            let window = (window_offset, window_bytes);
            let kept = self.pt_skin_bgs[i].as_ref().is_some_and(|b| {
                b.source == *src_vb
                    && b.geometry == *geometry
                    && b.window == window
                    && b.joints == *joints
                    && b.cor_handle == cor_handle
            });
            if !kept {
                let layout = if cor.is_some() {
                    &self.cor.as_ref().unwrap().ray.as_ref().unwrap().0
                } else {
                    self.pt_skin_layout.as_ref().unwrap()
                };
                let bind_group = self.skin_window_group(
                    layout,
                    &self.pt_skin_params[i],
                    src_vb,
                    geometry,
                    window,
                    w.joint_offset,
                    cor,
                );
                self.pt_skin_bgs[i] = Some(PtSkinBindGroup {
                    cor_handle,
                    source: src_vb.clone(),
                    geometry: geometry.clone(),
                    window,
                    joints: joints.clone(),
                    bind_group,
                });
            }
            dispatches.push((i, w.v_count));
        }

        if dispatches.is_empty() {
            return; // every window kept as it was: nothing to skin
        }
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("pt_skin"),
            timestamp_writes: profiler.and_then(|p| p.compute_pass_timestamp_writes(skin_row())),
        });
        let mut active = None;
        for (slot, vc) in dispatches {
            let cached = self.pt_skin_bgs[slot].as_ref().unwrap();
            let cor = cached.cor_handle.is_some();
            if active != Some(cor) {
                pass.set_pipeline(if cor {
                    &self.cor.as_ref().unwrap().ray.as_ref().unwrap().1
                } else {
                    self.pt_skin_pipeline.as_ref().unwrap()
                });
                active = Some(cor);
            }
            let bg = &cached.bind_group;
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(vc.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "pt_morph_tests.rs"]
mod morph_tests;
