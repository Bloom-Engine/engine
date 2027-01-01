//! Morph targets on the GPU: the per-instance morph pass, and what the
//! draws read from it. `docs/morph-targets.md` is the overview.
//!
//! A skinned cached model keeps one bind-pose vertex buffer shared by every
//! instance. An instance whose morph weights are not all zero gets its OWN
//! vertex buffer per morphed mesh, which a compute pass rewrites each frame
//! it is drawn: bind pose + sum of weight x delta for position, normal and
//! tangent (normal and tangent renormalised), one thread per vertex reading
//! its own sparse entries (`morph_targets.rs`, re-laid lane-interleaved per
//! block of 64 vertices so a wave reads them coalesced). Untouched vertices are
//! copied once, when the buffer is made, and never again.
//!
//! That buffer then simply replaces the shared one as the draw's vertex
//! buffer in every pass (`morph_vertex()` at each cached-draw site) and as
//! the source of the ray scene's compute skin, so no vertex shader changes
//! for the CURRENT position: skinning, shadows, transmitted shadows, custom
//! passes, the visibility buffer and GI all see the morphed mesh.
//!
//! Motion vectors need the PREVIOUS position too. The pass knows last
//! frame's weights (kept per animation handle, as the joint palettes are),
//! so it also writes `previous - current` displacement of every vertex of
//! the mesh into one frame-wide texture, the "morph arena" (bound at
//! `@group(3) @binding(2)`, next to the joint palettes, in every joint bind
//! group). A morphed draw's uniform `misc.w` is `1 + its first texel`; the
//! scene vertex shader's skinned branch adds the displacement to the
//! position it feeds the previous palette, so TAA and TSR get the real
//! velocity of a moving lip. `misc.w = 0` (every other draw) reads nothing.
//!
//! Costs nothing for models without morphs or instances at zero: no buffer,
//! no job, no texel. The frame an instance's weights return to zero it is
//! morphed once more (its velocity is not zero that frame), then it draws
//! from the shared buffer again; its own buffer is freed after
//! `IDLE_FRAMES` frames unused.
//!
//! Without compute (the WebGL2 baseline tier) the same is done on the CPU:
//! the instance buffer and the arena are uploaded from CPU copies.

use super::*;
use crate::gpu;
use crate::morph_targets::{MorphEntry, MorphTargets};
use std::collections::HashMap;
use std::sync::Arc;

/// Texels per arena row (any texture limit allows 2048).
const ARENA_WIDTH: u32 = 2048;
/// Frames an instance buffer survives unused.
const IDLE_FRAMES: u64 = 240;
/// Uniform stride of a job's parameters.
const PARAMS_STRIDE: u64 = 256;
const WORKGROUP: u32 = 64;
const MAX_GROUPS_X: u32 = 65535;

const MORPH_WGSL: &str = r#"
struct MorphParams {
    vertex_count: u32,
    arena_base: u32,
    weights_offset: u32,
    slot_count: u32,
    full_copy: u32,
    flags: u32,        // bit 0 normals, bit 1 tangents
    pos_scale: f32,
    row_groups: u32,   // workgroups in x
};
@group(0) @binding(0) var<uniform> p: MorphParams;
// Vertex3D as six vec4: [pos.xyz nrm.x] [nrm.yz col.rg] [col.ba uv]
// [joints] [weights] [tangent].
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
// Per block of 64 vertices: (first entry, entries per vertex). A block's
// entries are lane-interleaved: entry k of lane i is at first + k * 64 + i
// (padding slot 0xffffffff), so a wave reads them coalesced.
@group(0) @binding(3) var<storage, read> blocks: array<vec2<u32>>;
// One entry is three vec2<u32>: [slot, pos.xy] [pos.z|nrm.x, nrm.yz] [tan.xy, tan.z|0].
@group(0) @binding(4) var<storage, read> entries: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var prev_disp: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(64)
fn cs_morph(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let v = gid.x + gid.y * p.row_groups * 64u;
    if (v >= p.vertex_count) {
        return;
    }
    let texel = p.arena_base + v;
    let width = textureDimensions(prev_disp).x;
    let tc = vec2<u32>(texel % width, texel / width);
    let b = v * 6u;
    let block = blocks[v / 64u];
    if (p.full_copy != 0u) {
        for (var k = 0u; k < 6u; k = k + 1u) {
            dst[b + k] = src[b + k];
        }
    }
    if (block.y == 0u) {
        textureStore(prev_disp, tc, vec4<f32>(0.0));
        return;
    }
    var dp = vec3<f32>(0.0);
    var dpp = vec3<f32>(0.0);
    var dn = vec3<f32>(0.0);
    var dt = vec3<f32>(0.0);
    let tangents = (p.flags & 2u) != 0u;
    for (var k = 0u; k < block.y; k = k + 1u) {
        let o = (block.x + k * 64u + lane) * 3u;
        let e0 = entries[o];
        let slot = e0.x;
        if (slot >= p.slot_count) {
            continue;
        }
        let w = weights[p.weights_offset + slot];
        let wp = weights[p.weights_offset + p.slot_count + slot];
        if (w == 0.0 && wp == 0.0) {
            continue;
        }
        let e1 = entries[o + 1u];
        let a = unpack2x16float(e0.y);
        let c = unpack2x16float(e1.x);
        let d = unpack2x16float(e1.y);
        let pos = vec3<f32>(a.x, a.y, c.x) * p.pos_scale;
        dp = dp + w * pos;
        dpp = dpp + wp * pos;
        dn = dn + w * vec3<f32>(c.y, d.x, d.y);
        if (tangents) {
            let e2 = entries[o + 2u];
            let f = unpack2x16float(e2.x);
            let g = unpack2x16float(e2.y);
            dt = dt + w * vec3<f32>(f.x, f.y, g.x);
        }
    }
    let s0 = src[b];
    let s1 = src[b + 1u];
    var o0 = vec4<f32>(s0.xyz + dp, s0.w);
    if ((p.flags & 1u) != 0u) {
        let sn = vec3<f32>(s0.w, s1.x, s1.y);
        let n = sn + dn;
        let l = length(n);
        let nn = select(sn, n / l, l > 1e-12);
        o0.w = nn.x;
        dst[b + 1u] = vec4<f32>(nn.y, nn.z, s1.z, s1.w);
    }
    dst[b] = o0;
    if (tangents) {
        let st = src[b + 5u];
        if (dot(st.xyz, st.xyz) > 0.0) {
            let t = st.xyz + dt;
            let l = length(t);
            dst[b + 5u] = vec4<f32>(select(st.xyz, t / l, l > 1e-12), st.w);
        }
    }
    textureStore(prev_disp, tc, vec4<f32>(dpp - dp, 0.0));
}
"#;

/// One mesh's deltas on the GPU (shared by every instance).
pub(super) struct MorphMeshGpu {
    targets: Arc<MorphTargets>,
    /// `None` on the CPU path. Blocks and lane-interleaved entries
    /// (`interleave_blocks`).
    blocks: Option<gpu::Buffer>,
    entries: Option<gpu::Buffer>,
}

struct MorphInstance {
    vertex: gpu::Buffer,
    initialized: bool,
    last_frame: u64,
    /// CPU path: the instance's current vertices.
    cpu: Option<Vec<Vertex3D>>,
    /// GPU path: the bind group of the last frame's job, reused while it
    /// would be built from the same resources.
    bind: Option<MorphBind>,
}

/// A job's bind group with what it was built from.
struct MorphBind {
    group: gpu::BindGroup,
    /// Offset of the job's parameters in the params buffer.
    params_at: u64,
    /// [`MorphPass::shared_generation`] when it was built.
    shared_generation: u64,
    /// Source vertices, target blocks and entries.
    buffers: [gpu::Buffer; 3],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StagedMorph {
    /// The animation handle (keys the instance's own buffers).
    key: u64,
    weights_offset: u32,
    slots: u32,
}

struct Job {
    key: (u64, u64, usize),
    arena_base: u32,
    staged: StagedMorph,
}

/// What the morph pass did in the last frame (tests, stats, benches).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MorphFrameStats {
    pub jobs: u32,
    pub vertices: u32,
    pub instances: u32,
    pub arena_texels: u32,
    pub gpu: bool,
    /// GPU time of the morph pass in milliseconds, measured only while
    /// `set_morph_gpu_timing(true)` (blocking; for benches), else 0.
    pub gpu_ms: f64,
}

pub(super) struct MorphPass {
    meshes: HashMap<u64, Vec<Option<MorphMeshGpu>>>,
    instances: HashMap<(u64, u64, usize), MorphInstance>,
    /// In lockstep with `pending_skin_groups`: the morph state staged with
    /// each pose (`None` for a pose without morphs).
    pending: Vec<(super::skin_lod::PoseKey, Option<StagedMorph>)>,
    /// The last staged pose has not had its weights yet.
    pose_open: bool,
    /// The morph state of the pose `take_staged_skin_offset` just popped.
    current: Option<StagedMorph>,
    /// The last two frames' weights per animation handle.
    prev: super::skin_motion::KeyedHistory<f32>,
    /// This frame's weights: per staged instance, current then previous.
    weights: Vec<f32>,
    jobs: Vec<Job>,
    arena_cursor: u32,
    // Different models can share a pose and use the same local mesh index.
    pending_overrides: HashMap<(u64, u32, usize), gpu::Buffer>,
    overrides: HashMap<(u64, u32, usize), gpu::Buffer>,
    arena: gpu::Texture,
    arena_view: gpu::TextureView,
    arena_rows: u32,
    pub(super) compute: bool,
    pipeline: Option<(gpu::ComputePipeline, gpu::BindGroupLayout)>,
    weights_buffer: Option<(gpu::Buffer, u64)>,
    params_buffer: Option<(gpu::Buffer, u64)>,
    /// Counts the replacements of what every job's bind group shares: the
    /// weights and params buffers and the arena.
    shared_generation: u64,
    cpu_arena: Vec<[f32; 4]>,
    /// Timestamp queries around the pass (benches): set, resolve, readback.
    timing: Option<(gpu::QuerySet, gpu::Buffer, gpu::Buffer)>,
    /// In a browser the readback is read a frame or more later: 0 free, 1 waiting for its map,
    /// 2 mapped, 3 the map failed. A poll cannot wait there.
    #[cfg(target_arch = "wasm32")]
    timing_state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    frame: u64,
    stats: MorphFrameStats,
}

fn create_arena(
    device: &gpu::Device,
    rows: u32,
    compute: bool,
) -> (gpu::Texture, gpu::TextureView) {
    let mut usage = gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST;
    if compute {
        usage |= gpu::TextureUsages::STORAGE_BINDING;
    }
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("morph_prev_displacement"),
        size: gpu::Extent3d {
            width: ARENA_WIDTH,
            height: rows.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Rgba32Float,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&gpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Whether this device can run the morph compute pass.
fn device_has_compute(device: &gpu::Device) -> bool {
    let l = device.limits();
    l.max_compute_invocations_per_workgroup >= WORKGROUP
        && l.max_compute_workgroup_size_x >= WORKGROUP
        && l.max_storage_buffers_per_shader_stage >= 5
        && l.max_storage_textures_per_shader_stage >= 1
}

/// The GPU layout of a mesh's entries: per block of `WORKGROUP` vertices
/// (one workgroup), `(first entry, entries per vertex)`, and the block's
/// entries lane-interleaved and padded to its busiest vertex. Neighbouring
/// threads then read neighbouring entries. A block of untouched vertices
/// has none. Never empty (a storage binding may not be).
pub(super) fn interleave_blocks(targets: &MorphTargets) -> (Vec<[u32; 2]>, Vec<MorphEntry>) {
    let n = targets.vertex_count as usize;
    let lanes = WORKGROUP as usize;
    let pad = MorphEntry {
        slot: u32::MAX,
        packed: [0; 5],
    };
    let mut blocks = Vec::with_capacity(n.div_ceil(lanes).max(1));
    let mut entries = Vec::with_capacity(targets.entries.len());
    for first in (0..n).step_by(lanes) {
        let last = (first + lanes).min(n);
        let most = (first..last)
            .map(|v| targets.vertex_entries(v).len())
            .max()
            .unwrap_or(0);
        blocks.push([entries.len() as u32, most as u32]);
        for k in 0..most {
            for lane in 0..lanes {
                let v = first + lane;
                let e = if v < last {
                    targets.vertex_entries(v).get(k).copied()
                } else {
                    None
                };
                entries.push(e.unwrap_or(pad));
            }
        }
    }
    if blocks.is_empty() {
        blocks.push([0, 0]);
    }
    if entries.is_empty() {
        entries.push(pad);
    }
    (blocks, entries)
}

/// What the log says goes without, for a mesh whose deltas are on the GPU alone.
const CPU_MORPHS: &str = "morphing on the CPU";

/// The buffers of `interleave_blocks`.
#[cfg_attr(not(feature = "models3d"), allow(dead_code))]
pub(super) fn upload_blocks(
    device: &gpu::Device,
    blocks: &[[u32; 2]],
    entries: &[MorphEntry],
) -> (gpu::Buffer, gpu::Buffer) {
    let upload = |label, contents: &[u8]| {
        device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: gpu::BufferUsages::STORAGE,
        })
    };
    (
        upload("morph_blocks", bytemuck::cast_slice(blocks)),
        upload("morph_entries", bytemuck::cast_slice(entries)),
    )
}

impl MorphPass {
    pub(super) fn new(device: &gpu::Device) -> Self {
        let compute = device_has_compute(device) && std::env::var_os("BLOOM_MORPH_CPU").is_none();
        let (arena, arena_view) = create_arena(device, 1, device_has_compute(device));
        Self {
            meshes: HashMap::new(),
            instances: HashMap::new(),
            pending: Vec::new(),
            pose_open: false,
            current: None,
            prev: Default::default(),
            weights: Vec::new(),
            jobs: Vec::new(),
            arena_cursor: 0,
            pending_overrides: HashMap::new(),
            overrides: HashMap::new(),
            arena,
            arena_view,
            arena_rows: 1,
            compute,
            pipeline: None,
            weights_buffer: None,
            params_buffer: None,
            shared_generation: 0,
            cpu_arena: Vec::new(),
            timing: None,
            #[cfg(target_arch = "wasm32")]
            timing_state: Default::default(),
            frame: 1,
            stats: MorphFrameStats::default(),
        }
    }

    /// The previous-position displacement texture, bound at group 3
    /// binding 2 of every joint bind group.
    pub(super) fn arena_view(&self) -> &gpu::TextureView {
        &self.arena_view
    }

    /// A pose was staged (`pending_skin_groups.push`): keep step with it.
    #[inline]
    pub(super) fn note_group(&mut self, key: super::skin_lod::PoseKey) {
        self.pending.push((key, None));
        self.pose_open = true;
    }

    pub(super) fn next_pose_key(&self) -> Option<super::skin_lod::PoseKey> {
        self.pending.first().map(|(key, _)| *key)
    }

    /// A pose was popped (`pending_skin_groups.remove(0)`): its morph state
    /// becomes the current one, for the draw that popped it.
    #[inline]
    pub(super) fn pop_group(&mut self) {
        self.current = if self.pending.is_empty() {
            None
        } else {
            self.pending.remove(0).1
        };
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
        self.pose_open = false;
        self.current = None;
    }

    pub(super) fn reset_history(&mut self) {
        self.prev.clear();
    }

    /// The draw's vertex buffer: the morphed one of this instance's mesh if
    /// it was morphed this frame, else `draw` as it is.
    #[inline]
    pub(super) fn morph_vertex<'a>(
        &'a self,
        mut draw: MeshDrawRef<'a>,
        command: &super::CachedModelDraw,
    ) -> MeshDrawRef<'a> {
        if command.skinned {
            if let Some(vb) =
                self.vertex_buffer(command.cache_handle, command.joint_offset, command.mesh_idx)
            {
                draw.vertex = vb;
                draw.layout = VertexLayout::Full96;
            }
        }
        draw
    }

    /// The morphed vertex buffer of the draw at this joint offset and mesh.
    #[inline]
    pub(super) fn vertex_buffer(
        &self,
        handle: u64,
        joint_offset: f32,
        mesh_idx: usize,
    ) -> Option<&gpu::Buffer> {
        if self.overrides.is_empty() {
            return None;
        }
        self.overrides
            .get(&(handle, joint_offset.max(0.0) as u32, mesh_idx))
    }

    pub(super) fn has_targets(&self, handle: u64, index: usize) -> bool {
        self.meshes
            .get(&handle)
            .and_then(|meshes| meshes.get(index))
            .is_some_and(Option::is_some)
    }

    pub(super) fn forget_model(&mut self, cache_handle: u64) {
        self.meshes.remove(&cache_handle);
        self.instances.retain(|k, _| k.1 != cache_handle);
    }

    /// An animation handle's last weights and its morphed vertex buffers.
    pub(super) fn forget_animation(&mut self, key: u64) {
        self.prev.forget(key);
        self.instances.retain(|k, _| k.0 != key);
    }

    /// This frame's weights: per staged pose, current then previous.
    #[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
    pub(super) fn staged_weights(&self) -> &[f32] {
        &self.weights
    }

    pub(super) fn instance_count(&self) -> usize {
        self.instances.len()
    }

    pub(super) fn stats(&self) -> MorphFrameStats {
        self.stats
    }
}

impl Renderer {
    /// Upload a just-cached model's morph deltas.
    /// Only skinned models morph: weights travel with the pose.
    #[cfg(feature = "models3d")]
    pub(super) fn register_model_morphs(
        &mut self,
        handle: u64,
        meshes: &[&crate::models::MeshData],
    ) {
        if meshes.iter().all(|m| m.morph.is_none()) {
            return;
        }
        if !self.model_skinned.contains(&handle) {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                log::warn!("bloom: a model with morph targets has no skin; morphs are applied to skinned models only (drawn through an animation instance)");
            }
            return;
        }
        let compute = self.morph.compute;
        let mut gpu = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            let Some(targets) = mesh
                .morph
                .as_ref()
                .filter(|t| t.vertex_count as usize == mesh.vertices.len())
            else {
                gpu.push(None);
                continue;
            };
            let loaded = mesh
                .gpu_only()
                .and_then(|geometry| geometry.figure.as_ref())
                .and_then(|figure| figure.morph.clone());
            if !targets.has_deltas() && (!compute || loaded.is_none()) {
                // `set_morph_cpu_fallback` after the load: drawn unmorphed.
                crate::models::warn_gone(CPU_MORPHS);
                gpu.push(None);
                continue;
            }
            let (blocks, entries) = match loaded {
                Some((blocks, entries)) => (Some(blocks), Some(entries)),
                None if compute => {
                    let (blocks, entries) = interleave_blocks(targets);
                    let (blocks, entries) = upload_blocks(&self.device, &blocks, &entries);
                    (Some(blocks), Some(entries))
                }
                None => (None, None),
            };
            gpu.push(Some(MorphMeshGpu {
                targets: targets.clone(),
                blocks,
                entries,
            }));
        }
        self.morph.meshes.insert(handle, gpu);
    }

    /// Stage an animation instance's morph weights with the pose just staged
    /// by `set_joint_matrices_*` (call right after it; once). `key` is the
    /// same animation handle that keys the joint palettes. Ignored when no
    /// pose was just staged.
    pub fn stage_morph_weights(&mut self, key: u64, weights: &[f32]) {
        let m = &mut self.morph;
        if !std::mem::replace(&mut m.pose_open, false) {
            return;
        }
        if weights.is_empty() && !m.prev.contains(key) {
            return;
        }
        let nonzero = weights.iter().any(|w| *w != 0.0);
        let prev = m.prev.stage(key, m.frame, weights);
        let prev_nonzero = prev.is_some_and(|p| p.iter().any(|w| *w != 0.0));
        if nonzero || prev_nonzero {
            let n = weights.len().max(prev.map_or(0, |p| p.len()));
            let offset = m.weights.len();
            m.weights.extend_from_slice(weights);
            m.weights.resize(offset + n, 0.0);
            match prev {
                Some(p) => m.weights.extend_from_slice(p),
                // No known predecessor: no motion of its own.
                None => m.weights.extend_from_slice(weights),
            }
            m.weights.resize(offset + 2 * n, 0.0);
            if let Some((_, last)) = m.pending.last_mut() {
                *last = Some(StagedMorph {
                    key,
                    weights_offset: offset as u32,
                    slots: n as u32,
                });
            }
        }
    }

    /// The draw of a skinned cached model with the pose just popped: if that
    /// pose carries morph weights, give each morphed mesh its instance buffer
    /// and arena range for this frame. Returns `misc.w` per mesh (0 = not
    /// morphed).
    pub(super) fn morph_draw(
        &mut self,
        handle: u64,
        joint_offset: f32,
        mesh_count: usize,
        selection: &super::skin_lod::Selection,
    ) -> Vec<f32> {
        let Some(staged) = self.morph.current.take() else {
            return Vec::new();
        };
        // The figure's ray proxy is drawn by no raster level: the ray scene, the lamps' cubes and
        // the character shadow tiles take it.
        let proxy_used = selection.rays || self.proxy_casts(true);
        let MorphPass {
            meshes,
            weights,
            instances,
            jobs,
            arena_cursor,
            pending_overrides,
            frame,
            ..
        } = &mut self.morph;
        let Some(gpu) = meshes.get(&handle) else {
            return Vec::new();
        };
        let offset = staged.weights_offset as usize;
        let slots = staged.slots as usize;
        let (current, previous) = weights[offset..offset + slots * 2].split_at(slots);
        let mut out = vec![0.0f32; mesh_count];
        for (i, mesh) in gpu.iter().enumerate().take(mesh_count) {
            let Some(mesh) = mesh else {
                continue;
            };
            if !selection.needed(i)
                && !(proxy_used
                    && self
                        .model_gpu_cache
                        .get(&handle)
                        .and_then(Option::as_ref)
                        .and_then(|meshes| meshes.get(i))
                        .is_some_and(|mesh| {
                            mesh.profile_name.as_deref() == Some(super::RAY_PROXY_MATERIAL)
                        }))
            {
                continue;
            }
            if !mesh.targets.needs_morph(current, previous) {
                continue;
            }
            let vc = mesh.targets.vertex_count;
            if (*arena_cursor as u64 + vc as u64) >= (1u64 << 24) {
                // misc.w is an f32: past 16M texels the base is not exact.
                break;
            }
            let key = (staged.key, handle, i);
            let device = &self.device;
            let instance = instances.entry(key).or_insert_with(|| MorphInstance {
                vertex: device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("morph_instance_vb"),
                    size: (vc as u64 * std::mem::size_of::<Vertex3D>() as u64).max(4),
                    usage: gpu::BufferUsages::VERTEX
                        | gpu::BufferUsages::STORAGE
                        | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                initialized: false,
                last_frame: 0,
                cpu: None,
                bind: None,
            });
            instance.last_frame = *frame;
            let base = *arena_cursor;
            *arena_cursor += vc;
            pending_overrides.insert(
                (handle, joint_offset.max(0.0) as u32, i),
                instance.vertex.clone(),
            );
            jobs.push(Job {
                key,
                arena_base: base,
                staged,
            });
            out[i] = (base + 1) as f32;
        }
        out
    }

    /// Run this frame's morph jobs (called where the joint palettes are
    /// uploaded, before any pass that draws): GPU compute in its own submit,
    /// or the CPU path. Hands the morphed buffers to the coming passes.
    pub(super) fn encode_morph_pass(&mut self) {
        let jobs = std::mem::take(&mut self.morph.jobs);
        self.morph.overrides = std::mem::take(&mut self.morph.pending_overrides);
        let frame = self.morph.frame;
        self.morph.frame += 1;
        if frame.is_multiple_of(64) {
            self.morph
                .instances
                .retain(|_, inst| frame.saturating_sub(inst.last_frame) <= IDLE_FRAMES);
            self.morph.prev.forget_older(frame, 2);
        }
        let used = self.morph.arena_cursor;
        self.morph.stats = MorphFrameStats {
            jobs: jobs.len() as u32,
            vertices: used,
            instances: self.morph.instances.len() as u32,
            arena_texels: self.morph.arena_rows * ARENA_WIDTH,
            gpu: self.morph.compute,
            gpu_ms: 0.0,
        };
        if jobs.is_empty() {
            self.morph.weights.clear();
            self.morph.arena_cursor = 0;
            return;
        }
        let rows = used.div_ceil(ARENA_WIDTH).max(1);
        if rows > self.morph.arena_rows {
            let rows = rows.next_power_of_two();
            let (arena, view) = create_arena(&self.device, rows, device_has_compute(&self.device));
            self.morph.arena = arena;
            self.morph.arena_view = view;
            self.morph.arena_rows = rows;
            self.morph.shared_generation += 1;
            self.rebuild_joint_bind_groups();
            self.morph.stats.arena_texels = rows * ARENA_WIDTH;
        }
        if self.morph.compute {
            self.encode_morph_gpu(&jobs);
        } else {
            self.morph_cpu(&jobs, used);
        }
        self.morph.weights.clear();
        self.morph.arena_cursor = 0;
    }

    fn ensure_morph_buffer(
        device: &gpu::Device,
        slot: &mut Option<(gpu::Buffer, u64)>,
        bytes: u64,
        usage: gpu::BufferUsages,
        label: &'static str,
    ) -> bool {
        let grow = slot.as_ref().is_none_or(|(_, size)| *size < bytes);
        if slot.as_ref().is_none_or(|(_, size)| *size < bytes) {
            let size = bytes.next_power_of_two().max(256);
            *slot = Some((
                device.create_buffer(&gpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: usage | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                size,
            ));
        }
        grow
    }

    fn morph_pipeline(&mut self) {
        if self.morph.pipeline.is_some() {
            return;
        }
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
        let layout = self
            .device
            .create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("morph_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage(1, true),
                    storage(2, false),
                    storage(3, true),
                    storage(4, true),
                    storage(5, true),
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: gpu::TextureFormat::Rgba32Float,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let shader = self
            .device
            .create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("morph_shader"),
                source: gpu::ShaderSource::Wgsl(MORPH_WGSL.into()),
            });
        let pl = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("morph_pl"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                label: Some("morph_pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("cs_morph"),
                compilation_options: Default::default(),
                cache: None,
            });
        self.created_pipelines(1);
        self.morph.pipeline = Some((pipeline, layout));
    }

    fn encode_morph_gpu(&mut self, jobs: &[Job]) {
        self.morph_pipeline();
        let weights_bytes = (self.morph.weights.len().max(1) * 4) as u64;
        let new_weights = Self::ensure_morph_buffer(
            &self.device,
            &mut self.morph.weights_buffer,
            weights_bytes,
            gpu::BufferUsages::STORAGE,
            "morph_weights",
        );
        let new_params = Self::ensure_morph_buffer(
            &self.device,
            &mut self.morph.params_buffer,
            jobs.len() as u64 * PARAMS_STRIDE,
            gpu::BufferUsages::UNIFORM,
            "morph_params",
        );
        if new_weights || new_params {
            self.morph.shared_generation += 1;
        }
        let shared_generation = self.morph.shared_generation;
        if !self.morph.weights.is_empty() {
            self.queue.write_buffer(
                &self.morph.weights_buffer.as_ref().unwrap().0,
                0,
                bytemuck::cast_slice(&self.morph.weights),
            );
        }
        let mut params = vec![0u8; jobs.len() * PARAMS_STRIDE as usize];
        let mut dispatches: Vec<(gpu::BindGroup, u32, u32)> = Vec::with_capacity(jobs.len());
        for (j, job) in jobs.iter().enumerate() {
            let (_, cache, mesh_idx) = job.key;
            let Some(mesh) = self
                .morph
                .meshes
                .get(&cache)
                .and_then(|m| m.get(mesh_idx))
                .and_then(|m| m.as_ref())
            else {
                continue;
            };
            let Some(src) = self
                .model_gpu_cache
                .get(&cache)
                .and_then(|m| m.as_ref())
                .and_then(|m| m.get(mesh_idx))
                .and_then(|m| match &m.geometry {
                    // Morphs read and write 96-byte vertices: skinned meshes only.
                    gpu_driven::MeshGeometry::Dedicated {
                        vertex,
                        layout: super::VertexLayout::Full96,
                        ..
                    } => Some(vertex),
                    _ => None,
                })
            else {
                continue;
            };
            let Some(instance) = self.morph.instances.get_mut(&job.key) else {
                continue;
            };
            let t = &mesh.targets;
            let groups = t.vertex_count.div_ceil(WORKGROUP).max(1);
            let gx = groups.min(MAX_GROUPS_X);
            let gy = groups.div_ceil(gx);
            let flags = (t.has_normals as u32) | ((t.has_tangents as u32) << 1);
            let words: [u32; 8] = [
                t.vertex_count,
                job.arena_base,
                job.staged.weights_offset,
                job.staged.slots,
                (!instance.initialized) as u32,
                flags,
                t.pos_scale.to_bits(),
                gx,
            ];
            instance.initialized = true;
            let at = j * PARAMS_STRIDE as usize;
            params[at..at + 32].copy_from_slice(bytemuck::cast_slice(&words));
            let (layout, weights, params_buffer) = (
                &self.morph.pipeline.as_ref().unwrap().1,
                &self.morph.weights_buffer.as_ref().unwrap().0,
                &self.morph.params_buffer.as_ref().unwrap().0,
            );
            // A character's job keeps its resources from frame to frame, so
            // its bind group does too: one is built only when something it
            // binds was replaced or the job moved in the params buffer.
            let blocks = mesh.blocks.as_ref().unwrap();
            let entries = mesh.entries.as_ref().unwrap();
            let reuse = super::perf_ab::enabled("morph_bind")
                && instance.bind.as_ref().is_some_and(|bind| {
                    bind.params_at == at as u64
                        && bind.shared_generation == shared_generation
                        && bind.buffers[0] == *src
                        && bind.buffers[1] == *blocks
                        && bind.buffers[2] == *entries
                });
            if !reuse {
                let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("morph_bg"),
                    layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                                buffer: params_buffer,
                                offset: at as u64,
                                size: std::num::NonZeroU64::new(32),
                            }),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: src.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: instance.vertex.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: blocks.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: entries.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: weights.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::TextureView(&self.morph.arena_view),
                        },
                    ],
                });
                instance.bind = Some(MorphBind {
                    group,
                    params_at: at as u64,
                    shared_generation,
                    buffers: [src.clone(), blocks.clone(), entries.clone()],
                });
            }
            let bg = instance.bind.as_ref().unwrap().group.clone();
            dispatches.push((bg, gx, gy));
        }
        self.queue
            .write_buffer(&self.morph.params_buffer.as_ref().unwrap().0, 0, &params);
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("morph_encoder"),
            });
        {
            let timestamp_writes =
                self.morph
                    .timing
                    .as_ref()
                    .map(|(set, _, _)| gpu::ComputePassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    });
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("morph"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.morph.pipeline.as_ref().unwrap().0);
            for (bg, gx, gy) in &dispatches {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
        }
        // In a browser the readback is copied to only while nothing waits on it.
        #[cfg(target_arch = "wasm32")]
        let copy = self
            .morph
            .timing_state
            .load(std::sync::atomic::Ordering::Acquire)
            == 0;
        #[cfg(not(target_arch = "wasm32"))]
        let copy = true;
        if let Some((set, resolve, readback)) = self.morph.timing.as_ref() {
            encoder.resolve_query_set(set, 0..2, resolve, 0);
            if copy {
                encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 16);
            }
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        #[cfg(target_arch = "wasm32")]
        self.read_morph_timing_later(copy);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, _, readback)) = self.morph.timing.as_ref() {
            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(gpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = self.device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if let Ok(Ok(())) = rx.recv() {
                let ticks: [u64; 2] = {
                    let data = slice.get_mapped_range();
                    bytemuck::pod_read_unaligned(&data[..16])
                };
                readback.unmap();
                let period = self.queue.get_timestamp_period() as f64;
                self.morph.stats.gpu_ms = ticks[1].saturating_sub(ticks[0]) as f64 * period / 1e6;
            }
        }
    }

    /// In a browser: asks for the map of what this frame copied, and reads a map the browser has
    /// answered since (a frame or more old) into the stats.
    #[cfg(target_arch = "wasm32")]
    fn read_morph_timing_later(&mut self, copied: bool) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let Some((_, _, readback)) = self.morph.timing.as_ref() else {
            return;
        };
        let state = &self.morph.timing_state;
        match state.load(Acquire) {
            2 => {
                let ticks: [u64; 2] = {
                    let data = readback.slice(..).get_mapped_range();
                    bytemuck::pod_read_unaligned(&data[..16])
                };
                readback.unmap();
                let period = self.queue.get_timestamp_period() as f64;
                self.morph.stats.gpu_ms = ticks[1].saturating_sub(ticks[0]) as f64 * period / 1e6;
                state.store(0, Release);
            }
            3 => state.store(0, Release),
            _ => {}
        }
        if copied && state.load(Acquire) == 0 {
            state.store(1, Release);
            let answer = state.clone();
            readback
                .slice(..)
                .map_async(gpu::MapMode::Read, move |result| {
                    answer.store(if result.is_ok() { 2 } else { 3 }, Release);
                });
        }
    }

    /// The same as the compute pass, on the CPU (no compute on the device).
    fn morph_cpu(&mut self, jobs: &[Job], used: u32) {
        let mut arena = std::mem::take(&mut self.morph.cpu_arena);
        arena.clear();
        arena.resize(used as usize, [0.0; 4]);
        for job in jobs {
            let (_, cache, mesh_idx) = job.key;
            let Some(mesh) = self
                .morph
                .meshes
                .get(&cache)
                .and_then(|m| m.get(mesh_idx))
                .and_then(|m| m.as_ref())
            else {
                continue;
            };
            let Some(base) = self
                .model_gpu_cache
                .get(&cache)
                .and_then(|m| m.as_ref())
                .and_then(|m| m.get(mesh_idx))
                .and_then(|m| m.cpu_vertices.as_ref())
            else {
                continue;
            };
            let Some(instance) = self.morph.instances.get_mut(&job.key) else {
                continue;
            };
            let t = &mesh.targets;
            if base.len() != t.vertex_count as usize {
                continue;
            }
            let at = job.staged.weights_offset as usize;
            let n = job.staged.slots as usize;
            let cur = &self.morph.weights[at..at + n];
            let prev = &self.morph.weights[at + n..at + 2 * n];
            let out = instance.cpu.get_or_insert_with(|| base.clone());
            for v in 0..base.len() {
                if t.ranges[v] == t.ranges[v + 1] {
                    continue;
                }
                out[v] = t.morph_vertex(&base[v], v, cur);
                let pc = t.position_offset(v, prev);
                let cc = t.position_offset(v, cur);
                arena[job.arena_base as usize + v] =
                    [pc[0] - cc[0], pc[1] - cc[1], pc[2] - cc[2], 0.0];
            }
            instance.initialized = true;
            self.queue
                .write_buffer(&instance.vertex, 0, bytemuck::cast_slice(out));
        }
        let rows = used.div_ceil(ARENA_WIDTH);
        arena.resize((rows * ARENA_WIDTH) as usize, [0.0; 4]);
        self.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &self.morph.arena,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&arena),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ARENA_WIDTH * 16),
                rows_per_image: Some(rows),
            },
            gpu::Extent3d {
                width: ARENA_WIDTH,
                height: rows,
                depth_or_array_layers: 1,
            },
        );
        self.morph.cpu_arena = arena;
    }

    /// What the morph pass did last frame.
    pub fn morph_frame_stats(&self) -> MorphFrameStats {
        self.morph.stats()
    }

    /// Measure the morph pass's GPU time into `morph_frame_stats().gpu_ms`
    /// (timestamp queries, read back with a blocking wait each frame: for
    /// benches only). Returns false when the device has no timestamps.
    pub fn set_morph_gpu_timing(&mut self, on: bool) -> bool {
        if !on
            || !self
                .device
                .features()
                .contains(gpu::Features::TIMESTAMP_QUERY)
        {
            self.morph.timing = None;
            return false;
        }
        if self.morph.timing.is_none() {
            let set = self.device.create_query_set(&gpu::QuerySetDescriptor {
                label: Some("morph_timing"),
                ty: gpu::QueryType::Timestamp,
                count: 2,
            });
            let buffer = |usage| {
                self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("morph_timing"),
                    size: 16,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let resolve = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
            let readback = buffer(gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST);
            self.morph.timing = Some((set, resolve, readback));
        }
        true
    }

    /// Force the CPU path (the one used without compute) on a device that
    /// has compute, or go back to the GPU pass. For tests and comparison;
    /// a device without compute stays on the CPU. Returns whether the GPU
    /// pass is now used. It stays on the GPU while a cached mesh has its deltas only there
    /// (`setModelSkinnedCpuGeometry(false)`).
    pub fn set_morph_cpu_fallback(&mut self, cpu: bool) -> bool {
        let mut cached = self.morph.meshes.values().flatten().flatten();
        let gone = cpu && cached.any(|mesh| !mesh.targets.has_deltas());
        if gone {
            crate::models::warn_gone(CPU_MORPHS);
        }
        self.morph.compute = (!cpu || gone) && device_has_compute(&self.device);
        self.morph.compute
    }
}
