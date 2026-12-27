//! #767 — GPU culling of instanced material draws whose instances are placed by a per-draw
//! origin (`submit_material_draw_instanced_at`).
//!
//! A ring of grass that follows the camera keeps its instances as offsets and the material adds
//! the camera's grid square, so the buffer is never uploaded again and the engine's world-space
//! tiles (`material_instancing.rs`) cannot cull it. Such a draw names the origin it adds and a
//! margin for what its vertex stage moves (wind, jitter). Before the scene pass one compute pass
//! tests every instance of every such draw against the camera's frustum: a sphere about
//! `instance_pos + origin`, of the mesh's reach from its own origin times `instance_scale` plus the
//! margin. The survivors' whole 48-byte records are copied, in any order, into one buffer, and
//! the instance count of the draw's indirect arguments counts them. The main pass then binds that
//! copy at vertex slot 1 and draws indirectly, so materials read their instance inputs as before
//! (no ABI change) and the first instance stays 0 (no INDIRECT_FIRST_INSTANCE).
//!
//! A draw with a distance range (`submit_material_draw_instanced_range`) is tested by a second entry
//! point in the same pass: also against `near <= distance to the eye < far`, and against the
//! buffer's thinning (rank and floor, EN-060), which without a range the CPU's tiles do. Of its
//! buffer only the cells that reach into the range and the view are dispatched
//! (`material_instancing/range.rs`), all of them into the one draw. Such a draw always goes this
//! way, since nothing else can leave out single instances: with the culling switched off, for a
//! skinned figure or a mesh without bounds only the frustum test is left out. It takes no impostor.
//!
//! Without an attached impostor only the main view's draws (`MaterialSystem::dispatch`) are culled. The planar probes, the
//! shadow casters and the sorted translucent pass draw the whole buffer, with the origin applied
//! to the CPU's tile test. The order of the copies changes from frame to frame: opaque and cut-out
//! materials only (translucent commands never get here).

pub(crate) mod material;
mod split;
use super::material_instancing::range::{runs, Frustum, GPU_GAP};
use super::material_system::{InstanceDrawInfo, MaterialDrawCommand, MaterialSystem};
use super::Renderer;
use crate::gpu;
pub(super) use split::fade_layout;

/// Bytes of one instance record (`InstanceData3D`).
const RECORD: u64 = 48;
/// The dynamic-offset step between jobs: 256 is the largest `min_uniform_buffer_offset_alignment`.
const JOB_STRIDE: u64 = 256;
/// Bytes of one indexed indirect draw's arguments.
const ARGS: u64 = 20;
const GROUP: u32 = 64;

const SHADER: &str = concat!(
    include_str!("../../shaders/common/instance_lod.wgsl"),
    r#"
struct Job {
  planes: array<vec4<f32>, 6>,
  origin_reach: vec4<f32>,
  // the margin; the range's near and far
  margin: vec4<f32>,
  count: u32,
  out_base: u32,
  args_word: u32,
  first: u32,
  // (cs_cull_range alone reads `first` and what follows)
  eye: vec4<f32>,
  // start, end, minimum fraction, band; a band of 0: no thinning
  lod: vec4<f32>,
};
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read_write> records: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> args: array<atomic<u32>>;
@group(1) @binding(0) var<storage, read> source: array<vec4<f32>>;

// Whether an instance of this scale about `centre` is in view or straddles its border.
fn in_view(centre: vec3<f32>, scale: f32) -> bool {
  let radius = job.origin_reach.w * abs(scale) + job.margin.x;
  for (var p = 0u; p < 6u; p = p + 1u) {
    let plane = job.planes[p];
    let n = length(plane.xyz);
    if (n > 0.0 && dot(plane.xyz, centre) + plane.w < -radius * n) {
      return false;
    }
  }
  return true;
}

fn keep(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) {
  let slot = atomicAdd(&args[job.args_word + 1u], 1u);
  let at = (job.out_base + slot) * 3u;
  records[at] = a;
  records[at + 1u] = b;
  records[at + 2u] = c;
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= job.count) {
    return;
  }
  let a = source[i * 3u];
  let b = source[i * 3u + 1u];
  let c = source[i * 3u + 2u];
  if (in_view(a.xyz + job.origin_reach.xyz, b.x)) {
    keep(a, b, c);
  }
}

@compute @workgroup_size(64)
fn cs_cull_range(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= job.count) {
    return;
  }
  let i = job.first + id.x;
  let a = source[i * 3u];
  let centre = a.xyz + job.origin_reach.xyz;
  // as a material measures it: distance(view.camera_pos.xyz, instance position)
  let d = distance(job.eye.xyz, centre);
  if (!(d >= job.margin.y && d < job.margin.z)) {
    return;
  }
  let b = source[i * 3u + 1u];
  let c = source[i * 3u + 2u];
  // instance_extra.xy: the rank and the floor of the thinning
  if (job.lod.w > 0.0) {
    let level = instance_lod_level(d, job.lod, c.z);
    if (instance_lod_visible(c.y, level, job.lod.w) <= 0.0) {
      return;
    }
  }
  if (in_view(centre, b.x)) {
    keep(a, b, c);
  }
}
"#
);

/// One draw's test, as the shader's `Job`.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    planes: [[f32; 4]; 6],
    origin_reach: [f32; 4],
    margin: [f32; 4],
    count: u32,
    out_base: u32,
    args_word: u32,
    first: u32,
    eye: [f32; 4],
    lod: [f32; 4],
}

/// Where one draw's survivors are this frame.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Placed {
    pub args_at: u64,
    pub records_at: u64,
}

struct Gpu {
    pipeline: gpu::ComputePipeline,
    /// Made for the first draw with a distance range.
    range_pipeline: Option<gpu::ComputePipeline>,
    job_layout: gpu::BindGroupLayout,
    source_layout: gpu::BindGroupLayout,
    /// Capacity in jobs, and in records.
    jobs_cap: u64,
    records_cap: u64,
    jobs: gpu::Buffer,
    args: gpu::Buffer,
    records: gpu::Buffer,
    bind_group: gpu::BindGroup,
}

#[derive(Default)]
pub(crate) struct InstanceCull {
    splits: Option<Box<split::Splits>>,
    gpu: Option<Gpu>,
    /// By draw slot: this frame's culled draws.
    placed: Vec<Option<Placed>>,
    /// The source bind group of each instance buffer, by handle - 1.
    sources: Vec<Option<gpu::BindGroup>>,
    /// `set_instance_cull_enabled(false)`: every draw is drawn whole (the reference).
    pub(crate) off: bool,
}

/// The farthest corner of a mesh's local box from its origin: rotation about Y and a uniform
/// scale move no vertex farther than that times the scale.
pub(crate) fn reach(lmin: [f32; 3], lmax: [f32; 3]) -> f32 {
    if lmin[0] > lmax[0] {
        return 0.0;
    }
    let far = |a: f32, b: f32| a.abs().max(b.abs());
    let (x, y, z) = (
        far(lmin[0], lmax[0]),
        far(lmin[1], lmax[1]),
        far(lmin[2], lmax[2]),
    );
    (x * x + y * y + z * z).sqrt()
}

/// The CPU twin of the shader's test, for the unit tests: whether a sphere is inside or straddles
/// every plane.
#[cfg(test)]
fn sphere_survives(planes: &[[f32; 4]; 6], centre: [f32; 3], radius: f32) -> bool {
    planes.iter().all(|p| {
        let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        n <= 0.0 || p[0] * centre[0] + p[1] * centre[1] + p[2] * centre[2] + p[3] >= -radius * n
    })
}

impl InstanceCull {
    /// Forget everything of last frame's culling (with the frame's commands).
    pub(crate) fn new_frame(&mut self) {
        self.placed.clear();
        if let Some(s) = &mut self.splits {
            s.active.clear();
        }
    }

    /// An instance buffer went away: its source bind group goes with it.
    pub(crate) fn forget(&mut self, handle: u32) {
        if let Some(s) = &mut self.splits {
            s.forget(handle);
        }
        if let Some(slot) = self.sources.get_mut((handle as usize).wrapping_sub(1)) {
            *slot = None;
        }
    }

    /// The draw in `slot`'s survivors and the buffers to draw them from, if it was culled.
    pub(crate) fn placed(&self, slot: usize) -> Option<(Placed, &gpu::Buffer, &gpu::Buffer)> {
        let placed = (*self.placed.get(slot)?)?;
        let gpu = self.gpu.as_ref()?;
        Some((placed, &gpu.records, &gpu.args))
    }

    fn ensure(&mut self, device: &gpu::Device, jobs: u64, records: u64) {
        let fits = self
            .gpu
            .as_ref()
            .is_some_and(|g| g.jobs_cap >= jobs && g.records_cap >= records);
        if fits {
            return;
        }
        let (pipeline, range_pipeline, job_layout, source_layout) = match self.gpu.take() {
            Some(g) => (g.pipeline, g.range_pipeline, g.job_layout, g.source_layout),
            None => {
                let (job_layout, source_layout) = make_layouts(device);
                let pipeline = make_pipeline(device, &job_layout, &source_layout, "cs_cull");
                (pipeline, None, job_layout, source_layout)
            }
        };
        let old = (jobs, records);
        let jobs_cap = old.0.next_power_of_two().max(16);
        let records_cap = old.1.next_power_of_two().max(1024);
        let buffer = |label, size, usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let jobs = buffer(
            "instance_cull_jobs",
            jobs_cap * JOB_STRIDE,
            gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        );
        let args = buffer(
            "instance_cull_args",
            jobs_cap * ARGS,
            gpu::BufferUsages::INDIRECT
                | gpu::BufferUsages::STORAGE
                | gpu::BufferUsages::COPY_DST
                | gpu::BufferUsages::COPY_SRC,
        );
        let records = buffer(
            "instance_cull_records",
            records_cap * RECORD,
            gpu::BufferUsages::VERTEX | gpu::BufferUsages::STORAGE,
        );
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("instance_cull_bg"),
            layout: &job_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: &jobs,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<Job>() as u64),
                    }),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: records.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: args.as_entire_binding(),
                },
            ],
        });
        self.gpu = Some(Gpu {
            pipeline,
            range_pipeline,
            job_layout,
            source_layout,
            jobs_cap,
            records_cap,
            jobs,
            args,
            records,
            bind_group,
        });
    }
}

fn make_layouts(device: &gpu::Device) -> (gpu::BindGroupLayout, gpu::BindGroupLayout) {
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
    let job_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("instance_cull_job_layout"),
        entries: &[
            gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::COMPUTE,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<Job>() as u64),
                },
                count: None,
            },
            storage(1, false),
            storage(2, false),
        ],
    });
    let source_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("instance_cull_source_layout"),
        entries: &[storage(0, true)],
    });
    (job_layout, source_layout)
}

fn make_pipeline(
    device: &gpu::Device,
    job_layout: &gpu::BindGroupLayout,
    source_layout: &gpu::BindGroupLayout,
    entry: &str,
) -> gpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("instance_cull_pl"),
        bind_group_layouts: &[Some(job_layout), Some(source_layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("instance_cull_shader"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("instance_cull_pipeline"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Whether a command's draw is one the GPU culls: an origin was given, the buffer is whole
/// (no tier share, no EN-060 thinning, which the CPU's tiles do). A draw with a distance range
/// is not one of these: see `ranged_runs`.
fn wants_cull(ms: &MaterialSystem, info: &InstanceDrawInfo) -> Option<u32> {
    info.cull_margin?;
    if info.keep < 1.0 || info.buffer_handle == 0 || info.range.is_some() {
        return None;
    }
    let buffer = ms
        .instance_buffers
        .get(info.buffer_handle as usize - 1)?
        .as_ref()?;
    if buffer.lod.is_some() {
        return None;
    }
    Some(info.count.min(buffer.count)).filter(|&n| n > 0)
}

/// What the GPU has to look at of a draw with a distance range: parts of its buffer, each a
/// dispatch. `None`: the device cannot bind that much (the draw is then drawn by cells).
fn ranged_runs(
    ms: &MaterialSystem,
    info: &InstanceDrawInfo,
    frustum: Option<Frustum<'_>>,
    limits: &gpu::Limits,
    records: u64,
) -> Option<Vec<std::ops::Range<u32>>> {
    let buffer = ms
        .instance_buffers
        .get((info.buffer_handle as usize).checked_sub(1)?)?
        .as_ref()?;
    let whole = runs(&buffer.into(), info, ms.view_eye, frustum, None, GPU_GAP);
    let room = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let after = records + whole.iter().map(|run| run.len() as u64).sum::<u64>();
    // (as `ensure` rounds it up)
    if buffer.buffer.size() > room || after.next_power_of_two() * RECORD > room {
        return None;
    }
    let most = limits
        .max_compute_workgroups_per_dimension
        .saturating_mul(GROUP);
    if most == 0 {
        return None;
    }
    Some(
        whole
            .into_iter()
            .flat_map(|run| {
                run.clone()
                    .step_by(most as usize)
                    .map(move |at| at..run.end.min(at.saturating_add(most)))
            })
            .collect(),
    )
}

/// One dispatch: its job, the buffer it reads, whether by the range's entry point.
struct Dispatch {
    job: Job,
    handle: u32,
    ranged: bool,
}

impl Renderer {
    /// Turn the GPU culling of origin-placed instanced draws off (each is then drawn whole) or
    /// on again. On by default. Draws with a distance range keep it; they lose the frustum test.
    pub fn set_instance_cull_enabled(&mut self, on: bool) {
        self.material_system.instance_cull.off = !on;
    }

    /// Test and copy this frame's origin-placed instanced draws for the main view. Before the
    /// scene pass, after the frame's draws were submitted.
    pub(super) fn record_instance_cull(&mut self, encoder: &mut gpu::CommandEncoder) {
        let skipped = self.dbg_skip("instance_cull");
        self.material_system.instance_cull.new_frame();
        let off = self.material_system.instance_cull.off || skipped;
        let ranged = |cmd: &MaterialDrawCommand| cmd.instance.is_some_and(|i| i.range.is_some());
        if off && !self.material_system.commands.iter().any(ranged) {
            return;
        }
        let thinned = !self.dbg_skip("instance_lod");
        let planes = crate::scene::extract_frustum_planes(&super::mat4_multiply(
            self.current_proj_matrix_unjittered,
            self.current_view_matrix,
        ));
        if !off && self.material_system.instance_cull.splits.is_some() {
            self.record_splits(encoder, planes);
        }
        let ms = &mut self.material_system;
        let mut limits: Option<gpu::Limits> = None;
        let mut jobs: Vec<Dispatch> = Vec::new();
        let mut args: Vec<u32> = Vec::new();
        let mut placed: Vec<(usize, Placed)> = Vec::new();
        let mut records = 0u64;
        for cmd in &ms.commands {
            let Some(info) = cmd.instance.as_ref() else {
                continue;
            };
            let ranged = info.range;
            // a skinned figure's instances (#758) reach past the mesh's bounds: drawn whole
            let skinned = cmd.skin.is_some();
            if ranged.is_none()
                && (off || skinned || ms.instance_cull.split(cmd.draw_slot).is_some())
            {
                continue;
            }
            let count = wants_cull(ms, info);
            if ranged.is_none() && count.is_none() {
                continue;
            }
            let Some(mesh) = self
                .model_gpu_cache
                .get(&cmd.mesh_handle)
                .and_then(|m| m.as_ref())
                .and_then(|m| m.get(cmd.mesh_idx))
            else {
                continue;
            };
            // a mesh without bounds is never culled: drawn whole, as the CPU's tiles leave it
            let bounded = mesh.local_min[0] <= mesh.local_max[0];
            if ranged.is_none() && !bounded {
                continue;
            }
            let in_view = !off && !skinned && bounded;
            let parts = if ranged.is_some() {
                let limits = limits.get_or_insert_with(|| self.device.limits());
                // (a box whose half diagonal is the reach: no cell is left out for the frustum
                // that holds an instance the GPU would keep)
                let half = reach(mesh.local_min, mesh.local_max) / 3f32.sqrt();
                let frustum = in_view.then_some((&planes, ([-half; 3], [half; 3])));
                match ranged_runs(ms, info, frustum, limits, records) {
                    Some(parts) => parts,
                    None => continue,
                }
            } else {
                std::iter::once(0..count.unwrap_or(0)).collect()
            };
            let lod = ms.instance_buffers[info.buffer_handle as usize - 1]
                .as_ref()
                .and_then(|buffer| buffer.lod)
                .filter(|_| ranged.is_some() && thinned)
                .map_or([0.0; 4], |l| [l.start, l.end, l.min_fraction, l.band]);
            let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
            let indices = draw.index_range();
            let index = placed.len() as u64;
            let [x, y, z] = info.origin;
            let [ex, ey, ez] = ms.view_eye;
            let (near, far) = ranged.map_or((0.0, 0.0), |range| (range.near, range.far));
            jobs.extend(parts.iter().map(|part| Dispatch {
                job: Job {
                    // (planes of nothing let everything through)
                    planes: if in_view { planes } else { [[0.0; 4]; 6] },
                    origin_reach: [x, y, z, reach(mesh.local_min, mesh.local_max)],
                    margin: [info.cull_margin.unwrap_or(0.0).max(0.0), near, far, 0.0],
                    count: part.len() as u32,
                    out_base: records as u32,
                    args_word: (index * ARGS / 4) as u32,
                    first: part.start,
                    eye: [ex, ey, ez, 0.0],
                    lod,
                },
                handle: info.buffer_handle,
                ranged: ranged.is_some(),
            }));
            args.extend([
                indices.end - indices.start,
                0,
                indices.start,
                draw.base_vertex as u32,
                0,
            ]);
            placed.push((
                cmd.draw_slot,
                Placed {
                    args_at: index * ARGS,
                    records_at: records * RECORD,
                },
            ));
            records += parts.iter().map(|part| part.len() as u64).sum::<u64>();
        }
        if placed.is_empty() {
            return;
        }
        let device = &self.device;
        let cull = &mut ms.instance_cull;
        cull.ensure(device, jobs.len().max(placed.len()) as u64, records);
        if jobs.iter().any(|dispatch| dispatch.ranged) {
            let made = cull.gpu.as_mut().expect("ensured");
            let (jobs, source) = (&made.job_layout, &made.source_layout);
            made.range_pipeline
                .get_or_insert_with(|| make_pipeline(device, jobs, source, "cs_cull_range"));
        }
        for &Dispatch { handle, .. } in &jobs {
            let at = handle as usize - 1;
            if cull.sources.len() <= at {
                cull.sources.resize_with(at + 1, || None);
            }
            if cull.sources[at].is_none() {
                let Some(Some(buffer)) = ms.instance_buffers.get(at) else {
                    continue;
                };
                let layout = &cull.gpu.as_ref().expect("ensured").source_layout;
                cull.sources[at] = Some(device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("instance_cull_source_bg"),
                    layout,
                    entries: &[gpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.buffer.as_entire_binding(),
                    }],
                }));
            }
        }
        for (slot, at) in placed {
            if cull.placed.len() <= slot {
                cull.placed.resize(slot + 1, None);
            }
            cull.placed[slot] = Some(at);
        }
        let made = cull.gpu.as_ref().expect("ensured");
        let mut bytes = vec![0u8; jobs.len() * JOB_STRIDE as usize];
        for (i, Dispatch { job, .. }) in jobs.iter().enumerate() {
            let at = i * JOB_STRIDE as usize;
            bytes[at..at + std::mem::size_of::<Job>()].copy_from_slice(bytemuck::bytes_of(job));
        }
        self.queue
            .write_buffer(&made.args, 0, bytemuck::cast_slice(&args));
        if jobs.is_empty() {
            return; // every ranged draw is out of its range: no instances
        }
        self.queue.write_buffer(&made.jobs, 0, &bytes);
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("instance_cull"),
            timestamp_writes: None,
        });
        let mut bound = None;
        for (i, dispatch) in jobs.iter().enumerate() {
            let Some(Some(source)) = cull.sources.get(dispatch.handle as usize - 1) else {
                continue;
            };
            if bound != Some(dispatch.ranged) {
                let pipeline = made.range_pipeline.as_ref().filter(|_| dispatch.ranged);
                pass.set_pipeline(pipeline.unwrap_or(&made.pipeline));
                bound = Some(dispatch.ranged);
            }
            pass.set_bind_group(0, &made.bind_group, &[(i as u64 * JOB_STRIDE) as u32]);
            pass.set_bind_group(1, source, &[]);
            pass.dispatch_workgroups(dispatch.job.count.div_ceil(GROUP), 1, 1);
        }
    }

    /// The instance counts this frame's culling left, by draw slot (a test's look: it waits
    /// for the GPU). Draws that were not culled are left out.
    #[doc(hidden)]
    pub fn instance_cull_counts(&self) -> Vec<(usize, u32)> {
        let cull = &self.material_system.instance_cull;
        let Some(made) = cull.gpu.as_ref() else {
            return Vec::new();
        };
        let placed: Vec<(usize, Placed)> = cull
            .placed
            .iter()
            .enumerate()
            .filter_map(|(slot, p)| p.map(|p| (slot, p)))
            .collect();
        if placed.is_empty() {
            return Vec::new();
        }
        let size = made.jobs_cap * ARGS;
        let read = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("instance_cull_read"),
            size,
            usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("instance_cull_read"),
            });
        encoder.copy_buffer_to_buffer(&made.args, 0, &read, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = read.slice(..);
        slice.map_async(gpu::MapMode::Read, |_| {});
        let _ = self.device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let mapped = slice.get_mapped_range();
        let bytes: &[u8] = &mapped;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        drop(mapped);
        read.unmap();
        placed
            .into_iter()
            .map(|(slot, p)| (slot, words[(p.args_at / 4) as usize + 1]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_job_fits_its_uniform_step() {
        assert_eq!(std::mem::size_of::<Job>(), 176);
        assert!(std::mem::size_of::<Job>() as u64 <= JOB_STRIDE);
    }

    #[test]
    fn the_shader_is_valid_and_lays_the_job_out_as_the_cpu_does() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        let (members, span) = module
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some("Job") => {
                    Some((members, *span))
                }
                _ => None,
            })
            .expect("the job");
        assert_eq!(span as usize, std::mem::size_of::<Job>());
        let at = |name: &str| {
            let member = members.iter().find(|m| m.name.as_deref() == Some(name));
            member.expect(name).offset as usize
        };
        assert_eq!(at("margin"), std::mem::offset_of!(Job, margin));
        assert_eq!(at("count"), std::mem::offset_of!(Job, count));
        assert_eq!(at("first"), std::mem::offset_of!(Job, first));
        assert_eq!(at("eye"), std::mem::offset_of!(Job, eye));
        assert_eq!(at("lod"), std::mem::offset_of!(Job, lod));
        for entry in ["cs_cull", "cs_cull_range"] {
            assert!(module.entry_points.iter().any(|e| e.name == entry));
        }
    }

    #[test]
    fn reach_is_the_farthest_corner_from_the_origin() {
        assert_eq!(reach([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]), 6f32.sqrt());
        assert_eq!(reach([1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]), 0.0);
    }

    #[test]
    fn a_sphere_across_a_plane_or_inside_the_margin_survives() {
        // a box from -1 to 1 on every axis, as six planes facing in
        let planes = [
            [1.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, -1.0, 1.0],
        ];
        assert!(sphere_survives(&planes, [0.0; 3], 0.0));
        // centre outside, the sphere across the plane (an unnormalised plane too)
        assert!(sphere_survives(&planes, [0.0, 0.0, -1.2], 0.3));
        // just outside the box, kept only by the margin
        assert!(!sphere_survives(&planes, [1.5, 0.0, 0.0], 0.4));
        assert!(sphere_survives(&planes, [1.5, 0.0, 0.0], 0.4 + 0.2));
        assert!(!sphere_survives(&planes, [0.0, 3.0, 0.0], 1.0));
    }
}
