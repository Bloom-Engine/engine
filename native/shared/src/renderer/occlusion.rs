//! Hi-Z occlusion culling — coarse max-depth grid with async readback.
//!
//! The engine already builds a linear-depth Hi-Z pyramid for SSAO/SSR,
//! but that chain is min-reduced (nearest depth — what ray marching
//! wants). Occlusion needs the opposite bound: a node is provably hidden
//! only if its nearest point is farther than the FARTHEST depth across
//! its whole screen footprint. So this module adds one small compute
//! reduce: Hi-Z mip 0 → a 64×64 max-depth grid, copied to a mappable
//! buffer and read back asynchronously.
//!
//! The CPU test runs asynchronously against a previous frame's grid. To
//! preserve the culler's "uncertain means visible" contract while the
//! camera moves, object footprints are swept between the captured and
//! current view-projections. Effectively planar detail meshes are never
//! used as occludees because their zero-volume AABBs cannot establish a
//! conservative depth interval against a coplanar surface.
//!
//! `bloom_set_occlusion_culling(0/1)` exposes the kill switch to games;
//! default on.

use super::lazy_pipeline::LazyComputePipeline;
use crate::gpu;
use crate::gpu::util::DeviceExt;

pub(super) const GRID_W: u32 = 64;
pub(super) const GRID_H: u32 = 64;
// 64 texels * 4 bytes = 256 bytes per row — exactly wgpu's
// COPY_BYTES_PER_ROW_ALIGNMENT, so the readback needs no padding.
const ROW_BYTES: u32 = GRID_W * 4;

const REDUCE_SHADER: &str = "
struct Params {
    // xy = source (Hi-Z mip 0) size
    size: vec4<u32>,
};
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 64u || gid.y >= 64u) { return; }
    let grid_size = vec2<u32>(64u, 64u);
    // Partition the source in normalized grid coordinates. A fixed
    // ceil(source / 64) tile leaves unused cells whenever the source size is
    // not divisible by 64, while the CPU maps normalized UV across all 64
    // cells. That producer/consumer mismatch samples unrelated depth rows.
    // Round the end upward so adjacent cells overlap at most one source texel;
    // overlap is conservative for a max-depth reduction.
    let begin = gid.xy * u.size.xy / grid_size;
    let end = ((gid.xy + vec2<u32>(1u)) * u.size.xy + grid_size - vec2<u32>(1u)) / grid_size;
    var m: f32 = 0.0;
    for (var y: u32 = begin.y; y < end.y; y = y + 1u) {
        for (var x: u32 = begin.x; x < end.x; x = x + 1u) {
            m = max(m, textureLoad(src_tex, vec2<i32>(i32(x), i32(y)), 0).r);
        }
    }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(m, 0.0, 0.0, 0.0));
}
";

struct Readback {
    buffer: gpu::Buffer,
    /// capture VP for the data this buffer holds
    vp: [[f32; 4]; 4],
    /// Monotonic submission identity. Async maps may complete out of order.
    capture_id: u64,
    /// copy submitted, map_async issued, result not yet collected
    in_flight: bool,
    map_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

pub struct OcclusionCuller {
    pipeline: LazyComputePipeline,
    layout: gpu::BindGroupLayout,
    uniform: gpu::Buffer,
    grid_tex: gpu::Texture,
    grid_view: gpu::TextureView,
    bg_cache: Option<gpu::BindGroup>,
    readbacks: [Readback; 2],
    parity: usize,
    /// most recent completed grid
    grid: Vec<f32>,
    grid_valid: bool,
    grid_vp: [[f32; 4]; 4],
    grid_capture_id: u64,
    next_capture_id: u64,
    pub enabled: bool,
    /// EN-057 — false when no rasterized scene node exists to consume the
    /// culling verdicts (e.g. a scene whose only nodes are gi_only proxies:
    /// they never draw, so the reduce + readback benefited zero draws every
    /// frame). Set per frame by the engine from the scene graph; defaults to
    /// true so hosts that never call the setter keep today's behaviour.
    has_consumers: bool,
    /// set when record() ran this frame so after_submit() knows to map
    recorded_this_frame: bool,
}

impl OcclusionCuller {
    /// The reduce pipeline, for `Renderer::prewarm_pipelines`.
    pub(crate) fn warm_handle(&self) -> super::lazy_pipeline::WarmHandle {
        self.pipeline.warm_handle()
    }
}

impl OcclusionCuller {
    pub fn new(device: &gpu::Device) -> Self {
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("occlusion_reduce_shader"),
            source: gpu::ShaderSource::Wgsl(REDUCE_SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("occlusion_reduce_layout"),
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
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: gpu::TextureFormat::R32Float,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("occlusion_reduce_pl"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = LazyComputePipeline::new(
            device,
            &gpu::ComputePipelineDescriptor {
                label: Some("occlusion_reduce_pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let uniform = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("occlusion_reduce_uniform"),
            contents: &[0u8; 16],
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        let grid_tex = device.create_texture(&gpu::TextureDescriptor {
            label: Some("occlusion_grid"),
            size: gpu::Extent3d {
                width: GRID_W,
                height: GRID_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::R32Float,
            usage: gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let grid_view = grid_tex.create_view(&gpu::TextureViewDescriptor::default());
        let mk_readback = || Readback {
            buffer: device.create_buffer(&gpu::BufferDescriptor {
                label: Some("occlusion_readback"),
                size: (ROW_BYTES * GRID_H) as u64,
                usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            vp: [[0.0; 4]; 4],
            capture_id: 0,
            in_flight: false,
            map_done: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        Self {
            pipeline,
            layout,
            uniform,
            grid_tex,
            grid_view,
            bg_cache: None,
            readbacks: [mk_readback(), mk_readback()],
            parity: 0,
            grid: vec![0.0; (GRID_W * GRID_H) as usize],
            grid_valid: false,
            grid_vp: [[0.0; 4]; 4],
            grid_capture_id: 0,
            next_capture_id: 1,
            enabled: true,
            has_consumers: true,
            recorded_this_frame: false,
        }
    }

    /// EN-057 — tell the culler whether any rasterized consumer exists this
    /// frame. Going consumer-less also invalidates the grid, so if a
    /// consumer appears later the interim frames read the conservative
    /// "potentially visible" answer (test_aabb on an invalid grid) instead
    /// of a stale capture — the gate cannot cost a wrongly-culled draw by
    /// construction.
    pub fn set_has_consumers(&mut self, has: bool) {
        if !has {
            self.grid_valid = false;
            // Ignore captures submitted before the consumer-less interval if
            // their async maps finish after consumers return.
            self.grid_capture_id = self.next_capture_id.saturating_sub(1);
        }
        self.has_consumers = has;
    }

    /// Enable or disable culling. Re-enabling starts conservatively until a
    /// fresh capture completes instead of consuming a grid from before the
    /// toggle.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.grid_valid = false;
            // A pre-toggle map may still complete later. Mark every capture
            // allocated so far as stale; the next recorded generation is the
            // first one eligible to restore grid_valid.
            self.grid_capture_id = self.next_capture_id.saturating_sub(1);
        }
        self.enabled = enabled;
    }

    /// Drop cached bind group (call when the Hi-Z chain is reallocated,
    /// e.g. on resize / render-scale change).
    pub fn invalidate_bindings(&mut self) {
        self.bg_cache = None;
    }

    /// Collect any finished readback. Call once per frame before culling.
    pub fn poll(&mut self, device: &gpu::Device) {
        use std::sync::atomic::Ordering;
        // Non-blocking pump so map_async callbacks make progress even on
        // frames where nothing else polls the device.
        let _ = device.poll(gpu::PollType::Poll);
        for rb in &mut self.readbacks {
            if rb.in_flight && rb.map_done.load(Ordering::Acquire) {
                if rb.capture_id > self.grid_capture_id {
                    let n = self.grid.len();
                    let view = rb.buffer.slice(..).get_mapped_range();
                    let floats: &[f32] = bytemuck::cast_slice(&view);
                    self.grid.copy_from_slice(&floats[..n]);
                    drop(view);
                    self.grid_vp = rb.vp;
                    self.grid_capture_id = rb.capture_id;
                    self.grid_valid = true;
                }
                rb.buffer.unmap();
                rb.in_flight = false;
                rb.map_done.store(false, Ordering::Release);
            }
        }
    }

    /// Record the reduce + copy for this frame's grid capture.
    /// `src` is Hi-Z mip 0 (linear |view_z|, sky = 10000) of `src_size`.
    pub fn record(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        src: &gpu::TextureView,
        src_size: (u32, u32),
        vp: [[f32; 4]; 4],
    ) {
        self.recorded_this_frame = false;
        if !self.enabled || !self.has_consumers {
            return;
        }
        let rb = &mut self.readbacks[self.parity];
        if rb.in_flight {
            // Previous capture still in flight (GPU more than a frame
            // behind) — skip; the grid just stays one frame staler.
            return;
        }
        let params: [u32; 4] = [src_size.0, src_size.1, 0, 0];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&params));

        if self.bg_cache.is_none() {
            self.bg_cache = Some(device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("occlusion_reduce_bg"),
                layout: &self.layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::TextureView(src),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: gpu::BindingResource::TextureView(&self.grid_view),
                    },
                ],
            }));
        }
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("occlusion_reduce_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, self.bg_cache.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(GRID_W / 8, GRID_H / 8, 1);
        }
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &self.grid_tex,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &rb.buffer,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW_BYTES),
                    rows_per_image: Some(GRID_H),
                },
            },
            gpu::Extent3d {
                width: GRID_W,
                height: GRID_H,
                depth_or_array_layers: 1,
            },
        );
        rb.vp = vp;
        rb.capture_id = self.next_capture_id;
        self.next_capture_id = self.next_capture_id.wrapping_add(1).max(1);
        self.recorded_this_frame = true;
    }

    /// Issue the async map for the capture recorded this frame. Call
    /// after queue.submit() of the encoder passed to record().
    pub fn after_submit(&mut self) {
        if !self.recorded_this_frame {
            return;
        }
        let rb = &mut self.readbacks[self.parity];
        let done = rb.map_done.clone();
        rb.in_flight = true;
        rb.buffer
            .slice(..)
            .map_async(gpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    done.store(true, std::sync::atomic::Ordering::Release);
                }
                // On error the buffer stays flagged in-flight until the next
                // successful cycle on the other parity; culling simply keeps
                // using the older grid.
            });
        self.parity = 1 - self.parity;
        self.recorded_this_frame = false;
    }

    /// Conservative visibility test for a world-space AABB against the
    /// last completed grid. `true` = potentially visible (draw it).
    pub fn test_aabb(&self, wmin: [f32; 3], wmax: [f32; 3], current_vp: &[[f32; 4]; 4]) -> bool {
        if !self.enabled || !self.grid_valid {
            return true;
        }

        // A zero-volume (or numerically near-zero-volume) box cannot prove
        // that its rasterized surface is behind the depth buffer. This is
        // common for decals and ground details: their AABB may round behind
        // the coplanar receiver even though the biased surface is visible.
        // Keep those details visible rather than allowing intermittent holes.
        if (wmax[0] - wmin[0]).abs() <= 1.0e-4
            || (wmax[1] - wmin[1]).abs() <= 1.0e-4
            || (wmax[2] - wmin[2]).abs() <= 1.0e-4
        {
            return true;
        }

        let Some(captured) = project_aabb(&self.grid_vp, wmin, wmax) else {
            return true;
        };
        let Some(current) = project_aabb(current_vp, wmin, wmax) else {
            return true;
        };

        // A footprint outside either view cannot be conservatively classified
        // by the captured depth grid. Current-frame frustum culling handles
        // genuinely offscreen objects.
        if footprint_outside(captured.uv_min, captured.uv_max)
            || footprint_outside(current.uv_min, current.uv_max)
        {
            return true;
        }

        // Query the entire screen-space sweep between the captured and
        // current cameras. Newly revealed objects therefore touch the depth
        // region they moved into instead of being tested only where an old
        // occluder covered them.
        let uv_min = [
            captured.uv_min[0].min(current.uv_min[0]),
            captured.uv_min[1].min(current.uv_min[1]),
        ];
        let uv_max = [
            captured.uv_max[0].max(current.uv_max[0]),
            captured.uv_max[1].max(current.uv_max[1]),
        ];
        let nearest = captured.nearest.min(current.nearest);

        // Expand by one texel for footprint conservatism, clamp to grid.
        let tx0 = ((uv_min[0] * GRID_W as f32) as i32 - 1).clamp(0, GRID_W as i32 - 1) as usize;
        let tx1 = ((uv_max[0] * GRID_W as f32) as i32 + 1).clamp(0, GRID_W as i32 - 1) as usize;
        let ty0 = ((uv_min[1] * GRID_H as f32) as i32 - 1).clamp(0, GRID_H as i32 - 1) as usize;
        let ty1 = ((uv_max[1] * GRID_H as f32) as i32 + 1).clamp(0, GRID_H as i32 - 1) as usize;
        let (mut grid_min, mut grid_max) = self.grid_range(tx0, tx1, ty0, ty1);

        // The sweep above moves the occludee, not the occluders. When the eye
        // itself has moved since the capture, a near occluder slides across
        // the screen by up to t / (d - t) radians (t the eye's move, d the
        // occluder's captured depth); walking past a door leaf 0.3 m away
        // otherwise hides the whole street behind it for a frame. Widen the
        // footprint by that parallax, taken from the nearest captured depth
        // in it, until the nearest depth stops shrinking.
        let t = match (eye_of(&self.grid_vp), eye_of(current_vp)) {
            (Some(a), Some(b)) => {
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
            }
            (None, None) => 0.0,
            _ => return true,
        };
        if t > 1.0e-4 {
            let mut settled = false;
            for _ in 0..4 {
                if t >= 0.5 * grid_min {
                    return true;
                }
                // radians to uv: a generous bound (1 uv per radian is a
                // vertical field of view of about 53 degrees or wider)
                let m = ((t / (grid_min - t)) * PARALLAX_UV_PER_RAD * GRID_W as f32).ceil() as i32;
                if m >= GRID_W as i32 / 2 {
                    return true;
                }
                let x0 = (tx0 as i32 - m).max(0) as usize;
                let x1 = (tx1 as i32 + m).min(GRID_W as i32 - 1) as usize;
                let y0 = (ty0 as i32 - m).max(0) as usize;
                let y1 = (ty1 as i32 + m).min(GRID_H as i32 - 1) as usize;
                let (mn, mx) = self.grid_range(x0, x1, y0, y1);
                grid_max = mx;
                if mn >= grid_min {
                    settled = true;
                    break;
                }
                grid_min = mn;
            }
            if !settled {
                return true;
            }
            // an occluder can also have moved up to t further from the eye
            grid_max += t;
        }

        // Margin: 2% relative + 0.1 absolute absorbs depth linearization,
        // raster/AABB disagreement, and sub-grid camera motion.
        nearest <= grid_max * 1.02 + 0.1
    }

    /// The nearest and farthest captured depths over a grid rectangle.
    fn grid_range(&self, tx0: usize, tx1: usize, ty0: usize, ty1: usize) -> (f32, f32) {
        let mut lo = f32::MAX;
        let mut hi = 0.0f32;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let d = self.grid[ty * GRID_W as usize + tx];
                lo = lo.min(d);
                hi = hi.max(d);
            }
        }
        (lo, hi)
    }
}

/// See `test_aabb`: uv per radian of parallax, a bound for any field of view
/// of about 53 degrees or wider.
const PARALLAX_UV_PER_RAD: f32 = 1.0;

/// The eye of a perspective view-projection (vp[col][row]): the point whose
/// clip x, y and w are all zero. None for an orthographic one (no such point).
fn eye_of(vp: &[[f32; 4]; 4]) -> Option<[f32; 3]> {
    let r = [0usize, 1, 3];
    let a = |i: usize, c: usize| vp[c][r[i]] as f64;
    let b = |i: usize| -(vp[3][r[i]] as f64);
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
        - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    let scale = (0..3)
        .flat_map(|i| (0..3).map(move |c| (i, c)))
        .map(|(i, c)| a(i, c).abs())
        .fold(0.0f64, f64::max);
    if scale == 0.0 || det.abs() <= 1.0e-9 * scale * scale * scale {
        return None;
    }
    let mut e = [0.0f32; 3];
    for k in 0..3 {
        let col = |i: usize, c: usize| if c == k { b(i) } else { a(i, c) };
        let dk = col(0, 0) * (col(1, 1) * col(2, 2) - col(1, 2) * col(2, 1))
            - col(0, 1) * (col(1, 0) * col(2, 2) - col(1, 2) * col(2, 0))
            + col(0, 2) * (col(1, 0) * col(2, 1) - col(1, 1) * col(2, 0));
        e[k] = (dk / det) as f32;
    }
    Some(e)
}

#[derive(Clone, Copy)]
struct ProjectedAabb {
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    nearest: f32,
}

fn project_aabb(vp: &[[f32; 4]; 4], wmin: [f32; 3], wmax: [f32; 3]) -> Option<ProjectedAabb> {
    let mut uv_min = [f32::MAX, f32::MAX];
    let mut uv_max = [f32::MIN, f32::MIN];
    let mut nearest = f32::MAX;
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let x = if ix == 0 { wmin[0] } else { wmax[0] };
                let y = if iy == 0 { wmin[1] } else { wmax[1] };
                let z = if iz == 0 { wmin[2] } else { wmax[2] };
                let cw = vp[0][3] * x + vp[1][3] * y + vp[2][3] * z + vp[3][3];
                if cw <= 0.05 {
                    // A corner at/behind the near plane prevents a finite
                    // conservative footprint.
                    return None;
                }
                let cx = vp[0][0] * x + vp[1][0] * y + vp[2][0] * z + vp[3][0];
                let cy = vp[0][1] * x + vp[1][1] * y + vp[2][1] * z + vp[3][1];
                let u = (cx / cw) * 0.5 + 0.5;
                let v = 1.0 - ((cy / cw) * 0.5 + 0.5);
                uv_min[0] = uv_min[0].min(u);
                uv_min[1] = uv_min[1].min(v);
                uv_max[0] = uv_max[0].max(u);
                uv_max[1] = uv_max[1].max(v);
                nearest = nearest.min(cw);
            }
        }
    }
    Some(ProjectedAabb {
        uv_min,
        uv_max,
        nearest,
    })
}

fn footprint_outside(uv_min: [f32; 2], uv_max: [f32; 2]) -> bool {
    uv_max[0] <= 0.0 || uv_min[0] >= 1.0 || uv_max[1] <= 0.0 || uv_min[1] >= 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn try_device() -> Option<(gpu::Device, gpu::Queue)> {
        crate::test_device::found(
            "occlusion.rs: no device from try_device",
            try_device_or_none(),
        )
    }

    fn try_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..gpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
    }

    /// VP looking down -Z from the origin in the engine's column-major
    /// convention (vp[col][row]): clip.w = -z, x/y pass through.
    fn look_down_neg_z() -> [[f32; 4]; 4] {
        let mut m = [[0.0f32; 4]; 4];
        m[0][0] = 1.0;
        m[1][1] = 1.0;
        m[2][2] = -1.0;
        m[2][3] = -1.0; // w = -z
        m
    }

    #[test]
    fn occluded_and_visible_cases() {
        let Some((device, _queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let mut c = OcclusionCuller::new(&device);
        // Grid: farthest visible surface everywhere is at depth 10.
        c.grid.fill(10.0);
        c.grid_valid = true;
        c.grid_vp = look_down_neg_z();

        // Box fully behind that wall (depth 20..21, small footprint).
        assert!(
            !c.test_aabb([-0.1, -0.1, -21.0], [0.1, 0.1, -20.0], &look_down_neg_z(),),
            "box behind a full-screen depth-10 wall should be culled"
        );
        // Box in front of the wall (depth 5).
        assert!(c.test_aabb([-0.1, -0.1, -5.2], [0.1, 0.1, -5.0], &look_down_neg_z(),));
        // Box straddling the near plane — must play safe.
        assert!(c.test_aabb([-0.1, -0.1, -20.0], [0.1, 0.1, 1.0], &look_down_neg_z(),));
        // Coplanar/planar detail cannot be proven hidden from an AABB depth
        // interval and must remain visible.
        assert!(c.test_aabb([-0.5, 0.0, -21.0], [0.5, 0.0, -20.0], &look_down_neg_z(),));

        // A camera-shifted footprint that reaches a far-depth region is
        // potentially visible even though the captured footprint was hidden.
        let mut shifted = look_down_neg_z();
        shifted[3][0] = 15.0;
        for ty in 0..GRID_H as usize {
            for tx in 54..GRID_W as usize {
                c.grid[ty * GRID_W as usize + tx] = 100.0;
            }
        }
        assert!(c.test_aabb([-0.1, -0.1, -21.0], [0.1, 0.1, -20.0], &shifted,));
        // Without a valid grid, never cull.
        c.grid_valid = false;
        assert!(c.test_aabb([-0.1, -0.1, -21.0], [0.1, 0.1, -20.0], &look_down_neg_z(),));
        // Disabled culler never culls.
        c.grid_valid = true;
        c.set_enabled(false);
        assert!(c.test_aabb([-0.1, -0.1, -21.0], [0.1, 0.1, -20.0], &look_down_neg_z(),));
    }

    /// look_down_neg_z with the eye moved to z = -dz (forward).
    fn moved_forward(dz: f32) -> [[f32; 4]; 4] {
        let mut m = look_down_neg_z();
        m[3][3] = -dz; // w = -(z + dz)
        m
    }

    #[test]
    fn eye_of_finds_the_eye() {
        let e = eye_of(&moved_forward(0.25)).unwrap();
        assert!(
            e[0].abs() < 1e-5 && e[1].abs() < 1e-5 && (e[2] + 0.25).abs() < 1e-5,
            "{e:?}"
        );
        let mut ortho = [[0.0f32; 4]; 4];
        ortho[0][0] = 1.0;
        ortho[1][1] = 1.0;
        ortho[2][2] = -1.0;
        ortho[3][3] = 1.0;
        assert!(eye_of(&ortho).is_none());
    }

    #[test]
    fn eye_moving_past_a_near_occluder_reveals_what_it_hid() {
        let Some((device, _queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let mut c = OcclusionCuller::new(&device);
        c.grid_valid = true;
        c.grid_vp = look_down_neg_z();
        // A door leaf 0.3 m off filling the captured view.
        c.grid.fill(0.3);
        let behind = ([-0.1, -0.1, -21.0], [0.1, 0.1, -20.0]);
        assert!(
            !c.test_aabb(behind.0, behind.1, &look_down_neg_z()),
            "still eye: hidden"
        );
        // The eye has stepped 0.15 m forward, beside or past the leaf: the
        // captured grid can no longer prove the street behind it hidden.
        assert!(c.test_aabb(behind.0, behind.1, &moved_forward(0.15)));

        // A wall 10 m off: a 5 cm step keeps the box behind it culled.
        c.grid.fill(10.0);
        assert!(!c.test_aabb(behind.0, behind.1, &moved_forward(0.05)));
        // A post 0.5 m off against an open sky.
        c.grid.fill(10000.0);
        for ty in 30..=34usize {
            for tx in 30..=34usize {
                c.grid[ty * GRID_W as usize + tx] = 0.5;
            }
        }
        // the post hides a sliver behind it with a still eye ...
        assert!(!c.test_aabb(
            [-0.001, -0.001, -21.0],
            [0.001, 0.001, -20.0],
            &look_down_neg_z()
        ));
        // ... and stops hiding it once the eye moves 0.2 m (40% of its depth)
        assert!(c.test_aabb(
            [-0.001, -0.001, -21.0],
            [0.001, 0.001, -20.0],
            &moved_forward(0.2)
        ));
    }

    #[test]
    fn non_divisible_source_populates_the_full_normalized_grid() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };

        // Neither dimension is divisible by the 64x64 destination grid. The
        // former ceil-tile reducer covered only 44x33 cells for this source,
        // leaving the CPU-visible tail filled with stale/unrelated depth.
        const SRC_W: u32 = 130;
        const SRC_H: u32 = 66;
        const PADDED_ROW_BYTES: u32 = 768;
        let src = device.create_texture(&gpu::TextureDescriptor {
            label: Some("occlusion_non_divisible_source"),
            size: gpu::Extent3d {
                width: SRC_W,
                height: SRC_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::R32Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let padded_row_floats = (PADDED_ROW_BYTES / 4) as usize;
        let mut source = vec![0.0f32; padded_row_floats * SRC_H as usize];
        for y in 0..SRC_H as usize {
            let value = if y == SRC_H as usize - 1 { 77.0 } else { 1.0 };
            source[y * padded_row_floats..y * padded_row_floats + SRC_W as usize].fill(value);
        }
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &src,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&source),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(PADDED_ROW_BYTES),
                rows_per_image: Some(SRC_H),
            },
            gpu::Extent3d {
                width: SRC_W,
                height: SRC_H,
                depth_or_array_layers: 1,
            },
        );

        let mut culler = OcclusionCuller::new(&device);
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("occlusion_non_divisible_encoder"),
        });
        culler.record(
            &device,
            &queue,
            &mut encoder,
            &src.create_view(&gpu::TextureViewDescriptor::default()),
            (SRC_W, SRC_H),
            look_down_neg_z(),
        );
        queue.submit(std::iter::once(encoder.finish()));
        culler.after_submit();
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        culler.poll(&device);

        assert!(culler.grid_valid, "reduced grid did not complete");
        assert_eq!(culler.grid[0], 1.0);
        assert!(
            culler.grid[(GRID_H as usize - 1) * GRID_W as usize..]
                .iter()
                .all(|&depth| depth == 77.0),
            "the final normalized row must cover the source's final depth row"
        );
    }
}
