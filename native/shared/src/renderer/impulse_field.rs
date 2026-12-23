//! Both texture views stay bound. Copying history lets every pass use the same groups.
//!
//! Each texel holds four lanes (docs/impulse-field.md): the decaying splat field, the slow
//! trample memory, and the spring's displacement in x and z. The spring's velocity lives in a
//! texture of its own that only the compute pass reads, ping-ponged rather than copied.
use super::lazy_pipeline::LazyComputePipeline;
use crate::gpu;
use crate::renderer::shader_include::ShaderSource;
use crate::renderer::shader_library::library;

pub(crate) use super::impulse_interactors::bend_layout_entries;
pub use super::impulse_interactors::{spring_step, ImpulseBindings, Interactors, MAX_INTERACTORS};
use super::impulse_interactors::{InteractorUniforms, Spring};

pub const MAX_SPLATS_PER_FRAME: usize = 48;
pub const IMPULSE_SIZE: u32 = 256;
pub const IMPULSE_WORLD_HALF_EXTENT: f32 = 64.0;
const DEFAULT_DECAY_SECONDS: f32 = 2.0;
const DEFAULT_MEMORY_SECONDS: f32 = 30.0;
/// Legacy 60 Hz value for callers comparing the two curves.
pub const IMPULSE_DECAY_PER_FRAME: f32 = 0.968;
/// Field and spring velocity texels: four f32 lanes.
const FIELD_FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba32Float;
const TEXEL_BYTES: u32 = 16;
/// Per 8 x 8 texels: bits of the current (xy) and previous (zw) bodies that reach the tile.
pub(super) const TILE_FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba32Uint;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct SplatData {
    pos: [f32; 2], // world xz
    radius: f32,
    strength: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct InfoUniforms {
    world_min: [f32; 2],  // meters
    world_size: [f32; 2], // meters
    decay: f32,
    splat_count: u32,
    shift: [i32; 2],
    /// The spring's step: (x, v) relative to its target times [[x, y], [z, w]].
    spring: [f32; 4],
    /// x: memory decay this frame, y: the frame's seconds (capped), zw: unused.
    memory: [f32; 4],
    splats: [SplatData; MAX_SPLATS_PER_FRAME],
}

/// Whether the field can hold anything but zero (`ImpulseField::advance`). A field that nothing
/// presses stays zero, so a game that never splats or sets an interactor runs no pass for it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Still {
    /// All four textures hold zero, and the tiles say no body: no pass changes them.
    #[default]
    Zero,
    /// Pressed: `quiet` seconds since the last splat or body, `memory` whether a body trampled.
    Moving { quiet: f32, memory: bool },
}

pub struct ImpulseField {
    pipeline: LazyComputePipeline,
    /// By the velocity texture the pass reads: 0 reads `velocity[0]`.
    groups: [gpu::BindGroup; 2],
    parity: usize,
    info_buf: gpu::FrameBuffer<InfoUniforms>,
    current: gpu::Texture,
    previous: gpu::Texture,
    velocity: [gpu::Texture; 2],
    pub(super) bindings: ImpulseBindings,
    sampler: gpu::Sampler,
    size: u32,
    extent: f32,
    pub(super) follow: bool,
    decay_seconds: f32,
    memory_seconds: f32,
    spring: Spring,
    pub(super) interactors: Interactors,
    /// Where the field may still be moving (impulse_activity.rs).
    pub(super) activity: super::impulse_activity::Activity,
    initialized: bool,
    /// What may be left in the textures since they were last all zero: nothing, or the
    /// seconds since anything last pressed the field (`Still`).
    still: Still,
    /// Passes recorded since the field was made.
    pub(super) passes: u64,
    pub(super) rect: [f32; 4],
    pub(super) prev_rect: [f32; 4],
    last_rect: [f32; 4],
    splats: Vec<SplatData>,
}

impl ImpulseField {
    /// GPU bytes of the field's four textures (`BLOOM_MEM_STATS`).
    pub(crate) fn gpu_bytes(&self) -> u64 {
        use crate::app_services::memory_figures::texture_bytes;
        [
            &self.current,
            &self.previous,
            &self.velocity[0],
            &self.velocity[1],
        ]
        .into_iter()
        .map(texture_bytes)
        .sum()
    }

    /// The device class's field: 256 texels over 128 m, 128 on the low class.
    pub fn new(device: &gpu::Device) -> Self {
        let budget = crate::device_class::impulse_budget(crate::device_class::device_class());
        let mut field = Self::with_size(device, budget.texels, IMPULSE_WORLD_HALF_EXTENT * 2.0);
        field.interactors.set_limit(budget.interactors);
        field
    }

    pub(super) fn with_size(device: &gpu::Device, size: u32, extent: f32) -> Self {
        let both = gpu::ShaderStages::COMPUTE;
        let sampled = |binding| gpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: false },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding| gpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: gpu::BindingType::StorageTexture {
                access: gpu::StorageTextureAccess::WriteOnly,
                format: FIELD_FORMAT,
                view_dimension: gpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let uniform = |binding| gpu::BindGroupLayoutEntry {
            binding,
            visibility: both,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bg_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("impulse_field_bg_layout"),
            entries: &[
                // 0: src (previous-frame field), 1: dst (this frame's field)
                sampled(0),
                storage(1),
                // 2: info UBO (splats, bounds, decay, spring)
                uniform(2),
                // 3: the spring's velocity last frame, 4: this frame's
                sampled(3),
                storage(4),
                // 5: the interactors (shared with the materials)
                uniform(5),
                // 6: which bodies reach each 8 x 8 tile (shared with the materials)
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: both,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: TILE_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("impulse_field_pipeline_layout"),
            bind_group_layouts: &[Some(&bg_layout)],
            immediate_size: 0,
        });

        let shader_src = library()
            .fetch("impulse_field.wgsl")
            .expect("impulse_field.wgsl must be present in shader_library")
            .to_string();
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("impulse_field"),
            source: gpu::ShaderSource::Wgsl(shader_src.into()),
        });
        let pipeline = LazyComputePipeline::new(
            device,
            &gpu::ComputePipelineDescriptor {
                label: Some("impulse_field_pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let info_buf = device.create_frame_buffer::<InfoUniforms>("impulse_field_info");
        let interactor_buf = super::impulse_interactors::interactor_buffer(device);

        let make_tex = |label: &str| {
            let tex = device.create_texture(&gpu::TextureDescriptor {
                label: Some(label),
                size: gpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: FIELD_FORMAT,
                usage: gpu::TextureUsages::TEXTURE_BINDING
                    | gpu::TextureUsages::STORAGE_BINDING
                    | gpu::TextureUsages::COPY_SRC
                    | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (current, cur) = make_tex("impulse_current");
        let (previous, prev) = make_tex("impulse_previous");
        let (velocity_a, vel_a) = make_tex("impulse_velocity_a");
        let (velocity_b, vel_b) = make_tex("impulse_velocity_b");
        let tiles = device
            .create_texture(&gpu::TextureDescriptor {
                label: Some("impulse_interactor_tiles"),
                size: gpu::Extent3d {
                    width: size / 8,
                    height: size / 8,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: TILE_FORMAT,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("impulse_field_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let make_bg = |vel_src: &gpu::TextureView, vel_dst: &gpu::TextureView| {
            let texture = |binding, view| gpu::BindGroupEntry {
                binding,
                resource: gpu::BindingResource::TextureView(view),
            };
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("impulse_field_bg"),
                layout: &bg_layout,
                entries: &[
                    texture(0, &prev),
                    texture(1, &cur),
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: info_buf.as_entire_binding(),
                    },
                    texture(3, vel_src),
                    texture(4, vel_dst),
                    gpu::BindGroupEntry {
                        binding: 5,
                        resource: interactor_buf.as_entire_binding(),
                    },
                    texture(6, &tiles),
                ],
            })
        };
        let groups = [make_bg(&vel_a, &vel_b), make_bg(&vel_b, &vel_a)];
        let rect = [-extent * 0.5, -extent * 0.5, extent.recip(), extent.recip()];
        Self {
            pipeline,
            groups,
            parity: 0,
            info_buf,
            current,
            previous,
            velocity: [velocity_a, velocity_b],
            bindings: ImpulseBindings {
                views: [cur, prev],
                interactors: interactor_buf,
                tiles,
            },
            sampler,
            size,
            extent,
            follow: false,
            decay_seconds: DEFAULT_DECAY_SECONDS,
            memory_seconds: DEFAULT_MEMORY_SECONDS,
            spring: Spring::default(),
            interactors: Interactors::default(),
            activity: Default::default(),
            initialized: false,
            still: Still::default(),
            passes: 0,
            rect,
            prev_rect: rect,
            last_rect: rect,
            splats: Vec::with_capacity(MAX_SPLATS_PER_FRAME),
        }
    }

    pub fn submit_splat(&mut self, world_x: f32, world_z: f32, radius: f32, strength: f32) {
        if self.splats.len() >= MAX_SPLATS_PER_FRAME {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                log::warn!(
                    "Impulse field dropped splats beyond {MAX_SPLATS_PER_FRAME} in one frame"
                )
            });
            return;
        }
        self.splats.push(SplatData {
            pos: [world_x, world_z],
            radius,
            strength,
        });
    }

    // A skipped frame must not advance the transform of the last completed texture.
    pub(super) fn prepare(&mut self, eye: [f32; 3]) {
        self.prev_rect = self.last_rect;
        let step = self.extent / self.size as f32;
        for (i, x) in [eye[0], eye[2]].into_iter().enumerate() {
            let center = if self.follow {
                (x / step).round() * step
            } else {
                0.0
            };
            self.rect[i] = center - self.extent * 0.5;
        }
    }

    pub fn update(&mut self, queue: &gpu::Queue, encoder: &mut gpu::CommandEncoder) {
        self.advance(queue, encoder, 1.0 / 60.0, None);
    }

    pub(super) fn advance(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        dt: f32,
        timestamps: Option<gpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.advance_timed(queue, encoder, dt, || timestamps);
    }

    /// As `advance`, asking for the pass's timestamps only when the pass runs. A pair of
    /// timestamps given out and never written is not empty on every backend: Metal's counter
    /// buffers keep what an earlier frame wrote there, and the profiler then reports a pass that
    /// did not run.
    pub(super) fn advance_timed<'t>(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        dt: f32,
        timestamps: impl FnOnce() -> Option<gpu::ComputePassTimestampWrites<'t>>,
    ) {
        let dt = dt.clamp(0.0, 0.25);
        // Nothing presses the field and it holds only zero (or what is left fades below
        // a millionth first, and is then cleared): the pass would write zero again.
        let zero = self.settle(queue, dt);
        if self.initialized && zero {
            self.activity.tick(dt);
            if let Some(uniforms) = self.interactors.frame([self.rect, self.prev_rect]) {
                queue.write_buffer(
                    &self.bindings.interactors,
                    0,
                    bytemuck::bytes_of::<InteractorUniforms>(&uniforms),
                );
            }
            self.last_rect = self.rect;
            return;
        }
        let size = self.current.size();
        let previous = self.previous.as_image_copy();
        if self.initialized {
            encoder.copy_texture_to_texture(self.current.as_image_copy(), previous, size);
        } else {
            // Native heaps can contain old pixels on the first frame. The pass still runs
            // once, so the tiles say no body.
            self.zero(queue);
            self.initialized = true;
        }
        let n = self.size as f32;
        let mut info = InfoUniforms {
            world_min: [self.rect[0], self.rect[1]],
            world_size: [self.extent; 2],
            decay: 0.02f32.powf(dt / self.decay_seconds),
            splat_count: self.splats.len() as u32,
            shift: std::array::from_fn(|i| {
                ((self.rect[i] - self.prev_rect[i]) * n / self.extent)
                    .round()
                    .clamp(-n, n) as i32
            }),
            spring: spring_step(self.spring.hz, self.spring.damping, dt),
            memory: [0.02f32.powf(dt / self.memory_seconds), dt, 0.0, 0.0],
            splats: bytemuck::Zeroable::zeroed(),
        };
        info.splats[..self.splats.len()].copy_from_slice(&self.splats);
        self.info_buf.write(queue, &info);
        // Where bent shadow casters must keep being redrawn (impulse_activity.rs).
        self.activity.tick(dt);
        let settle = super::impulse_activity::settle_seconds(self.spring.hz, self.spring.damping);
        for (min, max, trample) in self.interactors.footprints() {
            let memory = if trample > 0.0 {
                self.memory_seconds
            } else {
                0.0
            };
            self.activity.stamp(min, max, settle.max(memory));
        }
        for splat in &self.splats {
            let r = splat.radius;
            self.activity.stamp(
                [splat.pos[0] - r, splat.pos[1] - r],
                [splat.pos[0] + r, splat.pos[1] + r],
                settle.max(self.decay_seconds),
            );
        }
        if let Some(uniforms) = self.interactors.frame([self.rect, self.prev_rect]) {
            queue.write_buffer(
                &self.bindings.interactors,
                0,
                bytemuck::bytes_of::<InteractorUniforms>(&uniforms),
            );
        }
        self.splats.clear();
        self.last_rect = self.rect;
        self.dispatch(encoder, timestamps());
        self.passes += 1;
        self.parity ^= 1;
    }

    /// Whether this frame can go without the pass: nothing presses the field and it holds
    /// only zero. A field left alone fades to a millionth of what it held within three times
    /// its slowest fade (the splats, the spring's settling, and the trample memory where a body
    /// trampled), and is then cleared to zero once.
    fn settle(&mut self, queue: &gpu::Queue, dt: f32) -> bool {
        let pressed = !self.splats.is_empty() || self.interactors.busy();
        let trampled = self.interactors.trampling();
        self.still = match self.still {
            _ if pressed => Still::Moving {
                quiet: 0.0,
                memory: trampled || matches!(self.still, Still::Moving { memory: true, .. }),
            },
            Still::Zero => Still::Zero,
            Still::Moving { quiet, memory } => {
                let settle =
                    super::impulse_activity::settle_seconds(self.spring.hz, self.spring.damping);
                let mut fade = self.decay_seconds.max(settle);
                if memory {
                    fade = fade.max(self.memory_seconds);
                }
                if quiet + dt >= 3.0 * fade {
                    self.zero(queue);
                    Still::Zero
                } else {
                    Still::Moving {
                        quiet: quiet + dt,
                        memory,
                    }
                }
            }
        };
        self.still == Still::Zero
    }

    /// Every texel of the field, last frame's and the spring's velocity to zero.
    fn zero(&self, queue: &gpu::Queue) {
        let zeros = vec![0; (self.size * self.size * TEXEL_BYTES) as usize];
        for texture in [
            &self.current,
            &self.previous,
            &self.velocity[0],
            &self.velocity[1],
        ] {
            queue.write_texture(
                texture.as_image_copy(),
                &zeros,
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.size * TEXEL_BYTES),
                    rows_per_image: Some(self.size),
                },
                texture.size(),
            );
        }
    }

    fn dispatch(
        &self,
        encoder: &mut gpu::CommandEncoder,
        timestamps: Option<gpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("impulse_field_pass"),
            timestamp_writes: timestamps,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[self.parity], &[]);
        let groups = self.size / 8;
        pass.dispatch_workgroups(groups, groups, 1);
    }

    pub fn front_view(&self) -> &gpu::TextureView {
        &self.bindings.views[0]
    }

    pub fn sampler(&self) -> &gpu::Sampler {
        &self.sampler
    }
}

impl super::Renderer {
    pub fn set_impulse_decay_seconds(&mut self, seconds: f32) -> bool {
        if !seconds.is_finite() || seconds <= 0.0 {
            return false;
        }
        self.impulse_field.decay_seconds = seconds;
        true
    }

    /// Seconds for trampled memory to fade to 2%. 30 by default.
    pub fn set_impulse_memory_seconds(&mut self, seconds: f32) -> bool {
        if !seconds.is_finite() || seconds <= 0.0 {
            return false;
        }
        self.impulse_field.memory_seconds = seconds;
        true
    }

    /// The bush spring: natural frequency in hertz (0.05..20) and damping ratio (0..1).
    pub fn set_impulse_spring(&mut self, hz: f32, damping: f32) -> bool {
        if !(0.05..=20.0).contains(&hz) || !(0.0..=1.0).contains(&damping) {
            return false;
        }
        self.impulse_field.spring = Spring { hz, damping };
        true
    }

    pub fn set_impulse_field(&mut self, extent: f32, texels: f64, follow: bool) -> bool {
        let size = texels as u32;
        if !extent.is_finite()
            || extent <= 0.0
            || !extent.recip().is_finite()
            || size as f64 != texels
            || !size.is_power_of_two()
            || !(128..=1024).contains(&size)
        {
            return false;
        }
        let field = &mut self.impulse_field;
        let rebuilt = size != field.size || extent != field.extent;
        if rebuilt {
            let mut next = ImpulseField::with_size(&self.device, size, extent);
            next.decay_seconds = field.decay_seconds;
            next.memory_seconds = field.memory_seconds;
            next.spring = field.spring;
            next.interactors = std::mem::take(&mut field.interactors);
            next.activity = std::mem::take(&mut field.activity);
            next.interactors.reupload();
            next.splats = std::mem::take(&mut field.splats);
            *field = next;
            self.material_system.set_impulse_views(&self.device, field);
            self.material_per_view_bg_live = false;
            self.planar_probe_view_bgs.fill_with(|| None);
        }
        field.follow = follow;
        if rebuilt {
            // The built-in model material and the sun shadow pass bind the field too.
            if self.lighting_bg_is_procedural {
                self.swap_lighting_bg_to_procedural();
            } else {
                self.swap_lighting_bg_to_panorama();
            }
            self.shadow_map
                .set_impulse(&self.device, &self.impulse_field.bindings);
        }
        true
    }
}

#[cfg(test)]
#[path = "impulse_frame_bench.rs"]
mod frame_bench;

#[cfg(test)]
mod tests {
    use super::*;

    // R32Float storage writes are core. Only the benchmark needs timestamps.
    fn try_create_device() -> Option<(gpu::Device, gpu::Queue)> {
        crate::test_device::found(
            "impulse_field.rs: no device from try_create_device",
            try_create_device_or_none(gpu::Limits::downlevel_defaults()),
        )
    }

    fn try_create_device_or_none(
        required_limits: gpu::Limits,
    ) -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            power_preference: gpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        eprintln!("impulse GPU: {}", adapter.get_info().name);
        let supported = adapter.features();
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("impulse-test-device"),
            required_features: supported & gpu::Features::TIMESTAMP_QUERY,
            required_limits,
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    /// Read back the whole front texture, four lanes a texel.
    fn read_texels(
        device: &gpu::Device,
        queue: &gpu::Queue,
        texture: &gpu::Texture,
    ) -> Vec<[f32; 4]> {
        let size = texture.size().width;
        let bpr_unpadded = size * TEXEL_BYTES;
        let bpr = (bpr_unpadded + 255) & !255;
        let staging = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("impulse_test_staging"),
            size: (bpr * size) as u64,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("impulse_test_readback"),
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            gpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(size),
                },
            },
            texture.size(),
        );
        queue.submit(std::iter::once(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .expect("map_async sender dropped")
            .expect("map failed");
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((size * size) as usize);
        for row in 0..size {
            let row_start = (row * bpr) as usize;
            let row_end = row_start + (bpr_unpadded as usize);
            let texels: &[[f32; 4]] = bytemuck::cast_slice(&data[row_start..row_end]);
            out.extend_from_slice(texels);
        }
        drop(data);
        staging.unmap();
        out
    }

    /// The splat lane of the front texture.
    fn read_front_texture(
        device: &gpu::Device,
        queue: &gpu::Queue,
        field: &ImpulseField,
    ) -> Vec<f32> {
        read_texels(device, queue, &field.current)
            .into_iter()
            .map(|t| t[0])
            .collect()
    }

    /// Convert a world-XZ position into the impulse texel index that
    /// owns it. Mirrors the WGSL `world_min + uv * world_size` math.
    fn world_to_texel(x: f32, z: f32) -> (u32, u32) {
        let w_min = -IMPULSE_WORLD_HALF_EXTENT;
        let w_size = IMPULSE_WORLD_HALF_EXTENT * 2.0;
        let u = ((x - w_min) / w_size).clamp(0.0, 1.0 - 1e-6);
        let v = ((z - w_min) / w_size).clamp(0.0, 1.0 - 1e-6);
        let tx = (u * IMPULSE_SIZE as f32) as u32;
        let ty = (v * IMPULSE_SIZE as f32) as u32;
        (tx, ty)
    }

    /// EN-006 — verifies that submitting a splat + dispatching the
    /// impulse-field compute shader writes a non-zero value at the
    /// expected texel and that the value decays monotonically across
    /// subsequent frames with no new splats.
    /// Skipped on adapters without `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`
    /// (R32Float storage textures).
    #[test]
    fn splat_appears_then_decays_across_frames() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::new(&device);

        // Submit a splat at world origin with a generous radius so it
        // covers a couple of texels (the texture is 0.5 m / texel; a
        // 2 m radius lights up a 4-texel disc).
        field.submit_splat(0.0, 0.0, 2.0, 1.0);

        // Dispatch frame 1.
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("impulse_test_frame_1"),
        });
        field.update(&queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));

        let pixels = read_front_texture(&device, &queue, &field);
        let (tx, ty) = world_to_texel(0.0, 0.0);
        let center_idx = (ty * IMPULSE_SIZE + tx) as usize;
        let center_v1 = pixels[center_idx];
        assert!(
            center_v1 > 0.0,
            "splat should write a positive value at the centre texel ({}, {}); got {}",
            tx,
            ty,
            center_v1,
        );

        // A texel far outside the splat radius (16 m away ≫ 2 m radius)
        // must remain zero — confirms the splat is localised.
        let far_idx = {
            let (fx, fy) = world_to_texel(16.0, 16.0);
            (fy * IMPULSE_SIZE + fx) as usize
        };
        assert_eq!(pixels[far_idx], 0.0, "no splat far from origin");

        // Dispatch a few more frames with no new splats. The value at
        // the centre texel must decay strictly monotonically — the
        // shader multiplies by IMPULSE_DECAY_PER_FRAME (~0.968) every
        // frame.
        let mut prev = center_v1;
        for frame in 2..=4 {
            let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("impulse_test_decay"),
            });
            field.update(&queue, &mut encoder);
            queue.submit(std::iter::once(encoder.finish()));
            let pixels = read_front_texture(&device, &queue, &field);
            let v = pixels[center_idx];
            assert!(
                v < prev,
                "frame {} centre value {} should be < previous {}",
                frame,
                v,
                prev,
            );
            assert!(
                v > 0.0,
                "frame {} centre value should still be positive (decay, not clear)",
                frame
            );
            // Verify the multiplier is roughly the documented decay.
            let ratio = v / prev;
            assert!(
                (ratio - IMPULSE_DECAY_PER_FRAME).abs() < 1e-3,
                "frame {} ratio {} should match documented decay {}",
                frame,
                ratio,
                IMPULSE_DECAY_PER_FRAME,
            );
            prev = v;
        }
    }

    #[test]
    fn decay_is_in_seconds_and_stalls_are_capped() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        for fps in [30, 60, 144] {
            let mut field = ImpulseField::new(&device);
            field.submit_splat(0.25, 0.25, 0.5, 1.0);
            let dt = 1.0 / fps as f32;
            for _ in 0..=2 * fps {
                let mut encoder = device.create_command_encoder(&Default::default());
                field.advance(&queue, &mut encoder, dt, None);
                queue.submit([encoder.finish()]);
            }
            let center = 128 * 256 + 128;
            let value = read_front_texture(&device, &queue, &field)[center];
            let one_frame = 0.02f32.powf(dt / 2.0);
            assert!(
                (0.02 * one_frame..=0.02 / one_frame).contains(&value),
                "{fps} fps: {value}"
            );
            field.decay_seconds = 0.25;
            let mut encoder = device.create_command_encoder(&Default::default());
            field.advance(&queue, &mut encoder, 2.0, None);
            queue.submit([encoder.finish()]);
            let clamped = read_front_texture(&device, &queue, &field)[center];
            assert!((clamped / value - 0.02).abs() < 1e-5);
        }
    }

    #[test]
    #[ignore = "GPU timestamp benchmark"]
    fn impulse_gpu_time() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        if !device.features().contains(gpu::Features::TIMESTAMP_QUERY) {
            eprintln!("skipped: adapter has no GPU timestamps");
            return;
        }
        // Keep the GPU busy and read the timestamps only after the last frame.
        const FRAMES: usize = 65;
        const WARMUP: usize = 8;
        const QUERIES: u32 = 2 * (WARMUP + FRAMES) as u32;
        let queries = device.create_query_set(&gpu::QuerySetDescriptor {
            label: None,
            ty: gpu::QueryType::Timestamp,
            count: QUERIES,
        });
        let bytes = u64::from(QUERIES) * 8;
        let buffer = |usage| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolve = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
        let readback = buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ);
        let median_us = |mut ticks: Vec<u64>| {
            ticks.sort_unstable();
            let median = ticks[FRAMES / 2];
            assert!(median > 0, "missing GPU timestamps");
            median as f64 * queue.get_timestamp_period() as f64 / 1000.0
        };
        eprintln!("GPU medians in µs/frame over {FRAMES} frames");
        for size in [128, 256, 512] {
            let mut field = ImpulseField::with_size(&device, size, 128.0);
            for (count, bodies, copies) in [
                (0, 0, 1),
                (MAX_SPLATS_PER_FRAME, 0, 1),
                (0, MAX_INTERACTORS, 1),
                (MAX_SPLATS_PER_FRAME, MAX_INTERACTORS, 1),
                (0, 0, 33),
            ] {
                for i in 0..count {
                    field.submit_splat(
                        (i % 8) as f32 * 16.0 - 56.0,
                        (i / 8) as f32 * 20.0 - 50.0,
                        2.0,
                        1.0,
                    );
                }
                // Walkers spread over the field, each a person-sized capsule.
                for i in 0..bodies {
                    let (x, z) = ((i % 8) as f32 * 14.0 - 50.0, (i / 8) as f32 * 14.0 - 50.0);
                    assert!(field
                        .interactors
                        .set(i, [x, 0.3, z], [x + 0.2, 1.6, z], 0.4, 0.3));
                }
                assert!(field.interactors.set_count(bodies));
                let mut encoder = device.create_command_encoder(&Default::default());
                // Reuse the same splats and decay for every frame in the batch.
                field.update(&queue, &mut encoder);
                for frame in 0..WARMUP + FRAMES {
                    // The copy has no timestamp slots. Its producer and consumer bracket it.
                    // A longer chain amortizes the cost of switching passes.
                    for i in 0..copies {
                        let (src, dst) = if i % 2 == 0 {
                            (&field.current, &field.previous)
                        } else {
                            (&field.previous, &field.current)
                        };
                        encoder.copy_texture_to_texture(
                            src.as_image_copy(),
                            dst.as_image_copy(),
                            src.size(),
                        );
                    }
                    field.dispatch(
                        &mut encoder,
                        Some(gpu::ComputePassTimestampWrites {
                            query_set: &queries,
                            beginning_of_pass_write_index: Some(2 * frame as u32),
                            end_of_pass_write_index: Some(2 * frame as u32 + 1),
                        }),
                    );
                }
                encoder.resolve_query_set(&queries, 0..QUERIES, &resolve, 0);
                encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, bytes);
                queue.submit([encoder.finish()]);
                let slice = readback.slice(..);
                slice.map_async(gpu::MapMode::Read, |r| r.unwrap());
                let _ = device.poll(gpu::PollType::wait_indefinitely());
                let data = slice.get_mapped_range();
                let ticks: &[u64] = bytemuck::cast_slice(&data);
                let mut compute = Vec::new();
                let mut history = Vec::new();
                for frame in WARMUP..WARMUP + FRAMES {
                    let i = frame * 2;
                    compute.push(ticks[i + 1].saturating_sub(ticks[i]));
                    history.push(ticks[i].saturating_sub(ticks[i - 1]));
                }
                drop(data);
                readback.unmap();
                if copies == 1 {
                    eprintln!(
                        "{size}², {count} splats, {bodies} interactors, compute {:.2}, history copy with sync {:.2}",
                        median_us(compute),
                        median_us(history)
                    );
                } else {
                    eprintln!(
                        "{size}², history copy {:.2} ({copies} chained copies, amortized)",
                        median_us(history) / copies as f64
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "whole-frame GPU timestamp benchmark"]
    fn impulse_grass_frame_gpu_time() {
        let mut limits = gpu::Limits::downlevel_defaults();
        limits.max_bind_groups = 5;
        limits.max_uniform_buffer_binding_size = 64 << 10;
        // A field reader takes up to 19 fragment textures with both optional shadow paths.
        limits.max_sampled_textures_per_shader_stage = 19;
        let Some((device, queue)) = crate::test_device::found(
            "impulse grass benchmark: no device",
            try_create_device_or_none(limits),
        ) else {
            return;
        };
        if !device.features().contains(gpu::Features::TIMESTAMP_QUERY) {
            eprintln!("skipped: adapter has no GPU timestamps");
            return;
        }
        frame_bench::time_grass_frames(&device, &queue);
    }

    /// Run `frames` frames at 60 fps and return the front texel at world (x, z).
    fn run(
        device: &gpu::Device,
        queue: &gpu::Queue,
        field: &mut ImpulseField,
        frames: usize,
        at: (f32, f32),
    ) -> [f32; 4] {
        for _ in 0..frames {
            let mut encoder = device.create_command_encoder(&Default::default());
            field.advance(queue, &mut encoder, 1.0 / 60.0, None);
            queue.submit([encoder.finish()]);
        }
        let (tx, ty) = world_to_texel(at.0, at.1);
        read_texels(device, queue, &field.current)[(ty * IMPULSE_SIZE + tx) as usize]
    }

    // Texel centres sit at a quarter metre past each half metre.
    #[test]
    fn a_body_pushes_the_spring_which_swings_back_once_and_settles() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::with_size(&device, IMPULSE_SIZE, 128.0);
        // A standing body of radius 2 at (0.25, 0.25), trampling nothing.
        assert!(field
            .interactors
            .set(0, [0.25, 0.0, 0.25], [0.25, 1.8, 0.25], 2.0, 0.0));
        assert!(field.interactors.set_count(1));
        // One metre east of its axis the push is (1 - 1/2) eastward.
        let held = run(&device, &queue, &mut field, 240, (1.25, 0.25));
        assert!(
            (held[2] - 0.5).abs() < 1e-3 && held[3].abs() < 1e-4,
            "{held:?}"
        );
        assert_eq!(held[0..2], [0.0, 0.0], "no splat and no trample");
        for outside in [(2.25, 0.25), (0.25, -1.75), (3.0, 3.0)] {
            let t = run(&device, &queue, &mut field, 0, outside);
            assert_eq!(t[2..4], [0.0, 0.0], "outside the radius at {outside:?}");
        }
        let west = run(&device, &queue, &mut field, 0, (-0.75, 0.25));
        assert!(
            (west[2] + 0.5).abs() < 1e-3,
            "pushed west on the west side: {west:?}"
        );

        // The body leaves: the bush swings back past rest once and settles.
        assert!(field.interactors.set_count(0));
        let mut trace = Vec::new();
        for _ in 0..300 {
            trace.push(run(&device, &queue, &mut field, 1, (1.25, 0.25))[2]);
        }
        let low = trace.iter().copied().fold(f32::MAX, f32::min);
        assert!((low / 0.5 + 0.163).abs() < 0.01, "first overshoot {low}");
        let after_low = trace.iter().position(|&x| x == low).unwrap();
        let high = trace[after_low..].iter().copied().fold(f32::MIN, f32::max);
        assert!(high > 0.0 && high < 0.5 * 0.03, "second swing {high}");
        assert!(
            trace[150..].iter().all(|x| x.abs() < 1e-3),
            "settled after 2.5 s"
        );
    }

    #[test]
    fn a_splat_drives_the_spring_smoothly_and_keeps_its_own_lane() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::with_size(&device, IMPULSE_SIZE, 128.0);
        // One footfall at (0.25, 0.25), two metres wide; read one metre east of it.
        field.submit_splat(0.25, 0.25, 2.0, 1.0);
        let first = run(&device, &queue, &mut field, 1, (1.25, 0.25));
        // The splat lane is the splat, as before: (1 - 1/2)^2.
        assert!((first[0] - 0.25).abs() < 1e-6, "{first:?}");
        let mut trace = vec![first[2]];
        for _ in 0..360 {
            trace.push(run(&device, &queue, &mut field, 1, (1.25, 0.25))[2]);
        }
        let peak = trace.iter().copied().fold(f32::MIN, f32::max);
        let step = trace
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max);
        println!(
            "splat spring: peak {peak}, largest step {step}, last {}",
            trace[360]
        );
        // Pushed east (away from the splat), without a jump, and back at rest.
        assert!(peak > 0.05, "the spring moves: {peak}");
        assert!(
            step < 0.25 * peak,
            "smoothly: a step of {step} against a peak of {peak}"
        );
        assert!(trace[360].abs() < 2e-3, "it settles: {}", trace[360]);
        // Nothing moves on the far side of the window.
        let far = run(&device, &queue, &mut field, 0, (20.25, 0.25));
        assert_eq!(far[2..4], [0.0, 0.0]);
    }

    #[test]
    fn a_field_nothing_presses_runs_no_pass_and_one_left_alone_clears_and_stops() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::with_size(&device, IMPULSE_SIZE, 128.0);
        // The first frame clears the textures and writes the tiles; then nothing.
        run(&device, &queue, &mut field, 120, (0.25, 0.25));
        assert_eq!(field.passes, 1);
        // A splat runs the pass until it has faded: three times the slowest of its 2 s
        // fade and the spring's settling, here 6 s.
        field.submit_splat(0.25, 0.25, 2.0, 1.0);
        let pressed = run(&device, &queue, &mut field, 1, (0.25, 0.25));
        assert!(pressed[0] > 0.9, "{pressed:?}");
        let faded = run(&device, &queue, &mut field, 350, (0.25, 0.25));
        assert_eq!(field.passes, 2 + 350, "every frame within 6 s runs");
        assert!(faded[0] > 0.0 && faded[0] < 2e-5, "{faded:?}");
        run(&device, &queue, &mut field, 60, (0.25, 0.25));
        let stopped = field.passes;
        assert!(stopped <= 2 + 360, "then no pass: {stopped}");
        let cleared = run(&device, &queue, &mut field, 60, (0.25, 0.25));
        assert_eq!(field.passes, stopped);
        assert!(
            read_texels(&device, &queue, &field.current)
                .iter()
                .chain(&read_texels(&device, &queue, &field.previous))
                .all(|t| *t == [0.0; 4]),
            "and the field is all zero: {cleared:?}"
        );
        // A body brings it back, and its trample keeps it running past the splats' fade.
        assert!(field
            .interactors
            .set(0, [0.25, 0.0, 0.25], [0.25, 0.1, 0.25], 0.5, 0.5));
        assert!(field.interactors.set_count(1));
        let trodden = run(&device, &queue, &mut field, 30, (0.25, 0.25));
        assert!(trodden[1] > 0.0, "{trodden:?}");
        assert!(field.interactors.set_count(0));
        let passes = field.passes;
        run(&device, &queue, &mut field, 600, (0.25, 0.25));
        assert_eq!(
            field.passes,
            passes + 600,
            "the memory fades over 30 s, not 6"
        );
    }

    #[test]
    fn trampled_memory_decays_over_its_set_time() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::with_size(&device, IMPULSE_SIZE, 128.0);
        field.memory_seconds = 10.0;
        // A foot of radius 0.5 over the texel, trampling 0.5 a second for one second.
        assert!(field
            .interactors
            .set(0, [0.25, 0.1, 0.25], [0.25, 0.1, 0.25], 0.5, 0.5));
        assert!(field.interactors.set_count(1));
        let stood = run(&device, &queue, &mut field, 60, (0.25, 0.25))[1];
        // 0.5 a second times 1 s, less what faded meanwhile (about 18% on average).
        assert!(
            (0.4..0.5).contains(&stood),
            "memory after a second: {stood}"
        );
        assert!(field.interactors.set_count(0));
        let half = run(&device, &queue, &mut field, 300, (0.25, 0.25))[1];
        let gone = run(&device, &queue, &mut field, 300, (0.25, 0.25))[1];
        // 2% after the ten seconds, and the square root of that halfway.
        assert!((gone / stood - 0.02).abs() < 1e-3, "{stood} -> {gone}");
        assert!(
            (half / stood - 0.02f32.sqrt()).abs() < 2e-3,
            "{stood} -> {half}"
        );
        // The splat field and the spring never saw a splat or a push off the axis.
        let t = run(&device, &queue, &mut field, 0, (0.25, 0.25));
        assert_eq!(t[0], 0.0);
        assert!(t[2].abs() < 1e-6 && t[3].abs() < 1e-6, "{t:?}");
    }

    #[test]
    fn impulse_accepts_48_splats_then_drops_overflow() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let mut field = ImpulseField::new(&device);
        for _ in 0..47 {
            field.submit_splat(0.25, 0.25, 1.0, 0.1);
        }
        field.submit_splat(2.25, 0.25, 1.0, 0.5);
        field.submit_splat(4.25, 0.25, 1.0, 1.0);
        let mut encoder = device.create_command_encoder(&Default::default());
        field.update(&queue, &mut encoder);
        queue.submit([encoder.finish()]);
        let pixels = read_front_texture(&device, &queue, &field);
        let center = 128 * 256 + 128;
        assert_eq!(pixels[center], 1.);
        assert_eq!(pixels[center + 4], 0.5);
        assert_eq!(pixels[center + 8], 0.);
        assert!(field.splats.is_empty());
    }
}
