//! Both texture views stay bound. Copying history lets every pass use the same groups.
use super::lazy_pipeline::LazyComputePipeline;
use crate::gpu;
use crate::renderer::shader_include::ShaderSource;
use crate::renderer::shader_library::library;

pub const MAX_SPLATS_PER_FRAME: usize = 48;
pub const IMPULSE_SIZE: u32 = 256;
pub const IMPULSE_WORLD_HALF_EXTENT: f32 = 64.0;
const DEFAULT_DECAY_SECONDS: f32 = 2.0;
/// Legacy 60 Hz value for callers comparing the two curves.
pub const IMPULSE_DECAY_PER_FRAME: f32 = 0.968;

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
    splats: [SplatData; MAX_SPLATS_PER_FRAME],
}

pub struct ImpulseField {
    pipeline: LazyComputePipeline,
    group: gpu::BindGroup,
    info_buf: gpu::FrameBuffer<InfoUniforms>,
    current: gpu::Texture,
    previous: gpu::Texture,
    pub(super) views: [gpu::TextureView; 2],
    sampler: gpu::Sampler,
    size: u32,
    extent: f32,
    pub(super) follow: bool,
    decay_seconds: f32,
    initialized: bool,
    pub(super) rect: [f32; 4],
    pub(super) prev_rect: [f32; 4],
    last_rect: [f32; 4],
    splats: Vec<SplatData>,
}

impl ImpulseField {
    pub fn new(device: &gpu::Device) -> Self {
        Self::with_size(device, IMPULSE_SIZE, IMPULSE_WORLD_HALF_EXTENT * 2.0)
    }

    fn with_size(device: &gpu::Device, size: u32, extent: f32) -> Self {
        let bg_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("impulse_field_bg_layout"),
            entries: &[
                // 0: src (previous-frame sampled texture)
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 1: dst (write-only storage)
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: gpu::TextureFormat::R32Float,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 2: info UBO (splats + bounds + decay)
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                format: gpu::TextureFormat::R32Float,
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

        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("impulse_field_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let make_bg = |src: &gpu::TextureView, dst: &gpu::TextureView| {
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("impulse_field_bg"),
                layout: &bg_layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(src),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::TextureView(dst),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: info_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let group = make_bg(&prev, &cur);
        let rect = [-extent * 0.5, -extent * 0.5, extent.recip(), extent.recip()];
        Self {
            pipeline,
            group,
            info_buf,
            current,
            previous,
            views: [cur, prev],
            sampler,
            size,
            extent,
            follow: false,
            decay_seconds: DEFAULT_DECAY_SECONDS,
            initialized: false,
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
        let size = self.current.size();
        let previous = self.previous.as_image_copy();
        if self.initialized {
            encoder.copy_texture_to_texture(self.current.as_image_copy(), previous, size);
        } else {
            // Native heaps can contain old pixels on the first frame.
            queue.write_texture(
                previous,
                &vec![0; (self.size * self.size * 4) as usize],
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.size * 4),
                    rows_per_image: Some(self.size),
                },
                size,
            );
            self.initialized = true;
        }
        let n = self.size as f32;
        let mut info = InfoUniforms {
            world_min: [self.rect[0], self.rect[1]],
            world_size: [self.extent; 2],
            decay: 0.02f32.powf(dt.clamp(0.0, 0.25) / self.decay_seconds),
            splat_count: self.splats.len() as u32,
            shift: std::array::from_fn(|i| {
                ((self.rect[i] - self.prev_rect[i]) * n / self.extent)
                    .round()
                    .clamp(-n, n) as i32
            }),
            splats: bytemuck::Zeroable::zeroed(),
        };
        info.splats[..self.splats.len()].copy_from_slice(&self.splats);
        self.info_buf.write(queue, &info);
        self.splats.clear();
        self.last_rect = self.rect;
        self.dispatch(encoder, timestamps);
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
        pass.set_bind_group(0, &self.group, &[]);
        let groups = self.size / 8;
        pass.dispatch_workgroups(groups, groups, 1);
    }

    pub fn front_view(&self) -> &gpu::TextureView {
        &self.views[0]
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
        if size != field.size || extent != field.extent {
            let mut next = ImpulseField::with_size(&self.device, size, extent);
            next.decay_seconds = field.decay_seconds;
            next.splats = std::mem::take(&mut field.splats);
            *field = next;
            self.material_system.set_impulse_views(&self.device, field);
            self.material_per_view_bg_live = false;
            self.planar_probe_view_bgs.fill_with(|| None);
        }
        field.follow = follow;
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

    /// Read back the entire impulse front texture as `IMPULSE_SIZE *
    /// IMPULSE_SIZE` floats. R32Float = 4 B/texel, padded to 256 B per
    /// row by wgpu's copy-to-buffer rules.
    fn read_front_texture(
        device: &gpu::Device,
        queue: &gpu::Queue,
        field: &ImpulseField,
    ) -> Vec<f32> {
        let bpr_unpadded = IMPULSE_SIZE * 4;
        let bpr = (bpr_unpadded + 255) & !255;
        let staging = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("impulse_test_staging"),
            size: (bpr * IMPULSE_SIZE) as u64,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let front_tex = &field.current;
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("impulse_test_readback"),
        });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: front_tex,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(IMPULSE_SIZE),
                },
            },
            gpu::Extent3d {
                width: IMPULSE_SIZE,
                height: IMPULSE_SIZE,
                depth_or_array_layers: 1,
            },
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
        let mut out: Vec<f32> = Vec::with_capacity((IMPULSE_SIZE * IMPULSE_SIZE) as usize);
        for row in 0..IMPULSE_SIZE {
            let row_start = (row * bpr) as usize;
            let row_end = row_start + (bpr_unpadded as usize);
            let slice = &data[row_start..row_end];
            let floats: &[f32] = bytemuck::cast_slice(slice);
            out.extend_from_slice(floats);
        }
        drop(data);
        staging.unmap();
        out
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
        for size in [256, 512] {
            let mut field = ImpulseField::with_size(&device, size, 128.0);
            for (count, copies) in [(0, 1), (MAX_SPLATS_PER_FRAME, 1), (0, 33)] {
                for i in 0..count {
                    field.submit_splat(
                        (i % 8) as f32 * 16.0 - 56.0,
                        (i / 8) as f32 * 20.0 - 50.0,
                        2.0,
                        1.0,
                    );
                }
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
                        "{size}², {count} splats, compute {:.2}, history copy with sync {:.2}",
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
