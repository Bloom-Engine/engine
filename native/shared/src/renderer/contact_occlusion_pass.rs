//! Short-range contact occlusion for sky and ambient light: four short rays a pixel, marched
//! through the scene's depth before the compose, which multiplies the indirect light by the
//! result (`shaders/contact_occlusion.rs`, `shaders/post.rs`).
//!
//! GTAO (`hiz.rs`) is the wide term: its steps are centimetres to decimetres apart and its blur is
//! five half-size texels, so the dark line where a thing touches the ground is lost in it. This is
//! that line, and nothing beyond the reach (15 cm unless set).
//!
//! Off by default, and no quality preset switches it on. Off, no pass is recorded, its targets are
//! 1x1 and the compose does not read them. It has no history of its own: the noise turns with the
//! TAA's frames and TAA, or the platform's upscaler, resolves it.

use super::lazy_pipeline::WarmHandle;
use super::shaders::contact_occlusion::{
    CONTACT_BLUR_SHADER_WGSL, CONTACT_DEBUG_SHADER_WGSL, CONTACT_TRACE_SHADER_WGSL,
};
use super::{LazyComputePipeline, Renderer};
use crate::gpu;

const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;
const DEFAULT_RADIUS: f32 = 0.15;
/// Up to this many render pixels the pass runs at render size, above at half (setting 0).
const FULL_SIZE_PIXELS: u64 = 1_500_000;
/// The noise's turns before it starts again. An endless series drifts: TAA clips the history to the
/// newest frame's range and follows the drift, which flickers almost twice as much.
const TURNS: u32 = 8;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 4],
    proj_row01: [f32; 4],
    proj_z: [f32; 4],
    reach: [f32; 4],
}

struct Pipelines {
    trace: LazyComputePipeline,
    trace_layout: gpu::BindGroupLayout,
    blur: LazyComputePipeline,
    blur_layout: gpu::BindGroupLayout,
    params: gpu::FrameBuffer<Params>,
}

/// The trace's output, and the blurred one the compose reads.
struct Targets {
    textures: [gpu::Texture; 2],
    views: [gpu::TextureView; 2],
}

pub(super) struct ContactOcclusion {
    strength: f32,
    radius: f32,
    downscale: u32,
    /// How much of it also applies where the sun's shadow map says lit.
    pub(super) in_light: f32,
    pipelines: Option<Pipelines>,
    targets: Targets,
    bind_groups: Option<[gpu::BindGroup; 2]>,
    /// The targets hold the frame being drawn.
    ran: bool,
}

/// Render pixels per texel of the pass, along each axis.
fn divisor(setting: u32, width: u32, height: u32) -> u32 {
    match setting {
        0 if u64::from(width) * u64::from(height) <= FULL_SIZE_PIXELS => 1,
        1 => 1,
        _ => 2,
    }
}

/// `value` in its range, or `or` for a NaN.
fn sane(value: f32, low: f32, high: f32, or: f32) -> f32 {
    if value.is_nan() {
        or
    } else {
        value.clamp(low, high)
    }
}

fn layout_entry(binding: u32, ty: gpu::BindingType) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

const UNIFORM: gpu::BindingType = gpu::BindingType::Buffer {
    ty: gpu::BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};
const OUTPUT: gpu::BindingType = gpu::BindingType::StorageTexture {
    access: gpu::StorageTextureAccess::WriteOnly,
    format: FORMAT,
    view_dimension: gpu::TextureViewDimension::D2,
};

fn sampled(sample_type: gpu::TextureSampleType) -> gpu::BindingType {
    gpu::BindingType::Texture {
        sample_type,
        view_dimension: gpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

impl Targets {
    fn new(device: &gpu::Device, (width, height): (u32, u32)) -> Self {
        let textures = ["contact_occlusion_raw", "contact_occlusion"].map(|label| {
            device.create_texture(&gpu::TextureDescriptor {
                label: Some(label),
                size: gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: FORMAT,
                usage: gpu::TextureUsages::STORAGE_BINDING
                    | gpu::TextureUsages::TEXTURE_BINDING
                    | gpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        });
        let views =
            [0, 1].map(|i: usize| textures[i].create_view(&gpu::TextureViewDescriptor::default()));
        Self { textures, views }
    }

    fn size(&self) -> (u32, u32) {
        (self.textures[1].width(), self.textures[1].height())
    }
}

impl Pipelines {
    fn new(device: &gpu::Device) -> Self {
        let make = |label: &str, source: &'static str, entries: &[gpu::BindGroupLayoutEntry]| {
            let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            });
            let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some(label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = LazyComputePipeline::new(
                device,
                &gpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("cs_main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (pipeline, layout)
        };
        let (trace, trace_layout) = make(
            "contact_occlusion_trace",
            CONTACT_TRACE_SHADER_WGSL,
            &[
                layout_entry(0, UNIFORM),
                layout_entry(1, sampled(gpu::TextureSampleType::Depth)),
                layout_entry(2, OUTPUT),
            ],
        );
        let (blur, blur_layout) = make(
            "contact_occlusion_blur",
            CONTACT_BLUR_SHADER_WGSL,
            &[
                layout_entry(
                    0,
                    sampled(gpu::TextureSampleType::Float { filterable: false }),
                ),
                layout_entry(1, OUTPUT),
            ],
        );
        Self {
            trace,
            trace_layout,
            blur,
            blur_layout,
            params: device.create_frame_buffer::<Params>("contact_occlusion_params"),
        }
    }
}

impl ContactOcclusion {
    pub(super) fn new(device: &gpu::Device) -> Self {
        Self {
            strength: 0.0,
            radius: DEFAULT_RADIUS,
            downscale: 0,
            in_light: 0.0,
            pipelines: None,
            targets: Targets::new(device, (1, 1)),
            bind_groups: None,
            ran: false,
        }
    }

    pub(super) fn wanted(&self) -> bool {
        self.strength > 0.0
    }

    /// The exponent the compose applies this frame: 0 when the pass did not run.
    pub(super) fn applied_strength(&self) -> f32 {
        if self.ran {
            self.strength
        } else {
            0.0
        }
    }

    pub(super) fn result(&self) -> &gpu::TextureView {
        &self.targets.views[1]
    }

    /// Once a frame, before its passes: the targets the size this render extent wants, or 1x1
    /// while the effect is off. True when they were made again.
    pub(super) fn ensure_targets(&mut self, device: &gpu::Device, width: u32, height: u32) -> bool {
        self.ran = false;
        let size = if self.wanted() {
            let d = divisor(self.downscale, width, height);
            (width.div_ceil(d).max(1), height.div_ceil(d).max(1))
        } else {
            (1, 1)
        };
        if self.targets.size() == size {
            return false;
        }
        self.targets = Targets::new(device, size);
        self.bind_groups = None;
        true
    }

    /// The depth the trace reads was made again.
    pub(super) fn drop_target_bindings(&mut self) {
        self.bind_groups = None;
    }

    /// Its pipelines, made here the first time the effect is on.
    pub(super) fn warm_handles(&mut self, device: &gpu::Device) -> Vec<WarmHandle> {
        if !self.wanted() {
            return Vec::new();
        }
        let p = self.pipelines.get_or_insert_with(|| Pipelines::new(device));
        vec![p.trace.warm_handle(), p.blur.warm_handle()]
    }
}

impl Renderer {
    /// Short-range contact occlusion of sky and ambient light: the exponent on the near
    /// visibility, 0 to 1. 0 (the default) is off and costs nothing; 0.8 is a good start.
    pub fn set_contact_occlusion(&mut self, strength: f32) {
        self.contact_occlusion.strength = sane(strength, 0.0, 1.0, 0.0);
    }

    /// Its reach in metres, 0.03 to 0.5 (default 0.15).
    pub fn set_contact_occlusion_radius(&mut self, metres: f32) {
        self.contact_occlusion.radius = sane(metres, 0.03, 0.5, DEFAULT_RADIUS);
    }

    /// Its size as a divisor of the render size: 1, 2, or 0 (the default) for 1 up to 1.5 million
    /// render pixels and 2 above.
    pub fn set_contact_occlusion_downscale(&mut self, divisor: u32) {
        self.contact_occlusion.downscale = divisor.min(2);
    }

    /// How much of the ambient occlusion also applies where the sun's shadow map says lit, 0 to 1
    /// (default 0). For weather and hours without a sun, when nearly all light is ambient. Today
    /// this reaches the contact term only, not the wide term (`set_ssao_enabled`).
    pub fn set_ambient_occlusion_in_light(&mut self, share: f32) {
        self.contact_occlusion.in_light = sane(share, 0.0, 1.0, 0.0);
    }

    pub(super) fn record_contact_occlusion(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        let p = self.current_proj_matrix;
        let orthographic = p[3][3] != 0.0;
        self.contact_occlusion.ran = self.contact_occlusion.wanted()
            && !orthographic
            && !self.pt_owns_frame()
            && !self.dbg_skip("contact_occlusion")
            && super::perf_ab::enabled("contact_occlusion");
        if !self.contact_occlusion.ran {
            return;
        }
        let (rw, rh) = self.render_extent();
        // Without TAA nothing averages the frames: the noise stands still. With it, the noise
        // goes round in a circle, so that the average stands still.
        let turn = if self.taa_enabled {
            let frame = (self.taa_frame_index % TURNS) as f32;
            [(frame * 0.618_034).fract(), (frame * 0.754_878).fract()]
        } else {
            [0.0; 2]
        };
        let state = &mut self.contact_occlusion;
        let pipelines = state
            .pipelines
            .get_or_insert_with(|| Pipelines::new(&self.device));
        let (width, height) = state.targets.size();
        pipelines.params.write(
            &self.queue,
            &Params {
                size: [width, height, divisor(state.downscale, rw, rh), 0],
                proj_row01: [p[0][0], p[1][1], p[2][0], p[2][1]],
                proj_z: [p[2][2], p[3][2], turn[0], turn[1]],
                reach: [state.radius, 0.0, 0.0, 0.0],
            },
        );
        let targets = &state.targets;
        let groups = state.bind_groups.get_or_insert_with(|| {
            let view = |binding, view| gpu::BindGroupEntry {
                binding,
                resource: gpu::BindingResource::TextureView(view),
            };
            [
                self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("contact_occlusion_trace"),
                    layout: &pipelines.trace_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: pipelines.params.as_entire_binding(),
                        },
                        view(1, &self.depth_view),
                        view(2, &targets.views[0]),
                    ],
                }),
                self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("contact_occlusion_blur"),
                    layout: &pipelines.blur_layout,
                    entries: &[view(0, &targets.views[0]), view(1, &targets.views[1])],
                }),
            ]
        });
        for (label, pipeline, group) in [
            ("contact_occlusion_trace", &pipelines.trace, &groups[0]),
            ("contact_occlusion_blur", &pipelines.blur, &groups[1]),
        ] {
            let timestamp_writes = profiler.compute_pass_timestamp_writes(label);
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
    }

    /// The near visibility in grey over `output_view`: white where the pass did not run.
    pub(super) fn record_contact_occlusion_debug_view(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        output_view: &gpu::TextureView,
    ) {
        // split screen: this view's rectangle
        let rect = self
            .split
            .active
            .then(|| self.split_view_rect_px(self.split.index));
        let (x, y, w, h) =
            rect.unwrap_or((0, 0, self.surface_config.width, self.surface_config.height));
        let pass = self
            .debug_view
            .contact
            .get_or_insert_with(|| DebugPass::new(&self.device, self.output_format));
        let p = self.current_proj_matrix;
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let params: [[f32; 4]; 2] = [
            [x as f32, y as f32, w as f32, h as f32],
            [
                p[2][2],
                p[3][2],
                flag(pass.srgb),
                flag(self.contact_occlusion.ran),
            ],
        ];
        self.queue
            .write_buffer(&pass.params, 0, bytemuck::bytes_of(&params));
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("contact_occlusion_debug_view"),
            layout: &pass.layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: pass.params.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&self.depth_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(self.contact_occlusion.result()),
                },
            ],
        });
        let mut render = encoder.begin_render(&gpu::RenderTargets {
            label: Some("contact_occlusion_debug_view"),
            color: &[Some(gpu::ColorTarget::new(
                output_view,
                gpu::LoadOp::Load,
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        if rect.is_some() {
            render.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
            render.set_scissor_rect(x, y, w, h);
        }
        render.set_pipeline(&pass.pipeline);
        render.set_bind_group(0, &group, &[]);
        render.draw(0..3, 0..1);
    }
}

pub(super) struct DebugPass {
    pipeline: gpu::RenderPipeline,
    layout: gpu::BindGroupLayout,
    params: gpu::Buffer,
    srgb: bool,
}

impl DebugPass {
    fn new(device: &gpu::Device, format: gpu::TextureFormat) -> Self {
        let label = Some("contact_occlusion_debug_view");
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                UNIFORM,
                sampled(gpu::TextureSampleType::Depth),
                sampled(gpu::TextureSampleType::Float { filterable: false }),
            ]
            .into_iter()
            .zip(0..)
            .map(|(ty, binding)| gpu::BindGroupLayoutEntry {
                visibility: gpu::ShaderStages::FRAGMENT,
                ..layout_entry(binding, ty)
            })
            .collect::<Vec<_>>(),
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label,
            source: gpu::ShaderSource::Wgsl(CONTACT_DEBUG_SHADER_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label,
            layout: Some(&pipeline_layout),
            vertex: gpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(gpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: gpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: gpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            params: device.create_buffer(&gpu::BufferDescriptor {
                label,
                size: 32,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            srgb: matches!(
                format,
                gpu::TextureFormat::Bgra8UnormSrgb | gpu::TextureFormat::Rgba8UnormSrgb
            ),
        }
    }
}

#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
#[path = "contact_occlusion_tests.rs"]
mod contact_occlusion_tests;
