//! The last step at the screen's own size, below an output scale of 1.
//!
//! `output_scale` shrinks every output-sized pass. The swapchain used to shrink with them, so
//! the window system stretched the finished picture, text and all, with its own bilinear filter:
//! on a 4K screen at 0.5 the whole game was a soft 1080p. Here the swapchain keeps the window's
//! size. The frame is drawn into a texture of the scaled size, enlarged with a Catmull-Rom
//! filter, and the 2D overlay is drawn after that, at full size, so text and HUD are sharp.
//!
//! On for a window on Windows and macOS. Phones, TV boxes and the web keep the small swapchain:
//! their compositor scales for free and their pixels are too small to tell. `BLOOM_SCREEN_SCALE=0`
//! gives the old way for a comparison, and a headless renderer only does it when a test asks.

use super::{gpu, Renderer};

const SHADER: &str = "
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vid & 1u) * 4u) - 1.0, f32((vid >> 1u) * 4u) - 1.0, 0.0, 1.0);
}

struct Screen { size: vec4<f32> };
@group(0) @binding(2) var<uniform> screen: Screen;

// Catmull-Rom in five bilinear reads, held between the darkest and the brightest of them so a
// leaf against the sky gets no ring.
@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(picture));
    let inv = 1.0 / size;
    let p = at.xy * screen.size.zw * size;
    let p1 = floor(p - 0.5) + 0.5;
    let f = p - p1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (p1 - 1.0) * inv;
    let t3 = (p1 + 2.0) * inv;
    let t12 = (p1 + w2 / w12) * inv;
    let c = textureSampleLevel(picture, samp, t12, 0.0).rgb;
    let u = textureSampleLevel(picture, samp, vec2<f32>(t12.x, t0.y), 0.0).rgb;
    let l = textureSampleLevel(picture, samp, vec2<f32>(t0.x, t12.y), 0.0).rgb;
    let r = textureSampleLevel(picture, samp, vec2<f32>(t3.x, t12.y), 0.0).rgb;
    let d = textureSampleLevel(picture, samp, vec2<f32>(t12.x, t3.y), 0.0).rgb;
    let wc = w12.x * w12.y;
    let wu = w12.x * w0.y;
    let wl = w0.x * w12.y;
    let wr = w3.x * w12.y;
    let wd = w12.x * w3.y;
    let sum = (c * wc + u * wu + l * wl + r * wr + d * wd) / (wc + wu + wl + wr + wd);
    let low = min(c, min(min(u, d), min(l, r)));
    let high = max(c, max(max(u, d), max(l, r)));
    return vec4<f32>(clamp(sum, low, high), 1.0);
}
";

struct Pass {
    pipeline: gpu::RenderPipeline,
    layout: gpu::BindGroupLayout,
    sampler: gpu::Sampler,
    size: gpu::Buffer,
}

struct Target {
    view: gpu::TextureView,
    size: (u32, u32),
    bind_group: gpu::BindGroup,
}

pub(super) struct ScreenScale {
    /// Whether this renderer keeps the swapchain at the window's size.
    allowed: bool,
    pass: Option<Pass>,
    target: Option<Target>,
    /// This frame's real output, while the picture goes into `target`.
    screen: Option<gpu::TextureView>,
    /// What the swapchain was last configured at.
    configured: (u32, u32),
}

impl ScreenScale {
    pub(super) fn new(windowed: bool, configured: (u32, u32)) -> Self {
        let wanted = cfg!(any(target_os = "windows", target_os = "macos"))
            && std::env::var("BLOOM_SCREEN_SCALE").map_or(true, |v| v.trim() != "0");
        Self {
            allowed: windowed && wanted,
            pass: None,
            target: None,
            screen: None,
            configured,
        }
    }

    /// The picture of this frame is in the texture and still has to go to the screen.
    pub(super) fn pending(&self) -> bool {
        self.screen.is_some()
    }
}

impl Renderer {
    /// Thin outlines keep their temporal history below native scale (off by default). No effect
    /// while the fast resolve runs (`set_taa_fast`, the Mobile temporal upscale).
    pub fn set_taa_outline_history(&mut self, on: bool) {
        self.taa_outline_history = on;
    }

    /// For tests: a headless renderer keeps its small target unless told otherwise.
    #[doc(hidden)]
    pub fn set_screen_scale(&mut self, on: bool) {
        self.screen_scale.allowed = on;
        let (w, h) = self.native_size();
        self.resize(w, h, self.logical_width, self.logical_height);
    }

    fn screen_scale_on(&self) -> bool {
        self.screen_scale.allowed
            && self.native_width > 0
            && self.native_height > 0
            && (self.native_width, self.native_height)
                != (self.surface_config.width, self.surface_config.height)
    }

    /// The size of the texture that is presented, which the 2D overlay is drawn at.
    pub fn screen_size(&self) -> (u32, u32) {
        if self.screen_scale_on() {
            (self.native_width, self.native_height)
        } else {
            (self.surface_config.width, self.surface_config.height)
        }
    }

    /// The size of what the 2D overlay is drawn into: the bound render target, else the screen.
    /// Text is rasterised for it.
    pub(crate) fn overlay_size(&self) -> (u32, u32) {
        if self.rt_color_view.is_some() {
            (self.rt_width, self.rt_height)
        } else {
            self.screen_size()
        }
    }

    /// Whether the swapchain has to be configured again for `screen_size`.
    pub(super) fn screen_size_changed(&self) -> bool {
        self.screen_scale.configured != self.screen_size()
    }

    pub(super) fn note_screen_configured(&mut self) {
        self.screen_scale.configured = self.screen_size();
    }

    /// `surface_config` holds the scaled size, which the pipeline is built on; this is the
    /// swapchain's.
    pub(super) fn swapchain_config(&self) -> gpu::SurfaceConfiguration {
        let (width, height) = self.screen_size();
        let mut config = self.surface_config.clone();
        config.width = width;
        config.height = height;
        config
    }

    /// Where the frame is to be drawn: `screen` itself, or the texture that
    /// `record_screen_scale` enlarges onto it.
    pub(super) fn begin_screen_scale(&mut self, screen: gpu::TextureView) -> gpu::TextureView {
        self.screen_scale.screen = None;
        if !self.screen_scale_on() {
            self.screen_scale.target = None;
            return screen;
        }
        let size = (self.surface_config.width, self.surface_config.height);
        if self.screen_scale.pass.is_none() {
            self.screen_scale.pass = Some(Pass::new(&self.device, self.output_format));
        }
        if self.screen_scale.target.as_ref().map(|t| t.size) != Some(size) {
            let pass = self.screen_scale.pass.as_ref().expect("made above");
            self.screen_scale.target =
                Some(Target::new(&self.device, pass, size, self.output_format));
        }
        self.screen_scale.screen = Some(screen);
        self.screen_scale
            .target
            .as_ref()
            .expect("made above")
            .view
            .clone()
    }

    /// Enlarge the picture onto the screen and draw the 2D overlay over it.
    pub(super) fn record_screen_scale(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        timestamps: Option<gpu::RenderPassTimestampWrites<'_>>,
    ) {
        let Some(screen) = self.screen_scale.screen.take() else {
            return;
        };
        let (Some(pass), Some(target)) = (&self.screen_scale.pass, &self.screen_scale.target)
        else {
            return;
        };
        let (w, h) = (self.native_width as f32, self.native_height as f32);
        self.queue.write_buffer(
            &pass.size,
            0,
            bytemuck::cast_slice(&[w, h, 1.0 / w, 1.0 / h]),
        );
        let mut render = encoder.begin_render(&gpu::RenderTargets {
            label: Some("screen_scale_pass"),
            color: &[Some(gpu::ColorTarget::new(
                &screen,
                gpu::LoadOp::Clear(gpu::Color::BLACK),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps,
        });
        render.set_pipeline(&pass.pipeline);
        render.set_bind_group(0, &target.bind_group, &[]);
        render.draw(0..3, 0..1);
        if !self.vertices_2d.is_empty() {
            self.draw_overlay_2d(&mut render);
        }
    }
}

impl Target {
    fn new(
        device: &gpu::Device,
        pass: &Pass,
        size: (u32, u32),
        format: gpu::TextureFormat,
    ) -> Self {
        let texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("screen_scale_picture"),
            size: gpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("screen_scale"),
            layout: &pass.layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&pass.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: pass.size.as_entire_binding(),
                },
            ],
        });
        Self {
            view,
            size,
            bind_group,
        }
    }
}

impl Pass {
    fn new(device: &gpu::Device, format: gpu::TextureFormat) -> Self {
        let entry = |binding, ty| gpu::BindGroupLayoutEntry {
            binding,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("screen_scale"),
            entries: &[
                entry(
                    0,
                    gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                ),
                entry(
                    2,
                    gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        });
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("screen_scale"),
            source: gpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("screen_scale"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("screen_scale"),
            layout: Some(&pipeline_layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            sampler: device.create_sampler(&gpu::SamplerDescriptor {
                label: Some("screen_scale"),
                mag_filter: gpu::FilterMode::Linear,
                min_filter: gpu::FilterMode::Linear,
                ..Default::default()
            }),
            size: device.create_buffer(&gpu::BufferDescriptor {
                label: Some("screen_scale"),
                size: 16,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
}
