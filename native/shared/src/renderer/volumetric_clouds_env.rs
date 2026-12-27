//! The volumetric clouds in the environment: what reflections, probes, the sky's light (IBL) and
//! SSR's misses read (#826).
//!
//! The procedural sky's environment is an equirect (256 x 128, with GGX mips and a diffuse map)
//! baked from the sky-view table when the sun moves. It drew no clouds: a lake, a wet street or a
//! window reflected a clear sky under a clouded one. With this on, the clouds are marched over the
//! directions of a 64 x 32 equirect from the camera, with a quarter of the screen's long steps and
//! short ones twice as long, once every
//! 16 frames at high quality and 32 at low; half a sweep later they are laid over the sky in its top
//! mip (bilinear, 256 x 128) and the mips and the diffuse map are made again, with a quarter of
//! their usual samples. A texel takes half of its last sweep's value, so the march's offset does
//! not show as noise in a mirror.
//!
//! All of it in one dispatch, not a band of rows a frame: the time a dispatch takes is the
//! longest ray's (a ray toward the horizon through the clouds' soft fringes): at 128 x 64 with
//! half the screen's steps, 1.2 ms for a sixteenth of the rows and 4 to 5 for all of them.
//!
//! The clouds' own ambient keeps reading the clear sky's light (`clear_diffuse`, made when the sun
//! re-bakes the sky): read from a clouded environment, a cloud would light itself.
//!
//! Cross-fade (`set_env_cloud_blend`, off by default): without it each sweep replaces the
//! environment at once, and a mirror (calm water at grazing angles) shows the reflected clouds
//! jump every sweep. With it, two more copies of the environment (all its mips and the diffuse
//! map) are kept: `prev`, what was shown just before the sweep's bake, and `next`, the bake. Every
//! frame one small pass per mip writes mix(prev, next, t) into the environment the scene reads,
//! t going from 0 to 1 over one sweep's frames, so the clouds glide from one sweep to the next.
//! The GGX prefilter and the diffuse convolution are linear in the top mip, so blending their
//! outputs is blending their input. A texel also keeps more of its last sweep (3/4, not 1/2).
//! A bake for the sun (not the clouds') ends a running fade at the bake's clouds, and the first
//! sweep after a camera cut is laid at once: the old place's clouds do not fade into the new one's.
//!
//! Only the procedural sky: a loaded panorama has whatever clouds it was taken with. Off on the
//! low device class (`docs/quality-presets.md`); `set_volumetric_cloud_reflections` decides, and
//! pins it.

use super::super::lazy_pipeline::{LazyComputePipeline, LazyRenderPipeline};
use super::super::Renderer;
use super::{source, Quality, COLOR_FORMAT, MARCH_WGSL};
use crate::gpu;

/// Share of the last sweep's value a texel keeps.
const HISTORY_WEIGHT: f32 = 0.5;
/// The same with the cross-fade on: the fade hides the lag, so more of the march's noise is
/// averaged away.
const BLEND_HISTORY_WEIGHT: f32 = 0.75;

const ENV_WGSL: &str = "
@group(1) @binding(0) var env_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var env_prev: texture_2d<f32>;
// x: first row (0), y: sweep, z: history weight
@group(1) @binding(2) var<uniform> band: vec4<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_env(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(env_out);
    let px = vec2<u32>(gid.x, gid.y + u32(band.x));
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    // The equirect's direction (as the prefilter's uv_to_dir): u = phi / 2 pi, v = theta / pi
    // from the zenith.
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(size);
    let phi = uv.x * 6.2831853;
    let theta = uv.y * 3.14159265;
    let dir = vec3<f32>(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
    let jitter = fract(ign(vec2<f32>(px)) + band.y * 0.61803399);
    var value = march_ray(p.inv_view[3].xyz, dir, 1.0e9, jitter, p.tier.y * 0.25, 2.0).value;
    if (band.z > 0.0) {
        value = mix(value, textureLoad(env_prev, vec2<i32>(px), 0), band.z);
    }
    textureStore(env_out, vec2<i32>(px), value);
}
";

/// Lays a finished sweep over the sky in the equirect's top mip: colour = in-scatter / the
/// environment's intensity (the scene scales what it reads from the environment by it) + colour *
/// transmittance.
const COMPOSITE_WGSL: &str = "
@group(0) @binding(0) var clouds: texture_2d<f32>;
// x: 1 / the environment's intensity; zw: the target's size
@group(0) @binding(1) var<uniform> k: vec4<f32>;
@group(0) @binding(2) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(clouds, samp, frag.xy / k.zw, 0.0);
    return vec4<f32>(c.rgb * k.x, c.a);
}
";

/// The share of the new bake on step `step` (1 is the first) of a fade of `frames` steps.
fn fade_share(step: u32, frames: u32) -> f32 {
    (step as f32 / frames.max(1) as f32).min(1.0)
}

/// mix(prev, next, t) of one mip level (or of the diffuse map) into the environment.
const BLEND_WGSL: &str = "
@group(0) @binding(0) var prev_env: texture_2d<f32>;
@group(0) @binding(1) var next_env: texture_2d<f32>;
// x: t, the share of the next bake
@group(0) @binding(2) var<uniform> k: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(frag.xy);
    return mix(textureLoad(prev_env, px, 0), textureLoad(next_env, px, 0), k.x);
}
";

/// The cross-fade's copies of the environment and the pass that mixes them (made on the first
/// sweep with the fade on, dropped when it is turned off).
struct BlendGpu {
    pipeline: LazyRenderPipeline,
    t: gpu::Buffer,
    /// [prev, next]: the equirect (all mips) and the diffuse map.
    equirect: [gpu::Texture; 2],
    diffuse: [gpu::Texture; 2],
    /// One per equirect mip, then the diffuse map: the mix's bind group and its target (a view
    /// of the environment the scene reads).
    levels: Vec<(gpu::BindGroup, gpu::TextureView)>,
    /// The environment's size it was made for.
    size: (u32, u32, u32),
}

const PREV: usize = 0;
const NEXT: usize = 1;

struct EnvGpu {
    march: LazyComputePipeline,
    composite: LazyRenderPipeline,
    /// Around the sweeps' targets, ping-pong: sweep i writes target i % 2 and reads the other.
    march_bgs: [gpu::BindGroup; 2],
    composite_bgs: [gpu::BindGroup; 2],
    band: gpu::Buffer,
    composite_k: gpu::Buffer,
    /// The clear sky's diffuse light, for the clouds' own ambient.
    clear_diffuse: gpu::TextureView,
    size: (u32, u32),
}

/// The clouds in the environment: the game's switch and the sweep's progress.
pub(in crate::renderer) struct EnvClouds {
    /// The game's or the device class's choice (`set_volumetric_cloud_reflections`).
    pub(in crate::renderer) enabled: bool,
    gpu: Option<EnvGpu>,
    /// Frames left before the next sweep.
    row: u32,
    sweep: u32,
    /// A sweep finished last frame: lay it over the sky before the next band.
    finished: Option<usize>,
    /// The target last laid over the sky.
    laid: Option<usize>,
    history_valid: bool,
    /// The environment holds clouds now.
    composited: bool,
    /// The bake running is the clouds' own (not the sun's: the clear sky's light stands).
    refreshing: bool,
    clear_ok: bool,
    /// The cross-fade between bakes (`set_env_cloud_blend`); off by default.
    blend: bool,
    blend_gpu: Option<BlendGpu>,
    /// The running fade: the steps of it already shown and its length, in frames.
    fade: Option<(u32, u32)>,
    /// The sweep in the making started without a history (a camera cut, the first one): it is laid
    /// at once, not faded to.
    fresh: bool,
}

impl EnvClouds {
    pub(in crate::renderer) fn new() -> Self {
        Self {
            enabled: true,
            gpu: None,
            row: 0,
            sweep: 0,
            finished: None,
            laid: None,
            history_valid: false,
            composited: false,
            refreshing: false,
            clear_ok: false,
            blend: false,
            blend_gpu: None,
            fade: None,
            fresh: false,
        }
    }

    pub(in crate::renderer) fn invalidate_history(&mut self) {
        self.history_valid = false;
    }
}

/// Frames from one sweep to the next at each quality.
pub(super) fn sweep_frames(quality: Quality) -> u32 {
    match quality {
        Quality::High => 16,
        Quality::Low => 32,
    }
}

impl BlendGpu {
    fn new(r: &Renderer) -> Self {
        let device = &r.device;
        let live = &r.procedural_sky_equirect_texture;
        let live_diffuse = &r.procedural_env_diffuse_texture;
        let size = (live.width(), live.height(), live.mip_level_count());
        let make = |label: &str, w: u32, h: u32, mips: u32| {
            device.create_texture(&gpu::TextureDescriptor {
                label: Some(label),
                size: gpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba16Float,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let equirect = [
            make("env_blend_prev", size.0, size.1, size.2),
            make("env_blend_next", size.0, size.1, size.2),
        ];
        let diffuse = [
            make(
                "env_blend_prev_diffuse",
                live_diffuse.width(),
                live_diffuse.height(),
                1,
            ),
            make(
                "env_blend_next_diffuse",
                live_diffuse.width(),
                live_diffuse.height(),
                1,
            ),
        ];
        let t = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("env_blend_t"),
            size: 16,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fragment = gpu::ShaderStages::FRAGMENT;
        let tex_entry = |binding: u32| gpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("env_blend_layout"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("env_blend_shader"),
            source: gpu::ShaderSource::Wgsl(BLEND_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("env_blend_pl"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = LazyRenderPipeline::new(
            device,
            &gpu::RenderPipelineDescriptor {
                label: Some("env_blend_pipeline"),
                layout: Some(&pl),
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
                        format: gpu::TextureFormat::Rgba16Float,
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
            },
        );
        let level_view = |tex: &gpu::Texture, level: u32| {
            tex.create_view(&gpu::TextureViewDescriptor {
                label: Some("env_blend_level"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let bind = |prev: &gpu::TextureView, next: &gpu::TextureView| {
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("env_blend_bg"),
                layout: &layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(prev),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::TextureView(next),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: t.as_entire_binding(),
                    },
                ],
            })
        };
        let mut levels = Vec::with_capacity(size.2 as usize + 1);
        for level in 0..size.2 {
            let bg = bind(
                &level_view(&equirect[PREV], level),
                &level_view(&equirect[NEXT], level),
            );
            levels.push((bg, level_view(live, level)));
        }
        let bg = bind(
            &level_view(&diffuse[PREV], 0),
            &level_view(&diffuse[NEXT], 0),
        );
        levels.push((bg, r.procedural_env_diffuse_view.clone()));
        Self {
            pipeline,
            t,
            equirect,
            diffuse,
            levels,
            size,
        }
    }

    /// Copies the environment the scene reads (all its mips and the diffuse map) into `prev` or
    /// `next`.
    fn copy_from_live(&self, r: &Renderer, encoder: &mut gpu::CommandEncoder, slot: usize) {
        let pairs = [
            (&r.procedural_sky_equirect_texture, &self.equirect[slot]),
            (&r.procedural_env_diffuse_texture, &self.diffuse[slot]),
        ];
        for (src, dst) in pairs {
            for level in 0..dst.mip_level_count() {
                encoder.copy_texture_to_texture(
                    gpu::TexelCopyTextureInfo {
                        texture: src,
                        mip_level: level,
                        origin: gpu::Origin3d::ZERO,
                        aspect: gpu::TextureAspect::All,
                    },
                    gpu::TexelCopyTextureInfo {
                        texture: dst,
                        mip_level: level,
                        origin: gpu::Origin3d::ZERO,
                        aspect: gpu::TextureAspect::All,
                    },
                    gpu::Extent3d {
                        width: (dst.width() >> level).max(1),
                        height: (dst.height() >> level).max(1),
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }
}

impl EnvGpu {
    fn new(r: &Renderer, march_layout: &gpu::BindGroupLayout) -> Self {
        let device = &r.device;
        // a quarter of the environment's top mip each way: it is laid over it bilinearly
        let size = (
            (r.procedural_sky_equirect_texture.width() / 4).max(1),
            (r.procedural_sky_equirect_texture.height() / 4).max(1),
        );
        let make = |label: &str, w: u32, h: u32, usage: gpu::TextureUsages| {
            device
                .create_texture(&gpu::TextureDescriptor {
                    label: Some(label),
                    size: gpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: COLOR_FORMAT,
                    usage,
                    view_formats: &[],
                })
                .create_view(&gpu::TextureViewDescriptor::default())
        };
        let storage = gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::TEXTURE_BINDING;
        let tex = [
            make("vclouds_env_0", size.0, size.1, storage),
            make("vclouds_env_1", size.0, size.1, storage),
        ];
        let clear_diffuse = make(
            "vclouds_env_clear_diffuse",
            r.procedural_env_diffuse_texture.width(),
            r.procedural_env_diffuse_texture.height(),
            gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
        );
        let uniform = |label: &str| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let band = uniform("vclouds_env_band");
        let composite_k = uniform("vclouds_env_k");
        let float = gpu::TextureSampleType::Float { filterable: true };
        let tex_entry = |binding: u32, stages: gpu::ShaderStages| gpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
            ty: gpu::BindingType::Texture {
                sample_type: float,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let uniform_entry = |binding: u32, stages: gpu::ShaderStages| gpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let compute = gpu::ShaderStages::COMPUTE;
        let env_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("vclouds_env_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: compute,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: COLOR_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                tex_entry(1, compute),
                uniform_entry(2, compute),
            ],
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("vclouds_env_shader"),
            source: gpu::ShaderSource::Wgsl(source(&format!("{MARCH_WGSL}{ENV_WGSL}")).into()),
        });
        let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("vclouds_env_pl"),
            bind_group_layouts: &[Some(march_layout), Some(&env_layout)],
            ..Default::default()
        });
        let march = LazyComputePipeline::new(
            device,
            &gpu::ComputePipelineDescriptor {
                label: Some("vclouds_env_pipeline"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_env"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let march_bgs = [0usize, 1].map(|write| {
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("vclouds_env_bg"),
                layout: &env_layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(&tex[write]),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::TextureView(&tex[1 - write]),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: band.as_entire_binding(),
                    },
                ],
            })
        });

        let fragment = gpu::ShaderStages::FRAGMENT;
        // (the equirect wraps across its seam, as the scene samples it)
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("vclouds_env_sampler"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let composite_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("vclouds_env_composite_layout"),
            entries: &[
                tex_entry(0, fragment),
                uniform_entry(1, fragment),
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let composite_module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("vclouds_env_composite_shader"),
            source: gpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let composite_pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("vclouds_env_composite_pl"),
            bind_group_layouts: &[Some(&composite_layout)],
            ..Default::default()
        });
        let composite = LazyRenderPipeline::new(
            device,
            &gpu::RenderPipelineDescriptor {
                label: Some("vclouds_env_composite_pipeline"),
                layout: Some(&composite_pl),
                vertex: gpu::VertexState {
                    module: &composite_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &composite_module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: gpu::TextureFormat::Rgba16Float,
                        // sky * transmittance + in-scatter; the sky's alpha kept
                        blend: Some(gpu::BlendState {
                            color: gpu::BlendComponent {
                                src_factor: gpu::BlendFactor::One,
                                dst_factor: gpu::BlendFactor::SrcAlpha,
                                operation: gpu::BlendOperation::Add,
                            },
                            alpha: gpu::BlendComponent {
                                src_factor: gpu::BlendFactor::Zero,
                                dst_factor: gpu::BlendFactor::One,
                                operation: gpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: gpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let composite_bgs = [0usize, 1].map(|read| {
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("vclouds_env_composite_bg"),
                layout: &composite_layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(&tex[read]),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: composite_k.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: gpu::BindingResource::Sampler(&sampler),
                    },
                ],
            })
        });
        Self {
            march,
            composite,
            march_bgs,
            composite_bgs,
            band,
            composite_k,
            clear_diffuse,
            size,
        }
    }
}

impl Renderer {
    /// Whether the volumetric clouds are drawn into the environment (reflections, probes, the
    /// sky's light, SSR's misses). On by default where the clouds are on, the procedural sky
    /// draws, and the device is not of the low class; this sets it and pins it.
    pub fn set_volumetric_cloud_reflections(&mut self, on: bool) {
        self.volumetric_clouds.env.enabled = on;
    }

    /// Cross-fade the environment from one clouds' sweep to the next over the sweep's frames (16,
    /// 32 at low quality), instead of replacing it at once: the reflected clouds glide, not jump.
    /// Off by default. Two more copies of the environment (0.8 MB) are made on the first sweep with
    /// it on and freed when it is turned off, which also ends a running fade at its last sweep.
    pub fn set_env_cloud_blend(&mut self, on: bool) {
        if self.volumetric_clouds.env.blend == on {
            return;
        }
        if let Some((_, frames)) = self.volumetric_clouds.env.fade {
            // (only while it was on) the last step: the environment is the bake
            self.volumetric_clouds.env.fade = Some((frames.saturating_sub(1), frames));
            self.step_env_blend();
        }
        let env = &mut self.volumetric_clouds.env;
        env.blend = on;
        env.fade = None;
        if !on {
            env.blend_gpu = None;
        }
    }

    /// The share of its usual samples the environment's bake takes: a quarter when it is the
    /// clouds' own, once a sweep (the full bake took 6 ms of wall time here, a hitch each sweep).
    pub(in crate::renderer) fn env_bake_samples(&self) -> f32 {
        if self.volumetric_clouds.env.refreshing {
            0.25
        } else {
            1.0
        }
    }

    /// Whether the environment should hold the clouds.
    fn env_clouds_wanted(&self) -> bool {
        self.volumetric_clouds.replaces_deck()
            && self.volumetric_clouds.env.enabled
            && self.procedural_sky_enabled
            && self.lighting_bg_is_procedural
    }

    /// The sky's diffuse light the clouds' march reads: the clear sky's while the environment
    /// holds clouds.
    pub(super) fn cloud_sky_light_view(&self) -> Option<gpu::TextureView> {
        let env = &self.volumetric_clouds.env;
        (env.clear_ok && self.env_clouds_wanted())
            .then(|| env.gpu.as_ref().map(|g| g.clear_diffuse.clone()))
            .flatten()
    }

    /// Called every frame before the clouds are marched: a finished sweep is laid over the sky
    /// (the environment re-baked), or the clouds are taken out of it once no longer wanted.
    pub(super) fn refresh_env_clouds(&mut self) {
        let wanted = self.env_clouds_wanted();
        let env = &mut self.volumetric_clouds.env;
        if !wanted {
            env.fade = None;
            env.finished = None;
            env.laid = None;
            env.row = 0;
            env.history_valid = false;
            env.clear_ok = false;
            if env.composited && self.procedural_sky_enabled {
                env.composited = false;
                self.bake_procedural_ibl();
            }
            return;
        }
        // Laid over the sky half a sweep after it was marched: the march and the bake, each a
        // millisecond or so, fall on different frames.
        let half = sweep_frames(self.volumetric_clouds.settings.quality) / 2;
        let env = &mut self.volumetric_clouds.env;
        if env.row <= half {
            if let Some(done) = env.finished.take() {
                self.lay_env_clouds(done);
            }
        }
        self.step_env_blend();
    }

    /// Bakes the environment with the finished sweep `done` over the sky, or, with the cross-fade
    /// on, starts the fade to that.
    fn lay_env_clouds(&mut self, done: usize) {
        let fade = !self.volumetric_clouds.env.fresh && self.env_blend_ready();
        if fade {
            // What is shown now is where the fade starts.
            self.keep_env_for_blend(PREV);
        }
        let env = &mut self.volumetric_clouds.env;
        env.laid = Some(done);
        env.refreshing = true;
        self.bake_procedural_ibl();
        let env = &mut self.volumetric_clouds.env;
        env.refreshing = false;
        env.composited = true;
        // (a fade still running would mix the sweeps before this one)
        env.fade = None;
        if fade {
            self.keep_env_for_blend(NEXT);
            let frames = sweep_frames(self.volumetric_clouds.settings.quality);
            self.volumetric_clouds.env.fade = Some((0, frames));
        }
    }

    /// Copies the environment as it is now into the fade's `slot`.
    fn keep_env_for_blend(&self, slot: usize) {
        if let Some(b) = self.volumetric_clouds.env.blend_gpu.as_ref() {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            b.copy_from_live(self, &mut encoder, slot);
            self.queue.submit(std::iter::once(encoder.finish()));
        }
    }

    /// With the cross-fade on, its copies made (once; again if the environment's size changed).
    fn env_blend_ready(&mut self) -> bool {
        if !self.volumetric_clouds.env.blend {
            return false;
        }
        let size = (
            self.procedural_sky_equirect_texture.width(),
            self.procedural_sky_equirect_texture.height(),
            self.procedural_sky_equirect_texture.mip_level_count(),
        );
        if self
            .volumetric_clouds
            .env
            .blend_gpu
            .as_ref()
            .map(|b| b.size)
            != Some(size)
        {
            let made = BlendGpu::new(self);
            self.volumetric_clouds.env.blend_gpu = Some(made);
        }
        true
    }

    /// One frame of the running fade: mix(prev, next, t) into every mip of the environment and
    /// its diffuse map, t going from 0 to 1 over the fade's frames. It ends once t is 1: the
    /// environment is then the bake.
    fn step_env_blend(&mut self) {
        let env = &mut self.volumetric_clouds.env;
        let Some((shown, frames)) = env.fade.take() else {
            return;
        };
        let Some(b) = env.blend_gpu.as_ref() else {
            return;
        };
        let step = shown + 1;
        if step < frames {
            env.fade = Some((step, frames));
        }
        let t = fade_share(step, frames);
        self.queue
            .write_buffer(&b.t, 0, bytemuck::cast_slice(&[t, 0.0f32, 0.0, 0.0]));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (bg, target) in &b.levels {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("env_blend"),
                color: &[Some(gpu::ColorTarget::new(
                    target,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&b.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Called by the environment's bake (`bake_procedural_ibl`) once the clear sky is in its top
    /// mip: the clear sky's diffuse light is kept for the clouds' march when the bake is the
    /// sun's, and the last finished sweep is laid over the sky.
    pub(in crate::renderer) fn composite_env_clouds(&mut self, encoder: &mut gpu::CommandEncoder) {
        if !self.volumetric_clouds.env.refreshing {
            // A bake for the sun (or the clear sky): the fade's copies hold the old sky; the
            // environment is this bake now, and the next sweep fades on from it.
            self.volumetric_clouds.env.fade = None;
        }
        if !self.env_clouds_wanted() {
            return;
        }
        let env = &mut self.volumetric_clouds.env;
        let Some(g) = env.gpu.as_ref() else {
            return;
        };
        if !env.refreshing || !env.clear_ok {
            // The diffuse pass reads the top mip only. Its uniforms are written here and the pass
            // submitted with them, before the bake writes its mips' own.
            let (w, h) = (
                self.procedural_env_diffuse_texture.width() as f32,
                self.procedural_env_diffuse_texture.height() as f32,
            );
            self.queue.write_buffer(
                &self.prefilter_uniform_buffer,
                0,
                bytemuck::cast_slice(&[1.0f32, 1024.0, w, h]),
            );
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("vclouds_env_clear_diffuse"),
                color: &[Some(gpu::ColorTarget::new(
                    &g.clear_diffuse,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.prefilter_diffuse_pipeline);
            pass.set_bind_group(0, &self.procedural_prefilter_bind_group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            let done = std::mem::replace(
                encoder,
                self.device.create_command_encoder(&Default::default()),
            );
            self.queue.submit(std::iter::once(done.finish()));
            env.clear_ok = true;
        }
        let Some(read) = env.laid else {
            return;
        };
        let intensity = self.lighting_uniforms.camera_pos[3];
        let k = if intensity > 1e-4 {
            1.0 / intensity
        } else {
            0.0
        };
        let (w, h) = (
            self.procedural_sky_equirect_texture.width() as f32,
            self.procedural_sky_equirect_texture.height() as f32,
        );
        self.queue
            .write_buffer(&g.composite_k, 0, bytemuck::cast_slice(&[k, 0.0, w, h]));
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("vclouds_env_composite"),
            color: &[Some(gpu::ColorTarget::new(
                &self.procedural_sky_equirect_mip0_view,
                gpu::LoadOp::Load,
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&g.composite);
        pass.set_bind_group(0, &g.composite_bgs[read], &[]);
        pass.draw(0..3, 0..1);
    }

    /// One band of the environment's sweep, after the screen's march (whose bind group, `march_bg`,
    /// it shares: the same uniforms, noise and sky light).
    pub(super) fn record_env_clouds(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        march_bg_index: usize,
    ) {
        if !self.env_clouds_wanted() {
            return;
        }
        let quality = self.volumetric_clouds.settings.quality;
        if self.volumetric_clouds.env.gpu.is_none() {
            let Some(layout) = self
                .volumetric_clouds
                .gpu
                .as_ref()
                .map(|g| g.march_layout.clone())
            else {
                return;
            };
            let made = EnvGpu::new(self, &layout);
            self.volumetric_clouds.env.gpu = Some(made);
        }
        let clouds = &mut self.volumetric_clouds;
        let Some(march_bg) = clouds
            .gpu
            .as_ref()
            .and_then(|g| g.march_bgs.as_ref())
            .map(|b| &b[march_bg_index])
        else {
            return;
        };
        let env = &mut clouds.env;
        if env.row > 0 {
            env.row -= 1;
            return;
        }
        let g = env.gpu.as_ref().expect("made above");
        let rows = g.size.1;
        let write = (env.sweep & 1) as usize;
        env.fresh = !env.history_valid;
        let weight = if env.history_valid && env.blend {
            BLEND_HISTORY_WEIGHT
        } else if env.history_valid {
            HISTORY_WEIGHT
        } else {
            0.0
        };
        self.queue.write_buffer(
            &g.band,
            0,
            bytemuck::cast_slice(&[0.0, (env.sweep % 64) as f32, weight, 0.0]),
        );
        crate::graph_step!(encoder, "vclouds_env");
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("vclouds_env"),
                timestamp_writes: profiler.compute_pass_timestamp_writes("vclouds_env"),
            });
            pass.set_bind_group(0, march_bg, &[]);
            pass.set_bind_group(1, &g.march_bgs[write], &[]);
            pass.set_pipeline(&g.march);
            pass.dispatch_workgroups(g.size.0.div_ceil(8), rows.div_ceil(8), 1);
        }
        crate::graph_leave!(encoder, "vclouds_env");
        env.row = sweep_frames(quality) - 1;
        env.finished = Some(write);
        env.sweep = env.sweep.wrapping_add(1);
        env.history_valid = true;
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu;

    fn engine() -> Option<crate::engine::EngineState> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = crate::test_device::found(
            "volumetric_clouds_env.rs: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        if adapter.get_info().device_type == gpu::DeviceType::Cpu && !crate::test_device::required()
        {
            crate::test_device::proved_nothing("volumetric_clouds_env.rs: only a software adapter");
            return None;
        }
        let (device, queue) = crate::test_device::found(
            "volumetric_clouds_env.rs: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                label: Some("volumetric_clouds_env_test"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        let mut eng = crate::engine::EngineState::new(crate::renderer::Renderer::new_headless(
            device, queue, 320, 180,
        ));
        eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
        Some(eng)
    }

    /// Mip `level` of the procedural sky's environment, linear RGBA.
    fn mip(r: &crate::renderer::Renderer, level: u32) -> (u32, u32, Vec<[f32; 4]>) {
        let t = &r.procedural_sky_equirect_texture;
        let (w, h) = ((t.width() >> level).max(1), (t.height() >> level).max(1));
        let row = (w * 8).div_ceil(256) * 256;
        let buffer = r.device.create_buffer(&gpu::BufferDescriptor {
            label: None,
            size: u64::from(row * h),
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = r.device.create_command_encoder(&Default::default());
        let mut src = t.as_image_copy();
        src.mip_level = level;
        enc.copy_texture_to_buffer(
            src,
            gpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            gpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        r.queue.submit([enc.finish()]);
        buffer
            .slice(..)
            .map_async(gpu::MapMode::Read, |res| res.unwrap());
        let _ = r.device.poll(gpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range().to_vec();
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let i = (y * row + x * 8) as usize;
                let c = |k: usize| {
                    half::f16::from_le_bytes([data[i + 2 * k], data[i + 2 * k + 1]]).to_f32()
                };
                out.push([c(0), c(1), c(2), c(3)]);
            }
        }
        (w, h, out)
    }

    /// Mean luminance of rows `rows` (as shares of the height) of a mip.
    fn band(m: &(u32, u32, Vec<[f32; 4]>), rows: std::ops::Range<f32>) -> f32 {
        let (w, h, px) = m;
        let (y0, y1) = (
            (rows.start * *h as f32) as u32,
            (rows.end * *h as f32) as u32,
        );
        let mut s = 0.0;
        for y in y0..y1.max(y0 + 1) {
            for x in 0..*w {
                let p = px[(y * w + x) as usize];
                s += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            }
        }
        s / ((y1.max(y0 + 1) - y0) * w) as f32
    }

    /// The share of the pixels in rows `rows` (as shares of the height) that differ by more than 5 %.
    fn changed(
        a: &(u32, u32, Vec<[f32; 4]>),
        b: &(u32, u32, Vec<[f32; 4]>),
        rows: std::ops::Range<f32>,
    ) -> f32 {
        let (w, h, _) = a;
        let (y0, y1) = (
            (rows.start * *h as f32) as u32,
            (rows.end * *h as f32) as u32,
        );
        let mut n = 0;
        for y in y0..y1 {
            for x in 0..*w {
                let i = (y * w + x) as usize;
                let d: f32 = (0..3).map(|c| (a.2[i][c] - b.2[i][c]).abs()).sum();
                let m: f32 = (0..3).map(|c| a.2[i][c]).sum::<f32>().max(1e-4);
                if d / m > 0.05 {
                    n += 1;
                }
            }
        }
        n as f32 / ((y1 - y0) * w) as f32
    }

    fn frame(eng: &mut crate::engine::EngineState) {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 2.0, 0.0, 0.0, 4.0, -10.0, 0.0, 1.0, 0.0, 70.0, 0.0);
        r.set_directional_light(0.4, 0.6, -0.7, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.4);
        eng.end_frame();
    }

    fn sky(eng: &mut crate::engine::EngineState) {
        let r = &mut eng.renderer;
        r.set_procedural_sky(true, 1.0, 1.0, 0.1);
        r.set_sun_direction(0.4, 0.6, -0.7, 1.0);
        r.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    }

    /// Every prefiltered mip of the procedural environment holds the whole sphere: its sky above
    /// and its dark ground below, as the first mip does. (All the mips were filtered with the last
    /// uniforms written before the bake's one submission, the diffuse map's 128 x 64, so a mip of
    /// 64 x 32 or less held the upper half of the sky stretched over it, and a rough reflection
    /// of the ground showed sky.)
    #[test]
    fn each_prefiltered_mip_holds_the_whole_sky() {
        let Some(mut eng) = engine() else {
            return;
        };
        sky(&mut eng);
        for _ in 0..3 {
            frame(&mut eng);
        }
        let r = &eng.renderer;
        let first = mip(r, 1);
        let ratio = |m: &(u32, u32, Vec<[f32; 4]>)| band(m, 0.8..1.0) / band(m, 0.0..0.3).max(1e-6);
        let want = ratio(&first);
        for level in 2..5 {
            let m = mip(r, level);
            eprintln!(
                "mip {level}: ground/sky {:.3} (mip 1: {want:.3})",
                ratio(&m)
            );
            assert!(
                (ratio(&m) - want).abs() < 0.15 + want * 0.5,
                "mip {level}: ground against sky {:.3}, mip 1 {want:.3}",
                ratio(&m)
            );
        }
    }

    /// The clouds reach the environment: with them on, after a few sweeps the sky part of its
    /// top mip has changed and the ground part has not; with them off again it is the clear sky.
    /// Off (`set_volumetric_cloud_reflections(false)`), it never changes.
    #[test]
    fn the_clouds_reach_the_environment_and_leave_it() {
        let Some(mut eng) = engine() else {
            return;
        };
        sky(&mut eng);
        for _ in 0..3 {
            frame(&mut eng);
        }
        let clear = mip(&eng.renderer, 0);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        for _ in 0..40 {
            frame(&mut eng);
        }
        let r = &eng.renderer;
        assert!(
            r.volumetric_clouds.env.composited,
            "no sweep was laid over the sky"
        );
        assert!(
            r.cloud_sky_light_view().is_some(),
            "the march does not read the clear sky's light"
        );
        let clouded = mip(r, 0);
        let up = changed(&clear, &clouded, 0.05..0.45);
        let down = changed(&clear, &clouded, 0.55..1.0);
        eprintln!(
            "environment with clouds: {:.0} % of the sky changed, {:.1} % of the ground",
            up * 100.0,
            down * 100.0
        );
        assert!(
            up > 0.3,
            "the clouds changed {:.0} % of the environment's sky",
            up * 100.0
        );
        assert!(
            down < 0.01,
            "the clouds changed {:.1} % of the ground",
            down * 100.0
        );

        eng.renderer
            .set_volumetric_clouds(false, 1500.0, 2700.0, 0.7, 0.04);
        frame(&mut eng);
        let back = mip(&eng.renderer, 0);
        let left = changed(&clear, &back, 0.05..0.45);
        assert!(left < 0.01, "{:.1} % of the sky kept clouds", left * 100.0);

        eng.renderer.set_volumetric_cloud_reflections(false);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        for _ in 0..40 {
            frame(&mut eng);
        }
        let off = mip(&eng.renderer, 0);
        let off_changed = changed(&clear, &off, 0.05..0.45);
        assert!(
            off_changed < 0.01,
            "off, {:.1} % of the sky has clouds",
            off_changed * 100.0
        );
    }

    /// The clouds in the environment take the clouds' own sun: a strong one makes the environment's
    /// sky brighter than one without light, the key light being the same; its ground stays.
    #[test]
    fn the_clouds_own_sun_lights_them_in_the_environment() {
        if !crate::renderer::Renderer::volumetric_clouds_supported() {
            return;
        }
        // A new engine for each, so that neither holds the other's sweeps.
        let lit = |power: f32| {
            let mut eng = engine()?;
            sky(&mut eng);
            let r = &mut eng.renderer;
            r.set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
            r.set_volumetric_cloud_sun([0.4, 0.6, -0.7], [1.0; 3], power);
            for _ in 0..40 {
                frame(&mut eng);
            }
            assert!(
                eng.renderer.volumetric_clouds.env.composited,
                "no sweep was laid over the sky"
            );
            Some(mip(&eng.renderer, 0))
        };
        let Some(dark) = lit(0.0) else {
            return;
        };
        let bright = lit(20.0).expect("a device, as before");
        let (before, after) = (band(&dark, 0.05..0.45), band(&bright, 0.05..0.45));
        let up = changed(&dark, &bright, 0.05..0.45);
        let down = changed(&dark, &bright, 0.55..1.0);
        let what = format!(
            "the environment's sky {before:.4} under clouds without a sun, {after:.4} with a \
             strong one; changed: {:.0} % of the sky, {:.1} % of the ground",
            up * 100.0,
            down * 100.0
        );
        eprintln!("{what}");
        assert!(after > before * 1.2 && up > 0.3, "{what}");
        assert!(down < 0.01, "{what}");
    }

    /// What a re-bake of the environment takes, with the clouds laid over the sky and without:
    /// the bake and a wait for it, timed on the CPU (so with the submissions' overhead), the
    /// median of 21 each, alternated. Printed, not judged.
    #[test]
    fn what_the_environment_rebake_costs() {
        let Some(mut eng) = engine() else {
            return;
        };
        sky(&mut eng);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        for _ in 0..20 {
            frame(&mut eng);
        }
        let r = &mut eng.renderer;
        let mut timed = |clouds: bool, r: &mut crate::renderer::Renderer| {
            r.volumetric_clouds.env.enabled = clouds;
            r.volumetric_clouds.env.refreshing = clouds;
            let t = std::time::Instant::now();
            r.bake_procedural_ibl();
            let _ = r.device.poll(gpu::PollType::wait_indefinitely());
            t.elapsed().as_secs_f64() * 1000.0
        };
        let (mut with, mut without) = (Vec::new(), Vec::new());
        for _ in 0..21 {
            without.push(timed(false, r));
            with.push(timed(true, r));
        }
        r.volumetric_clouds.env.refreshing = false;
        r.volumetric_clouds.env.enabled = true;
        for v in [&mut with, &mut without] {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        eprintln!(
            "environment re-bake: {:.2} ms with the clouds laid over the sky, {:.2} ms without (median of 21)",
            with[10], without[10]
        );
    }

    /// Frame-to-frame change of the environment's sky (mean absolute, top mip, rows 5..45 %)
    /// over three sweeps, with the clouds on and the cross-fade on or off.
    fn sky_steps(blend: bool) -> Option<Vec<f32>> {
        let mut eng = engine()?;
        sky(&mut eng);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        eng.renderer.set_env_cloud_blend(blend);
        for _ in 0..40 {
            frame(&mut eng);
        }
        let rows = |m: &(u32, u32, Vec<[f32; 4]>)| {
            let (w, h, px) = m;
            let (y0, y1) = ((*h as f32 * 0.05) as u32, (*h as f32 * 0.45) as u32);
            (y0..y1)
                .flat_map(|y| (0..*w).map(move |x| (y * w + x) as usize))
                .map(|i| px[i])
                .collect::<Vec<_>>()
        };
        let mut last = rows(&mip(&eng.renderer, 0));
        let mut steps = Vec::new();
        for _ in 0..48 {
            frame(&mut eng);
            let now = rows(&mip(&eng.renderer, 0));
            let d: f32 = now
                .iter()
                .zip(&last)
                .map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>())
                .sum();
            steps.push(d / now.len() as f32);
            last = now;
        }
        Some(steps)
    }

    /// With the cross-fade on, the environment's clouds change a little every frame, not all at
    /// once a sweep: the largest frame's change is a small share of three sweeps' change (off,
    /// each sweep's change falls on one frame: a third of it or more).
    #[test]
    fn the_cross_fade_spreads_each_sweep_over_its_frames() {
        let Some(off) = sky_steps(false) else {
            return;
        };
        let Some(on) = sky_steps(true) else {
            return;
        };
        let share = |s: &[f32]| {
            let total: f32 = s.iter().sum();
            s.iter().cloned().fold(0.0, f32::max) / total.max(1e-9)
        };
        eprintln!(
            "largest step / total: off {:.3}, on {:.3}",
            share(&off),
            share(&on)
        );
        assert!(
            off.iter().sum::<f32>() > 0.0,
            "the clouds never changed the environment"
        );
        assert!(
            share(&off) > 0.2,
            "off: the sweeps did not land at once ({:.3})",
            share(&off)
        );
        assert!(
            share(&on) < 0.1,
            "on: a frame took {:.3} of the change",
            share(&on)
        );
    }

    #[test]
    fn the_fade_ends_on_the_bake_and_its_shader_is_valid() {
        for quality in [super::Quality::High, super::Quality::Low] {
            let frames = super::sweep_frames(quality);
            let shares: Vec<f32> = (1..=frames).map(|k| super::fade_share(k, frames)).collect();
            assert!(shares[0] > 0.0 && shares.windows(2).all(|w| w[1] > w[0]));
            assert_eq!(shares.last(), Some(&1.0));
        }
        assert_eq!(super::fade_share(1, 0), 1.0);
        let module = gpu::naga::front::wgsl::parse_str(super::BLEND_WGSL).expect("parses");
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("valid");
        assert!(!super::EnvClouds::new().blend, "off by default");
    }

    /// Turned off in the middle of a fade, the environment is that fade's bake, its copies are
    /// gone; and the first sweep after a camera cut is laid at once.
    #[test]
    fn the_cross_fade_ends_when_turned_off_and_skips_a_cut() {
        let Some(mut eng) = engine() else {
            return;
        };
        sky(&mut eng);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.7, 0.04);
        eng.renderer.set_env_cloud_blend(true);
        let run = |eng: &mut crate::engine::EngineState, until: fn(&super::EnvClouds) -> bool| {
            for _ in 0..200 {
                frame(eng);
                if until(&eng.renderer.volumetric_clouds.env) {
                    return;
                }
            }
            panic!("not reached in 200 frames");
        };
        run(&mut eng, |env| {
            env.fade.is_some_and(|(shown, _)| shown == 4)
        });
        let mid = mip(&eng.renderer, 0);
        eng.renderer.set_env_cloud_blend(false);
        let env = &eng.renderer.volumetric_clouds.env;
        assert!(env.fade.is_none() && env.blend_gpu.is_none());
        assert!(
            mid.2 != mip(&eng.renderer, 0).2,
            "the fade stopped half way"
        );

        eng.renderer.set_env_cloud_blend(true);
        run(&mut eng, |env| {
            env.fade.is_some_and(|(shown, _)| shown == 1)
        });
        eng.renderer.reset_temporal_history();
        run(&mut eng, |env| env.fresh && env.finished.is_some());
        run(&mut eng, |env| env.finished.is_none());
        assert!(
            eng.renderer.volumetric_clouds.env.fade.is_none(),
            "the old place's clouds fade into the new one's"
        );
    }
}
